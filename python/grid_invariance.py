#!/usr/bin/env python3
"""Head-write quantization grid on SmolLM2-135M. Not part of make test.

Replays the float64 full element of python/checkpoint_gauge.py (seed 20261203,
RMSNorm variance kept in float64) and asks whether the one-bin classical
mismatch is a bin edge or a real motion of the head-write norms.

The grid is q = round(x / step - offset) with step = max|x| / 3.5 frozen from
the baseline. offset 0 is the sweep. A mismatch that disappears when the
offset moves is a bin edge. A mismatch that survives a small offset shift is
the orbit.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import checkpoint_gauge as cg  # noqa: E402

OFFSETS = (0.0, 1e-6, -1e-6, 1e-4, -1e-4, 1e-3, -1e-3, 0.01, -0.01, 0.05, 0.1, -0.1, 0.25)


def advance_rng(gen: torch.Generator, n_layers: int, n_kv: int, hd: int, d: int) -> None:
    """Consume the generator the way run_dtype does before the full element."""
    cg.random_rotation(d, gen)
    for _ in range(n_layers * n_kv):
        cg.torus(hd, gen)
    for _ in range(n_layers * n_kv):
        cg.random_gl(hd, gen)


def head_perm(n_heads: int, n_kv: int) -> torch.Tensor:
    """Destination of each head under the within-group reversal in apply_factor."""
    hpg = n_heads // n_kv
    perm = torch.arange(n_heads)
    for g in range(n_kv):
        heads = list(range(g * hpg, (g + 1) * hpg))
        rev = list(reversed(heads))
        for src, dst in zip(heads, rev):
            perm[src] = dst
    return perm


def align_heads(series: torch.Tensor, perm: torch.Tensor, n_heads: int) -> torch.Tensor:
    # series is (L*H, S), row-major over heads.
    length = series.shape[-1]
    layers = series.shape[0] // n_heads
    grouped = series.reshape(layers, n_heads, length)
    return grouped[:, perm, :].reshape(-1, length)


def edge_distance(x: torch.Tensor, step: float, offset: float) -> torch.Tensor:
    y = x / step - offset
    return 0.5 - (y - torch.round(y)).abs()


def quantize(x: torch.Tensor, step: float, offset: float) -> torch.Tensor:
    return torch.round(x / step - offset)


def summarize_pair(base: torch.Tensor, other: torch.Tensor, step: float, offset: float) -> dict:
    delta = (base - other).abs()
    bins_base = quantize(base, step, offset)
    bins_other = quantize(other, step, offset)
    flip = bins_base != bins_other
    edges = edge_distance(base, step, offset)
    n_flip = int(flip.sum().item())
    out = {
        "flips": n_flip,
        "samples": int(base.numel()),
        "max_abs": float(delta.max().item()),
        "nearest_edge_bins": float(edges.min().item()),
    }
    if n_flip:
        flip_edge = edges[flip]
        flip_delta = delta[flip]
        out["min_flip_edge_bins"] = float(flip_edge.min().item())
        out["max_flip_abs"] = float(flip_delta.max().item())
        out["max_flip_abs_over_step"] = float((flip_delta / step).max().item())
    return out


def flip_rows(base: torch.Tensor, other: torch.Tensor, step: float, n_heads: int, limit: int = 12) -> list:
    delta = (base - other).abs()
    flip = quantize(base, step, 0.0) != quantize(other, step, 0.0)
    edges = edge_distance(base, step, 0.0)
    idx = flip.nonzero(as_tuple=False)
    rows = []
    # Closest flips first.
    if idx.numel() == 0:
        return rows
    order = torch.argsort(edges[flip])
    for k in order[:limit].tolist():
        i, t = int(idx[k, 0]), int(idx[k, 1])
        layer, head = divmod(i, n_heads)
        x = float(base[i, t].item())
        y = float(other[i, t].item())
        rows.append(
            {
                "layer": layer,
                "head": head,
                "token": t,
                "baseline": x,
                "aligned": y,
                "abs_delta": abs(x - y),
                "bin_baseline": int(quantize(base[i, t], step, 0.0).item()),
                "bin_aligned": int(quantize(other[i, t], step, 0.0).item()),
                "edge_bins": float(edges[i, t].item()),
                "delta_over_step": abs(x - y) / step,
            }
        )
    return rows


def closest_edges(base: torch.Tensor, other: torch.Tensor, step: float, n_heads: int, limit: int = 5) -> list:
    edges = edge_distance(base, step, 0.0)
    flat = edges.reshape(-1)
    take = min(limit, flat.numel())
    vals, pos = torch.topk(flat, take, largest=False)
    rows = []
    length = base.shape[-1]
    for v, p in zip(vals.tolist(), pos.tolist()):
        i, t = divmod(int(p), length)
        layer, head = divmod(i, n_heads)
        rows.append(
            {
                "layer": layer,
                "head": head,
                "token": t,
                "edge_bins": float(v),
                "abs_delta": float((base[i, t] - other[i, t]).abs().item()),
                "delta_over_step": float((base[i, t] - other[i, t]).abs().item()) / step,
            }
        )
    return rows


def multiset_max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    sa, _ = torch.sort(a.reshape(-1))
    sb, _ = torch.sort(b.reshape(-1))
    return float((sa - sb).abs().max().item())


def evidence_multiset(a: torch.Tensor, b: torch.Tensor) -> dict:
    diff = cg.multiset_diff(cg.evidence_batch(a), cg.evidence_batch(b))
    return {k: float(diff[k]) if k in ("classical", "sigma") else int(diff[k]) for k in diff}


def match_series(base: torch.Tensor, other: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Greedy row matching. Head relabeling preserves the multiset of series."""
    n = base.shape[0]
    used = torch.zeros(n, dtype=torch.bool)
    index = torch.empty(n, dtype=torch.long)
    worst = 0.0
    inf = torch.tensor(float("inf"))
    for i in range(n):
        dist = (other - base[i]).abs().amax(dim=-1)
        dist = dist.masked_fill(used, inf)
        j = int(torch.argmin(dist).item())
        used[j] = True
        index[i] = j
        worst = max(worst, float(dist[j].item()))
    return other[index], worst


def rank_crossings(base: torch.Tensor, other: torch.Tensor, step: float) -> list:
    """Order statistics that fall on opposite sides of a bin edge."""
    sa, ia = torch.sort(base.reshape(-1))
    sb, ib = torch.sort(other.reshape(-1))
    flip = quantize(sa, step, 0.0) != quantize(sb, step, 0.0)
    rows = []
    length = base.shape[-1]
    for k in flip.nonzero(as_tuple=False).flatten().tolist():
        pa = int(ia[k].item())
        pb = int(ib[k].item())
        xa = float(sa[k].item())
        xb = float(sb[k].item())
        rows.append(
            {
                "rank": int(k),
                "baseline": xa,
                "gauged": xb,
                "abs_delta": abs(xa - xb),
                "delta_over_step": abs(xa - xb) / step,
                "edge_bins_baseline": float(edge_distance(sa[k], step, 0.0).item()),
                "edge_bins_gauged": float(edge_distance(sb[k], step, 0.0).item()),
                "bin_baseline": int(quantize(sa[k], step, 0.0).item()),
                "bin_gauged": int(quantize(sb[k], step, 0.0).item()),
                "baseline_index": [pa // length, pa % length],
                "gauged_index": [pb // length, pb % length],
            }
        )
    return rows


def capture_head(model, ids, perm: torch.Tensor, n_heads: int):
    cap = cg.capture(model, ids)
    logits = cap["logits"]
    series = cg.series_from("head contrib norm", cap)
    aligned = align_heads(series, perm, n_heads)
    del cap
    gc.collect()
    return logits, series, aligned


def main() -> None:
    torch.set_num_threads(4)
    cg.compile_evidence()
    cg.check_evidence_cli()
    cg.patch_softmax_dtype()
    cg.patch_rmsnorm_dtype()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cg.MODEL_ID)
    ids = cg.prompt_ids(tok)
    model, _ = cg.load_model(torch.float64)
    tied = cg.untie_lm_head(model)
    cg.absorb_gains(model)
    cfg = model.config
    d = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or d // n_heads
    n_layers = cfg.num_hidden_layers
    perm = head_perm(n_heads, n_kv)

    print(f"model {cg.MODEL_ID} tokens {ids.shape[1]} seed {cg.SEED} float64 RMSNorm", flush=True)
    print(f"d {d} layers {n_layers} heads {n_heads} kv {n_kv} head_dim {hd} tied_cloned {tied}", flush=True)

    base_logits, base_series, base_aligned = capture_head(model, ids, perm, n_heads)
    scale = float(base_series.abs().max().item())
    step = scale / 3.5
    print(f"baseline head-write scale {scale:.12g} step {step:.12g}", flush=True)

    # Pure head reversal. No generator use, so this does not disturb the full element.
    trial = cg._clone(model)
    cg.apply_factor(trial, "head_pi", torch.Generator().manual_seed(0))
    hp_logits, hp_series, hp_aligned = capture_head(trial, ids, perm, n_heads)
    del trial
    gc.collect()

    gen = torch.Generator().manual_seed(cg.SEED)
    advance_rng(gen, n_layers, n_kv, hd, d)
    trial = cg._clone(model)
    cg.apply_factor(trial, "all", gen)
    all_logits, all_series, all_aligned = capture_head(trial, ids, perm, n_heads)
    del trial, model
    gc.collect()

    def logit_err(other):
        return float((base_logits - other).abs().max().item())

    def block(name, series, reversed_rows, logits):
        indexed = float((base_series - series).abs().max().item())
        reversed_max = float((base_series - reversed_rows).abs().max().item())
        matched, matched_max = match_series(base_series, series)
        multi = multiset_max_abs(base_series, series)
        refit = float(series.abs().max().item()) / 3.5
        crossings = rank_crossings(base_series, series, step)
        print(
            f"{name}: logit {logit_err(logits):.3e} indexed {indexed:.3e} "
            f"reversal {reversed_max:.3e} matched {matched_max:.3e} "
            f"value-multiset {multi:.3e} step rel {abs(refit - step) / step:.3e} "
            f"rank crossings {len(crossings)}",
            flush=True,
        )
        for row in crossings[:8]:
            print(
                f"  rank {row['rank']} bin {row['bin_baseline']} -> {row['bin_gauged']} "
                f"|dx| {row['abs_delta']:.3e} ({row['delta_over_step']:.3e} bins) "
                f"edge {row['edge_bins_baseline']:.3e} / {row['edge_bins_gauged']:.3e}",
                flush=True,
            )
        offsets = []
        for offset in OFFSETS:
            summary = summarize_pair(base_series, matched, step, offset)
            ev = evidence_multiset(quantize(base_series, step, offset), quantize(series, step, offset))
            summary["offset"] = offset
            summary["evidence_multiset"] = ev
            offsets.append(summary)
            print(
                f"  offset {offset:+.4g} matched flips {summary['flips']} "
                f"classical {ev['classical']:.6g} sigma {ev['sigma']:.6g} "
                f"matched max|dx| {summary['max_abs']:.3e}",
                flush=True,
            )
        return {
            "logit": logit_err(logits),
            "indexed_max_abs": indexed,
            "within_group_reversal_max_abs": reversed_max,
            "matched_series_max_abs": matched_max,
            "value_multiset_max_abs": multi,
            "refit_step": refit,
            "refit_step_rel": abs(refit - step) / step,
            "rank_crossings": crossings,
            "closest_edges": closest_edges(base_series, matched, step, n_heads),
            "offsets": offsets,
        }

    head_pi = block("head_pi", hp_series, hp_aligned, hp_logits)
    full = block("all", all_series, all_aligned, all_logits)

    gaps = [row["evidence_multiset"]["classical"] for row in full["offsets"]]
    classical0 = gaps[0]
    cleared = classical0 > 0 and all(g == 0 for g in gaps[1:])
    dust = full["value_multiset_max_abs"] < 1e-6 * step
    if classical0 == 0 and dust:
        kind = "bin-edge-absent"
    elif cleared and dust:
        kind = "bin-edge"
    elif classical0 > 0 and not cleared:
        kind = "orbit"
    else:
        kind = "unresolved"

    report = {
        "model": cg.MODEL_ID,
        "seed": cg.SEED,
        "dtype": "float64",
        "rmsnorm": "variance kept in float64",
        "tokens": int(ids.shape[1]),
        "scale": scale,
        "step": step,
        "head_permutation": "reverse heads inside each key-value group",
        "classification": kind,
        "head_pi": head_pi,
        "all": full,
    }
    dest = ROOT / "python" / "results" / "grid-item4.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"classification {kind}", flush=True)
    print(f"wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
