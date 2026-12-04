#!/usr/bin/env python3
"""Channel measurements and the LLaMA gauge on a real checkpoint.

Not part of `make test`. Needs torch, transformers, and g++.

The checkpoint is HuggingFaceTB/SmolLM2-135M (LlamaForCausalLM, Apache-2.0).
Weights stay in the Hugging Face cache and are not committed.

HF Llama RoPE pairs coordinate i with i+head_dim/2 (rotate_half). The rotary
torus is built on those planes so it commutes with this checkpoint's RoPE.
RMSNorm gains are absorbed into the maps that read them (arXiv:2612.02679
§3.3) and the norm scales are set to 1 before the gauge of §3.4 is applied.
A tied lm_head is cloned first so the final gain is absorbed only into the
unembedding.

`python3 python/checkpoint_gauge.py --g5-g6` is a separate probe of (g5) and
(g6). It writes python/results/smollm2-135m-g5-g6.json and does not touch the
measurement grid in python/results/smollm2-135m.json.
"""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "tools" / "series_evidence.cpp"
BIN = ROOT / "build" / "series_evidence"
MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
SEED = 20261203
MAX_TOKENS = 64

FACTORS = ("R", "A", "B", "lambda", "head_pi", "neuron_pi", "all")


def compile_evidence() -> None:
    BIN.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        ["g++", "-std=c++17", "-O2", f"-I{ROOT / 'legacy'}", str(CPP), "-o", str(BIN)]
    )


def evidence_batch(series: torch.Tensor) -> dict[str, torch.Tensor]:
    """series: (n, T) float tensor. Returns classical, sigma, confirmed, talent."""
    arr = series.detach().to(dtype=torch.float64, device="cpu").contiguous()
    n, length = arr.shape
    payload = struct.pack("<ii", n, length) + arr.numpy().tobytes()
    proc = subprocess.run([str(BIN)], input=payload, capture_output=True, check=True)
    need = n * (4 + 4 + 4 + 4)
    if len(proc.stdout) != need:
        raise RuntimeError(f"evidence cli wrote {len(proc.stdout)} bytes, expected {need}")
    classical = torch.empty(n)
    sigma = torch.empty(n)
    confirmed = torch.empty(n, dtype=torch.int32)
    talent = torch.empty(n, dtype=torch.int32)
    off = 0
    for i in range(n):
        classical[i], sigma[i], confirmed[i], talent[i] = struct.unpack_from("<ffii", proc.stdout, off)
        off += 16
    return {
        "classical": classical,
        "sigma": sigma,
        "confirmed": confirmed,
        "talent": talent,
    }


def check_evidence_cli() -> None:
    # The C++ suite pins the legacy goldens. This only checks that the batch CLI runs.
    series = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]], dtype=torch.float64)
    out = evidence_batch(series)
    if not (out["classical"][0] > 0 and out["sigma"][0] == 0 and out["confirmed"][0] == 0):
        raise RuntimeError(f"evidence cli failed the monotone smoke test: {out}")


def patch_rmsnorm_dtype() -> None:
    """Keep RMSNorm in the activation dtype.

    transformers computes the variance in float32 even when the residual is
    float64. The sum of squares is then not rotation-equivariant: R changes
    the coordinates, and the float32 rounding of ||Rx||^2 differs from ||x||^2.
    Float32 and bfloat16 keep the library's float32 reduction.
    """
    import transformers.models.llama.modeling_llama as ml

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        compute = torch.float64 if input_dtype == torch.float64 else torch.float32
        x = hidden_states.to(compute)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight.to(compute) * x).to(input_dtype)

    ml.LlamaRMSNorm.forward = forward


def patch_softmax_dtype() -> None:
    """Eager attention in transformers softmaxes in float32. Keep the query dtype."""
    import transformers.models.llama.modeling_llama as ml

    def eager_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        scaling: float,
        dropout: float = 0.0,
        **kwargs,
    ):
        key_states = ml.repeat_kv(key, module.num_key_value_groups)
        value_states = ml.repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=query.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    ml.eager_attention_forward = eager_attention_forward
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        if hasattr(ALL_ATTENTION_FUNCTIONS, "_global_mapping"):
            ALL_ATTENTION_FUNCTIONS._global_mapping["eager"] = eager_attention_forward
        elif isinstance(ALL_ATTENTION_FUNCTIONS, dict):
            ALL_ATTENTION_FUNCTIONS["eager"] = eager_attention_forward
    except Exception:
        pass


def load_model(dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=dtype, attn_implementation="eager"
    )
    model.eval()
    return model, tok


def prompt_ids(tok) -> torch.Tensor:
    text = (
        "The residual stream of a decoder has an inner product and no preferred basis. "
        "Heads share a value space inside a key-value group, and each SwiGLU neuron "
        "is a gate, an up projection, and a down projection. "
    ) * 4
    ids = tok(text, return_tensors="pt").input_ids
    if ids.shape[1] < 16:
        raise RuntimeError(f"prompt tokenized to only {ids.shape[1]} tokens")
    return ids[:, :MAX_TOKENS]


def untie_lm_head(model) -> bool:
    emb = model.model.embed_tokens.weight
    head = model.lm_head.weight
    tied = emb.data_ptr() == head.data_ptr()
    if tied:
        model.lm_head.weight = nn.Parameter(head.detach().clone())
    return tied


def absorb_gains(model) -> None:
    """Fold RMSNorm gains into the following linears and set the gains to 1."""
    for layer in model.model.layers:
        g = layer.input_layernorm.weight.data
        for proj in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
        ):
            proj.weight.data.mul_(g.unsqueeze(0))
        layer.input_layernorm.weight.data.fill_(1)
        g2 = layer.post_attention_layernorm.weight.data
        for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
            proj.weight.data.mul_(g2.unsqueeze(0))
        layer.post_attention_layernorm.weight.data.fill_(1)
    gf = model.model.norm.weight.data
    model.lm_head.weight.data.mul_(gf.unsqueeze(0))
    model.model.norm.weight.data.fill_(1)


@torch.no_grad()
def logits_of(model, ids) -> torch.Tensor:
    return model(ids).logits.detach()


@torch.no_grad()
def capture(model, ids) -> dict[str, torch.Tensor]:
    cfg = model.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    n_heads = cfg.num_attention_heads
    residuals: list[torch.Tensor] = []
    heads: list[torch.Tensor] = []
    neurons: list[torch.Tensor] = []
    handles = []
    for layer in model.model.layers:
        handles.append(
            layer.register_forward_hook(
                lambda _m, _i, out, box=residuals: box.append(out.detach())
            )
        )
        handles.append(
            layer.self_attn.o_proj.register_forward_pre_hook(
                lambda _m, args, box=heads: box.append(args[0].detach())
            )
        )
        handles.append(
            layer.mlp.down_proj.register_forward_pre_hook(
                lambda _m, args, box=neurons: box.append(args[0].detach())
            )
        )
    logits = logits_of(model, ids)
    for handle in handles:
        handle.remove()
    residual = torch.stack(residuals, 0)[:, 0].to(torch.float64)  # L, S, D
    head = torch.stack(
        [h.reshape(h.shape[0], h.shape[1], n_heads, hd) for h in heads], 0
    )[:, 0].permute(0, 2, 1, 3).contiguous().to(torch.float64)  # L, H, S, Dv
    neuron = torch.stack(neurons, 0)[:, 0].to(torch.float64)  # L, S, F
    return {
        "logits": logits[0].to(torch.float64),
        "residual": residual,
        "head": head,
        "neuron": neuron,
        "down": _down_columns(model),
        "o_proj": _o_slices(model, n_heads, hd),
    }


def _down_columns(model) -> torch.Tensor:
    cols = [layer.mlp.down_proj.weight.detach().to(torch.float64).T for layer in model.model.layers]
    return torch.stack(cols, 0)  # L, F, D


def _o_slices(model, n_heads: int, hd: int) -> torch.Tensor:
    slices = []
    for layer in model.model.layers:
        w = layer.self_attn.o_proj.weight.detach().to(torch.float64)  # D, H*hd
        slices.append(w.view(w.shape[0], n_heads, hd).permute(1, 0, 2))  # H, D, hd
    return torch.stack(slices, 0)  # L, H, D, hd


def count_ties(tensor: torch.Tensor, token_dim: int) -> dict[str, int]:
    a = tensor.transpose(token_dim, -1)
    # a: (..., T, rest) flattened as series along the last-but-one? 
    # After moving token to dim 1 of a contiguous view of pairs:
    left = tensor.narrow(token_dim, 0, tensor.shape[token_dim] - 1)
    right = tensor.narrow(token_dim, 1, tensor.shape[token_dim] - 1)
    eq = left == right
    # series with at least one tie
    reduce_dims = [d for d in range(eq.ndim) if d != token_dim]
    # eq has token_dim shortened. Count per series by flattening non-token axes.
    series = eq.transpose(token_dim, 0).reshape(eq.shape[token_dim], -1)
    with_tie = int((series.any(dim=0)).sum().item())
    return {
        "pairs": int(eq.numel()),
        "ties": int(eq.sum().item()),
        "series": int(series.shape[1]),
        "series_with_tie": with_tie,
    }


def head_contrib_norm(head: torch.Tensor, o_slices: torch.Tensor) -> torch.Tensor:
    # head (L,H,S,Dv), o (L,H,D,Dv) -> (L,H,S)
    contrib = torch.einsum("lhsv,lhdv->lhsd", head, o_slices)
    return contrib.norm(dim=-1)


def neuron_contrib_norm(neuron: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    # neuron (L,S,F), down (L,F,D) -> (L,S,F)
    col = down.norm(dim=-1)  # L, F
    return neuron.abs() * col[:, None, :]


def consecutive_inner(residual: torch.Tensor) -> torch.Tensor:
    # (L, S, D) -> (L, S-1)
    return (residual[:, :-1, :] * residual[:, 1:, :]).sum(-1)


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max().item())


def series_from(kind: str, cap: dict) -> torch.Tensor:
    if kind == "residual raw":
        x = cap["residual"]  # L,S,D
        return x.permute(0, 2, 1).reshape(-1, x.shape[1])
    if kind == "residual norm":
        return cap["residual"].norm(dim=-1)  # L,S
    if kind == "residual inner":
        return consecutive_inner(cap["residual"])
    if kind == "head value raw":
        h = cap["head"]  # L,H,S,Dv
        return h.permute(0, 1, 3, 2).reshape(-1, h.shape[2])
    if kind == "head contrib norm":
        n = head_contrib_norm(cap["head"], cap["o_proj"])  # L,H,S
        return n.reshape(-1, n.shape[-1])
    if kind == "neuron hidden":
        z = cap["neuron"]  # L,S,F
        return z.permute(0, 2, 1).reshape(-1, z.shape[1])
    if kind == "neuron contrib norm":
        n = neuron_contrib_norm(cap["neuron"], cap["down"])  # L,S,F
        return n.permute(0, 2, 1).reshape(-1, n.shape[1])
    raise KeyError(kind)


CHANNELS = (
    "residual raw",
    "residual norm",
    "residual inner",
    "head value raw",
    "head contrib norm",
    "neuron hidden",
    "neuron contrib norm",
)


def quantize(series: torch.Tensor, step: float) -> torch.Tensor:
    return torch.round(series / step)


def evidence_diff(a: dict, b: dict) -> dict[str, float]:
    return {
        "classical": float((a["classical"] - b["classical"]).abs().max()),
        "sigma": float((a["sigma"] - b["sigma"]).abs().max()),
        "confirmed": int((a["confirmed"] != b["confirmed"]).sum()),
        "talent": int((a["talent"] != b["talent"]).sum()),
    }


def multiset_diff(a: dict, b: dict) -> dict[str, float]:
    import numpy as np

    def pack(ev):
        classical = ev["classical"].numpy()
        sigma = ev["sigma"].numpy()
        confirmed = ev["confirmed"].numpy()
        talent = ev["talent"].numpy()
        # lexsort: last key is the primary key.
        order = np.lexsort((talent, confirmed, sigma, classical))
        return classical[order], sigma[order], confirmed[order], talent[order]

    ca, sa, cfa, ta = pack(a)
    cb, sb, cfb, tb = pack(b)
    return {
        "classical": float(np.max(np.abs(ca - cb))),
        "sigma": float(np.max(np.abs(sa - sb))),
        "confirmed": int(np.sum(cfa != cfb)),
        "talent": int(np.sum(ta != tb)),
    }


def torus(hd: int, gen: torch.Generator) -> torch.Tensor:
    half = hd // 2
    rho = 1.5 + 1.0 * torch.rand(half, generator=gen, dtype=torch.float64)
    flip = torch.randint(0, 2, (half,), generator=gen)
    rho = torch.where(flip.bool(), rho, 1.0 / rho)
    theta = 0.8 + 1.8 * torch.rand(half, generator=gen, dtype=torch.float64)
    A = torch.eye(hd, dtype=torch.float64)
    c, s = torch.cos(theta), torch.sin(theta)
    idx = torch.arange(half)
    A[idx, idx] = rho * c
    A[idx, idx + half] = -rho * s
    A[idx + half, idx] = rho * s
    A[idx + half, idx + half] = rho * c
    return A


def check_torus_commutes(hd: int, gen: torch.Generator) -> float:
    A = torus(hd, gen)
    phi = torch.rand(hd // 2, dtype=torch.float64)
    # Build one RoPE block-diagonal on the same planes and compare A R vs R A.
    R = torch.eye(hd, dtype=torch.float64)
    half = hd // 2
    c, s = torch.cos(phi), torch.sin(phi)
    idx = torch.arange(half)
    R[idx, idx] = c
    R[idx, idx + half] = -s
    R[idx + half, idx] = s
    R[idx + half, idx + half] = c
    return float((A @ R - R @ A).abs().max())


def householder_reflection(v: torch.Tensor) -> torch.Tensor:
    u = v.double()
    u = u / u.norm()
    d = u.numel()
    return torch.eye(d, dtype=torch.float64) - 2.0 * torch.outer(u, u)


def random_rotation(d: int, gen: torch.Generator) -> torch.Tensor:
    a = torch.randn(d, d, generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(a)
    if torch.det(q) < 0:
        q[:, 0] *= -1
    return q


def frame_elements(d: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
    """-I, a rotation times one Householder (det -1), and that Householder alone.

    det(-I) = (-1)^d. At even d, including 8 and 576, -I is in SO(d).
    """
    v = torch.arange(1, d + 1, dtype=torch.float64)
    H = householder_reflection(v)
    Q = random_rotation(d, gen)
    return {
        "minus_I": -torch.eye(d, dtype=torch.float64),
        "det_minus": Q @ H,
        "householder": H,
    }


def random_gl(n: int, gen: torch.Generator) -> torch.Tensor:
    eye = torch.eye(n, dtype=torch.float64)
    noise = 0.35 * torch.randn(n, n, generator=gen, dtype=torch.float64)
    B = eye * 1.5 + noise
    if abs(float(torch.det(B))) < 1e-2:
        B = B + eye
    return B


def _rows(w: torch.Tensor, start: int, width: int) -> torch.Tensor:
    return w[start : start + width]


def apply_rotation(model, R: torch.Tensor) -> None:
    dtype = model.lm_head.weight.dtype
    Rt = R.T.to(dtype)
    Rm = R.to(dtype)

    def row_rotate(param):
        param.data.copy_(param.data @ Rt)

    def col_rotate(param):
        param.data.copy_(Rm @ param.data)

    row_rotate(model.model.embed_tokens.weight)
    row_rotate(model.lm_head.weight)
    for layer in model.model.layers:
        row_rotate(layer.self_attn.q_proj.weight)
        row_rotate(layer.self_attn.k_proj.weight)
        row_rotate(layer.self_attn.v_proj.weight)
        col_rotate(layer.self_attn.o_proj.weight)
        row_rotate(layer.mlp.gate_proj.weight)
        row_rotate(layer.mlp.up_proj.weight)
        col_rotate(layer.mlp.down_proj.weight)


def apply_factor(model, factor: str, gen: torch.Generator) -> torch.Tensor | None:
    cfg = model.config
    d = cfg.hidden_size
    hd = getattr(cfg, "head_dim", None) or d // cfg.num_attention_heads
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hpg = n_heads // n_kv
    ff = cfg.intermediate_size
    dtype = model.lm_head.weight.dtype
    R = None
    do_r = factor in ("R", "all")
    do_a = factor in ("A", "all")
    do_b = factor in ("B", "all")
    do_l = factor in ("lambda", "all")
    do_hp = factor in ("head_pi", "all")
    do_np = factor in ("neuron_pi", "all")
    if do_r:
        R = random_rotation(d, gen)
        apply_rotation(model, R)
    if do_a or do_b:
        for layer in model.model.layers:
            q = layer.self_attn.q_proj.weight
            k = layer.self_attn.k_proj.weight
            v = layer.self_attn.v_proj.weight
            o = layer.self_attn.o_proj.weight
            for g in range(n_kv):
                heads = range(g * hpg, (g + 1) * hpg)
                if do_a:
                    A = torus(hd, gen).to(dtype)
                    AinvT = torch.linalg.inv(A.double()).T.to(dtype)
                    for h in heads:
                        sl = slice(h * hd, (h + 1) * hd)
                        q.data[sl] = A @ q.data[sl]
                    slk = slice(g * hd, (g + 1) * hd)
                    k.data[slk] = AinvT @ k.data[slk]
                if do_b:
                    B = random_gl(hd, gen).to(dtype)
                    Binv = torch.linalg.inv(B.double()).to(dtype)
                    slv = slice(g * hd, (g + 1) * hd)
                    v.data[slv] = B @ v.data[slv]
                    for h in heads:
                        sl = slice(h * hd, (h + 1) * hd)
                        o.data[:, sl] = o.data[:, sl] @ Binv
    if do_l:
        for layer in model.model.layers:
            lam = torch.empty(ff, dtype=dtype)
            lam[0::2] = 1.7
            lam[1::2] = 1.0 / 1.7
            # up_proj is linear. gate_proj is the SiLU argument and is not scaled.
            layer.mlp.up_proj.weight.data.mul_(lam.unsqueeze(1))
            layer.mlp.down_proj.weight.data.div_(lam.unsqueeze(0))
    if do_hp:
        for layer in model.model.layers:
            q = layer.self_attn.q_proj.weight.data
            o = layer.self_attn.o_proj.weight.data
            for g in range(n_kv):
                heads = list(range(g * hpg, (g + 1) * hpg))
                rev = list(reversed(heads))
                q_blocks = [q[h * hd : (h + 1) * hd].clone() for h in heads]
                o_blocks = [o[:, h * hd : (h + 1) * hd].clone() for h in heads]
                for src, dst in zip(heads, rev):
                    i = heads.index(src)
                    q[dst * hd : (dst + 1) * hd] = q_blocks[i]
                    o[:, dst * hd : (dst + 1) * hd] = o_blocks[i]
    if do_np:
        for layer in model.model.layers:
            gate = layer.mlp.gate_proj.weight.data
            up = layer.mlp.up_proj.weight.data
            down = layer.mlp.down_proj.weight.data
            perm = torch.roll(torch.arange(ff), 1)
            gate.copy_(gate[perm])
            up.copy_(up[perm])
            down.copy_(down[:, perm])
    return R


def cross_group_swap(model) -> None:
    cfg = model.config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    hpg = cfg.num_attention_heads // cfg.num_key_value_heads
    h0, h1 = 0, hpg
    for layer in model.model.layers:
        q = layer.self_attn.q_proj.weight.data
        o = layer.self_attn.o_proj.weight.data
        q0 = q[h0 * hd : (h0 + 1) * hd].clone()
        q1 = q[h1 * hd : (h1 + 1) * hd].clone()
        q[h0 * hd : (h0 + 1) * hd] = q1
        q[h1 * hd : (h1 + 1) * hd] = q0
        o0 = o[:, h0 * hd : (h0 + 1) * hd].clone()
        o1 = o[:, h1 * hd : (h1 + 1) * hd].clone()
        o[:, h0 * hd : (h0 + 1) * hd] = o1
        o[:, h1 * hd : (h1 + 1) * hd] = o0


def fmt(x: float) -> str:
    if x == 0:
        return "0"
    if x < 0.01:
        return f"{x:.2e}"
    return f"{x:.3f}"


def evidence_same(diff: dict) -> bool:
    return (
        diff["classical"] < 1e-5
        and diff["sigma"] < 1e-5
        and diff["confirmed"] == 0
        and diff["talent"] == 0
    )


def series_moved(series_diff: float, scale: float) -> bool:
    # Depth-30 float64 matmuls leave dust well below 1e-5 of the channel's magnitude.
    # A real gauge motion (a rotation, a GL map, a scale, a permutation) is far larger.
    return series_diff > 1e-5 * max(scale, 1.0)


def _evidence_counts(before: dict, after: dict) -> dict:
    sigma_changed = int((before["sigma"] - after["sigma"]).abs().gt(1e-5).sum())
    confirmed_changed = int((before["confirmed"] != after["confirmed"]).sum())
    classical_changed = int((before["classical"] - after["classical"]).abs().gt(1e-5).sum())
    nonzero = before["sigma"].abs().gt(1e-5)
    not_odd = int(((after["sigma"] + before["sigma"]).abs().gt(1e-4) & nonzero).sum())
    odd = int(((after["sigma"] + before["sigma"]).abs().le(1e-4) & nonzero).sum())
    return {
        "series": int(before["sigma"].numel()),
        "sigma_changed": sigma_changed,
        "confirmed_changed": confirmed_changed,
        "classical_changed": classical_changed,
        "nonzero_sigma": int(nonzero.sum()),
        "not_odd": not_odd,
        "odd": odd,
    }


def orthogonal_frame_report(model, ids, baseline: dict, gen: torch.Generator) -> dict:
    d = model.config.hidden_size
    elements = frame_elements(d, gen)
    raw0 = series_from("residual raw", baseline)
    step = float(raw0.abs().max()) / 3.5
    exact0 = evidence_batch(raw0)
    quant0 = evidence_batch(torch.round(raw0 / step))
    norm0 = series_from("residual norm", baseline)
    inner0 = series_from("residual inner", baseline)
    head0 = series_from("head contrib norm", baseline)
    neuron0 = series_from("neuron contrib norm", baseline)
    out = {"quantize_step": step, "det_minus_I": float(torch.linalg.slogdet(elements["minus_I"]).sign), "elements": {}}
    for name, R in elements.items():
        sign = float(torch.linalg.slogdet(R).sign)
        trial = _clone(model)
        apply_rotation(trial, R)
        cap = capture(trial, ids)
        del trial
        raw1 = series_from("residual raw", cap)
        quant1 = evidence_batch(torch.round(raw1 / step))
        exact1 = evidence_batch(raw1)
        head1 = series_from("head contrib norm", cap)
        neuron1 = series_from("neuron contrib norm", cap)
        head_abs = max_abs_diff(head0, head1)
        neuron_abs = max_abs_diff(neuron0, neuron1)
        entry = {
            "det_sign": sign,
            "logit": max_abs_diff(baseline["logits"], cap["logits"]),
            "raw_coordinate": max_abs_diff(raw0, raw1),
            "token_norm": max_abs_diff(norm0, series_from("residual norm", cap)),
            "consecutive_inner": max_abs_diff(inner0, series_from("residual inner", cap)),
            "head_write_abs": head_abs,
            "head_write_rel": head_abs / max(float(head0.abs().max()), 1e-30),
            "neuron_write_abs": neuron_abs,
            "neuron_write_rel": neuron_abs / max(float(neuron0.abs().max()), 1e-30),
            "exact": _evidence_counts(exact0, exact1),
            "quantized": _evidence_counts(quant0, quant1),
        }
        if name == "minus_I":
            neg = evidence_batch(torch.round((-raw0) / step))
            match = (neg["sigma"] - quant1["sigma"]).abs().le(1e-5) & (neg["confirmed"] == quant1["confirmed"])
            entry["matches_single_series_negation"] = int(match.sum())
        out["elements"][name] = entry
        del cap
    return out


def run_dtype(dtype: torch.dtype, ids: torch.Tensor, gen: torch.Generator, full_table: bool):
    model, _tok = load_model(dtype)
    tied = untie_lm_head(model)
    base_logits = logits_of(model, ids)
    absorb_gains(model)
    absorbed = logits_of(model, ids)
    absorb_err = max_abs_diff(base_logits.to(torch.float64), absorbed.to(torch.float64))
    baseline = capture(model, ids) if full_table else {"logits": absorbed[0].to(torch.float64)}
    if not full_table:
        baseline = capture(model, ids)
    logit_err = {}
    tables = {}
    orth = None
    for factor in FACTORS:
        trial = _clone(model)
        R = apply_factor(trial, factor, gen)
        if factor == "R" and R is not None:
            eye = torch.eye(R.shape[0], dtype=torch.float64)
            orth = float((R.double().T @ R.double() - eye).abs().max())
        cap = capture(trial, ids)
        logit_err[factor] = max_abs_diff(baseline["logits"], cap["logits"])
        del trial
        if full_table:
            tables[factor] = cap
    ident = _clone(model)
    apply_rotation(ident, torch.eye(model.config.hidden_size, dtype=torch.float64))
    identity_err = max_abs_diff(baseline["logits"], logits_of(ident, ids)[0].to(torch.float64))
    del ident
    frame = orthogonal_frame_report(model, ids, baseline, gen)
    swap = _clone(model)
    cross_group_swap(swap)
    swap_logits = logits_of(swap, ids)[0].to(torch.float64)
    cross_err = max_abs_diff(baseline["logits"], swap_logits)
    del model, swap
    return {
        "tied_before_clone": tied,
        "absorb_logit_max": absorb_err,
        "logit_err": logit_err,
        "cross_group_logit_max": cross_err,
        "rotation_orth": orth,
        "identity_rotation_logit_max": identity_err,
        "orthogonal_frame": frame,
        "baseline": baseline if full_table else None,
        "tables": tables if full_table else None,
    }


def _clone(model):
    import copy

    cloned = copy.deepcopy(model)
    cloned.eval()
    return cloned


def degeneracy(cap: dict) -> dict:
    """Exact (unquantized) evidence on every series. classical==1 and sigma==0 when there are no ties."""
    out = {}
    for kind in ("residual raw", "head value raw", "neuron hidden"):
        series = series_from(kind, cap).contiguous()
        # Subsample if enormous, but these sizes are small.
        ev = evidence_batch(series)
        n = series.shape[0]
        degenerate = int(((ev["classical"] == 1) & (ev["sigma"] == 0) & (ev["confirmed"] == 0)).sum())
        out[kind] = {
            "series": n,
            "degenerate": degenerate,
            "max_classical_gap": float((1 - ev["classical"]).abs().max()),
            "max_abs_sigma": float(ev["sigma"].abs().max()),
            "confirmed": int(ev["confirmed"].sum()),
        }
    return out


def build_verdict(baseline: dict, tables: dict) -> dict:
    steps = {}
    base_series = {}
    base_ev = {}
    for kind in CHANNELS:
        s = series_from(kind, baseline)
        base_series[kind] = s
        step = float(s.abs().max().item()) / 3.5
        steps[kind] = step
        base_ev[kind] = evidence_batch(quantize(s, step))
    rows = {}
    for kind in CHANNELS:
        rows[kind] = {}
        for factor, cap in tables.items():
            s = series_from(kind, cap)
            diff = max_abs_diff(base_series[kind], s)
            ev = evidence_batch(quantize(s, steps[kind]))
            indexed = evidence_diff(base_ev[kind], ev)
            multi = multiset_diff(base_ev[kind], ev)
            scale = float(base_series[kind].abs().max().item())
            moved = series_moved(diff, scale)
            if not moved:
                label = "inv"
            elif evidence_same(indexed):
                label = "scale-blind"
            elif evidence_same(multi):
                label = "perm"
            else:
                label = "break"
            rows[kind][factor] = {
                "series": diff,
                "scale": scale,
                "indexed": indexed,
                "multiset": multi,
                "verdict": label,
            }
    return {"steps": steps, "rows": rows}


def tie_report(model, ids) -> dict:
    cap = capture(model, ids)
    return {
        "residual": count_ties(cap["residual"], 1),
        "head": count_ties(cap["head"], 2),
        "neuron": count_ties(cap["neuron"], 1),
        "degeneracy": degeneracy(cap),
        "seq": int(cap["residual"].shape[1]),
        "layers": int(cap["residual"].shape[0]),
        "d_model": int(cap["residual"].shape[2]),
        "heads": int(cap["head"].shape[1]),
        "d_v": int(cap["head"].shape[3]),
        "d_ff": int(cap["neuron"].shape[2]),
    }


def _clone_state(model) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def rmsnorm_float64_check() -> dict:
    """The PR #5 path: float64 activations keep the variance in float64."""
    import inspect
    import transformers.models.llama.modeling_llama as ml

    src = inspect.getsource(ml.LlamaRMSNorm.forward)
    patched = "torch.float64 if input_dtype == torch.float64" in src
    d = 576
    gen = torch.Generator().manual_seed(SEED)
    module = ml.LlamaRMSNorm(d, eps=1e-5)
    with torch.no_grad():
        module.weight.fill_(1)
        x = torch.randn(4, d, generator=gen, dtype=torch.float64) * 100
        R = random_rotation(d, gen)
        y = module(x)
        y_rot = module(x @ R.T)
        err = float((y @ R.T - y_rot).abs().max())
    return {"patched_source": patched, "rotation_equivariance": err}


def silu_branch_formula() -> dict:
    """Which SwiGLU branch a negative scale may touch.

    HF LlamaMLP and the toy decoder both compute
    down(silu(gate(x)) * up(x)). up is linear. gate is the SiLU argument.
    silu(z) - silu(-z) = z, so SiLU is not odd.
    """
    z = torch.tensor([-4.0, -1.7, -0.5, 0.3, 1.0, 2.5], dtype=torch.float64)
    ident = float((torch.nn.functional.silu(z) - torch.nn.functional.silu(-z) - z).abs().max())
    not_odd = float((torch.nn.functional.silu(z) + torch.nn.functional.silu(-z)).abs().max())
    gen = torch.Generator().manual_seed(SEED)
    d = 8
    u = torch.randn(d, generator=gen, dtype=torch.float64)
    gate = torch.randn(d, generator=gen, dtype=torch.float64)
    ell = torch.randn(d, generator=gen, dtype=torch.float64)
    c = torch.randn(d, generator=gen, dtype=torch.float64)
    lam = -1.7
    gz = torch.dot(gate, u)
    lz = torch.dot(ell, u)
    h = torch.nn.functional.silu(gz) * lz
    write = h * c
    h_lin = torch.nn.functional.silu(gz) * (lam * lz)
    write_lin = h_lin * (c / lam)
    h_gate = torch.nn.functional.silu(lam * gz) * lz
    write_gate = h_gate * (c / lam)
    return {
        "silu_identity": ident,
        "silu_not_odd": not_odd,
        "linear_branch_hidden_law": float(abs(h_lin - lam * h)),
        "linear_branch_write": float((write_lin - write).abs().max()),
        "gate_branch_write": float((write_gate - write).abs().max()),
    }


def build_scale_family(n_layers: int, ff: int) -> dict[str, torch.Tensor]:
    """Negative and mixed-sign scales. Magnitudes match the positive sweep.

    random_signed draws magnitudes in [1.6, 2.6] or their reciprocals from
    seed 20261203, then an independent sign. Neuron 0 of each layer is forced
    negative and neuron 1 positive, so a layer cannot collapse to one sign.
    """
    gen = torch.Generator().manual_seed(SEED)
    single = torch.ones(n_layers, ff, dtype=torch.float64)
    single[0, 0] = -1.7
    matched_neg = torch.empty(n_layers, ff, dtype=torch.float64)
    matched_neg[:, 0::2] = -1.7
    matched_neg[:, 1::2] = -1.0 / 1.7
    matched_mixed = torch.empty(n_layers, ff, dtype=torch.float64)
    matched_mixed[:, 0::2] = -1.7
    matched_mixed[:, 1::2] = 1.0 / 1.7
    random_signed = torch.empty(n_layers, ff, dtype=torch.float64)
    for layer in range(n_layers):
        u = torch.rand(ff, generator=gen, dtype=torch.float64)
        mag = 1.6 + u
        coin = torch.randint(0, 2, (ff,), generator=gen)
        mag = torch.where(coin.bool(), mag, 1.0 / mag)
        sign = torch.randint(0, 2, (ff,), generator=gen).to(torch.float64).mul_(2).sub_(1)
        sign[0] = -1.0
        sign[1] = 1.0
        random_signed[layer] = sign * mag
    return {
        "single_-1.7": single,
        "all_-1": torch.full((n_layers, ff), -1.0, dtype=torch.float64),
        "all_-1.7": torch.full((n_layers, ff), -1.7, dtype=torch.float64),
        "all_-1/1.7": torch.full((n_layers, ff), -1.0 / 1.7, dtype=torch.float64),
        "matched_neg": matched_neg,
        "matched_mixed": matched_mixed,
        "random_signed": random_signed,
    }


def _lam_summary(lam: torch.Tensor) -> dict:
    return {
        "n_negative": int((lam < 0).sum()),
        "n_positive": int((lam > 0).sum()),
        "n_zero": int((lam == 0).sum()),
        "min": float(lam.min()),
        "max": float(lam.max()),
    }


def _scale_up_down(model, lam: torch.Tensor) -> None:
    """ell *= λ, c /= λ. Gate fixed. up_proj is ell; down_proj is c."""
    for i, layer in enumerate(model.model.layers):
        scale = lam[i].to(dtype=layer.mlp.up_proj.weight.dtype)
        layer.mlp.up_proj.weight.data.mul_(scale.unsqueeze(1))
        layer.mlp.down_proj.weight.data.div_(scale.unsqueeze(0))


def _scale_gate(model, lam: torch.Tensor, compensate_down: bool) -> None:
    """Scale the SiLU branch. Not a gauge element. compensate_down also does c /= λ."""
    for i, layer in enumerate(model.model.layers):
        scale = lam[i].to(dtype=layer.mlp.gate_proj.weight.dtype)
        layer.mlp.gate_proj.weight.data.mul_(scale.unsqueeze(1))
        if compensate_down:
            layer.mlp.down_proj.weight.data.div_(scale.unsqueeze(0))


def _weight_scale_err(before: torch.Tensor, after: torch.Tensor, scale: torch.Tensor, rows: bool) -> float:
    factor = scale.to(dtype=before.dtype)
    if rows:
        expect = before * factor.unsqueeze(1)
    else:
        expect = before / factor.unsqueeze(0)
    return float((after.detach() - expect).abs().max())


@torch.no_grad()
def capture_neuron_view(model, ids) -> dict[str, torch.Tensor]:
    residuals: list[torch.Tensor] = []
    neurons: list[torch.Tensor] = []
    handles = []
    for layer in model.model.layers:
        handles.append(
            layer.register_forward_hook(
                lambda _m, _i, out, box=residuals: box.append(out.detach())
            )
        )
        handles.append(
            layer.mlp.down_proj.register_forward_pre_hook(
                lambda _m, args, box=neurons: box.append(args[0].detach())
            )
        )
    logits = logits_of(model, ids)
    for handle in handles:
        handle.remove()
    return {
        "logits": logits[0].to(torch.float64),
        "residual": torch.stack(residuals, 0)[:, 0].to(torch.float64),
        "neuron": torch.stack(neurons, 0)[:, 0].to(torch.float64),
        "down": _down_columns(model),
    }


def _hidden_metrics(base: torch.Tensor, new: torch.Tensor, lam: torch.Tensor) -> dict:
    law = float((new - base * lam[:, None, :]).abs().max())
    moved = float((new - base).abs().max())
    peak = base.abs().argmax(dim=1)
    b = base.gather(1, peak.unsqueeze(1)).squeeze(1)
    n = new.gather(1, peak.unsqueeze(1)).squeeze(1)
    meaningful = b.abs() > 1e-6
    neg = (lam < 0) & meaningful
    pos = (lam > 0) & meaningful
    return {
        "hidden_law": law,
        "hidden_moved": moved,
        "hidden_scale": float(base.abs().max()),
        "sign_checked": int(neg.sum()),
        "sign_flipped": int((neg & (b * n < 0)).sum()),
        "pos_checked": int(pos.sum()),
        "pos_kept": int((pos & (b * n > 0)).sum()),
    }


def _measure_case(base: dict, cap: dict, lam: torch.Tensor | None) -> dict:
    write0 = neuron_contrib_norm(base["neuron"], base["down"])
    write1 = neuron_contrib_norm(cap["neuron"], cap["down"])
    write_abs = max_abs_diff(write0, write1)
    entry = {
        "logit": max_abs_diff(base["logits"], cap["logits"]),
        "residual": max_abs_diff(base["residual"], cap["residual"]),
        "write_abs": write_abs,
        "write_rel": write_abs / max(float(write0.abs().max()), 1e-30),
    }
    if lam is not None:
        entry.update(_hidden_metrics(base["neuron"], cap["neuron"], lam))
    return entry


def negative_scale_report(model, ids, family: dict[str, torch.Tensor]) -> dict:
    """Survey λ<0 and mixed signs. Gate stays fixed on the symmetry cases."""
    cfg = model.config
    ff = cfg.intermediate_size
    d = cfg.hidden_size
    layer0 = model.model.layers[0].mlp
    shapes = {
        "up": list(layer0.up_proj.weight.shape),
        "down": list(layer0.down_proj.weight.shape),
        "gate": list(layer0.gate_proj.weight.shape),
    }
    if shapes["up"] != [ff, d] or shapes["down"] != [d, ff] or shapes["gate"] != [ff, d]:
        raise RuntimeError(f"unexpected SwiGLU shapes {shapes}, ff={ff}, d={d}")
    biases = {
        "up": layer0.up_proj.bias is not None,
        "down": layer0.down_proj.bias is not None,
        "gate": layer0.gate_proj.bias is not None,
    }
    if any(biases.values()):
        raise RuntimeError(f"MLP bias is present; the weight-only gauge does not cover it: {biases}")
    saved = _clone_state(model)
    base = capture_neuron_view(model, ids)
    symmetries = {}
    for name, lam in family.items():
        model.load_state_dict(saved)
        gates = [layer.mlp.gate_proj.weight.detach().clone() for layer in model.model.layers]
        ups = [layer.mlp.up_proj.weight.detach().clone() for layer in model.model.layers]
        downs = [layer.mlp.down_proj.weight.detach().clone() for layer in model.model.layers]
        _scale_up_down(model, lam)
        gate_err = 0.0
        up_err = 0.0
        down_err = 0.0
        for i, layer in enumerate(model.model.layers):
            gate_err = max(
                gate_err, float((layer.mlp.gate_proj.weight.detach() - gates[i]).abs().max())
            )
            up_err = max(up_err, _weight_scale_err(ups[i], layer.mlp.up_proj.weight, lam[i], rows=True))
            down_err = max(down_err, _weight_scale_err(downs[i], layer.mlp.down_proj.weight, lam[i], rows=False))
        cap = capture_neuron_view(model, ids)
        entry = _measure_case(base, cap, lam)
        entry.update(_lam_summary(lam))
        entry["gate_weight"] = gate_err
        entry["up_weight"] = up_err
        entry["down_weight"] = down_err
        symmetries[name] = entry
        del cap, gates, ups, downs
        print(
            f"  {name:16} neg {entry['n_negative']:5d} pos {entry['n_positive']:5d} "
            f"logit {entry['logit']:.3e} residual {entry['residual']:.3e} "
            f"hidden {entry['hidden_law']:.3e} moved {entry['hidden_moved']:.3e} "
            f"write {entry['write_abs']:.3e} ({entry['write_rel']:.3e}) "
            f"flip {entry['sign_flipped']}/{entry['sign_checked']} "
            f"keep {entry['pos_kept']}/{entry['pos_checked']}",
            flush=True,
        )
    gate_one = torch.ones(cfg.num_hidden_layers, ff, dtype=torch.float64)
    gate_one[0, 0] = -1.0
    gate_all = torch.full((cfg.num_hidden_layers, ff), -1.0, dtype=torch.float64)
    gate_comp = torch.full((cfg.num_hidden_layers, ff), -1.7, dtype=torch.float64)
    control_spec = (
        ("gate_one_-1", gate_one, False),
        ("gate_all_-1", gate_all, False),
        ("gate_comp_-1.7", gate_comp, True),
    )
    control_out = {}
    for name, lam, compensate in control_spec:
        model.load_state_dict(saved)
        _scale_gate(model, lam, compensate)
        cap = capture_neuron_view(model, ids)
        entry = _measure_case(base, cap, None)
        entry["hidden_moved"] = float((cap["neuron"] - base["neuron"]).abs().max())
        control_out[name] = entry
        del cap
        print(
            f"  {name:16} CONTROL logit {entry['logit']:.3e} residual {entry['residual']:.3e} "
            f"write {entry['write_abs']:.3e} hidden_moved {entry['hidden_moved']:.3e}",
            flush=True,
        )
    model.load_state_dict(saved)
    del saved, base
    return {
        "shapes": shapes,
        "bias": biases,
        "mlp_bias_config": bool(getattr(cfg, "mlp_bias", False)),
        "hidden_act": str(getattr(cfg, "hidden_act", "")),
        "symmetries": symmetries,
        "controls": control_out,
    }


def survey_negative_scales(ids: torch.Tensor) -> dict:
    patch_softmax_dtype()
    patch_rmsnorm_dtype()
    branch = silu_branch_formula()
    rms = rmsnorm_float64_check()
    print(
        f"silu identity {branch['silu_identity']:.3e} not-odd {branch['silu_not_odd']:.3e} "
        f"linear write {branch['linear_branch_write']:.3e} gate write {branch['gate_branch_write']:.3e}",
        flush=True,
    )
    print(
        f"RMSNorm patch {rms['patched_source']} rotation equivariance {rms['rotation_equivariance']:.3e}",
        flush=True,
    )
    if not rms["patched_source"] or rms["rotation_equivariance"] > 1e-8:
        raise RuntimeError("float64 RMSNorm variance path from PR #5 is not active")
    if branch["linear_branch_write"] > 1e-10 or branch["gate_branch_write"] < 1e-3:
        raise RuntimeError("SwiGLU branch formula check failed")
    probe, _tok = load_model(torch.float32)
    n_layers = probe.config.num_hidden_layers
    ff = probe.config.intermediate_size
    family = build_scale_family(n_layers, ff)
    del probe
    out = {
        "seed": SEED,
        "branch": (
            "gate_proj -> SiLU, up_proj linear, down_proj write. "
            "Gauge scales up_proj by lambda and down_proj by 1/lambda. Gate fixed."
        ),
        "formula": branch,
        "rmsnorm": rms,
        "dtypes": {},
    }
    for dtype_name, dtype in (("float32", torch.float32), ("float64", torch.float64)):
        print(f"negative scales {dtype_name}", flush=True)
        model, _tok = load_model(dtype)
        untie_lm_head(model)
        absorb_gains(model)
        out["dtypes"][dtype_name] = negative_scale_report(model, ids, family)
        del model
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (float, int, str, bool)) or o is None:
        return o
    return o


def merge_negative_scales(report: dict) -> None:
    dest = ROOT / "python" / "results" / "smollm2-135m.json"
    data = json.loads(dest.read_text())
    data["negative_scales"] = _jsonable(report)
    dest.write_text(json.dumps(data, indent=2) + "\n")
    print(f"updated {dest}", flush=True)


def run_negative_scales_only() -> None:
    torch.set_num_threads(4)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    ids = prompt_ids(tok)
    print(f"model {MODEL_ID}  tokens {ids.shape[1]}  seed {SEED}  negative scales only", flush=True)
    report = survey_negative_scales(ids)
    merge_negative_scales(report)


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--negative-scales-only", action="store_true")
    args = parser.parse_args(argv)
    if args.negative_scales_only:
        run_negative_scales_only()
        return

    torch.set_num_threads(4)
    compile_evidence()
    check_evidence_cli()
    patch_softmax_dtype()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    ids = prompt_ids(tok)
    print(f"model {MODEL_ID}  tokens {ids.shape[1]}  seed {SEED}", flush=True)

    fp32, _ = load_model(torch.float32)
    print("config", {k: getattr(fp32.config, k) for k in (
        "hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "rms_norm_eps", "vocab_size",
    )}, flush=True)
    gen = torch.Generator().manual_seed(SEED)
    hd = getattr(fp32.config, "head_dim", None) or fp32.config.hidden_size // fp32.config.num_attention_heads
    commute = check_torus_commutes(hd, gen)
    print(f"torus commutes with rotate_half planes: max |AR-RA| = {commute:.3e}", flush=True)
    if commute > 1e-10:
        raise RuntimeError("rotary torus does not commute with the RoPE planes")

    print("counting ties on the unmodified checkpoint", flush=True)
    ties32 = tie_report(fp32, ids)
    del fp32
    bf = load_model(torch.bfloat16)[0]
    ties_bf = tie_report(bf, ids)
    del bf

    # Ties above are the unmodified checkpoint. The gauge below keeps a
    # float64 residual in float64 through RMSNorm; the library would downcast
    # the variance to float32 and break rotation equivariance.
    patch_rmsnorm_dtype()
    print("float32 gauge", flush=True)
    gen32 = torch.Generator().manual_seed(SEED)
    fp32_gauge = run_dtype(torch.float32, ids, gen32, full_table=False)
    print("float64 gauge and verdict", flush=True)
    gen64 = torch.Generator().manual_seed(SEED)
    fp64_gauge = run_dtype(torch.float64, ids, gen64, full_table=True)
    verdict_table = build_verdict(fp64_gauge["baseline"], fp64_gauge["tables"])

    def dump_ties(name, t):
        print(f"\n{name} seq={t['seq']} layers={t['layers']} d={t['d_model']} heads={t['heads']} dv={t['d_v']} ff={t['d_ff']}")
        for ch in ("residual", "head", "neuron"):
            c = t[ch]
            print(f"  {ch}: ties {c['ties']} / {c['pairs']} pairs, series with a tie {c['series_with_tie']} / {c['series']}")
        for kind, d in t["degeneracy"].items():
            print(f"  exact evidence {kind}: degenerate {d['degenerate']} / {d['series']}  max |sigma| {d['max_abs_sigma']:.3e} confirmed {d['confirmed']}")

    dump_ties("float32", ties32)
    dump_ties("bfloat16", ties_bf)
    print("\nlogit max |delta|")
    print(f"  absorb fp32 {fp32_gauge['absorb_logit_max']:.3e}  fp64 {fp64_gauge['absorb_logit_max']:.3e}")
    print(f"  tied lm_head cloned: fp32 {fp32_gauge['tied_before_clone']} fp64 {fp64_gauge['tied_before_clone']}")
    for factor in FACTORS:
        print(f"  {factor:10} fp32 {fp32_gauge['logit_err'][factor]:.3e}  fp64 {fp64_gauge['logit_err'][factor]:.3e}")
    print(f"  cross-group head swap (not in G) fp32 {fp32_gauge['cross_group_logit_max']:.6f}  fp64 {fp64_gauge['cross_group_logit_max']:.6f}")
    print(f"  max |R^T R - I| {fp64_gauge['rotation_orth']:.3e}")
    print(f"  R=I control fp32 {fp32_gauge['identity_rotation_logit_max']:.3e}  fp64 {fp64_gauge['identity_rotation_logit_max']:.3e}")
    print("\nO(d) frame elements (logit / raw / norm / inner / head_write / neuron_write)")
    for dtype_name, gauge in (("float32", fp32_gauge), ("float64", fp64_gauge)):
        block = gauge["orthogonal_frame"]
        print(f"  {dtype_name} det(-I) sign {block['det_minus_I']}")
        for name, entry in block["elements"].items():
            print(
                f"    {name:12} det {entry['det_sign']:+.0f} logit {entry['logit']:.3e} "
                f"raw {entry['raw_coordinate']:.3e} norm {entry['token_norm']:.3e} "
                f"inner {entry['consecutive_inner']:.3e} "
                f"head {entry['head_write_abs']:.3e} ({entry['head_write_rel']:.3e}) "
                f"neuron {entry['neuron_write_abs']:.3e} ({entry['neuron_write_rel']:.3e}) "
                f"exact dsigma {entry['exact']['sigma_changed']}/{entry['exact']['series']} "
                f"dconf {entry['exact']['confirmed_changed']} "
                f"quant dsigma {entry['quantized']['sigma_changed']} "
                f"dconf {entry['quantized']['confirmed_changed']} "
                f"nonzero {entry['quantized']['nonzero_sigma']} not_odd {entry['quantized']['not_odd']}"
                + (
                    f" match_negation {entry['matches_single_series_negation']}"
                    if "matches_single_series_negation" in entry
                    else ""
                )
            )

    print("\nfloat64 indexed activation max |delta|")
    header = "| channel | " + " | ".join(FACTORS) + " |"
    print(header)
    for kind in CHANNELS:
        cells = [fmt(verdict_table["rows"][kind][f]["series"]) for f in FACTORS]
        print("| " + kind + " | " + " | ".join(cells) + " |")
    print("\nfloat64 quantized-evidence verdict")
    print(header)
    for kind in CHANNELS:
        cells = [verdict_table["rows"][kind][f]["verdict"] for f in FACTORS]
        print("| " + kind + " | " + " | ".join(cells) + " |")

    out = {
        "model": MODEL_ID,
        "tokens": int(ids.shape[1]),
        "seed": SEED,
        "torus_commute": commute,
        "float32_ties": ties32,
        "bfloat16_ties": ties_bf,
        "fp32_logits": {
            "absorb": fp32_gauge["absorb_logit_max"],
            "factors": fp32_gauge["logit_err"],
            "cross_group": fp32_gauge["cross_group_logit_max"],
            "tied_cloned": fp32_gauge["tied_before_clone"],
        },
        "fp64_logits": {
            "absorb": fp64_gauge["absorb_logit_max"],
            "factors": fp64_gauge["logit_err"],
            "cross_group": fp64_gauge["cross_group_logit_max"],
            "tied_cloned": fp64_gauge["tied_before_clone"],
        },
        "rotation_diagnosis": {
            "cause": "LlamaRMSNorm reduced the variance in float32, which is not rotation-equivariant",
            "max_abs_RtR_minus_I": fp64_gauge["rotation_orth"],
            "identity_rotation_fp64": fp64_gauge["identity_rotation_logit_max"],
            "identity_rotation_fp32": fp32_gauge["identity_rotation_logit_max"],
            "before_rmsnorm_patch": {
                "fp64_R": 5.197669440271113e-05,
                "fp64_B": 5.868618192295116e-06,
                "fp64_all": 0.0001084516168061711,
                "fp32_R": 0.0005025863647460938,
                "fp32_all": 0.007211208343505859,
            },
        },
        "orthogonal_frame": {
            "float32": fp32_gauge["orthogonal_frame"],
            "float64": fp64_gauge["orthogonal_frame"],
        },
        "negative_scales": survey_negative_scales(ids),
        "steps": verdict_table["steps"],
        "verdict": {
            kind: {f: verdict_table["rows"][kind][f] for f in FACTORS} for kind in CHANNELS
        },
    }
    dest = ROOT / "python" / "results" / "smollm2-135m.json"
    dest.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, float):
            return o
        if isinstance(o, (int, str, bool)) or o is None:
            return o
        return o

    dest.write_text(json.dumps(conv(out), indent=2) + "\n")
    print(f"\nwrote {dest}", flush=True)


def _head_tied(model) -> bool:
    return model.model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()


def _untie_head(model) -> None:
    """Clone lm_head so a later update of L does not write the embedding."""
    if _head_tied(model):
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
    model.config.tie_word_embeddings = False
    tied = getattr(model, "all_tied_weights_keys", None)
    if isinstance(tied, dict):
        tied.pop("lm_head.weight", None)
    if _head_tied(model):
        raise RuntimeError("lm_head is still the embedding tensor")


def _rms_modules(model) -> list:
    return [m for m in model.modules() if m.__class__.__name__.endswith("RMSNorm")]


def _set_eps(model, eps: float) -> int:
    model.config.rms_norm_eps = eps
    mods = _rms_modules(model)
    if not mods:
        raise RuntimeError("no RMSNorm modules")
    for mod in mods:
        mod.variance_epsilon = eps
    return len(mods)


def _assert_no_output_bias(model) -> None:
    for layer in model.model.layers:
        if layer.self_attn.o_proj.bias is not None or layer.mlp.down_proj.bias is not None:
            raise RuntimeError("output bias is outside the (g6) action")


def _scale_g6(model, alpha: float, scale_head: bool) -> None:
    """E, O_h, c_j <- alpha * those. scale_head is the tied-storage counterexample, not (g6)."""
    if not scale_head and _head_tied(model):
        raise RuntimeError("cannot scale E without scaling a tied head")
    model.model.embed_tokens.weight.data.mul_(alpha)
    if scale_head and not _head_tied(model):
        model.lm_head.weight.data.mul_(alpha)
    for layer in model.model.layers:
        layer.self_attn.o_proj.weight.data.mul_(alpha)
        layer.mlp.down_proj.weight.data.mul_(alpha)


def _scale_embedding_only(model, alpha: float) -> None:
    if _head_tied(model):
        raise RuntimeError("E-only scale would also scale a tied head")
    model.model.embed_tokens.weight.data.mul_(alpha)


@torch.no_grad()
def _logits_and_final(model, ids) -> tuple[torch.Tensor, torch.Tensor]:
    box: dict[str, torch.Tensor] = {}

    def keep(_module, _inputs, out):
        box["h"] = out.detach()

    handle = model.model.norm.register_forward_hook(keep)
    try:
        logits = model(ids).logits.detach()
    finally:
        handle.remove()
    if "h" not in box:
        raise RuntimeError("final RMSNorm did not run")
    return logits[0].to(torch.float64), box["h"][0].to(torch.float64)


def _prob_max(a: torch.Tensor, b: torch.Tensor) -> float:
    pa = torch.softmax(a, dim=-1)
    pb = torch.softmax(b, dim=-1)
    return max_abs_diff(pa, pb)


def _shift_spread(a: torch.Tensor, b: torch.Tensor) -> float:
    delta = b - a
    return float((delta.max(dim=-1).values - delta.min(dim=-1).values).max())


def _shift_fit(base: torch.Tensor, shifted: torch.Tensor, hidden: torch.Tensor, c: torch.Tensor) -> float:
    pred = hidden @ c
    return float((shifted - base - pred.unsqueeze(1)).abs().max())


def _load_fresh():
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float64, attn_implementation="eager"
    )
    model.eval()
    return model


def main_g5_g6() -> None:
    """(g5) and (g6) against the shipped SmolLM2-135M weights.

    The released head is tied and rms_norm_eps > 0, so neither map is a symmetry
    of that checkpoint. An untied clone and an eps=0 copy are different models.
    """
    import gc

    torch.set_num_threads(4)
    patch_softmax_dtype()
    patch_rmsnorm_dtype()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    ids = prompt_ids(tok)
    alpha = 1.7
    c_std = 0.05

    print(f"g5/g6 probe  model {MODEL_ID}  tokens {ids.shape[1]}  seed {SEED}", flush=True)
    probe = _load_fresh()
    _assert_no_output_bias(probe)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(SEED)
    c = torch.randn(probe.config.hidden_size, generator=gen, dtype=torch.float64) * c_std
    shipped = {
        "tied_lm_head": _head_tied(probe),
        "tie_word_embeddings": bool(probe.config.tie_word_embeddings),
        "rms_norm_eps": float(probe.config.rms_norm_eps),
        "rms_modules": len(_rms_modules(probe)),
        "module_eps": sorted({float(m.variance_epsilon) for m in _rms_modules(probe)}),
        "hidden_size": int(probe.config.hidden_size),
        "vocab_size": int(probe.config.vocab_size),
        "num_hidden_layers": int(probe.config.num_hidden_layers),
        "float64_rmsnorm_variance": True,
        "output_bias": False,
    }
    print("shipped", shipped, flush=True)
    if not shipped["tied_lm_head"] or not (shipped["rms_norm_eps"] > 0.0):
        raise RuntimeError("expected a tied head and eps > 0 on the shipped checkpoint")

    acc = {"sum": 0.0, "n": 0}

    def residual_var(_module, _inputs, out):
        acc["sum"] += float(out.detach().to(torch.float64).pow(2).mean())
        acc["n"] += 1

    handles = [layer.register_forward_hook(residual_var) for layer in probe.model.layers]
    base_logits, base_h = _logits_and_final(probe, ids)
    for handle in handles:
        handle.remove()
    mean_var = acc["sum"] / acc["n"]
    print(f"shipped forward  logit_abs {float(base_logits.abs().max()):.6g}  "
          f"mean residual |x|^2/d {mean_var:.6g}  final dtype {base_h.dtype}", flush=True)
    del probe
    gc.collect()

    def compare(name: str, logits: torch.Tensor, hidden: torch.Tensor | None = None) -> dict:
        row = {
            "logit_max": max_abs_diff(base_logits, logits),
            "prob_max": _prob_max(base_logits, logits),
            "logit_abs": float(logits.abs().max()),
        }
        if hidden is not None:
            row["final_hidden_max"] = max_abs_diff(base_h, hidden)
            row["shift_spread"] = _shift_spread(base_logits, logits)
            row["shift_fit"] = _shift_fit(base_logits, logits, base_h, c)
        print(f"{name}  " + "  ".join(f"{k} {v:.6g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()),
              flush=True)
        return row

    # (g5) on a cloned, untied head. Probabilities of the shipped function should hold.
    # The parameter is no longer the tied checkpoint.
    g5 = _load_fresh()
    _untie_head(g5)
    g5.lm_head.weight.data.add_(c.to(dtype=g5.lm_head.weight.dtype).unsqueeze(0))
    g5_logits, g5_h = _logits_and_final(g5, ids)
    g5_row = compare("g5 cloned head", g5_logits, g5_h)
    g5_row["tied_after"] = _head_tied(g5)
    del g5, g5_logits, g5_h
    gc.collect()

    # Same additive update on the shared tied matrix. The embedding moves.
    g5t = _load_fresh()
    if not _head_tied(g5t):
        raise RuntimeError("tied-storage probe lost the tie on load")
    g5t.model.embed_tokens.weight.data.add_(c.to(dtype=g5t.model.embed_tokens.weight.dtype).unsqueeze(0))
    if not _head_tied(g5t):
        raise RuntimeError("adding to the embedding broke the tie")
    g5t_logits, g5t_h = _logits_and_final(g5t, ids)
    g5_tied_row = compare("g5 tied storage", g5t_logits, g5t_h)
    g5_tied_row["tied_after"] = True
    del g5t, g5t_logits, g5t_h
    gc.collect()

    def load_eps(eps: float, untie: bool):
        model = _load_fresh()
        if untie:
            _untie_head(model)
        nmods = _set_eps(model, eps)
        if untie and _head_tied(model):
            raise RuntimeError("untie failed")
        if (not untie) and (not _head_tied(model)):
            raise RuntimeError("tied probe is not tied")
        return model, nmods

    # eps = 0 copy, head still numerically the embedding (untied storage, same values).
    # This forward is the baseline for the scale probes. It is not the shipped model.
    eps0, nmods = load_eps(0.0, untie=True)
    eps0_logits, eps0_h = _logits_and_final(eps0, ids)
    eps0_vs_shipped = compare("eps=0 untied copy vs shipped", eps0_logits)
    eps0_vs_shipped["rms_modules_set"] = nmods
    del eps0
    gc.collect()

    g6 = load_eps(0.0, untie=True)[0]
    _scale_g6(g6, alpha, scale_head=False)
    g6_logits, _g6_h = _logits_and_final(g6, ids)
    g6_row = {
        "logit_max": max_abs_diff(eps0_logits, g6_logits),
        "prob_max": _prob_max(eps0_logits, g6_logits),
        "tied_after": _head_tied(g6),
        "compared_to": "eps=0 untied copy, not the shipped checkpoint",
    }
    print(f"g6 eps=0 untied  logit {g6_row['logit_max']:.6g}  prob {g6_row['prob_max']:.6g}", flush=True)
    del g6, g6_logits, _g6_h
    gc.collect()

    eonly = load_eps(0.0, untie=True)[0]
    _scale_embedding_only(eonly, alpha)
    eonly_logits, _ = _logits_and_final(eonly, ids)
    eonly_row = {
        "logit_max": max_abs_diff(eps0_logits, eonly_logits),
        "prob_max": _prob_max(eps0_logits, eonly_logits),
        "compared_to": "eps=0 untied copy",
    }
    print(f"g6 control E only  logit {eonly_row['logit_max']:.6g}  prob {eonly_row['prob_max']:.6g}", flush=True)
    del eonly, eonly_logits
    gc.collect()

    # Shipped eps, untied head, paper's scale. Not exact, and the head is no longer tied.
    g6_eps = load_eps(float(shipped["rms_norm_eps"]), untie=True)[0]
    _scale_g6(g6_eps, alpha, scale_head=False)
    g6e_logits, _ = _logits_and_final(g6_eps, ids)
    g6_eps_row = compare("g6 shipped-eps untied", g6e_logits)
    g6_eps_row["tied_after"] = False
    g6_eps_row["compared_to"] = "shipped forward (untie does not change the values)"
    del g6_eps, g6e_logits
    gc.collect()

    # eps = 0 but the shared tied matrix is scaled, so L scales with E.
    tied_scale = load_eps(0.0, untie=False)[0]
    _scale_g6(tied_scale, alpha, scale_head=True)
    if not _head_tied(tied_scale):
        raise RuntimeError("tied scale split the head from the embedding")
    tied_logits, _ = _logits_and_final(tied_scale, ids)
    versus_alpha = max_abs_diff(tied_logits, alpha * eps0_logits)
    mag = max(float(tied_logits.abs().max()), 1.0)
    g6_tied_row = {
        "logit_max_vs_eps0": max_abs_diff(eps0_logits, tied_logits),
        "prob_max_vs_eps0": _prob_max(eps0_logits, tied_logits),
        "versus_alpha_logits": versus_alpha,
        "versus_alpha_rel": versus_alpha / mag,
        "tied_after": True,
        "compared_to": "eps=0 copy with the same numerical head, not the shipped eps",
    }
    print(
        f"g6 eps=0 tied  logit {g6_tied_row['logit_max_vs_eps0']:.6g}  "
        f"versus_alpha {versus_alpha:.6g}  rel {versus_alpha / mag:.6g}",
        flush=True,
    )
    del tied_scale, tied_logits
    gc.collect()

    # eps comparable to a constant of order 1, so the eps term is not hidden by a large residual.
    eps1, _ = load_eps(1.0, untie=True)
    eps1_logits, _ = _logits_and_final(eps1, ids)
    del eps1
    gc.collect()
    g6_big = load_eps(1.0, untie=True)[0]
    _scale_g6(g6_big, alpha, scale_head=False)
    big_logits, _ = _logits_and_final(g6_big, ids)
    g6_eps1_row = {
        "logit_max": max_abs_diff(eps1_logits, big_logits),
        "prob_max": _prob_max(eps1_logits, big_logits),
        "eps1_vs_shipped_logit": max_abs_diff(base_logits, eps1_logits),
        "compared_to": "eps=1 untied copy",
    }
    print(f"g6 eps=1 untied  logit {g6_eps1_row['logit_max']:.6g}  prob {g6_eps1_row['prob_max']:.6g}", flush=True)
    del g6_big, big_logits, eps1_logits
    gc.collect()

    out = {
        "model": MODEL_ID,
        "seed": SEED,
        "tokens": int(ids.shape[1]),
        "alpha": alpha,
        "c_std": c_std,
        "c_norm": float(c.norm()),
        "prompt": "same text as the channel gauge, first 64 tokens",
        "float64_rmsnorm_variance": True,
        "mean_residual_var": mean_var,
        "shipped": shipped,
        "deviates_from_shipped": {
            "g5_cloned_head": "lm_head was cloned; the shipped tensor is tied",
            "g6_eps0": "every RMSNorm epsilon was set to 0 and the head was cloned",
            "g6_eps1": "every RMSNorm epsilon was set to 1 and the head was cloned",
        },
        "g5_cloned_head": g5_row,
        "g5_tied_storage": g5_tied_row,
        "eps0_untied_vs_shipped": eps0_vs_shipped,
        "g6_eps0_untied": g6_row,
        "g6_embedding_only_eps0": eonly_row,
        "g6_shipped_eps_untied": g6_eps_row,
        "g6_eps0_tied_storage": g6_tied_row,
        "g6_eps1_untied": g6_eps1_row,
        "item_5": "not closed for the shipped checkpoint: tied lm_head and rms_norm_eps > 0",
    }
    dest = ROOT / "python" / "results" / "smollm2-135m-g5-g6.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {dest}", flush=True)

    problems = []
    if g5_row["prob_max"] > 1e-8:
        problems.append("g5 cloned head moved probabilities")
    if g5_row["logit_max"] < 1e-2:
        problems.append("g5 cloned head did not move logits")
    if g5_row["shift_spread"] > 1e-6:
        problems.append("g5 cloned head logit shift is not constant across the vocabulary")
    if g5_row["shift_fit"] > 1e-6:
        problems.append("g5 cloned head shift is not c · h")
    if g5_row["tied_after"]:
        problems.append("g5 cloned head is still tied")
    if g5_tied_row["prob_max"] < 1e-3:
        problems.append("g5 on the tied matrix did not move probabilities")
    if g6_row["logit_max"] > 1e-5:
        problems.append("g6 at eps=0 on an untied copy moved logits")
    if g6_row["tied_after"]:
        problems.append("g6 eps=0 copy is still tied")
    if eonly_row["logit_max"] < 1e-2:
        problems.append("scaling E alone at eps=0 did not move logits")
    if g6_tied_row["versus_alpha_rel"] > 1e-5:
        problems.append("tied scale at eps=0 did not multiply logits by alpha")
    if g6_tied_row["logit_max_vs_eps0"] < 1e-2:
        problems.append("tied scale at eps=0 left logits unchanged")
    if g6_eps1_row["logit_max"] < 1e-2:
        problems.append("g6 at eps=1 did not move logits")
    if problems:
        for item in problems:
            print("FAIL", item, flush=True)
        raise SystemExit(1)
    print("g5/g6 probe matches the paper on the modified copies; shipped checkpoint is tied with eps>0", flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--g5-g6":
        main_g5_g6()
    else:
        main()
