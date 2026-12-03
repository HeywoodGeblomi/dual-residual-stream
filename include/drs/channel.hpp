#pragma once
// Channel reductions for the dual-residual primitive.
//
// The primitive (legacy/dual_residual.hpp) consumes one ordered 1-D array.
// A transformer activation is a tensor. This header chooses the 1-D series
// and then calls dual_residual::evidence unchanged.
//
// Two reductions are offered.
//
// Raw coordinate. Walk tokens at a fixed index of the channel's last axis.
//   Residual stream  [layer, token, d_model]:
//       one series per (layer, coordinate). Comparisons are along tokens.
//   Head output      [layer, head, token, d_v]  (value space, before O_h):
//       one series per (layer, head, value coordinate).
//   Neuron activation [layer, token, d_ff]:
//       the hidden scalar h_j = silu(g_j^T u) * (ell_j^T u),
//       one series per (layer, neuron). The neuron axis is already scalar.
//
// Frame-free. Series built from quantities that do not prefer a basis the
// gauge can still move.
//   Residual: per layer, the token norms ||x_t|| and the consecutive inner
//       products <x_t, x_{t+1}>. Both are invariant under x |-> R x, R in O(d).
//       The full Gram matrix is invariant as well; the primitive needs an
//       ordered 1-D array, so the time-adjacent Gram entries are the series.
//   Head: the value space has no gauge-invariant inner product, because
//       B in GL(d_v) acts on it. The frame-free series is the norm of the
//       head's residual write ||O_h v_t||. That norm is unchanged by A, by B,
//       and by a residual rotation (the write rotates with the stream).
//   Neuron: the hidden scalar scales by lambda under (g2). The frame-free
//       series is the residual-write norm ||h_t c_j|| = |h_t| ||c_j||, which
//       is unchanged by any lambda != 0 and by a residual rotation.
//
// Positive scaling of a raw series does not change the primitive. Polarity is
// a comparison, and the values that enter sigma_delta are the polarity samples
// in {-1, 0, +1}, not the original magnitudes. lambda > 0 leaves every
// comparison, and therefore the whole Evidence value, exactly as it was.
//
// A strictly varying real series has no consecutive ties, so its polarity
// stream lies in {+1, -1}. For that stream the even-indexed crossing values
// are constant, and sigma_delta is identically 0 while classical is 1. The
// decision is then always "not confirmed". Ties are what make sigma_delta
// nonzero; the original test vectors are integers and have ties.
//
// Negating a series negates each polarity sample and leaves classical unchanged.
// It does not, in general, negate sigma_delta. An event is a change of
// `polarity > 0` (legacy/dual_residual.hpp, detail::compute). A polarity 0
// fails that test on both the series and its negation, so the crossing set
// moves whenever a tie is present. The resolved statement is
// docs/corrections/2026-12-03-sigma-delta-sign-flip.md.
//
// quantize_step > 0 maps each real series onto a fixed absolute grid,
//   q_t = round(x_t / step),
// and then calls the same primitive. The grid is the tie-producing adapter
// for real channels. It is not used by the legacy 1-D path. A step frozen
// from the baseline (rather than re-fit per gauge element) lets a scaling
// move samples across bins. Frame-free series that the gauge leaves unchanged
// stay on the same bins, up to a numerical error far below the bin width.

#include "drs/decoder.hpp"

#include "dual_residual.hpp"

#include <utility>
#include <vector>

namespace drs {

enum class Channel {
    ResidualRaw,
    ResidualNorm,
    ResidualConsecutiveInner,
    HeadRaw,
    HeadContribNorm,
    NeuronRaw,
    NeuronContribNorm
};

inline const char* channel_name(Channel ch) {
    switch (ch) {
        case Channel::ResidualRaw: return "residual raw";
        case Channel::ResidualNorm: return "residual norm";
        case Channel::ResidualConsecutiveInner: return "residual <x_t,x_{t+1}>";
        case Channel::HeadRaw: return "head value raw";
        case Channel::HeadContribNorm: return "head contrib norm";
        case Channel::NeuronRaw: return "neuron hidden";
        case Channel::NeuronContribNorm: return "neuron contrib norm";
    }
    return "unknown";
}

struct Series {
    int layer = -1;
    int slot = -1;   // coordinate, head, or neuron
    int coord = -1;  // value coordinate for HeadRaw; otherwise -1
    std::vector<double> values;
};

struct MeasuredSeries {
    Series series;
    dual_residual::Evidence evidence;
};

inline std::vector<Series> extract_series(Channel ch, const Trace& tr, const Config& cfg) {
    std::vector<Series> out;
    const int n = cfg.n_tokens;
    const int d = cfg.d_model;
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        const std::vector<double>& residual = tr.residual[static_cast<std::size_t>(layer)];
        if (ch == Channel::ResidualRaw) {
            for (int i = 0; i < d; ++i) {
                Series s;
                s.layer = layer;
                s.slot = i;
                s.values.resize(static_cast<std::size_t>(n));
                for (int t = 0; t < n; ++t) {
                    s.values[static_cast<std::size_t>(t)] = residual[static_cast<std::size_t>(t * d + i)];
                }
                out.push_back(std::move(s));
            }
        } else if (ch == Channel::ResidualNorm) {
            Series s;
            s.layer = layer;
            s.values.resize(static_cast<std::size_t>(n));
            for (int t = 0; t < n; ++t) {
                s.values[static_cast<std::size_t>(t)] =
                    norm2(residual.data() + static_cast<std::size_t>(t * d), d);
            }
            out.push_back(std::move(s));
        } else if (ch == Channel::ResidualConsecutiveInner) {
            Series s;
            s.layer = layer;
            s.values.resize(static_cast<std::size_t>(n - 1));
            for (int t = 0; t + 1 < n; ++t) {
                s.values[static_cast<std::size_t>(t)] =
                    dot(residual.data() + static_cast<std::size_t>(t * d),
                        residual.data() + static_cast<std::size_t>((t + 1) * d), d);
            }
            out.push_back(std::move(s));
        } else if (ch == Channel::HeadRaw) {
            const std::vector<double>& hv = tr.head_value[static_cast<std::size_t>(layer)];
            for (int h = 0; h < cfg.n_heads; ++h) {
                for (int i = 0; i < cfg.d_v; ++i) {
                    Series s;
                    s.layer = layer;
                    s.slot = h;
                    s.coord = i;
                    s.values.resize(static_cast<std::size_t>(n));
                    for (int t = 0; t < n; ++t) {
                        s.values[static_cast<std::size_t>(t)] =
                            hv[static_cast<std::size_t>((h * n + t) * cfg.d_v + i)];
                    }
                    out.push_back(std::move(s));
                }
            }
        } else if (ch == Channel::HeadContribNorm) {
            const std::vector<double>& hn = tr.head_contrib_norm[static_cast<std::size_t>(layer)];
            for (int h = 0; h < cfg.n_heads; ++h) {
                Series s;
                s.layer = layer;
                s.slot = h;
                s.values.resize(static_cast<std::size_t>(n));
                for (int t = 0; t < n; ++t) {
                    s.values[static_cast<std::size_t>(t)] = hn[static_cast<std::size_t>(h * n + t)];
                }
                out.push_back(std::move(s));
            }
        } else if (ch == Channel::NeuronRaw) {
            const std::vector<double>& nh = tr.neuron_h[static_cast<std::size_t>(layer)];
            for (int j = 0; j < cfg.d_ff; ++j) {
                Series s;
                s.layer = layer;
                s.slot = j;
                s.values.resize(static_cast<std::size_t>(n));
                for (int t = 0; t < n; ++t) {
                    s.values[static_cast<std::size_t>(t)] = nh[static_cast<std::size_t>(t * cfg.d_ff + j)];
                }
                out.push_back(std::move(s));
            }
        } else if (ch == Channel::NeuronContribNorm) {
            const std::vector<double>& nn = tr.neuron_contrib_norm[static_cast<std::size_t>(layer)];
            for (int j = 0; j < cfg.d_ff; ++j) {
                Series s;
                s.layer = layer;
                s.slot = j;
                s.values.resize(static_cast<std::size_t>(n));
                for (int t = 0; t < n; ++t) {
                    s.values[static_cast<std::size_t>(t)] = nn[static_cast<std::size_t>(j * n + t)];
                }
                out.push_back(std::move(s));
            }
        }
    }
    return out;
}

// Legacy 1-D entry. Same function the original repository exports.
template <typename T>
inline dual_residual::Evidence evidence_1d(const T* a, std::size_t n) {
    return dual_residual::evidence(a, n);
}

inline void quantize_series(std::vector<double>& values, double step) {
    if (!(step > 0.0)) return;
    for (double& x : values) x = std::round(x / step);
}

inline std::vector<MeasuredSeries> measure_channel(Channel ch, const Trace& tr, const Config& cfg,
                                                   double quantize_step = 0.0) {
    std::vector<Series> series = extract_series(ch, tr, cfg);
    std::vector<MeasuredSeries> out;
    out.reserve(series.size());
    for (Series& s : series) {
        MeasuredSeries m;
        m.series = std::move(s);
        quantize_series(m.series.values, quantize_step);
        if (m.series.values.size() >= 2) {
            m.evidence = evidence_1d(m.series.values.data(), m.series.values.size());
        }
        out.push_back(std::move(m));
    }
    return out;
}

}  // namespace drs
