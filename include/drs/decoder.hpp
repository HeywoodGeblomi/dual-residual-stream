#pragma once
// Tiny LLaMA-style decoder, effective parameters of arXiv:2612.02679 §3.1.
//
// Pre-norm RMSNorm without a gain (the gain is absorbed into the maps that
// read it, §3.3), RoPE, grouped-query attention, a causal mask, and SwiGLU
// neurons. Untied unembedding. Logits, not probabilities.
//
//   N_eps(x) = x / sqrt(|x|^2 / d + eps)
//   head_h(U)_a = O_h P_g * sum_{c<=a} w_h(a,c) u_c
//   w from scores exp(u_a^T Q_h R_{c-a} K_g^T u_c), stabilized by log-sum-exp
//   neuron_j(u) = silu(g_j^T u) * (ell_j^T u) * c_j
//   silu(z) = z / (1 + exp(-z))
//   Y = X + sum_h head_h(N(X))
//   X+ = Y + sum_j neuron_j(N(Y))
//   logits_a = L N(x^{(D)}_a)
//
// Shapes recorded in the trace:
//   residual[layer]            post-block stream,            (tokens, d_model)
//   head_value[layer]          value-space head output,      (heads, tokens, d_v)
//   head_contrib_norm[layer]   ||O_h v|| of that head,       (heads, tokens)
//   neuron_h[layer]            SwiGLU hidden scalar,         (tokens, d_ff)
//   neuron_contrib_norm[layer] ||h_j c_j||,                  (neurons, tokens)
//   logits                     (tokens, vocab)

#include "drs/linalg.hpp"

#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace drs {

struct Config {
    int d_model = 8;
    int n_tokens = 32;
    int n_layers = 2;
    int n_heads = 4;
    int n_groups = 2;
    int d_k = 4;
    int d_v = 4;
    int d_ff = 8;
    int vocab = 12;
    double eps = 1e-5;
    double rope_base = 10000.0;
};

inline int heads_per_group(const Config& c) {
    return c.n_heads / c.n_groups;
}

inline void validate(const Config& c) {
    if (c.d_model < 1 || c.n_tokens < 2 || c.n_layers < 1 || c.vocab < 1) {
        throw std::runtime_error("decoder config has a non-positive dimension");
    }
    if (c.d_k < 2 || (c.d_k % 2) != 0) {
        throw std::runtime_error("d_k must be even and at least 2");
    }
    if (c.d_v < 1 || c.d_ff < 1 || c.n_heads < 1 || c.n_groups < 1) {
        throw std::runtime_error("decoder config has an empty head or neuron axis");
    }
    if (c.n_heads % c.n_groups != 0) {
        throw std::runtime_error("n_heads must be divisible by n_groups");
    }
    if (c.eps < 0.0) throw std::runtime_error("eps must be >= 0");
}

struct LayerWeights {
    // Q: [head][d_model][d_k], K: [group][d_model][d_k]
    // O: [head][d_model][d_v], P: [group][d_v][d_model]
    // gate, ell, cdir: [neuron][d_model]
    std::vector<double> Q, K, O, P, gate, ell, cdir;
};

struct Params {
    Config cfg;
    std::vector<double> E;      // [d_model][vocab]
    std::vector<double> L;      // [vocab][d_model]
    std::vector<double> omega;  // [d_k/2], LLaMA frequencies
    std::vector<LayerWeights> layers;
};

struct Trace {
    std::vector<std::vector<double>> residual;
    std::vector<std::vector<double>> head_value;
    std::vector<std::vector<double>> head_contrib_norm;
    std::vector<std::vector<double>> neuron_h;
    std::vector<std::vector<double>> neuron_contrib_norm;
    std::vector<double> logits;
};

inline void rmsnorm(const double* x, double* out, int d, double eps) {
    double ss = 0.0;
    for (int i = 0; i < d; ++i) ss += x[i] * x[i];
    double inv = 1.0 / std::sqrt(ss / static_cast<double>(d) + eps);
    for (int i = 0; i < d; ++i) out[i] = x[i] * inv;
}

inline double silu(double z) {
    if (z >= 0.0) return z / (1.0 + std::exp(-z));
    double ez = std::exp(z);
    return z * ez / (1.0 + ez);
}

// Block-diagonal rotation: plane p rotates by `angle_scale * omega[p]`.
inline void apply_rope(const double* in, double* out, int d_k, double angle_scale,
                       const double* omega) {
    const int planes = d_k / 2;
    for (int p = 0; p < planes; ++p) {
        double ang = angle_scale * omega[p];
        double c = std::cos(ang);
        double s = std::sin(ang);
        double x = in[2 * p];
        double y = in[2 * p + 1];
        out[2 * p] = c * x - s * y;
        out[2 * p + 1] = s * x + c * y;
    }
}

inline void fill_rope_frequencies(Params& p) {
    const int planes = p.cfg.d_k / 2;
    p.omega.resize(static_cast<std::size_t>(planes));
    for (int i = 0; i < planes; ++i) {
        double e = -2.0 * static_cast<double>(i) / static_cast<double>(p.cfg.d_k);
        p.omega[static_cast<std::size_t>(i)] = std::pow(p.cfg.rope_base, e);
    }
}

inline void init_random(Params& p, std::mt19937_64& rng, double stddev) {
    validate(p.cfg);
    const Config& c = p.cfg;
    std::normal_distribution<double> nd(0.0, stddev);
    auto fill = [&](std::vector<double>& a) {
        for (double& x : a) x = nd(rng);
    };
    p.E.assign(static_cast<std::size_t>(c.d_model * c.vocab), 0.0);
    p.L.assign(static_cast<std::size_t>(c.vocab * c.d_model), 0.0);
    fill(p.E);
    fill(p.L);
    fill_rope_frequencies(p);
    p.layers.assign(static_cast<std::size_t>(c.n_layers), LayerWeights{});
    for (LayerWeights& Lw : p.layers) {
        Lw.Q.assign(static_cast<std::size_t>(c.n_heads * c.d_model * c.d_k), 0.0);
        Lw.K.assign(static_cast<std::size_t>(c.n_groups * c.d_model * c.d_k), 0.0);
        Lw.O.assign(static_cast<std::size_t>(c.n_heads * c.d_model * c.d_v), 0.0);
        Lw.P.assign(static_cast<std::size_t>(c.n_groups * c.d_v * c.d_model), 0.0);
        Lw.gate.assign(static_cast<std::size_t>(c.d_ff * c.d_model), 0.0);
        Lw.ell.assign(static_cast<std::size_t>(c.d_ff * c.d_model), 0.0);
        Lw.cdir.assign(static_cast<std::size_t>(c.d_ff * c.d_model), 0.0);
        fill(Lw.Q);
        fill(Lw.K);
        fill(Lw.O);
        fill(Lw.P);
        fill(Lw.gate);
        fill(Lw.ell);
        fill(Lw.cdir);
    }
}

inline void init_tokens(const Config& c, std::mt19937_64& rng, std::vector<double>& Z,
                        double stddev) {
    Z.assign(static_cast<std::size_t>(c.n_tokens * c.vocab), 0.0);
    std::normal_distribution<double> nd(0.0, stddev);
    for (double& z : Z) z = nd(rng);
}

inline void require_finite(const std::vector<double>& a, const char* what) {
    for (double v : a) {
        if (!std::isfinite(v)) {
            throw std::runtime_error(std::string("non-finite ") + what);
        }
    }
}

inline void forward(const Params& p, const std::vector<double>& Z, Trace& tr) {
    const Config& c = p.cfg;
    validate(c);
    if (static_cast<int>(Z.size()) != c.n_tokens * c.vocab) {
        throw std::runtime_error("token matrix has the wrong shape");
    }
    const int d = c.d_model;
    const int n = c.n_tokens;
    const int V = c.vocab;
    const int hpg = heads_per_group(c);

    tr.residual.assign(static_cast<std::size_t>(c.n_layers), std::vector<double>(static_cast<std::size_t>(n * d)));
    tr.head_value.assign(static_cast<std::size_t>(c.n_layers),
                         std::vector<double>(static_cast<std::size_t>(c.n_heads * n * c.d_v)));
    tr.head_contrib_norm.assign(static_cast<std::size_t>(c.n_layers),
                                std::vector<double>(static_cast<std::size_t>(c.n_heads * n)));
    tr.neuron_h.assign(static_cast<std::size_t>(c.n_layers),
                       std::vector<double>(static_cast<std::size_t>(n * c.d_ff)));
    tr.neuron_contrib_norm.assign(static_cast<std::size_t>(c.n_layers),
                                  std::vector<double>(static_cast<std::size_t>(c.d_ff * n)));
    tr.logits.assign(static_cast<std::size_t>(n * V), 0.0);

    std::vector<double> X(static_cast<std::size_t>(n * d), 0.0);
    for (int t = 0; t < n; ++t) {
        matvec(p.E.data(), Z.data() + static_cast<std::size_t>(t * V),
               X.data() + static_cast<std::size_t>(t * d), d, V);
    }

    std::vector<double> u(static_cast<std::size_t>(n * d), 0.0);
    std::vector<double> q(static_cast<std::size_t>(c.n_heads * n * c.d_k), 0.0);
    std::vector<double> k(static_cast<std::size_t>(c.n_groups * n * c.d_k), 0.0);
    std::vector<double> pval(static_cast<std::size_t>(c.n_groups * n * c.d_v), 0.0);
    std::vector<double> Y(static_cast<std::size_t>(n * d), 0.0);
    std::vector<double> ropek(static_cast<std::size_t>(c.d_k), 0.0);
    std::vector<double> v(static_cast<std::size_t>(c.d_v), 0.0);
    std::vector<double> contrib(static_cast<std::size_t>(d), 0.0);
    std::vector<double> scores;
    std::vector<double> w;

    for (int layer = 0; layer < c.n_layers; ++layer) {
        const LayerWeights& Lw = p.layers[static_cast<std::size_t>(layer)];
        for (int t = 0; t < n; ++t) {
            rmsnorm(X.data() + static_cast<std::size_t>(t * d),
                    u.data() + static_cast<std::size_t>(t * d), d, c.eps);
        }
        for (int h = 0; h < c.n_heads; ++h) {
            const double* Q = Lw.Q.data() + static_cast<std::size_t>(h * d * c.d_k);
            for (int t = 0; t < n; ++t) {
                matvec_T(Q, u.data() + static_cast<std::size_t>(t * d),
                         q.data() + static_cast<std::size_t>((h * n + t) * c.d_k), d, c.d_k);
            }
        }
        for (int g = 0; g < c.n_groups; ++g) {
            const double* K = Lw.K.data() + static_cast<std::size_t>(g * d * c.d_k);
            const double* P = Lw.P.data() + static_cast<std::size_t>(g * c.d_v * d);
            for (int t = 0; t < n; ++t) {
                matvec_T(K, u.data() + static_cast<std::size_t>(t * d),
                         k.data() + static_cast<std::size_t>((g * n + t) * c.d_k), d, c.d_k);
                matvec(P, u.data() + static_cast<std::size_t>(t * d),
                       pval.data() + static_cast<std::size_t>((g * n + t) * c.d_v), c.d_v, d);
            }
        }

        std::fill(Y.begin(), Y.end(), 0.0);
        for (int h = 0; h < c.n_heads; ++h) {
            const int g = h / hpg;
            const double* O = Lw.O.data() + static_cast<std::size_t>(h * d * c.d_v);
            for (int a = 0; a < n; ++a) {
                const double* qa = q.data() + static_cast<std::size_t>((h * n + a) * c.d_k);
                scores.assign(static_cast<std::size_t>(a + 1), 0.0);
                double maxs = -1e300;
                for (int cpos = 0; cpos <= a; ++cpos) {
                    const double* kc = k.data() + static_cast<std::size_t>((g * n + cpos) * c.d_k);
                    apply_rope(kc, ropek.data(), c.d_k, static_cast<double>(cpos - a), p.omega.data());
                    double s = dot(qa, ropek.data(), c.d_k);
                    scores[static_cast<std::size_t>(cpos)] = s;
                    if (s > maxs) maxs = s;
                }
                w.resize(scores.size());
                double sumw = 0.0;
                for (int cpos = 0; cpos <= a; ++cpos) {
                    double ew = std::exp(scores[static_cast<std::size_t>(cpos)] - maxs);
                    w[static_cast<std::size_t>(cpos)] = ew;
                    sumw += ew;
                }
                std::fill(v.begin(), v.end(), 0.0);
                for (int cpos = 0; cpos <= a; ++cpos) {
                    const double* pc = pval.data() + static_cast<std::size_t>((g * n + cpos) * c.d_v);
                    double wc = w[static_cast<std::size_t>(cpos)] / sumw;
                    for (int i = 0; i < c.d_v; ++i) v[static_cast<std::size_t>(i)] += wc * pc[i];
                }
                double* dst = tr.head_value[static_cast<std::size_t>(layer)].data() +
                              static_cast<std::size_t>((h * n + a) * c.d_v);
                for (int i = 0; i < c.d_v; ++i) dst[i] = v[static_cast<std::size_t>(i)];
                matvec(O, v.data(), contrib.data(), d, c.d_v);
                tr.head_contrib_norm[static_cast<std::size_t>(layer)][static_cast<std::size_t>(h * n + a)] =
                    norm2(contrib.data(), d);
                double* Ya = Y.data() + static_cast<std::size_t>(a * d);
                for (int i = 0; i < d; ++i) Ya[i] += contrib[static_cast<std::size_t>(i)];
            }
        }
        for (int t = 0; t < n; ++t) {
            for (int i = 0; i < d; ++i) {
                Y[static_cast<std::size_t>(t * d + i)] += X[static_cast<std::size_t>(t * d + i)];
            }
        }

        std::vector<double> X2(static_cast<std::size_t>(n * d), 0.0);
        for (int t = 0; t < n; ++t) {
            double* ut = u.data() + static_cast<std::size_t>(t * d);
            rmsnorm(Y.data() + static_cast<std::size_t>(t * d), ut, d, c.eps);
            double* out = X2.data() + static_cast<std::size_t>(t * d);
            for (int i = 0; i < d; ++i) out[i] = Y[static_cast<std::size_t>(t * d + i)];
            for (int j = 0; j < c.d_ff; ++j) {
                double gz = dot(Lw.gate.data() + static_cast<std::size_t>(j * d), ut, d);
                double lz = dot(Lw.ell.data() + static_cast<std::size_t>(j * d), ut, d);
                double h = silu(gz) * lz;
                tr.neuron_h[static_cast<std::size_t>(layer)][static_cast<std::size_t>(t * c.d_ff + j)] = h;
                const double* cj = Lw.cdir.data() + static_cast<std::size_t>(j * d);
                tr.neuron_contrib_norm[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j * n + t)] =
                    std::fabs(h) * norm2(cj, d);
                for (int i = 0; i < d; ++i) out[i] += h * cj[i];
            }
        }
        tr.residual[static_cast<std::size_t>(layer)] = X2;
        X.swap(X2);
    }

    std::vector<double> uf(static_cast<std::size_t>(d), 0.0);
    for (int t = 0; t < n; ++t) {
        rmsnorm(X.data() + static_cast<std::size_t>(t * d), uf.data(), d, c.eps);
        matvec(p.L.data(), uf.data(), tr.logits.data() + static_cast<std::size_t>(t * V), V, d);
    }
    require_finite(tr.logits, "logit");
}

}  // namespace drs
