#pragma once
// Gauge group of arXiv:2612.02679 §3.4, restricted to the factors exercised here.
//
// (g1) Per layer and key-value group:
//        A in C^x ≅ (C^x)^{d_k/2}  (each rotary plane multiplied by rho * e^{i theta})
//        Q_h <- Q_h A^T,  K_g <- K_g A^{-1}
//        B in GL(d_v):  P_g <- B P_g,  O_h <- O_h B^{-1}
// (g2) Per neuron, lambda != 0:  ell <- lambda ell,  c <- c / lambda.
//      The gate g is not scaled. ell is the linear branch; the gate is the
//      SiLU argument. silu(z) - silu(-z) = z, so a negative scale on the gate
//      is not a symmetry. The same scale on (ell, c) is, for every lambda in
//      R^x. The invariance sweep still draws lambda > 0. The sign survey is
//      tests/test_negative_scales.cpp.
// (g3) Permutations of neurons in a block, and of heads inside a key-value group.
//      Permuting key-value groups (moving K and P with the heads) is also in (g3);
//      swap_kv_groups implements that. Swapping heads across groups without their
//      K and P is not in the group.
// (g4) R in O(d) on the residual stream. random_rotation draws SO(d).
//      random_reflection draws det -1 (a rotation times a Householder).
//      minus_identity is -I: det(-I) = (-1)^d, so it is a rotation when d is even.
//        E <- R E,  Q,K,O <- R Q, R K, R O,  P <- P R^T,
//        g, ell, c <- R g, R ell, R c,  L <- L R^T.
// (g5) and (g6) are not fields of GaugeElement. The sweeps read logits at eps > 0.
//      shift_unembedding and scale_global are the two maps; tests/test_g5_g6.cpp
//      applies them where the hypotheses hold, and where they do not.

#include "drs/decoder.hpp"

#include <random>
#include <utility>
#include <vector>

namespace drs {

struct GaugeElement {
    std::vector<double> R;  // [d_model][d_model]
    // A[layer][group] is d_k x d_k. B[layer][group] is d_v x d_v.
    std::vector<std::vector<std::vector<double>>> A;
    std::vector<std::vector<std::vector<double>>> B;
    std::vector<std::vector<double>> lambda;       // [layer][neuron], nonzero
    std::vector<std::vector<int>> head_perm;       // [layer][head], old -> new
    std::vector<std::vector<int>> neuron_perm;     // [layer][neuron], old -> new
};

inline GaugeElement identity_gauge(const Config& cfg) {
    validate(cfg);
    GaugeElement g;
    identity(g.R, cfg.d_model);
    g.A.assign(static_cast<std::size_t>(cfg.n_layers), {});
    g.B.assign(static_cast<std::size_t>(cfg.n_layers), {});
    g.lambda.assign(static_cast<std::size_t>(cfg.n_layers),
                    std::vector<double>(static_cast<std::size_t>(cfg.d_ff), 1.0));
    g.head_perm.assign(static_cast<std::size_t>(cfg.n_layers), {});
    g.neuron_perm.assign(static_cast<std::size_t>(cfg.n_layers), {});
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        g.A[static_cast<std::size_t>(layer)].resize(static_cast<std::size_t>(cfg.n_groups));
        g.B[static_cast<std::size_t>(layer)].resize(static_cast<std::size_t>(cfg.n_groups));
        for (int group = 0; group < cfg.n_groups; ++group) {
            identity(g.A[static_cast<std::size_t>(layer)][static_cast<std::size_t>(group)], cfg.d_k);
            identity(g.B[static_cast<std::size_t>(layer)][static_cast<std::size_t>(group)], cfg.d_v);
        }
        g.head_perm[static_cast<std::size_t>(layer)].resize(static_cast<std::size_t>(cfg.n_heads));
        g.neuron_perm[static_cast<std::size_t>(layer)].resize(static_cast<std::size_t>(cfg.d_ff));
        for (int h = 0; h < cfg.n_heads; ++h) {
            g.head_perm[static_cast<std::size_t>(layer)][static_cast<std::size_t>(h)] = h;
        }
        for (int j = 0; j < cfg.d_ff; ++j) {
            g.neuron_perm[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)] = j;
        }
    }
    return g;
}

inline void left_multiply_maps(std::vector<double>& M, int count, int rows, int cols,
                               const double* R) {
    std::vector<double> out(M.size(), 0.0);
    std::vector<double> block(static_cast<std::size_t>(rows * cols), 0.0);
    const int stride = rows * cols;
    for (int i = 0; i < count; ++i) {
        matmul(R, M.data() + static_cast<std::size_t>(i * stride), block.data(), rows, rows, cols);
        for (int k = 0; k < stride; ++k) {
            out[static_cast<std::size_t>(i * stride + k)] = block[static_cast<std::size_t>(k)];
        }
    }
    M.swap(out);
}

inline void rotate_row_vectors(std::vector<double>& M, int count, int d, const double* R) {
    std::vector<double> out(M.size(), 0.0);
    std::vector<double> y(static_cast<std::size_t>(d), 0.0);
    for (int i = 0; i < count; ++i) {
        matvec(R, M.data() + static_cast<std::size_t>(i * d), y.data(), d, d);
        for (int k = 0; k < d; ++k) out[static_cast<std::size_t>(i * d + k)] = y[static_cast<std::size_t>(k)];
    }
    M.swap(out);
}

inline void apply_gauge(const GaugeElement& g, const Params& in, Params& out) {
    const Config& c = in.cfg;
    out = in;
    const int d = c.d_model;
    const double* R = g.R.data();

    {
        std::vector<double> RE(out.E.size(), 0.0);
        matmul(R, out.E.data(), RE.data(), d, d, c.vocab);
        out.E.swap(RE);
    }
    {
        std::vector<double> LR(out.L.size(), 0.0);
        matmul_BT(out.L.data(), R, LR.data(), c.vocab, d, d);
        out.L.swap(LR);
    }

    const int hpg = heads_per_group(c);
    for (int layer = 0; layer < c.n_layers; ++layer) {
        LayerWeights& Lw = out.layers[static_cast<std::size_t>(layer)];
        left_multiply_maps(Lw.Q, c.n_heads, d, c.d_k, R);
        left_multiply_maps(Lw.K, c.n_groups, d, c.d_k, R);
        left_multiply_maps(Lw.O, c.n_heads, d, c.d_v, R);
        {
            std::vector<double> PR(Lw.P.size(), 0.0);
            const int stride = c.d_v * d;
            std::vector<double> block(static_cast<std::size_t>(stride), 0.0);
            for (int group = 0; group < c.n_groups; ++group) {
                matmul_BT(Lw.P.data() + static_cast<std::size_t>(group * stride), R, block.data(),
                          c.d_v, d, d);
                for (int k = 0; k < stride; ++k) {
                    PR[static_cast<std::size_t>(group * stride + k)] = block[static_cast<std::size_t>(k)];
                }
            }
            Lw.P.swap(PR);
        }
        rotate_row_vectors(Lw.gate, c.d_ff, d, R);
        rotate_row_vectors(Lw.ell, c.d_ff, d, R);
        rotate_row_vectors(Lw.cdir, c.d_ff, d, R);

        for (int group = 0; group < c.n_groups; ++group) {
            const std::vector<double>& A =
                g.A[static_cast<std::size_t>(layer)][static_cast<std::size_t>(group)];
            const std::vector<double>& B =
                g.B[static_cast<std::size_t>(layer)][static_cast<std::size_t>(group)];
            std::vector<double> Ainv, Binv;
            if (!invert(A, c.d_k, Ainv)) throw std::runtime_error("rotary torus element is singular");
            if (!invert(B, c.d_v, Binv)) throw std::runtime_error("GL(d_v) element is singular");

            const int kstride = d * c.d_k;
            std::vector<double> Kblk(static_cast<std::size_t>(kstride), 0.0);
            matmul(Lw.K.data() + static_cast<std::size_t>(group * kstride), Ainv.data(), Kblk.data(),
                   d, c.d_k, c.d_k);
            for (int k = 0; k < kstride; ++k) {
                Lw.K[static_cast<std::size_t>(group * kstride + k)] = Kblk[static_cast<std::size_t>(k)];
            }

            const int pstride = c.d_v * d;
            std::vector<double> Pblk(static_cast<std::size_t>(pstride), 0.0);
            matmul(B.data(), Lw.P.data() + static_cast<std::size_t>(group * pstride), Pblk.data(),
                   c.d_v, c.d_v, d);
            for (int k = 0; k < pstride; ++k) {
                Lw.P[static_cast<std::size_t>(group * pstride + k)] = Pblk[static_cast<std::size_t>(k)];
            }

            for (int local = 0; local < hpg; ++local) {
                int h = group * hpg + local;
                const int qstride = d * c.d_k;
                std::vector<double> Qblk(static_cast<std::size_t>(qstride), 0.0);
                matmul_BT(Lw.Q.data() + static_cast<std::size_t>(h * qstride), A.data(), Qblk.data(),
                          d, c.d_k, c.d_k);
                for (int k = 0; k < qstride; ++k) {
                    Lw.Q[static_cast<std::size_t>(h * qstride + k)] = Qblk[static_cast<std::size_t>(k)];
                }
                const int ostride = d * c.d_v;
                std::vector<double> Oblk(static_cast<std::size_t>(ostride), 0.0);
                matmul(Lw.O.data() + static_cast<std::size_t>(h * ostride), Binv.data(), Oblk.data(),
                       d, c.d_v, c.d_v);
                for (int k = 0; k < ostride; ++k) {
                    Lw.O[static_cast<std::size_t>(h * ostride + k)] = Oblk[static_cast<std::size_t>(k)];
                }
            }
        }

        for (int j = 0; j < c.d_ff; ++j) {
            double lam = g.lambda[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)];
            if (lam == 0.0) throw std::runtime_error("neuron scale lambda must be nonzero");
            for (int i = 0; i < d; ++i) {
                Lw.ell[static_cast<std::size_t>(j * d + i)] *= lam;
                Lw.cdir[static_cast<std::size_t>(j * d + i)] /= lam;
            }
        }

        {
            LayerWeights src = Lw;
            const std::vector<int>& hp = g.head_perm[static_cast<std::size_t>(layer)];
            const int qstride = d * c.d_k;
            const int ostride = d * c.d_v;
            for (int h = 0; h < c.n_heads; ++h) {
                int nh = hp[static_cast<std::size_t>(h)];
                for (int k = 0; k < qstride; ++k) {
                    Lw.Q[static_cast<std::size_t>(nh * qstride + k)] =
                        src.Q[static_cast<std::size_t>(h * qstride + k)];
                }
                for (int k = 0; k < ostride; ++k) {
                    Lw.O[static_cast<std::size_t>(nh * ostride + k)] =
                        src.O[static_cast<std::size_t>(h * ostride + k)];
                }
            }
            const std::vector<int>& np = g.neuron_perm[static_cast<std::size_t>(layer)];
            for (int j = 0; j < c.d_ff; ++j) {
                int nj = np[static_cast<std::size_t>(j)];
                for (int i = 0; i < d; ++i) {
                    Lw.gate[static_cast<std::size_t>(nj * d + i)] =
                        src.gate[static_cast<std::size_t>(j * d + i)];
                    Lw.ell[static_cast<std::size_t>(nj * d + i)] =
                        src.ell[static_cast<std::size_t>(j * d + i)];
                    Lw.cdir[static_cast<std::size_t>(nj * d + i)] =
                        src.cdir[static_cast<std::size_t>(j * d + i)];
                }
            }
        }
    }
}

// (g3) permutation of two key-value groups: K, P, and the heads of each group move together.
inline void swap_kv_groups(LayerWeights& Lw, const Config& c, int g0, int g1) {
    if (g0 == g1) return;
    const int d = c.d_model;
    const int hpg = heads_per_group(c);
    const int kstride = d * c.d_k;
    for (int k = 0; k < kstride; ++k) {
        std::swap(Lw.K[static_cast<std::size_t>(g0 * kstride + k)],
                  Lw.K[static_cast<std::size_t>(g1 * kstride + k)]);
    }
    const int pstride = c.d_v * d;
    for (int k = 0; k < pstride; ++k) {
        std::swap(Lw.P[static_cast<std::size_t>(g0 * pstride + k)],
                  Lw.P[static_cast<std::size_t>(g1 * pstride + k)]);
    }
    const int qstride = d * c.d_k;
    const int ostride = d * c.d_v;
    for (int local = 0; local < hpg; ++local) {
        int h0 = g0 * hpg + local;
        int h1 = g1 * hpg + local;
        for (int k = 0; k < qstride; ++k) {
            std::swap(Lw.Q[static_cast<std::size_t>(h0 * qstride + k)],
                      Lw.Q[static_cast<std::size_t>(h1 * qstride + k)]);
        }
        for (int k = 0; k < ostride; ++k) {
            std::swap(Lw.O[static_cast<std::size_t>(h0 * ostride + k)],
                      Lw.O[static_cast<std::size_t>(h1 * ostride + k)]);
        }
    }
}

inline std::vector<double> minus_identity(int d) {
    std::vector<double> R(static_cast<std::size_t>(d * d), 0.0);
    for (int i = 0; i < d; ++i) R[static_cast<std::size_t>(i * d + i)] = -1.0;
    return R;
}

// H = I - 2 uu^T with u = v / ||v||. det H = -1.
inline std::vector<double> householder_reflection(const std::vector<double>& v) {
    const int d = static_cast<int>(v.size());
    double n2 = 0.0;
    for (double x : v) n2 += x * x;
    if (!(n2 > 0.0)) throw std::runtime_error("Householder vector is zero");
    const double inv = 1.0 / std::sqrt(n2);
    std::vector<double> u(static_cast<std::size_t>(d));
    for (int i = 0; i < d; ++i) u[static_cast<std::size_t>(i)] = v[static_cast<std::size_t>(i)] * inv;
    std::vector<double> H(static_cast<std::size_t>(d * d), 0.0);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            double e = (i == j) ? 1.0 : 0.0;
            H[static_cast<std::size_t>(i * d + j)] = e - 2.0 * u[static_cast<std::size_t>(i)] * u[static_cast<std::size_t>(j)];
        }
    }
    return H;
}

// Gram-Schmidt QR, then a column flip if needed so det = +1.
inline std::vector<double> random_rotation(std::mt19937_64& rng, int d) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> M(static_cast<std::size_t>(d * d));
    for (double& x : M) x = nd(rng);
    auto orthonormalize = [&]() {
        for (int j = 0; j < d; ++j) {
            for (int i = 0; i < j; ++i) {
                double s = 0.0;
                for (int r = 0; r < d; ++r) {
                    s += M[static_cast<std::size_t>(r * d + j)] * M[static_cast<std::size_t>(r * d + i)];
                }
                for (int r = 0; r < d; ++r) {
                    M[static_cast<std::size_t>(r * d + j)] -= s * M[static_cast<std::size_t>(r * d + i)];
                }
            }
            double nrm = 0.0;
            for (int r = 0; r < d; ++r) {
                double x = M[static_cast<std::size_t>(r * d + j)];
                nrm += x * x;
            }
            nrm = std::sqrt(nrm);
            if (nrm < 1e-15) throw std::runtime_error("Gram-Schmidt failed");
            for (int r = 0; r < d; ++r) M[static_cast<std::size_t>(r * d + j)] /= nrm;
        }
    };
    orthonormalize();
    orthonormalize();
    if (determinant(M, d) < 0.0) {
        for (int r = 0; r < d; ++r) M[static_cast<std::size_t>(r * d)] *= -1.0;
    }
    return M;
}

// det -1: a proper rotation times one Householder reflection.
inline std::vector<double> random_reflection(std::mt19937_64& rng, int d) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> v(static_cast<std::size_t>(d));
    for (double& x : v) x = nd(rng);
    const std::vector<double> H = householder_reflection(v);
    const std::vector<double> Q = random_rotation(rng, d);
    std::vector<double> R(static_cast<std::size_t>(d * d), 0.0);
    matmul(Q.data(), H.data(), R.data(), d, d, d);
    return R;
}

// L = E^T. This is the tied unembedding with the final gain absorbed into the identity.
// (g5) and (g6) are not symmetries of a parameter that stores only this one matrix.
inline void tie_unembedding(Params& p) {
    const int d = p.cfg.d_model;
    const int V = p.cfg.vocab;
    p.L.assign(static_cast<std::size_t>(V * d), 0.0);
    for (int v = 0; v < V; ++v) {
        for (int i = 0; i < d; ++i) {
            p.L[static_cast<std::size_t>(v * d + i)] = p.E[static_cast<std::size_t>(i * V + v)];
        }
    }
}

inline bool unembedding_matches_embedding(const Params& p) {
    const int d = p.cfg.d_model;
    const int V = p.cfg.vocab;
    if (static_cast<int>(p.L.size()) != V * d || static_cast<int>(p.E.size()) != d * V) return false;
    for (int v = 0; v < V; ++v) {
        for (int i = 0; i < d; ++i) {
            if (p.L[static_cast<std::size_t>(v * d + i)] != p.E[static_cast<std::size_t>(i * V + v)]) {
                return false;
            }
        }
    }
    return true;
}

// (g5) L <- L + 1 c^T. Each vocabulary row gains the same c.
// Logits at a token move by the scalar c · N(x). Softmax does not move.
// E is left alone, so a tied head (L = E^T) becomes untied.
inline void shift_unembedding(Params& p, const std::vector<double>& c) {
    const int d = p.cfg.d_model;
    const int V = p.cfg.vocab;
    if (static_cast<int>(c.size()) != d) throw std::runtime_error("logit shift c has the wrong width");
    for (int v = 0; v < V; ++v) {
        for (int i = 0; i < d; ++i) {
            p.L[static_cast<std::size_t>(v * d + i)] += c[static_cast<std::size_t>(i)];
        }
    }
}

// Tied storage has one matrix. The same additive update hits every embedding column and every head row.
// This is not (g5): the embedding changes, so the function changes.
inline void shift_tied_parameter(Params& p, const std::vector<double>& c) {
    shift_unembedding(p, c);
    const int d = p.cfg.d_model;
    const int V = p.cfg.vocab;
    if (static_cast<int>(c.size()) != d) throw std::runtime_error("logit shift c has the wrong width");
    for (int i = 0; i < d; ++i) {
        for (int v = 0; v < V; ++v) {
            p.E[static_cast<std::size_t>(i * V + v)] += c[static_cast<std::size_t>(i)];
        }
    }
}

// (g6) alpha > 0 acts by E, O_h, c_j <- alpha E, alpha O_h, alpha c_j.
// L is not scaled. N_0(alpha x) = N_0(x), so logits are unchanged when eps = 0.
// At eps > 0 the normalized reads move and the function moves.
inline void scale_global(Params& p, double alpha) {
    if (!(alpha > 0.0) || !std::isfinite(alpha)) {
        throw std::runtime_error("global scale alpha must be positive and finite");
    }
    for (double& x : p.E) x *= alpha;
    for (LayerWeights& Lw : p.layers) {
        for (double& x : Lw.O) x *= alpha;
        for (double& x : Lw.cdir) x *= alpha;
    }
}

// Not (g6). Tied storage scales the head with the embedding.
inline void scale_unembedding(Params& p, double alpha) {
    if (!(alpha > 0.0) || !std::isfinite(alpha)) {
        throw std::runtime_error("global scale alpha must be positive and finite");
    }
    for (double& x : p.L) x *= alpha;
}

}  // namespace drs
