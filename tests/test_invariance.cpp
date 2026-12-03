// Gauge invariance of dual-residual measurements on a tiny LLaMA-style decoder.
// The gauge is arXiv:2612.02679 §3.4. Assertions cover transformation laws and
// the invariances those laws imply. A cell that the laws do not force to be
// invariant is printed and is not required to match.
//
//   g++ -std=c++17 -O2 -Iinclude -Ilegacy -Ilegacy/tests tests/test_invariance.cpp -o test_invariance

#include "drs/channel.hpp"
#include "drs/gauge.hpp"
#include "generators.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static int fails = 0;

static void expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::printf("FAIL %s\n", msg.c_str());
        ++fails;
    }
}

static const char* talent_name(dual_residual::Talent t) {
    using dual_residual::Talent;
    switch (t) {
        case Talent::None: return "None";
        case Talent::T1: return "T1";
        case Talent::T2: return "T2";
        case Talent::T3: return "T3";
    }
    return "?";
}

static std::vector<double> random_rotation(std::mt19937_64& rng, int d) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> M(static_cast<std::size_t>(d * d));
    for (double& v : M) v = nd(rng);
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
                double v = M[static_cast<std::size_t>(r * d + j)];
                nrm += v * v;
            }
            nrm = std::sqrt(nrm);
            if (nrm < 1e-15) throw std::runtime_error("Gram-Schmidt failed");
            for (int r = 0; r < d; ++r) M[static_cast<std::size_t>(r * d + j)] /= nrm;
        }
    };
    orthonormalize();
    orthonormalize();
    if (drs::determinant(M, d) < 0.0) {
        for (int r = 0; r < d; ++r) M[static_cast<std::size_t>(r * d + 0)] *= -1.0;
    }
    return M;
}

static std::vector<double> random_gl(std::mt19937_64& rng, int n) {
    std::normal_distribution<double> nd(0.0, 0.45);
    for (int attempt = 0; attempt < 40; ++attempt) {
        std::vector<double> B(static_cast<std::size_t>(n * n));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                B[static_cast<std::size_t>(i * n + j)] = nd(rng);
            }
            B[static_cast<std::size_t>(i * n + i)] += 1.5;
        }
        if (std::fabs(drs::determinant(B, n)) > 0.05) return B;
    }
    throw std::runtime_error("failed to draw GL(d_v)");
}

static std::vector<double> random_torus(std::mt19937_64& rng, int d_k) {
    std::vector<double> A(static_cast<std::size_t>(d_k * d_k), 0.0);
    std::uniform_real_distribution<double> theta(0.8, 2.6);
    std::uniform_real_distribution<double> mag(1.5, 2.5);
    std::uniform_int_distribution<int> coin(0, 1);
    for (int p = 0; p < d_k / 2; ++p) {
        double th = theta(rng);
        double rho = mag(rng);
        if (coin(rng)) rho = 1.0 / rho;
        double c = std::cos(th);
        double s = std::sin(th);
        int i = 2 * p;
        A[static_cast<std::size_t>(i * d_k + i)] = rho * c;
        A[static_cast<std::size_t>(i * d_k + i + 1)] = -rho * s;
        A[static_cast<std::size_t>((i + 1) * d_k + i)] = rho * s;
        A[static_cast<std::size_t>((i + 1) * d_k + i + 1)] = rho * c;
    }
    return A;
}

static double random_positive_lambda(std::mt19937_64& rng) {
    std::uniform_real_distribution<double> mag(1.6, 2.6);
    std::uniform_int_distribution<int> coin(0, 1);
    double m = mag(rng);
    return coin(rng) ? m : 1.0 / m;
}

static std::vector<int> within_group_head_swap(const drs::Config& cfg) {
    std::vector<int> p(static_cast<std::size_t>(cfg.n_heads));
    const int hpg = drs::heads_per_group(cfg);
    for (int h = 0; h < cfg.n_heads; ++h) p[static_cast<std::size_t>(h)] = h;
    for (int g = 0; g < cfg.n_groups; ++g) {
        int a = g * hpg;
        int b = a + 1;
        p[static_cast<std::size_t>(a)] = b;
        p[static_cast<std::size_t>(b)] = a;
    }
    return p;
}

static std::vector<int> neuron_cycle(int n_neurons, int layer) {
    std::vector<int> p(static_cast<std::size_t>(n_neurons));
    int shift = 1 + (layer % (n_neurons - 1));
    for (int j = 0; j < n_neurons; ++j) {
        p[static_cast<std::size_t>(j)] = (j + shift) % n_neurons;
    }
    return p;
}

static double frobenius_to_identity(const std::vector<double>& M, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double v = M[static_cast<std::size_t>(i * n + j)];
            if (i == j) v -= 1.0;
            s += v * v;
        }
    }
    return std::sqrt(s);
}

static double column_gram_error(const std::vector<double>& R, int d) {
    double m = 0.0;
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            double s = 0.0;
            for (int r = 0; r < d; ++r) {
                s += R[static_cast<std::size_t>(r * d + i)] * R[static_cast<std::size_t>(r * d + j)];
            }
            double target = (i == j) ? 1.0 : 0.0;
            m = std::max(m, std::fabs(s - target));
        }
    }
    return m;
}

struct EvDiff {
    double classical = 0.0;
    double sigma = 0.0;
    int confirmed = 0;
    int talent = 0;
};

static EvDiff diff_indexed(const std::vector<drs::MeasuredSeries>& a,
                           const std::vector<drs::MeasuredSeries>& b) {
    EvDiff d;
    if (a.size() != b.size()) {
        d.classical = 1e300;
        d.confirmed = 1;
        d.talent = 1;
        return d;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        d.classical = std::max(d.classical,
                               std::fabs(static_cast<double>(a[i].evidence.classical - b[i].evidence.classical)));
        d.sigma = std::max(d.sigma, std::fabs(static_cast<double>(a[i].evidence.sigma_delta -
                                                                  b[i].evidence.sigma_delta)));
        if (a[i].evidence.confirmed != b[i].evidence.confirmed) ++d.confirmed;
        if (a[i].evidence.suggested != b[i].evidence.suggested) ++d.talent;
    }
    return d;
}

struct EvKey {
    float classical;
    float sigma;
    int confirmed;
    int talent;
    bool operator<(const EvKey& o) const {
        if (classical != o.classical) return classical < o.classical;
        if (sigma != o.sigma) return sigma < o.sigma;
        if (confirmed != o.confirmed) return confirmed < o.confirmed;
        return talent < o.talent;
    }
};

static std::vector<EvKey> ev_keys(const std::vector<drs::MeasuredSeries>& m) {
    std::vector<EvKey> k;
    k.reserve(m.size());
    for (const auto& s : m) {
        k.push_back(EvKey{s.evidence.classical, s.evidence.sigma_delta, s.evidence.confirmed ? 1 : 0,
                          static_cast<int>(s.evidence.suggested)});
    }
    std::sort(k.begin(), k.end());
    return k;
}

static EvDiff diff_multiset(const std::vector<drs::MeasuredSeries>& a,
                            const std::vector<drs::MeasuredSeries>& b) {
    EvDiff d;
    auto ka = ev_keys(a);
    auto kb = ev_keys(b);
    if (ka.size() != kb.size()) {
        d.classical = 1e300;
        d.confirmed = 1;
        d.talent = 1;
        return d;
    }
    for (std::size_t i = 0; i < ka.size(); ++i) {
        d.classical = std::max(d.classical, std::fabs(static_cast<double>(ka[i].classical - kb[i].classical)));
        d.sigma = std::max(d.sigma, std::fabs(static_cast<double>(ka[i].sigma - kb[i].sigma)));
        if (ka[i].confirmed != kb[i].confirmed) ++d.confirmed;
        if (ka[i].talent != kb[i].talent) ++d.talent;
    }
    return d;
}

static double series_diff(const std::vector<drs::Series>& a, const std::vector<drs::Series>& b) {
    if (a.size() != b.size()) return 1e300;
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].values.size() != b[i].values.size()) return 1e300;
        m = std::max(m, drs::max_abs_diff(a[i].values, b[i].values));
    }
    return m;
}

static double series_scale(const std::vector<drs::Series>& a) {
    double m = 0.0;
    for (const auto& s : a) m = std::max(m, drs::max_abs(s.values));
    return m;
}

static std::vector<drs::Series> just_series(const std::vector<drs::MeasuredSeries>& m) {
    std::vector<drs::Series> s;
    s.reserve(m.size());
    for (const auto& item : m) s.push_back(item.series);
    return s;
}

static double stream_law(const drs::Trace& base, const drs::Trace& got, const drs::GaugeElement& g,
                         const drs::Config& cfg) {
    const int d = cfg.d_model;
    std::vector<double> y(static_cast<std::size_t>(d));
    double m = 0.0;
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int t = 0; t < cfg.n_tokens; ++t) {
            const double* src =
                base.residual[static_cast<std::size_t>(layer)].data() + static_cast<std::size_t>(t * d);
            drs::matvec(g.R.data(), src, y.data(), d, d);
            const double* dst =
                got.residual[static_cast<std::size_t>(layer)].data() + static_cast<std::size_t>(t * d);
            m = std::max(m, drs::max_abs_diff(y.data(), dst, static_cast<std::size_t>(d)));
        }
    }
    return m;
}

static double head_value_law(const drs::Trace& base, const drs::Trace& got, const drs::GaugeElement& g,
                             const drs::Config& cfg) {
    const int n = cfg.n_tokens;
    const int dv = cfg.d_v;
    const int hpg = drs::heads_per_group(cfg);
    std::vector<double> y(static_cast<std::size_t>(dv));
    double m = 0.0;
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int h = 0; h < cfg.n_heads; ++h) {
            int group = h / hpg;
            int nh = g.head_perm[static_cast<std::size_t>(layer)][static_cast<std::size_t>(h)];
            const double* B = g.B[static_cast<std::size_t>(layer)][static_cast<std::size_t>(group)].data();
            for (int t = 0; t < n; ++t) {
                const double* src = base.head_value[static_cast<std::size_t>(layer)].data() +
                                    static_cast<std::size_t>((h * n + t) * dv);
                drs::matvec(B, src, y.data(), dv, dv);
                const double* dst = got.head_value[static_cast<std::size_t>(layer)].data() +
                                    static_cast<std::size_t>((nh * n + t) * dv);
                m = std::max(m, drs::max_abs_diff(y.data(), dst, static_cast<std::size_t>(dv)));
            }
        }
    }
    return m;
}

static double neuron_hidden_law(const drs::Trace& base, const drs::Trace& got, const drs::GaugeElement& g,
                                const drs::Config& cfg) {
    double m = 0.0;
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int j = 0; j < cfg.d_ff; ++j) {
            double lam = g.lambda[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)];
            int nj = g.neuron_perm[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)];
            for (int t = 0; t < cfg.n_tokens; ++t) {
                double expect = lam * base.neuron_h[static_cast<std::size_t>(layer)]
                                         [static_cast<std::size_t>(t * cfg.d_ff + j)];
                double gotv = got.neuron_h[static_cast<std::size_t>(layer)]
                                  [static_cast<std::size_t>(t * cfg.d_ff + nj)];
                m = std::max(m, std::fabs(expect - gotv));
            }
        }
    }
    return m;
}

static double head_norm_law(const drs::Trace& base, const drs::Trace& got, const drs::GaugeElement& g,
                            const drs::Config& cfg) {
    double m = 0.0;
    const int n = cfg.n_tokens;
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int h = 0; h < cfg.n_heads; ++h) {
            int nh = g.head_perm[static_cast<std::size_t>(layer)][static_cast<std::size_t>(h)];
            for (int t = 0; t < n; ++t) {
                double expect = base.head_contrib_norm[static_cast<std::size_t>(layer)]
                                    [static_cast<std::size_t>(h * n + t)];
                double gotv = got.head_contrib_norm[static_cast<std::size_t>(layer)]
                                  [static_cast<std::size_t>(nh * n + t)];
                m = std::max(m, std::fabs(expect - gotv));
            }
        }
    }
    return m;
}

static double neuron_norm_law(const drs::Trace& base, const drs::Trace& got, const drs::GaugeElement& g,
                              const drs::Config& cfg) {
    double m = 0.0;
    const int n = cfg.n_tokens;
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int j = 0; j < cfg.d_ff; ++j) {
            int nj = g.neuron_perm[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)];
            for (int t = 0; t < n; ++t) {
                double expect = base.neuron_contrib_norm[static_cast<std::size_t>(layer)]
                                    [static_cast<std::size_t>(j * n + t)];
                double gotv = got.neuron_contrib_norm[static_cast<std::size_t>(layer)]
                                  [static_cast<std::size_t>(nj * n + t)];
                m = std::max(m, std::fabs(expect - gotv));
            }
        }
    }
    return m;
}

static void fmt_num(double x, char* buf, std::size_t n) {
    if (x == 0.0) {
        std::snprintf(buf, n, "0");
    } else if (x < 0.01) {
        std::snprintf(buf, n, "%.2e", x);
    } else {
        std::snprintf(buf, n, "%.3f", x);
    }
}

enum FactorId { F_R = 0, F_A, F_B, F_LAM, F_HP, F_NP, F_ALL, F_COUNT };

static bool series_invariant_indexed(drs::Channel ch, int factor) {
    using drs::Channel;
    switch (ch) {
        case Channel::ResidualRaw:
            return factor != F_R && factor != F_ALL;
        case Channel::ResidualNorm:
        case Channel::ResidualConsecutiveInner:
            return true;
        case Channel::HeadRaw:
            return factor == F_R || factor == F_A || factor == F_LAM || factor == F_NP;
        case Channel::HeadContribNorm:
            return factor != F_HP && factor != F_ALL;
        case Channel::NeuronRaw:
            return factor == F_R || factor == F_A || factor == F_B || factor == F_HP;
        case Channel::NeuronContribNorm:
            return factor != F_NP && factor != F_ALL;
    }
    return false;
}

static bool series_must_move(drs::Channel ch, int factor) {
    using drs::Channel;
    if (ch == Channel::ResidualRaw && (factor == F_R || factor == F_ALL)) return true;
    if (ch == Channel::HeadRaw && (factor == F_B || factor == F_HP || factor == F_ALL)) return true;
    if (ch == Channel::HeadContribNorm && (factor == F_HP || factor == F_ALL)) return true;
    if (ch == Channel::NeuronRaw && (factor == F_LAM || factor == F_NP || factor == F_ALL)) return true;
    if (ch == Channel::NeuronContribNorm && (factor == F_NP || factor == F_ALL)) return true;
    return false;
}

static void polarity_scale_probe() {
    auto raw = dual_residual_test::biased_walk_t2(1024, 8);
    std::vector<double> x(raw.begin(), raw.end());
    std::vector<double> pos = x;
    std::vector<double> neg = x;
    for (double& v : pos) v *= 2.5;
    for (double& v : neg) v *= -2.5;
    auto e0 = drs::evidence_1d(x.data(), x.size());
    auto ep = drs::evidence_1d(pos.data(), pos.size());
    auto en = drs::evidence_1d(neg.data(), neg.size());
    auto e_int = dual_residual::evidence(raw.data(), raw.size());
    std::printf("Polarity probe on biased_walk_t2 (legacy vector, seed 8)\n");
    std::printf("  baseline        classical=%.6f sigma=%+.6f confirmed=%d talent=%s\n", e0.classical,
                e0.sigma_delta, e0.confirmed ? 1 : 0, talent_name(e0.suggested));
    std::printf("  x2.5 (lambda>0) classical=%.6f sigma=%+.6f confirmed=%d talent=%s\n", ep.classical,
                ep.sigma_delta, ep.confirmed ? 1 : 0, talent_name(ep.suggested));
    std::printf("  x-2.5 (lambda<0) classical=%.6f sigma=%+.6f confirmed=%d talent=%s\n", en.classical,
                en.sigma_delta, en.confirmed ? 1 : 0, talent_name(en.suggested));
    expect(std::fabs(e0.sigma_delta) > 0.1f, "polarity probe sigma is large enough to be informative");
    expect(e0.confirmed == e_int.confirmed && e0.suggested == e_int.suggested, "double and int64 paths agree");
    expect(std::fabs(e0.classical - e_int.classical) < 1e-6f, "double and int64 classical agree");
    expect(ep.classical == e0.classical && ep.sigma_delta == e0.sigma_delta, "positive scale leaves evidence");
    expect(ep.confirmed == e0.confirmed && ep.suggested == e0.suggested, "positive scale leaves the decision");

    // Open correction, not a sign law. On this one legacy vector, * -2.5 flips
    // every polarity sample and does not flip the sign of sigma_delta.
    // See docs/corrections/2026-12-03-sigma-delta-sign-flip.md.
    float pol[512], pol_neg[512];
    int tlen = dual_residual::detail::polarity_stream_strided(x.data(), x.size(), 1, pol, 512);
    int tlen_neg = dual_residual::detail::polarity_stream_strided(neg.data(), neg.size(), 1, pol_neg, 512);
    expect(tlen == 512 && tlen_neg == 512, "biased_walk polarity uses the 512-sample cap");
    int polarity_mismatches = 0;
    for (int i = 0; i < tlen; ++i) {
        if (pol[i] != -pol_neg[i]) ++polarity_mismatches;
    }
    auto events = dual_residual::detail::compute(pol, tlen, 0.f);
    auto events_neg = dual_residual::detail::compute(pol_neg, tlen_neg, 0.f);
    std::printf("  polarity mismatches under * -2.5: %d / %d\n", polarity_mismatches, tlen);
    std::printf("  n_events %d -> %d  even_mean %+.6f -> %+.6f  odd_mean %+.6f -> %+.6f\n",
                events.n_events, events_neg.n_events, events.even_mean, events_neg.even_mean,
                events.odd_mean, events_neg.odd_mean);
    expect(polarity_mismatches == 0, "per-step polarities flip exactly under * -2.5");
    expect(std::fabs(e0.classical - 0.7832f) < 1e-3f, "baseline classical is the legacy 0.7832 golden");
    expect(en.classical == e0.classical, "classical is unchanged by * -2.5 on this vector");
    expect(std::fabs(e0.sigma_delta - 0.1897f) < 1e-3f, "baseline sigma is the legacy 0.1897 golden");
    expect(en.sigma_delta == 0.f, "sigma_delta on this negated vector is 0, not -0.1897");
    expect(std::fabs(en.sigma_delta + e0.sigma_delta) > 0.1f,
           "this vector does not flip the sign of sigma_delta");
    expect(e0.confirmed && !en.confirmed, "confirmed goes from 1 to 0 on this negated vector");
    expect(events.n_events == 116 && events_neg.n_events == 75,
           "even-indexed event count goes from 116 to 75");
    expect(std::fabs(events.even_mean + 0.37931034f) < 1e-5f, "baseline even mean");
    expect(std::fabs(events.odd_mean + 0.5689655f) < 1e-5f, "baseline odd mean");
    expect(events_neg.even_mean == 1.f && events_neg.odd_mean == 1.f,
           "negated even and odd means are both 1");

    std::mt19937_64 rng(1);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> tie_free(256);
    for (double& v : tie_free) v = nd(rng);
    auto et = drs::evidence_1d(tie_free.data(), tie_free.size());
    for (double& v : tie_free) v = -v;
    auto etn = drs::evidence_1d(tie_free.data(), tie_free.size());
    std::printf("  tie-free gaussian  classical=%.6f sigma=%+.6f  negated classical=%.6f sigma=%+.6f\n",
                et.classical, et.sigma_delta, etn.classical, etn.sigma_delta);
    // Both sides are zero, so this draw does not test a sign flip of a nonzero sigma.
    expect(et.classical == 1.f && et.sigma_delta == 0.f && !et.confirmed,
           "this tie-free draw has classical 1, sigma 0, and is not confirmed");
    expect(etn.classical == 1.f && etn.sigma_delta == 0.f && !etn.confirmed,
           "negating this tie-free draw still has classical 1 and sigma 0");
}

int main() {
    const uint64_t seed = 20261203ull;
    drs::Config cfg;
    cfg.d_model = 8;
    cfg.n_tokens = 64;
    cfg.n_layers = 2;
    cfg.n_heads = 4;
    cfg.n_groups = 2;
    cfg.d_k = 4;
    cfg.d_v = 4;
    cfg.d_ff = 8;
    cfg.vocab = 12;
    cfg.eps = 1e-5;
    cfg.rope_base = 10000.0;

    std::printf("dual-residual-stream invariance\n");
    std::printf("seed %llu  depth %d  tokens %d  d %d  heads %d  groups %d  d_k %d  d_v %d  d_ff %d  eps %g\n",
                static_cast<unsigned long long>(seed), cfg.n_layers, cfg.n_tokens, cfg.d_model, cfg.n_heads,
                cfg.n_groups, cfg.d_k, cfg.d_v, cfg.d_ff, cfg.eps);
    std::printf("Gauge: arXiv:2612.02679 §3.4. Logits, untied L, eps>0, so (g5) and (g6) do not apply.\n");
    std::printf("lambda in the sweep is positive. A separate probe uses one negative SwiGLU scale.\n\n");

    polarity_scale_probe();
    std::printf("\n");

    std::mt19937_64 rng(seed);
    drs::Params params;
    params.cfg = cfg;
    drs::init_random(params, rng, 0.18);
    std::vector<double> Z;
    drs::init_tokens(cfg, rng, Z, 0.6);

    drs::Trace baseline;
    drs::forward(params, Z, baseline);
    drs::Trace again;
    drs::forward(params, Z, again);
    expect(drs::max_abs_diff(baseline.logits, again.logits) == 0.0, "forward is deterministic");

    drs::GaugeElement full = drs::identity_gauge(cfg);
    full.R = random_rotation(rng, cfg.d_model);
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int group = 0; group < cfg.n_groups; ++group) {
            full.A[static_cast<std::size_t>(layer)][static_cast<std::size_t>(group)] =
                random_torus(rng, cfg.d_k);
            full.B[static_cast<std::size_t>(layer)][static_cast<std::size_t>(group)] =
                random_gl(rng, cfg.d_v);
        }
        for (int j = 0; j < cfg.d_ff; ++j) {
            full.lambda[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)] =
                random_positive_lambda(rng);
        }
        full.head_perm[static_cast<std::size_t>(layer)] = within_group_head_swap(cfg);
        full.neuron_perm[static_cast<std::size_t>(layer)] = neuron_cycle(cfg.d_ff, layer);
    }

    expect(column_gram_error(full.R, cfg.d_model) < 1e-10, "R is orthogonal");
    expect(drs::determinant(full.R, cfg.d_model) > 0.5, "R is a rotation (det +1)");
    expect(frobenius_to_identity(full.R, cfg.d_model) > 1.0, "R is not near the identity");
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int group = 0; group < cfg.n_groups; ++group) {
            const auto& A = full.A[static_cast<std::size_t>(layer)][static_cast<std::size_t>(group)];
            const auto& B = full.B[static_cast<std::size_t>(layer)][static_cast<std::size_t>(group)];
            std::vector<double> Ainv, Binv, IA, IB;
            expect(drs::invert(A, cfg.d_k, Ainv), "A invertible");
            expect(drs::invert(B, cfg.d_v, Binv), "B invertible");
            IA.assign(static_cast<std::size_t>(cfg.d_k * cfg.d_k), 0.0);
            IB.assign(static_cast<std::size_t>(cfg.d_v * cfg.d_v), 0.0);
            drs::matmul(A.data(), Ainv.data(), IA.data(), cfg.d_k, cfg.d_k, cfg.d_k);
            drs::matmul(B.data(), Binv.data(), IB.data(), cfg.d_v, cfg.d_v, cfg.d_v);
            expect(frobenius_to_identity(IA, cfg.d_k) < 1e-9, "A Ainv = I");
            expect(frobenius_to_identity(IB, cfg.d_v) < 1e-9, "B Binv = I");
            expect(frobenius_to_identity(A, cfg.d_k) > 0.2, "A is not the identity");
            expect(frobenius_to_identity(B, cfg.d_v) > 0.2, "B is not the identity");
        }
        for (int h = 0; h < cfg.n_heads; ++h) {
            int nh = full.head_perm[static_cast<std::size_t>(layer)][static_cast<std::size_t>(h)];
            expect(h / drs::heads_per_group(cfg) == nh / drs::heads_per_group(cfg),
                   "head permutation stays inside the key-value group");
        }
    }

    const char* factor_name[F_COUNT] = {"R", "A", "B", "lambda", "head_pi", "neuron_pi", "all"};
    std::vector<drs::GaugeElement> factors(F_COUNT, drs::identity_gauge(cfg));
    factors[F_R].R = full.R;
    factors[F_A].A = full.A;
    factors[F_B].B = full.B;
    factors[F_LAM].lambda = full.lambda;
    factors[F_HP].head_perm = full.head_perm;
    factors[F_NP].neuron_perm = full.neuron_perm;
    factors[F_ALL] = full;

    const double law_tol = 1e-6;
    std::vector<drs::Trace> traces(F_COUNT);
    double law_stream[F_COUNT], law_head[F_COUNT], law_neuron[F_COUNT], law_hn[F_COUNT], law_nn[F_COUNT],
        law_logit[F_COUNT];
    for (int f = 0; f < F_COUNT; ++f) {
        drs::Params transformed;
        drs::apply_gauge(factors[static_cast<std::size_t>(f)], params, transformed);
        drs::forward(transformed, Z, traces[static_cast<std::size_t>(f)]);
        law_stream[f] = stream_law(baseline, traces[static_cast<std::size_t>(f)],
                                   factors[static_cast<std::size_t>(f)], cfg);
        law_head[f] = head_value_law(baseline, traces[static_cast<std::size_t>(f)],
                                     factors[static_cast<std::size_t>(f)], cfg);
        law_neuron[f] = neuron_hidden_law(baseline, traces[static_cast<std::size_t>(f)],
                                          factors[static_cast<std::size_t>(f)], cfg);
        law_hn[f] = head_norm_law(baseline, traces[static_cast<std::size_t>(f)],
                                  factors[static_cast<std::size_t>(f)], cfg);
        law_nn[f] = neuron_norm_law(baseline, traces[static_cast<std::size_t>(f)],
                                    factors[static_cast<std::size_t>(f)], cfg);
        law_logit[f] = drs::max_abs_diff(baseline.logits, traces[static_cast<std::size_t>(f)].logits);
        expect(law_stream[f] < law_tol, std::string("stream law ") + factor_name[f]);
        expect(law_head[f] < law_tol, std::string("head value law ") + factor_name[f]);
        expect(law_neuron[f] < law_tol, std::string("neuron hidden law ") + factor_name[f]);
        expect(law_hn[f] < law_tol, std::string("head contrib-norm law ") + factor_name[f]);
        expect(law_nn[f] < law_tol, std::string("neuron contrib-norm law ") + factor_name[f]);
        expect(law_logit[f] < law_tol, std::string("logits invariant under ") + factor_name[f]);
    }

    const drs::Channel channels[] = {
        drs::Channel::ResidualRaw,        drs::Channel::ResidualNorm,
        drs::Channel::ResidualConsecutiveInner, drs::Channel::HeadRaw,
        drs::Channel::HeadContribNorm,    drs::Channel::NeuronRaw,
        drs::Channel::NeuronContribNorm};
    const int nch = 7;

    std::vector<std::vector<drs::MeasuredSeries>> base_m(nch);
    for (int c = 0; c < nch; ++c) base_m[static_cast<std::size_t>(c)] = drs::measure_channel(channels[c], baseline, cfg);

    // Exact real series have no consecutive ties, so the primitive is degenerate:
    // classical = 1 and sigma_delta = 0 on every series. Record that, then run
    // the same primitive on a frozen absolute grid so ties exist.
    for (int c = 0; c < nch; ++c) {
        for (const auto& s : base_m[static_cast<std::size_t>(c)]) {
            expect(s.evidence.classical == 1.f && s.evidence.sigma_delta == 0.f && !s.evidence.confirmed,
                   std::string("exact ") + drs::channel_name(channels[c]) +
                       " is tie-free, so classical=1 and sigma=0");
        }
    }

    double step[7];
    for (int c = 0; c < nch; ++c) {
        double mx = series_scale(just_series(base_m[static_cast<std::size_t>(c)]));
        step[c] = mx / 3.5;
        for (int attempt = 0; attempt < 6; ++attempt) {
            double margin = 1.0;
            for (const auto& s : base_m[static_cast<std::size_t>(c)]) {
                for (double x : s.series.values) {
                    double y = x / step[c];
                    double dist = std::fabs(y - std::round(y));
                    margin = std::min(margin, 0.5 - dist);
                }
            }
            if (margin * step[c] > 1e-3) break;
            step[c] *= 1.09;
        }
    }

    double sdiff[7][F_COUNT];
    EvDiff ediff[7][F_COUNT];
    EvDiff mdiff[7][F_COUNT];
    std::vector<std::vector<drs::MeasuredSeries>> base_q(nch);
    for (int c = 0; c < nch; ++c) {
        base_q[static_cast<std::size_t>(c)] =
            drs::measure_channel(channels[c], baseline, cfg, step[c]);
        for (int f = 0; f < F_COUNT; ++f) {
            auto real = drs::measure_channel(channels[c], traces[static_cast<std::size_t>(f)], cfg);
            sdiff[c][f] = series_diff(just_series(base_m[static_cast<std::size_t>(c)]), just_series(real));
            auto quant = drs::measure_channel(channels[c], traces[static_cast<std::size_t>(f)], cfg, step[c]);
            ediff[c][f] = diff_indexed(base_q[static_cast<std::size_t>(c)], quant);
            mdiff[c][f] = diff_multiset(base_q[static_cast<std::size_t>(c)], quant);
        }
    }

    const double series_tol = 1e-5;
    const double ev_tol = 1e-5;
    auto evidence_same = [&](const EvDiff& d) {
        return d.classical < ev_tol && d.sigma < ev_tol && d.confirmed == 0 && d.talent == 0;
    };
    for (int c = 0; c < nch; ++c) {
        double scale = series_scale(just_series(base_m[static_cast<std::size_t>(c)]));
        expect(scale > 1e-6, std::string(drs::channel_name(channels[c])) + " baseline is nontrivial");
        expect(step[c] > 0.0, "quantization step is positive");
        for (int f = 0; f < F_COUNT; ++f) {
            std::string tag = std::string(drs::channel_name(channels[c])) + " / " + factor_name[f];
            if (series_invariant_indexed(channels[c], f)) {
                expect(sdiff[c][f] < series_tol, tag + " series indexed invariant");
                // The frozen grid is much coarser than the gauge residual, so the
                // integer series, and therefore the primitive, match.
                expect(evidence_same(ediff[c][f]), tag + " quantized evidence indexed invariant");
            }
            if (series_must_move(channels[c], f)) {
                expect(sdiff[c][f] > std::max(1e-3, 0.02 * scale), tag + " series indexed moves");
            }
        }
        // Pure relabeling: the multiset of quantized series is the same.
        if (channels[c] == drs::Channel::HeadRaw || channels[c] == drs::Channel::HeadContribNorm) {
            expect(evidence_same(mdiff[c][F_HP]),
                   std::string(drs::channel_name(channels[c])) + " head permutation preserves the evidence multiset");
        }
        if (channels[c] == drs::Channel::NeuronRaw || channels[c] == drs::Channel::NeuronContribNorm) {
            expect(evidence_same(mdiff[c][F_NP]),
                   std::string(drs::channel_name(channels[c])) +
                       " neuron permutation preserves the evidence multiset");
        }
    }

    std::printf("Transformation-law residuals (max abs). These are asserted < %.0e.\n", law_tol);
    std::printf("| law |");
    for (int f = 0; f < F_COUNT; ++f) std::printf(" %s |", factor_name[f]);
    std::printf("\n|---|");
    for (int f = 0; f < F_COUNT; ++f) std::printf("---:|");
    std::printf("\n");
    auto print_law_row = [&](const char* name, const double* row) {
        std::printf("| %s |", name);
        for (int f = 0; f < F_COUNT; ++f) {
            char buf[32];
            fmt_num(row[f], buf, sizeof(buf));
            std::printf(" %s |", buf);
        }
        std::printf("\n");
    };
    print_law_row("logits", law_logit);
    print_law_row("stream vs R·stream", law_stream);
    print_law_row("head value vs B and head_pi", law_head);
    print_law_row("neuron hidden vs lambda and neuron_pi", law_neuron);
    print_law_row("head contrib norm vs head_pi", law_hn);
    print_law_row("neuron contrib norm vs neuron_pi", law_nn);

    std::printf("\nIndexed activation deviation (max abs). This is the gauge action on the channels.\n");
    std::printf("| channel |");
    for (int f = 0; f < F_COUNT; ++f) std::printf(" %s |", factor_name[f]);
    std::printf("\n|---|");
    for (int f = 0; f < F_COUNT; ++f) std::printf("---:|");
    std::printf("\n");
    for (int c = 0; c < nch; ++c) {
        std::printf("| %s |", drs::channel_name(channels[c]));
        for (int f = 0; f < F_COUNT; ++f) {
            char buf[32];
            fmt_num(sdiff[c][f], buf, sizeof(buf));
            std::printf(" %s |", buf);
        }
        std::printf("\n");
    }

    std::printf("\nExact real series are tie-free, so classical=1, sigma_delta=0, confirmed=0 on every series.\n");
    std::printf("Evidence below is the same primitive on q = round(x / step), step frozen from the baseline max/3.5.\n");
    std::printf("steps:");
    for (int c = 0; c < nch; ++c) std::printf(" %s=%.4f", drs::channel_name(channels[c]), step[c]);
    std::printf("\n");
    std::printf("Indexed max |Δ classical| / |Δ sigma| / confirmed mismatches / talent mismatches.\n");
    std::printf("| channel |");
    for (int f = 0; f < F_COUNT; ++f) std::printf(" %s |", factor_name[f]);
    std::printf("\n|---|");
    for (int f = 0; f < F_COUNT; ++f) std::printf("---|");
    std::printf("\n");
    for (int c = 0; c < nch; ++c) {
        std::printf("| %s |", drs::channel_name(channels[c]));
        for (int f = 0; f < F_COUNT; ++f) {
            char bc[32], bs[32];
            fmt_num(ediff[c][f].classical, bc, sizeof(bc));
            fmt_num(ediff[c][f].sigma, bs, sizeof(bs));
            std::printf(" %s / %s / %d / %d |", bc, bs, ediff[c][f].confirmed, ediff[c][f].talent);
        }
        std::printf("\n");
    }

    std::printf("\nQuantized evidence multiset, same four fields after sorting series by their evidence.\n");
    std::printf("| channel |");
    for (int f = 0; f < F_COUNT; ++f) std::printf(" %s |", factor_name[f]);
    std::printf("\n|---|");
    for (int f = 0; f < F_COUNT; ++f) std::printf("---|");
    std::printf("\n");
    for (int c = 0; c < nch; ++c) {
        std::printf("| %s |", drs::channel_name(channels[c]));
        for (int f = 0; f < F_COUNT; ++f) {
            char bc[32], bs[32];
            fmt_num(mdiff[c][f].classical, bc, sizeof(bc));
            fmt_num(mdiff[c][f].sigma, bs, sizeof(bs));
            std::printf(" %s / %s / %d / %d |", bc, bs, mdiff[c][f].confirmed, mdiff[c][f].talent);
        }
        std::printf("\n");
    }

    std::printf("\nVerdict from the indexed activation and the indexed quantized evidence.\n");
    std::printf("inv: activation and evidence match. scale-blind: activation moves, quantized evidence matches.\n");
    std::printf("perm: indexed activation moves and indexed evidence moves, but the evidence multiset matches.\n");
    std::printf("break: quantized evidence changes even as a multiset.\n");
    std::printf("| channel |");
    for (int f = 0; f < F_COUNT; ++f) std::printf(" %s |", factor_name[f]);
    std::printf("\n|---|");
    for (int f = 0; f < F_COUNT; ++f) std::printf("---|");
    std::printf("\n");
    for (int c = 0; c < nch; ++c) {
        std::printf("| %s |", drs::channel_name(channels[c]));
        for (int f = 0; f < F_COUNT; ++f) {
            bool series_same = sdiff[c][f] < series_tol;
            bool ev_same = ediff[c][f].classical < ev_tol && ediff[c][f].sigma < ev_tol &&
                           ediff[c][f].confirmed == 0 && ediff[c][f].talent == 0;
            bool multi_same = mdiff[c][f].classical < ev_tol && mdiff[c][f].sigma < ev_tol &&
                              mdiff[c][f].confirmed == 0 && mdiff[c][f].talent == 0;
            const char* verdict = "break";
            if (series_same && ev_same) verdict = "inv";
            else if (!series_same && ev_same) verdict = "scale-blind";
            else if (!series_same && !ev_same && multi_same) verdict = "perm";
            std::printf(" %s |", verdict);
        }
        std::printf("\n");
    }

    // Negative SwiGLU scale on one neuron. Paper (g2) allows lambda in R^x.
    {
        drs::GaugeElement neg = drs::identity_gauge(cfg);
        neg.lambda[0][0] = -1.7;
        drs::Params transformed;
        drs::apply_gauge(neg, params, transformed);
        drs::Trace tr;
        drs::forward(transformed, Z, tr);
        double logit_err = drs::max_abs_diff(baseline.logits, tr.logits);
        double hid_err = neuron_hidden_law(baseline, tr, neg, cfg);
        double norm_err = neuron_norm_law(baseline, tr, neg, cfg);
        double stream_err = stream_law(baseline, tr, neg, cfg);
        auto base_n = drs::measure_channel(drs::Channel::NeuronRaw, baseline, cfg);
        auto got_n = drs::measure_channel(drs::Channel::NeuronRaw, tr, cfg);
        expect(logit_err < law_tol, "negative lambda leaves logits invariant");
        expect(hid_err < law_tol, "negative lambda scales that neuron's hidden by -1.7");
        expect(norm_err < law_tol, "negative lambda leaves contribution norms invariant");
        expect(stream_err < law_tol, "negative lambda leaves the stream invariant");
        bool found = false;
        for (std::size_t i = 0; i < base_n.size(); ++i) {
            if (base_n[i].series.layer == 0 && base_n[i].series.slot == 0) {
                found = true;
                // No consecutive ties, so the exact primitive stays degenerate on both sides.
                expect(base_n[i].evidence.classical == 1.f && got_n[i].evidence.classical == 1.f,
                       "negative lambda keeps classical at 1 on a tie-free hidden");
                expect(base_n[i].evidence.sigma_delta == 0.f && got_n[i].evidence.sigma_delta == 0.f,
                       "negative lambda keeps sigma at 0 on a tie-free hidden");
                std::printf("\nNegative lambda=-1.7 on layer 0 neuron 0: logit |Δ|=%.3e hidden-law=%.3e\n",
                            logit_err, hid_err);
                std::printf("  exact hidden evidence classical %.6f -> %.6f  sigma %+.6f -> %+.6f\n",
                            base_n[i].evidence.classical, got_n[i].evidence.classical,
                            base_n[i].evidence.sigma_delta, got_n[i].evidence.sigma_delta);
                double neuron_step = 0.0;
                for (int c = 0; c < nch; ++c) {
                    if (channels[c] == drs::Channel::NeuronRaw) neuron_step = step[c];
                }
                auto bq = drs::measure_channel(drs::Channel::NeuronRaw, baseline, cfg, neuron_step);
                auto gq = drs::measure_channel(drs::Channel::NeuronRaw, tr, cfg, neuron_step);
                std::printf("  quantized hidden evidence classical %.6f -> %.6f  sigma %+.6f -> %+.6f  talent %s -> %s\n",
                            bq[i].evidence.classical, gq[i].evidence.classical, bq[i].evidence.sigma_delta,
                            gq[i].evidence.sigma_delta, talent_name(bq[i].evidence.suggested),
                            talent_name(gq[i].evidence.suggested));
            }
        }
        expect(found, "found the scaled neuron series");
    }

    // (g3) key-value group swap moves K and P with the heads. Logits stay.
    {
        drs::Params swapped = params;
        for (int layer = 0; layer < cfg.n_layers; ++layer) {
            drs::swap_kv_groups(swapped.layers[static_cast<std::size_t>(layer)], cfg, 0, 1);
        }
        drs::Trace tr;
        drs::forward(swapped, Z, tr);
        double logit_err = drs::max_abs_diff(baseline.logits, tr.logits);
        expect(logit_err < law_tol, "KV-group swap leaves logits invariant");
        const int hpg = drs::heads_per_group(cfg);
        const int n = cfg.n_tokens;
        const int dv = cfg.d_v;
        double moved = 0.0;
        double aligned = 0.0;
        for (int layer = 0; layer < cfg.n_layers; ++layer) {
            for (int h = 0; h < cfg.n_heads; ++h) {
                int nh = (h + hpg) % cfg.n_heads;
                for (int t = 0; t < n; ++t) {
                    const double* src = baseline.head_value[static_cast<std::size_t>(layer)].data() +
                                        static_cast<std::size_t>((h * n + t) * dv);
                    const double* dst = tr.head_value[static_cast<std::size_t>(layer)].data() +
                                        static_cast<std::size_t>((nh * n + t) * dv);
                    const double* same = tr.head_value[static_cast<std::size_t>(layer)].data() +
                                         static_cast<std::size_t>((h * n + t) * dv);
                    aligned = std::max(aligned, drs::max_abs_diff(src, dst, static_cast<std::size_t>(dv)));
                    moved = std::max(moved, drs::max_abs_diff(src, same, static_cast<std::size_t>(dv)));
                }
            }
        }
        expect(aligned < law_tol, "KV-group swap permutes head value outputs with the groups");
        expect(moved > 1e-3, "KV-group swap changes indexed head outputs");
        std::printf("KV-group swap (in G): logit |Δ|=%.3e  aligned head |Δ|=%.3e  indexed head |Δ|=%.3f\n",
                    logit_err, aligned, moved);
    }

    // A head swap across groups that does not move K and P is not in G.
    {
        drs::Params bad = params;
        const int d = cfg.d_model;
        const int qstride = d * cfg.d_k;
        const int ostride = d * cfg.d_v;
        for (int layer = 0; layer < cfg.n_layers; ++layer) {
            auto& Lw = bad.layers[static_cast<std::size_t>(layer)];
            int h0 = 0;
            int h1 = drs::heads_per_group(cfg);  // first head of the next group
            for (int k = 0; k < qstride; ++k) {
                std::swap(Lw.Q[static_cast<std::size_t>(h0 * qstride + k)],
                          Lw.Q[static_cast<std::size_t>(h1 * qstride + k)]);
            }
            for (int k = 0; k < ostride; ++k) {
                std::swap(Lw.O[static_cast<std::size_t>(h0 * ostride + k)],
                          Lw.O[static_cast<std::size_t>(h1 * ostride + k)]);
            }
        }
        drs::Trace tr;
        drs::forward(bad, Z, tr);
        double logit_err = drs::max_abs_diff(baseline.logits, tr.logits);
        expect(logit_err > 1e-3, "cross-group head swap without K,P is outside G and moves logits");
        std::printf("Cross-group head swap without K,P (not in G): logit |Δ|=%.6f\n", logit_err);
    }

    if (fails) {
        std::printf("\n%d FAIL(s) in invariance suite\n", fails);
        return 1;
    }
    std::printf("\nALL GREEN (test_invariance)\n");
    return 0;
}
