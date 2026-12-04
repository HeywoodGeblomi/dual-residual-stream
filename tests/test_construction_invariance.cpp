// Exact-arithmetic invariance of evidence statistics (audit item 6).
//
// The statistic is a function of one ordered series. On integer channels and
// gauge elements whose products are exact (monomial orthogonal matrices,
// dyadic scales), an invariant channel is bitwise unchanged, and so is
// classical / sigma_delta / confirmed / talent. A one-ulp tie break is not.
// This file does not rerun the empirical gauge sweep and does not vary the
// quantization grid. Item 4 is resolved separately.
//
// Compile:
//   g++ -std=c++17 -O2 -Iinclude -Ilegacy tests/test_construction_invariance.cpp -o test_construction_invariance
#include "drs/channel.hpp"
#include "drs/gauge.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;

static void expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::printf("FAIL %s\n", msg.c_str());
        ++fails;
    }
}

static bool evidence_eq(const dual_residual::Evidence& a, const dual_residual::Evidence& b) {
    return a.classical == b.classical && a.sigma_delta == b.sigma_delta && a.confirmed == b.confirmed &&
           a.suggested == b.suggested;
}

static bool values_eq(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!(a[i] == b[i])) return false;
    }
    return true;
}

static const drs::MeasuredSeries* find_series(const std::vector<drs::MeasuredSeries>& all, int slot, int coord) {
    for (const auto& m : all) {
        if (m.series.slot == slot && m.series.coord == coord) return &m;
    }
    return nullptr;
}

static void expect_series_ev(const std::string& msg, const drs::MeasuredSeries& a, const drs::MeasuredSeries& b) {
    expect(values_eq(a.series.values, b.series.values), msg + " series bits");
    expect(evidence_eq(a.evidence, b.evidence), msg + " evidence bits");
}

static void expect_scaled(const std::string& msg, const drs::MeasuredSeries& base, const drs::MeasuredSeries& got,
                          double scale) {
    expect(base.series.values.size() == got.series.values.size(), msg + " length");
    bool changed = false;
    for (std::size_t t = 0; t < base.series.values.size(); ++t) {
        const double scaled = scale * base.series.values[t];
        expect(got.series.values[t] == scaled, msg + " sample is the exact scale");
        if (!(got.series.values[t] == base.series.values[t])) changed = true;
    }
    expect(changed, msg + " series is not the unscaled series");
    expect(evidence_eq(base.evidence, got.evidence), msg + " evidence matches by exact positive scale");
}

static std::vector<double> one_hot(const drs::Config& c) {
    std::vector<double> Z(static_cast<std::size_t>(c.n_tokens * c.vocab), 0.0);
    for (int t = 0; t < c.n_tokens; ++t) {
        Z[static_cast<std::size_t>(t * c.vocab + t)] = 1.0;
    }
    return Z;
}

static void allocate_zero(drs::Params& p) {
    const drs::Config& c = p.cfg;
    drs::validate(c);
    drs::fill_rope_frequencies(p);
    for (double& w : p.omega) w = 0.0;
    p.E.assign(static_cast<std::size_t>(c.d_model * c.vocab), 0.0);
    p.L.assign(static_cast<std::size_t>(c.vocab * c.d_model), 0.0);
    for (int v = 0; v < c.vocab; ++v) {
        p.L[static_cast<std::size_t>(v * c.d_model)] = 1.0;
    }
    p.layers.assign(static_cast<std::size_t>(c.n_layers), drs::LayerWeights{});
    for (drs::LayerWeights& Lw : p.layers) {
        Lw.Q.assign(static_cast<std::size_t>(c.n_heads * c.d_model * c.d_k), 0.0);
        Lw.K.assign(static_cast<std::size_t>(c.n_groups * c.d_model * c.d_k), 0.0);
        Lw.O.assign(static_cast<std::size_t>(c.n_heads * c.d_model * c.d_v), 0.0);
        Lw.P.assign(static_cast<std::size_t>(c.n_groups * c.d_v * c.d_model), 0.0);
        Lw.gate.assign(static_cast<std::size_t>(c.d_ff * c.d_model), 0.0);
        Lw.ell.assign(static_cast<std::size_t>(c.d_ff * c.d_model), 0.0);
        Lw.cdir.assign(static_cast<std::size_t>(c.d_ff * c.d_model), 0.0);
    }
}

static void set_column(drs::Params& p, int token, const std::vector<double>& col) {
    const int V = p.cfg.vocab;
    for (int i = 0; i < p.cfg.d_model; ++i) {
        p.E[static_cast<std::size_t>(i * V + token)] = col[static_cast<std::size_t>(i)];
    }
}

static drs::Config axis_config() {
    drs::Config c;
    c.d_model = 2;
    c.n_tokens = 6;
    c.n_layers = 1;
    c.n_heads = 2;
    c.n_groups = 1;
    c.d_k = 2;
    c.d_v = 2;
    c.d_ff = 2;
    c.vocab = 6;
    c.eps = 2.0;
    c.rope_base = 10000.0;
    return c;
}

static drs::Params axis_model() {
    drs::Params p;
    p.cfg = axis_config();
    allocate_zero(p);
    const double cols[6][2] = {{3, 0}, {7, 0}, {7, 0}, {8, 0}, {1, 0}, {2, 0}};
    for (int t = 0; t < 6; ++t) set_column(p, t, {cols[t][0], cols[t][1]});
    return p;
}

static drs::Config chain_config() {
    drs::Config c = axis_config();
    c.d_model = 6;
    c.n_tokens = 7;
    c.vocab = 7;
    return c;
}

// Consecutive dots are 3,7,7,8,1,2. Those integers are the inner-product series.
static drs::Params chain_model() {
    drs::Params p;
    p.cfg = chain_config();
    allocate_zero(p);
    const double cols[7][6] = {
        {3, 0, 0, 0, 0, 0}, {1, 7, 0, 0, 0, 0}, {0, 1, 7, 0, 0, 0}, {0, 0, 1, 8, 0, 0},
        {0, 0, 0, 1, 1, 0}, {0, 0, 0, 0, 1, 2}, {0, 0, 0, 0, 0, 1},
    };
    for (int t = 0; t < 7; ++t) {
        set_column(p, t, std::vector<double>(cols[t], cols[t] + 6));
    }
    return p;
}

static drs::Params block_model() {
    drs::Params p;
    p.cfg = axis_config();
    p.cfg.n_tokens = 8;
    p.cfg.vocab = 8;
    allocate_zero(p);
    const double cols[8][2] = {{2, 0}, {2, 0}, {0, 4}, {0, 2}, {4, 0}, {4, 0}, {0, 6}, {2, 0}};
    for (int t = 0; t < 8; ++t) set_column(p, t, {cols[t][0], cols[t][1]});
    drs::LayerWeights& Lw = p.layers[0];
    for (int h = 0; h < 2; ++h) {
        for (int i = 0; i < 2; ++i) {
            Lw.Q[static_cast<std::size_t>((h * 2 + i) * 2 + i)] = 1.0;
        }
    }
    Lw.K[0] = 1.0;
    Lw.K[3] = 1.0;
    Lw.P[0] = 1.0;
    Lw.O[0] = 2.0;
    Lw.O[static_cast<std::size_t>(1 * 2 * 2 + 1 * 2 + 1)] = 4.0;
    Lw.gate[0] = 2.0;
    Lw.ell[0] = 2.0;
    Lw.cdir[0] = 4.0;
    Lw.gate[3] = 2.0;
    Lw.ell[3] = 4.0;
    Lw.cdir[3] = 2.0;
    return p;
}

static std::vector<double> transposition(int d, int i, int j) {
    std::vector<double> R(static_cast<std::size_t>(d * d), 0.0);
    for (int k = 0; k < d; ++k) R[static_cast<std::size_t>(k * d + k)] = 1.0;
    R[static_cast<std::size_t>(i * d + i)] = 0.0;
    R[static_cast<std::size_t>(j * d + j)] = 0.0;
    R[static_cast<std::size_t>(i * d + j)] = 1.0;
    R[static_cast<std::size_t>(j * d + i)] = 1.0;
    return R;
}

static drs::Trace gauged(const drs::Params& base, const std::vector<double>& Z, const drs::GaugeElement& g) {
    drs::Params out;
    drs::apply_gauge(g, base, out);
    drs::Trace tr;
    drs::forward(out, Z, tr);
    return tr;
}

static double orth_err(const std::vector<double>& R, int d) {
    double m = 0.0;
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            double s = 0.0;
            for (int r = 0; r < d; ++r) {
                s += R[static_cast<std::size_t>(r * d + i)] * R[static_cast<std::size_t>(r * d + j)];
            }
            m = std::max(m, std::fabs(s - (i == j ? 1.0 : 0.0)));
        }
    }
    return m;
}

static bool monomial_pm1(const std::vector<double>& R) {
    for (double x : R) {
        if (!(x == -1.0 || x == 0.0 || x == 1.0)) return false;
    }
    return true;
}

static void expect_witness(const dual_residual::Evidence& e, const std::string& msg) {
    expect(e.classical != 0.f && e.classical != 1.f, msg + " classical is not the empty or tie-free value");
    expect(e.sigma_delta != 0.f, msg + " sigma_delta is not the tie-free zero");
    expect(e.confirmed, msg + " confirmed");
    expect(e.suggested == dual_residual::Talent::T2, msg + " talent T2");
}

static void expect_invariant_pair(const std::string& name, const drs::Trace& base, const drs::Trace& got,
                                  const drs::Config& cfg, drs::Channel ch) {
    const auto a = drs::measure_channel(ch, base, cfg);
    const auto b = drs::measure_channel(ch, got, cfg);
    expect(a.size() == b.size(), name + " series count");
    for (std::size_t i = 0; i < a.size(); ++i) {
        expect_series_ev(name + " [" + std::to_string(i) + "]", a[i], b[i]);
    }
}

int main() {
    const double witness[6] = {3, 7, 7, 8, 1, 2};
    const double witness_inner_axis[5] = {21, 49, 56, 8, 2};

    // --- Fixture 1: token norms carry a nontrivial statistic. ---
    {
        const drs::Params base = axis_model();
        const auto Z = one_hot(base.cfg);
        drs::Trace tr0;
        drs::forward(base, Z, tr0);
        const auto raw0 = drs::measure_channel(drs::Channel::ResidualRaw, tr0, base.cfg);
        const auto n0 = drs::measure_channel(drs::Channel::ResidualNorm, tr0, base.cfg);
        const auto g0 = drs::measure_channel(drs::Channel::ResidualConsecutiveInner, tr0, base.cfg);
        expect(n0.size() == 1 && g0.size() == 1, "axis fixture has one norm series and one inner series");
        const drs::MeasuredSeries* coord0 = find_series(raw0, 0, -1);
        const drs::MeasuredSeries* coord1 = find_series(raw0, 1, -1);
        expect(coord0 != nullptr && coord1 != nullptr, "axis raw coordinates exist");
        if (coord0 != nullptr && coord1 != nullptr && n0.size() == 1 && g0.size() == 1) {
            expect(values_eq(coord0->series.values, std::vector<double>(witness, witness + 6)),
                   "residual coordinate 0 is the integer witness");
            expect(values_eq(n0[0].series.values, std::vector<double>(witness, witness + 6)),
                   "token-norm series equals the witness");
            expect(values_eq(g0[0].series.values, std::vector<double>(witness_inner_axis, witness_inner_axis + 5)),
                   "axis inner products are the integer dots");
            bool coord1_zero = true;
            for (double v : coord1->series.values) coord1_zero = coord1_zero && v == 0.0;
            expect(coord1_zero, "coordinate 1 is identically zero");
            expect_witness(n0[0].evidence, "norm witness");
            expect(g0[0].evidence.classical == 1.f && g0[0].evidence.sigma_delta == 0.f && !g0[0].evidence.confirmed,
                   "axis inner series is tie-free, so its evidence is the degeneracy");
            std::printf("norm witness classical=%.9g sigma_delta=%.9g confirmed=%d talent=%d\n",
                        n0[0].evidence.classical, n0[0].evidence.sigma_delta, n0[0].evidence.confirmed ? 1 : 0,
                        static_cast<int>(n0[0].evidence.suggested));

            drs::GaugeElement minus = drs::identity_gauge(base.cfg);
            minus.R = drs::minus_identity(base.cfg.d_model);
            drs::GaugeElement swap = drs::identity_gauge(base.cfg);
            swap.R = transposition(base.cfg.d_model, 0, 1);
            expect(drs::determinant(minus.R, 2) > 0.5, "det(-I) = +1 at d=2");
            expect(drs::determinant(swap.R, 2) < -0.5, "coordinate transposition has det -1");

            const drs::Trace tr_minus = gauged(base, Z, minus);
            const drs::Trace tr_swap = gauged(base, Z, swap);
            expect(drs::max_abs_diff(tr0.logits, tr_minus.logits) == 0.0, "-I logits bitwise");
            expect(drs::max_abs_diff(tr0.logits, tr_swap.logits) == 0.0, "transposition logits bitwise");
            expect_invariant_pair("axis -I norm", tr0, tr_minus, base.cfg, drs::Channel::ResidualNorm);
            expect_invariant_pair("axis -I inner", tr0, tr_minus, base.cfg, drs::Channel::ResidualConsecutiveInner);
            expect_invariant_pair("axis swap norm", tr0, tr_swap, base.cfg, drs::Channel::ResidualNorm);
            expect_invariant_pair("axis swap inner", tr0, tr_swap, base.cfg, drs::Channel::ResidualConsecutiveInner);

            const auto raw_m = drs::measure_channel(drs::Channel::ResidualRaw, tr_minus, base.cfg);
            const drs::MeasuredSeries* neg0 = find_series(raw_m, 0, -1);
            expect(neg0 != nullptr, "-I raw coordinate 0 exists");
            if (neg0 != nullptr) {
                bool negated = neg0->series.values.size() == coord0->series.values.size();
                for (std::size_t t = 0; negated && t < neg0->series.values.size(); ++t) {
                    negated = neg0->series.values[t] == -coord0->series.values[t];
                }
                expect(negated, "-I negates raw coordinate 0 exactly");
                expect(neg0->evidence.classical == coord0->evidence.classical,
                       "-I preserves classical of the negated raw series");
                expect(neg0->evidence.sigma_delta != coord0->evidence.sigma_delta,
                       "-I changes sigma_delta of the raw series");
                expect(neg0->evidence.confirmed != coord0->evidence.confirmed,
                       "-I changes confirmed of the raw series");
                expect(n0[0].evidence.sigma_delta ==
                           drs::measure_channel(drs::Channel::ResidualNorm, tr_minus, base.cfg)[0].evidence.sigma_delta,
                       "norm sigma_delta is unchanged by the same -I");
            }

            const auto raw_s = drs::measure_channel(drs::Channel::ResidualRaw, tr_swap, base.cfg);
            const drs::MeasuredSeries* sw0 = find_series(raw_s, 0, -1);
            const drs::MeasuredSeries* sw1 = find_series(raw_s, 1, -1);
            expect(sw0 != nullptr && sw1 != nullptr, "swapped raw coordinates exist");
            if (sw0 != nullptr && sw1 != nullptr) {
                expect(values_eq(sw0->series.values, coord1->series.values),
                       "transposition moves coordinate 1 into slot 0");
                expect(values_eq(sw1->series.values, coord0->series.values),
                       "transposition moves coordinate 0 into slot 1");
                expect(!evidence_eq(sw0->evidence, coord0->evidence),
                       "indexed raw evidence changes under the transposition");
                expect(evidence_eq(sw1->evidence, coord0->evidence),
                       "raw evidence is restored by the inverse coordinate relabeling");
            }
        }
    }

    // --- Fixture 2: consecutive inner products carry the same witness. ---
    {
        const drs::Params base = chain_model();
        const auto Z = one_hot(base.cfg);
        drs::Trace tr0;
        drs::forward(base, Z, tr0);
        const auto g0 = drs::measure_channel(drs::Channel::ResidualConsecutiveInner, tr0, base.cfg);
        expect(g0.size() == 1, "chain fixture has one inner series");
        if (g0.size() == 1) {
            expect(values_eq(g0[0].series.values, std::vector<double>(witness, witness + 6)),
                   "consecutive inner products equal the integer witness");
            expect_witness(g0[0].evidence, "inner witness");
            std::printf("inner witness classical=%.9g sigma_delta=%.9g confirmed=%d talent=%d\n",
                        g0[0].evidence.classical, g0[0].evidence.sigma_delta, g0[0].evidence.confirmed ? 1 : 0,
                        static_cast<int>(g0[0].evidence.suggested));
        }
        drs::GaugeElement minus = drs::identity_gauge(base.cfg);
        minus.R = drs::minus_identity(base.cfg.d_model);
        drs::GaugeElement swap = drs::identity_gauge(base.cfg);
        swap.R = transposition(base.cfg.d_model, 0, 1);
        expect(drs::determinant(swap.R, base.cfg.d_model) < -0.5, "chain transposition has det -1");
        const drs::Trace tr_minus = gauged(base, Z, minus);
        const drs::Trace tr_swap = gauged(base, Z, swap);
        expect(drs::max_abs_diff(tr0.logits, tr_minus.logits) == 0.0, "chain -I logits bitwise");
        expect(drs::max_abs_diff(tr0.logits, tr_swap.logits) == 0.0, "chain transposition logits bitwise");
        expect_invariant_pair("chain -I inner", tr0, tr_minus, base.cfg, drs::Channel::ResidualConsecutiveInner);
        expect_invariant_pair("chain -I norm", tr0, tr_minus, base.cfg, drs::Channel::ResidualNorm);
        expect_invariant_pair("chain swap inner", tr0, tr_swap, base.cfg, drs::Channel::ResidualConsecutiveInner);
        expect_invariant_pair("chain swap norm", tr0, tr_swap, base.cfg, drs::Channel::ResidualNorm);
        const auto raw0 = drs::measure_channel(drs::Channel::ResidualRaw, tr0, base.cfg);
        const auto raw_s = drs::measure_channel(drs::Channel::ResidualRaw, tr_swap, base.cfg);
        int raw_changed = 0;
        for (std::size_t i = 0; i < raw0.size(); ++i) {
            if (!values_eq(raw0[i].series.values, raw_s[i].series.values)) ++raw_changed;
        }
        expect(raw_changed > 0, "chain transposition moves at least one raw coordinate");
    }

    // --- Fixture 3: relabeling, dyadic lambda and B, and A=2I, through a live block. ---
    {
        const drs::Params base = block_model();
        const auto Z = one_hot(base.cfg);
        drs::Trace tr0;
        drs::forward(base, Z, tr0);
        const auto head0 = drs::measure_channel(drs::Channel::HeadContribNorm, tr0, base.cfg);
        const auto neu0 = drs::measure_channel(drs::Channel::NeuronContribNorm, tr0, base.cfg);
        expect(head0.size() == 2 && neu0.size() == 2, "block fixture has two heads and two neurons");
        if (head0.size() == 2 && neu0.size() == 2) {
            expect(!values_eq(head0[0].series.values, head0[1].series.values),
                   "the two head-write series differ, so a swap is observable");
            expect(!values_eq(neu0[0].series.values, neu0[1].series.values),
                   "the two neuron-write series differ, so a swap is observable");
            expect(drs::max_abs(head0[0].series.values) > 0.0, "attention write is not identically zero");
        }

        drs::GaugeElement id = drs::identity_gauge(base.cfg);
        const drs::Trace tr_id = gauged(base, Z, id);
        expect_invariant_pair("identity raw", tr0, tr_id, base.cfg, drs::Channel::ResidualRaw);

        drs::GaugeElement swap = drs::identity_gauge(base.cfg);
        swap.R = transposition(2, 0, 1);
        const drs::Trace tr_swap = gauged(base, Z, swap);
        expect_invariant_pair("block swap norm", tr0, tr_swap, base.cfg, drs::Channel::ResidualNorm);
        expect_invariant_pair("block swap inner", tr0, tr_swap, base.cfg, drs::Channel::ResidualConsecutiveInner);
        expect_invariant_pair("block swap head write", tr0, tr_swap, base.cfg, drs::Channel::HeadContribNorm);
        expect_invariant_pair("block swap neuron write", tr0, tr_swap, base.cfg, drs::Channel::NeuronContribNorm);
        expect_invariant_pair("block swap neuron hidden", tr0, tr_swap, base.cfg, drs::Channel::NeuronRaw);
        expect_invariant_pair("block swap head value", tr0, tr_swap, base.cfg, drs::Channel::HeadRaw);
        const auto raw0 = drs::measure_channel(drs::Channel::ResidualRaw, tr0, base.cfg);
        const auto raw_s = drs::measure_channel(drs::Channel::ResidualRaw, tr_swap, base.cfg);
        int raw_changed = 0;
        for (std::size_t i = 0; i < raw0.size(); ++i) {
            if (!values_eq(raw0[i].series.values, raw_s[i].series.values)) ++raw_changed;
        }
        expect(raw_changed > 0, "block transposition moves a raw residual coordinate");

        drs::GaugeElement heads = drs::identity_gauge(base.cfg);
        heads.head_perm[0] = {1, 0};
        const drs::Trace tr_h = gauged(base, Z, heads);
        const auto head_p = drs::measure_channel(drs::Channel::HeadContribNorm, tr_h, base.cfg);
        if (head0.size() == 2 && head_p.size() == 2) {
            expect(!values_eq(head_p[0].series.values, head0[0].series.values),
                   "head swap changes slot 0");
            expect_series_ev("head 0 restored by inverse relabel", head0[0], head_p[1]);
            expect_series_ev("head 1 restored by inverse relabel", head0[1], head_p[0]);
        }
        expect_invariant_pair("head swap does not move norms", tr0, tr_h, base.cfg, drs::Channel::ResidualNorm);

        drs::GaugeElement neurons = drs::identity_gauge(base.cfg);
        neurons.neuron_perm[0] = {1, 0};
        const drs::Trace tr_n = gauged(base, Z, neurons);
        const auto neu_p = drs::measure_channel(drs::Channel::NeuronContribNorm, tr_n, base.cfg);
        const auto hid0 = drs::measure_channel(drs::Channel::NeuronRaw, tr0, base.cfg);
        const auto hid_p = drs::measure_channel(drs::Channel::NeuronRaw, tr_n, base.cfg);
        if (neu0.size() == 2 && neu_p.size() == 2 && hid0.size() == 2 && hid_p.size() == 2) {
            expect(!values_eq(neu_p[0].series.values, neu0[0].series.values), "neuron swap changes slot 0");
            expect_series_ev("neuron write 0 restored", neu0[0], neu_p[1]);
            expect_series_ev("neuron write 1 restored", neu0[1], neu_p[0]);
            expect_series_ev("neuron hidden 0 restored", hid0[0], hid_p[1]);
            expect_series_ev("neuron hidden 1 restored", hid0[1], hid_p[0]);
        }

        drs::GaugeElement lam = drs::identity_gauge(base.cfg);
        lam.lambda[0][0] = 2.0;
        const drs::Trace tr_l = gauged(base, Z, lam);
        const auto hid_l = drs::measure_channel(drs::Channel::NeuronRaw, tr_l, base.cfg);
        const auto neu_l = drs::measure_channel(drs::Channel::NeuronContribNorm, tr_l, base.cfg);
        if (hid0.size() == 2 && hid_l.size() == 2 && neu0.size() == 2 && neu_l.size() == 2) {
            expect_scaled("lambda=2 hidden", hid0[0], hid_l[0], 2.0);
            expect_series_ev("lambda=2 leaves the other hidden", hid0[1], hid_l[1]);
            expect_series_ev("lambda=2 neuron-write 0", neu0[0], neu_l[0]);
            expect_series_ev("lambda=2 neuron-write 1", neu0[1], neu_l[1]);
        }
        expect_invariant_pair("lambda=2 norms", tr0, tr_l, base.cfg, drs::Channel::ResidualNorm);

        drs::GaugeElement bscale = drs::identity_gauge(base.cfg);
        bscale.B[0][0] = {2.0, 0.0, 0.0, 2.0};
        const drs::Trace tr_b = gauged(base, Z, bscale);
        const auto hv0 = drs::measure_channel(drs::Channel::HeadRaw, tr0, base.cfg);
        const auto hv_b = drs::measure_channel(drs::Channel::HeadRaw, tr_b, base.cfg);
        expect(hv0.size() == hv_b.size(), "B=2I head-value count");
        for (std::size_t i = 0; i < hv0.size() && i < hv_b.size(); ++i) {
            expect(hv0[i].series.values.size() == hv_b[i].series.values.size(), "B=2I length");
            for (std::size_t t = 0; t < hv0[i].series.values.size() && t < hv_b[i].series.values.size(); ++t) {
                expect(hv_b[i].series.values[t] == 2.0 * hv0[i].series.values[t], "B=2I scales one value exactly");
            }
            expect(evidence_eq(hv0[i].evidence, hv_b[i].evidence),
                   "B=2I head-value evidence matches by exact positive scale");
        }
        expect_invariant_pair("B=2I head write", tr0, tr_b, base.cfg, drs::Channel::HeadContribNorm);

        drs::GaugeElement bswap = drs::identity_gauge(base.cfg);
        bswap.B[0][0] = {0.0, 1.0, 1.0, 0.0};
        const drs::Trace tr_bs = gauged(base, Z, bswap);
        const auto hv_s = drs::measure_channel(drs::Channel::HeadRaw, tr_bs, base.cfg);
        int value_changed = 0;
        for (std::size_t i = 0; i < hv0.size() && i < hv_s.size(); ++i) {
            if (!values_eq(hv0[i].series.values, hv_s[i].series.values)) ++value_changed;
        }
        expect(value_changed > 0, "value-coordinate swap moves head values");
        expect_invariant_pair("B swap head write", tr0, tr_bs, base.cfg, drs::Channel::HeadContribNorm);

        drs::GaugeElement a = drs::identity_gauge(base.cfg);
        a.A[0][0] = {2.0, 0.0, 0.0, 2.0};
        drs::Params a_params;
        drs::apply_gauge(a, base, a_params);
        expect(a_params.layers[0].Q[0] == 2.0, "A=2I doubles a Q entry that was 1");
        expect(a_params.layers[0].K[0] == 0.5, "A=2I halves a K entry that was 1");
        const drs::Trace tr_a = gauged(base, Z, a);
        expect_invariant_pair("A=2I raw", tr0, tr_a, base.cfg, drs::Channel::ResidualRaw);
        expect_invariant_pair("A=2I norm", tr0, tr_a, base.cfg, drs::Channel::ResidualNorm);
        expect_invariant_pair("A=2I inner", tr0, tr_a, base.cfg, drs::Channel::ResidualConsecutiveInner);
        expect_invariant_pair("A=2I head value", tr0, tr_a, base.cfg, drs::Channel::HeadRaw);
        expect_invariant_pair("A=2I head write", tr0, tr_a, base.cfg, drs::Channel::HeadContribNorm);
        expect_invariant_pair("A=2I neuron hidden", tr0, tr_a, base.cfg, drs::Channel::NeuronRaw);
        expect_invariant_pair("A=2I neuron write", tr0, tr_a, base.cfg, drs::Channel::NeuronContribNorm);
        expect(drs::max_abs_diff(tr0.logits, tr_a.logits) == 0.0, "A=2I logits bitwise");
    }

    // --- Comparison rules on one integer series. Not a gauge element. ---
    {
        double s[6];
        double up[6];
        double half[6];
        double down[6];
        for (int i = 0; i < 6; ++i) {
            s[i] = witness[i];
            up[i] = witness[i] * 2.0;
            half[i] = witness[i] * 0.5;
            down[i] = witness[i] * -2.0;
        }
        const auto e = dual_residual::evidence(s, 6);
        const auto e_up = dual_residual::evidence(up, 6);
        const auto e_half = dual_residual::evidence(half, 6);
        const auto e_down = dual_residual::evidence(down, 6);
        expect_witness(e, "bare witness");
        expect(evidence_eq(e, e_up), "times 2 leaves the whole Evidence record");
        expect(evidence_eq(e, e_half), "times 1/2 leaves the whole Evidence record");
        expect(!(up[0] == s[0]), "times 2 changes the series");
        expect(e_down.classical == e.classical, "times -2 leaves classical");
        expect(e_down.sigma_delta != e.sigma_delta, "times -2 does not preserve sigma_delta");
        expect(e_down.confirmed != e.confirmed, "times -2 changes confirmed");
        expect(e_down.suggested != e.suggested, "times -2 changes talent");

        const double tie_free_a[6] = {1, 2, 3, 4, 5, 6};
        const double tie_free_b[6] = {9, 1, 8, 2, 7, 0};
        const auto ea = dual_residual::evidence(tie_free_a, 6);
        const auto eb = dual_residual::evidence(tie_free_b, 6);
        expect(ea.classical == 1.f && ea.sigma_delta == 0.f && !ea.confirmed &&
                   ea.suggested == dual_residual::Talent::None,
               "tie-free series A is the degeneracy");
        expect(evidence_eq(ea, eb), "a different tie-free series has the same evidence");
        expect(!(tie_free_a[0] == tie_free_b[0]), "the two tie-free series are not the same series");
    }

    // --- Quantization of an exactly invariant series. Item 4 is not tested. ---
    {
        std::printf("quantize step = max|s|/3.5 of the invariant series; this suite does not vary the grid\n");
        const drs::Params base = axis_model();
        const auto Z = one_hot(base.cfg);
        drs::Trace tr0;
        drs::forward(base, Z, tr0);
        drs::GaugeElement swap = drs::identity_gauge(base.cfg);
        swap.R = transposition(2, 0, 1);
        const drs::Trace tr_s = gauged(base, Z, swap);
        const auto n0 = drs::measure_channel(drs::Channel::ResidualNorm, tr0, base.cfg);
        const auto n1 = drs::measure_channel(drs::Channel::ResidualNorm, tr_s, base.cfg);
        expect(n0.size() == 1 && n1.size() == 1, "quantize fixture");
        if (n0.size() == 1 && n1.size() == 1) {
            const double step0 = drs::max_abs(n0[0].series.values) / 3.5;
            const double step1 = drs::max_abs(n1[0].series.values) / 3.5;
            expect(step0 == step1 && step0 > 0.0, "equal series give the same positive step");
            const auto q0 = drs::measure_channel(drs::Channel::ResidualNorm, tr0, base.cfg, step0);
            const auto q1 = drs::measure_channel(drs::Channel::ResidualNorm, tr_s, base.cfg, step0);
            expect_series_ev("quantized norm", q0[0], q1[0]);
            bool grid_moved = false;
            for (std::size_t t = 0; t < q0[0].series.values.size(); ++t) {
                if (!(q0[0].series.values[t] == n0[0].series.values[t])) grid_moved = true;
            }
            expect(grid_moved, "this step changes at least one witness sample");
        }
    }

    // --- Floating point: the construction's hypothesis fails, and Ev is discontinuous. ---
    {
        const std::vector<double> v = {1.0, 2.0, 3.0, 4.0};
        const auto H = drs::householder_reflection(v);
        expect(!monomial_pm1(H), "float Householder is not an exact monomial matrix");
        expect(orth_err(H, 4) > 0.0 && orth_err(H, 4) < 1e-12, "Householder is orthogonal only up to rounding");
        int norm_mismatch = 0;
        int checked = 0;
        for (int t = 0; t < 8; ++t) {
            double x[4] = {static_cast<double>(t + 1), static_cast<double>(2 * t), static_cast<double>(t - 3), 1.0};
            double y[4];
            drs::matvec(H.data(), x, y, 4, 4);
            ++checked;
            if (!(drs::norm2(x, 4) == drs::norm2(y, 4))) ++norm_mismatch;
        }
        std::printf("float Householder norm bit mismatches %d / %d\n", norm_mismatch, checked);
        expect(norm_mismatch > 0, "a float Householder changes some integer-vector norm bits");

        double s[6];
        double bumped[6];
        for (int i = 0; i < 6; ++i) {
            s[i] = witness[i];
            bumped[i] = witness[i];
        }
        bumped[2] = std::nextafter(7.0, 8.0);
        const auto e = dual_residual::evidence(s, 6);
        const auto eb = dual_residual::evidence(bumped, 6);
        expect(e.classical != eb.classical, "one ulp across a tie changes classical");
        expect(e.sigma_delta != eb.sigma_delta, "one ulp across a tie changes sigma_delta");
        expect(e.confirmed != eb.confirmed, "one ulp across a tie changes confirmed");
        expect(e.suggested != eb.suggested, "one ulp across a tie changes talent");
        std::printf("ulp tie classical %.9g -> %.9g  sigma_delta %.9g -> %.9g  confirmed %d -> %d\n", e.classical,
                    eb.classical, e.sigma_delta, eb.sigma_delta, e.confirmed ? 1 : 0, eb.confirmed ? 1 : 0);
    }

    if (fails) {
        std::printf("%d FAIL(s) in construction invariance\n", fails);
        return 1;
    }
    std::printf("ALL GREEN (test_construction_invariance)\n");
    return 0;
}
