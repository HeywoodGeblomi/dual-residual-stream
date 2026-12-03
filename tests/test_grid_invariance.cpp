// Quantization grid on the gauge orbit. Open item 4 of docs/geometric-audit.md.
//
// The sweep freezes step = max|x| / 3.5 from the baseline. This file checks
// that rule itself: the step is constant on a gauge element when max|x| is,
// which holds for every channel the element leaves unchanged as a multiset,
// and fails when the element changes the largest magnitude. It also separates
// a bin-edge mismatch from an orbit mismatch by shifting the grid offset.
//
//   g++ -std=c++17 -O2 -Iinclude -Ilegacy tests/test_grid_invariance.cpp -o test_grid_invariance
#include "drs/channel.hpp"
#include "drs/gauge.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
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

static std::vector<double> random_gl(std::mt19937_64& rng, int n) {
    std::normal_distribution<double> nd(0.0, 0.45);
    for (int attempt = 0; attempt < 40; ++attempt) {
        std::vector<double> B(static_cast<std::size_t>(n * n));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) B[static_cast<std::size_t>(i * n + j)] = nd(rng);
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
    for (int j = 0; j < n_neurons; ++j) p[static_cast<std::size_t>(j)] = (j + shift) % n_neurons;
    return p;
}

static double channel_max_abs(const std::vector<drs::Series>& series) {
    double mx = 0.0;
    for (const auto& s : series) {
        for (double x : s.values) mx = std::max(mx, std::fabs(x));
    }
    return mx;
}

// The grid rule under test. Offset is 0: edges sit at half-integer multiples of the step.
static double grid_step(const std::vector<drs::Series>& series) {
    return channel_max_abs(series) / 3.5;
}

static long long bin_of(double x, double step, double offset) {
    return std::llround(x / step - offset);
}

static double edge_distance(double x, double step, double offset) {
    double y = x / step - offset;
    return 0.5 - std::fabs(y - std::round(y));
}

struct AlignStats {
    int flips = 0;
    double max_abs = 0.0;
    double min_edge = 1.0;
    double min_flip_edge = 1.0;
    double max_flip_edge = 0.0;
};

// map[i] is the gauged series that the gauge law pairs with baseline series i.
static AlignStats compare_aligned(const std::vector<drs::Series>& base, const std::vector<drs::Series>& gauged,
                                  const std::vector<int>& map, double step, double offset) {
    AlignStats st;
    for (std::size_t i = 0; i < base.size(); ++i) {
        const auto& a = base[i].values;
        const auto& b = gauged[static_cast<std::size_t>(map[i])].values;
        for (std::size_t t = 0; t < a.size(); ++t) {
            double x = a[t];
            double y = b[t];
            st.max_abs = std::max(st.max_abs, std::fabs(x - y));
            double edge = edge_distance(x, step, offset);
            st.min_edge = std::min(st.min_edge, edge);
            if (bin_of(x, step, offset) != bin_of(y, step, offset)) {
                ++st.flips;
                st.min_flip_edge = std::min(st.min_flip_edge, edge);
                st.max_flip_edge = std::max(st.max_flip_edge, edge);
            }
        }
    }
    return st;
}

static std::vector<int> identity_map(int n) {
    std::vector<int> m(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) m[static_cast<std::size_t>(i)] = i;
    return m;
}

static std::vector<int> head_align_map(const drs::GaugeElement& g, const drs::Config& cfg) {
    const int n = cfg.n_layers * cfg.n_heads;
    std::vector<int> m(static_cast<std::size_t>(n));
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        const auto& perm = g.head_perm[static_cast<std::size_t>(layer)];
        for (int h = 0; h < cfg.n_heads; ++h) {
            int src = layer * cfg.n_heads + h;
            int dst = layer * cfg.n_heads + perm[static_cast<std::size_t>(h)];
            m[static_cast<std::size_t>(src)] = dst;
        }
    }
    return m;
}

static void explicit_examples() {
    std::printf("Grid rule step = max|x| / 3.5. The step moves exactly when the largest magnitude moves.\n");

    const double s = std::sqrt(0.5);
    const double raw0 = 4.0;
    const double xr = s * raw0;
    const double yr = s * raw0;
    const double raw_step = raw0 / 3.5;
    const double rotated_step = std::max(std::fabs(xr), std::fabs(yr)) / 3.5;
    const double norm_step = raw0 / 3.5;
    const double rotated_norm_step = std::sqrt(xr * xr + yr * yr) / 3.5;
    std::printf("  rotation of (4, 0): raw step %.6f -> %.6f, norm step %.6f -> %.6f\n", raw_step, rotated_step,
                norm_step, rotated_norm_step);
    expect(std::fabs(rotated_norm_step - norm_step) < 1e-12, "norm step is invariant under a rotation");
    expect(rotated_step < raw_step * 0.8, "raw-coordinate step is not invariant under a rotation");

    const double lam = 2.5;
    const double hidden[] = {1.5, -0.4};
    const double cnorm = 2.0;
    double hidden_max = 0.0;
    double scaled_max = 0.0;
    double write_max = 0.0;
    double scaled_write_max = 0.0;
    for (double h : hidden) {
        hidden_max = std::max(hidden_max, std::fabs(h));
        scaled_max = std::max(scaled_max, std::fabs(h * lam));
        write_max = std::max(write_max, std::fabs(h) * cnorm);
        scaled_write_max = std::max(scaled_write_max, std::fabs(h * lam) * (cnorm / lam));
    }
    std::printf("  per-series lambda %.1f: hidden step %.6f -> %.6f, write step %.6f -> %.6f\n", lam,
                hidden_max / 3.5, scaled_max / 3.5, write_max / 3.5, scaled_write_max / 3.5);
    expect(std::fabs(scaled_max / hidden_max - lam) < 1e-12, "hidden step scales with lambda");
    expect(std::fabs(scaled_write_max - write_max) < 1e-12, "write-norm step is invariant under lambda");

    // A global scale refits the step and leaves round(x/step) unchanged.
    // A per-neuron scale does not: the step follows only the largest neuron.
    const double other = -0.4 * 1.1;
    const double global_step = (1.5 * lam) / 3.5;
    expect(bin_of(1.5 * lam, global_step, 0.0) == bin_of(1.5, hidden_max / 3.5, 0.0),
           "global scale keeps the bin of the scaled sample");
    expect(bin_of(other, scaled_max / 3.5, 0.0) != bin_of(-0.4, hidden_max / 3.5, 0.0),
           "a different per-neuron scale moves that neuron across a bin");

    const double v0 = 1.0, v1 = 2.0;
    const double b00 = 3.0, b11 = 0.5;
    const double bv0 = b00 * v0, bv1 = b11 * v1;
    const double value_step = std::max(std::fabs(v0), std::fabs(v1)) / 3.5;
    const double value_step_b = std::max(std::fabs(bv0), std::fabs(bv1)) / 3.5;
    std::printf("  B = diag(3, 0.5) on (1, 2): value step %.6f -> %.6f\n", value_step, value_step_b);
    expect(value_step_b > value_step * 1.2, "value-coordinate step is not invariant under B");

    const double perm_a[] = {0.2, 1.7, -0.5};
    const double perm_b[] = {1.7, -0.5, 0.2};
    double ma = 0.0, mb = 0.0;
    for (double x : perm_a) ma = std::max(ma, std::fabs(x));
    for (double x : perm_b) mb = std::max(mb, std::fabs(x));
    expect(ma == mb, "a relabeling leaves max|x|, so the step is unchanged");

    // Sign flip moves every raw sample and preserves the largest magnitude.
    expect(bin_of(-4.0, 4.0 / 3.5, 0.0) != bin_of(4.0, 4.0 / 3.5, 0.0),
           "negation moves a sample into a different bin");
    expect(std::fabs(4.0) / 3.5 == std::fabs(-4.0) / 3.5, "negation leaves the step unchanged");

    // Discriminator: an edge straddle dies when the offset moves the edge;
    // a gap of several tenths of a bin survives a small offset shift.
    const double step = 1.0;
    expect(bin_of(0.5 - 1e-8, step, 0.0) != bin_of(0.5 + 1e-8, step, 0.0),
           "samples on opposite sides of an edge land in different bins");
    expect(bin_of(0.5 - 1e-8, step, 0.1) == bin_of(0.5 + 1e-8, step, 0.1),
           "shifting the offset clears a one-edge straddle");
    expect(bin_of(0.2, step, 0.0) != bin_of(0.8, step, 0.0), "a wide gap is a bin mismatch");
    expect(bin_of(0.2, step, 0.05) != bin_of(0.8, step, 0.05), "a small offset keeps a wide gap");
    expect(bin_of(0.2, step, -0.05) != bin_of(0.8, step, -0.05), "a small negative offset keeps a wide gap");
}

static drs::Trace forward_gauge(const drs::GaugeElement& g, const drs::Params& params, const std::vector<double>& Z) {
    drs::Params transformed;
    drs::apply_gauge(g, params, transformed);
    drs::Trace tr;
    drs::forward(transformed, Z, tr);
    return tr;
}

int main() {
    explicit_examples();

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

    std::mt19937_64 rng(seed);
    drs::Params params;
    params.cfg = cfg;
    drs::init_random(params, rng, 0.18);
    std::vector<double> Z;
    drs::init_tokens(cfg, rng, Z, 0.6);
    drs::Trace baseline;
    drs::forward(params, Z, baseline);

    drs::GaugeElement full = drs::identity_gauge(cfg);
    full.R = drs::random_rotation(rng, cfg.d_model);
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int group = 0; group < cfg.n_groups; ++group) {
            full.A[static_cast<std::size_t>(layer)][static_cast<std::size_t>(group)] = random_torus(rng, cfg.d_k);
            full.B[static_cast<std::size_t>(layer)][static_cast<std::size_t>(group)] = random_gl(rng, cfg.d_v);
        }
        for (int j = 0; j < cfg.d_ff; ++j) {
            full.lambda[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)] = random_positive_lambda(rng);
        }
        full.head_perm[static_cast<std::size_t>(layer)] = within_group_head_swap(cfg);
        full.neuron_perm[static_cast<std::size_t>(layer)] = neuron_cycle(cfg.d_ff, layer);
    }

    const char* factor_name[] = {"R", "A", "B", "lambda", "head_pi", "neuron_pi", "all"};
    const int nfactor = 7;
    std::vector<drs::GaugeElement> factors(static_cast<std::size_t>(nfactor), drs::identity_gauge(cfg));
    factors[0].R = full.R;
    factors[1].A = full.A;
    factors[2].B = full.B;
    factors[3].lambda = full.lambda;
    factors[4].head_perm = full.head_perm;
    factors[5].neuron_perm = full.neuron_perm;
    factors[6] = full;

    const drs::Channel channels[] = {
        drs::Channel::ResidualRaw,     drs::Channel::ResidualNorm, drs::Channel::ResidualConsecutiveInner,
        drs::Channel::HeadRaw,          drs::Channel::HeadContribNorm, drs::Channel::NeuronRaw,
        drs::Channel::NeuronContribNorm};
    const int nch = 7;
    // 1: this element changes the largest magnitude of the channel on this seed.
    const int step_moves[7][7] = {
        {1, 0, 0, 0, 0, 0, 1},
        {0, 0, 0, 0, 0, 0, 0},
        {0, 0, 0, 0, 0, 0, 0},
        {0, 0, 1, 0, 0, 0, 1},
        {0, 0, 0, 0, 0, 0, 0},
        {0, 0, 0, 1, 0, 0, 1},
        {0, 0, 0, 0, 0, 0, 0},
    };

    std::vector<drs::Trace> traces;
    traces.reserve(static_cast<std::size_t>(nfactor));
    for (int f = 0; f < nfactor; ++f) traces.push_back(forward_gauge(factors[static_cast<std::size_t>(f)], params, Z));

    std::printf("\nToy seed %llu. Relative |step - step_baseline| / step_baseline, rule max|x|/3.5 refit on each element.\n",
                static_cast<unsigned long long>(seed));
    std::printf("| channel |");
    for (int f = 0; f < nfactor; ++f) std::printf(" %s |", factor_name[f]);
    std::printf("\n");

    for (int c = 0; c < nch; ++c) {
        auto base_series = drs::extract_series(channels[c], baseline, cfg);
        double step0 = grid_step(base_series);
        expect(step0 > 0.0, std::string(drs::channel_name(channels[c])) + " baseline step is positive");
        std::printf("| %s |", drs::channel_name(channels[c]));
        for (int f = 0; f < nfactor; ++f) {
            auto gauged = drs::extract_series(channels[c], traces[static_cast<std::size_t>(f)], cfg);
            double step = grid_step(gauged);
            double rel = std::fabs(step - step0) / step0;
            std::printf(" %.3e |", rel);
            std::string tag = std::string(drs::channel_name(channels[c])) + " / " + factor_name[f];
            if (step_moves[c][f]) {
                expect(rel > 1e-3, tag + " refit step moves");
            } else {
                expect(rel < 1e-8, tag + " refit step matches");
            }
        }
        std::printf("\n");
        double peak = 0.0;
        for (const auto& s : base_series) {
            for (double x : s.values) {
                if (std::fabs(x) > std::fabs(peak)) peak = x;
            }
        }
        double peak_bins = std::fabs(peak) / step0;
        std::printf("  peak |x|/step = %.16g, edge distance %.3e\n", peak_bins, edge_distance(peak, step0, 0.0));
        expect(std::fabs(peak_bins - 3.5) < 1e-9,
               std::string(drs::channel_name(channels[c])) + " largest sample is placed at 3.5 steps");
        expect(edge_distance(peak, step0, 0.0) < 1e-9,
               std::string(drs::channel_name(channels[c])) + " largest sample sits on a bin edge");
    }

    // -I moves raw coordinates and preserves max|x|. The step is unchanged.
    {
        drs::GaugeElement neg = drs::identity_gauge(cfg);
        neg.R = drs::minus_identity(cfg.d_model);
        drs::Trace tr = forward_gauge(neg, params, Z);
        auto raw0 = drs::extract_series(drs::Channel::ResidualRaw, baseline, cfg);
        auto raw1 = drs::extract_series(drs::Channel::ResidualRaw, tr, cfg);
        auto head0 = drs::extract_series(drs::Channel::HeadContribNorm, baseline, cfg);
        auto head1 = drs::extract_series(drs::Channel::HeadContribNorm, tr, cfg);
        AlignStats raw = compare_aligned(raw0, raw1, identity_map(static_cast<int>(raw0.size())), grid_step(raw0), 0.0);
        double raw_rel = std::fabs(grid_step(raw1) - grid_step(raw0)) / grid_step(raw0);
        double head_rel = std::fabs(grid_step(head1) - grid_step(head0)) / grid_step(head0);
        std::printf("-I raw coordinates move by %.3e, raw step rel %.3e, head-write step rel %.3e\n", raw.max_abs,
                    raw_rel, head_rel);
        expect(raw.max_abs > 0.1, "-I moves raw coordinates");
        expect(raw_rel < 1e-12, "-I preserves the raw-coordinate step");
        expect(head_rel < 1e-12, "-I preserves the head-write step");
    }

    auto head0 = drs::extract_series(drs::Channel::HeadContribNorm, baseline, cfg);
    auto head1 = drs::extract_series(drs::Channel::HeadContribNorm, traces[6], cfg);
    const double head_step = grid_step(head0);
    const auto head_map = head_align_map(full, cfg);
    const double offsets[] = {0.0, 1e-4, -1e-4, 0.01, -0.01, 0.05, 0.1};
    std::printf("Head-write norms, full element, frozen step %.6f. Aligned residual and bin flips versus grid offset.\n",
                head_step);
    AlignStats head_at_0;
    for (double offset : offsets) {
        AlignStats st = compare_aligned(head0, head1, head_map, head_step, offset);
        if (offset == 0.0) head_at_0 = st;
        std::printf("  offset %+.4f  flips %d  aligned max|dx| %.3e  nearest edge %.3e bins\n", offset, st.flips,
                    st.max_abs, st.min_edge);
        // Offset 0 parks max|x| on an edge, so last-place dust can flip that one sample.
        // A shifted offset moves the edge, and the same dust does not flip anything.
        if (offset == 0.0) {
            expect(st.max_abs < 1e-12, "full element leaves aligned head-write norms at float dust");
            if (st.flips > 0) {
                expect(st.max_flip_edge < 1e-8, "offset 0 head-write flips sit on a bin edge");
            }
        } else {
            expect(st.flips == 0, "shifting the offset clears head-write bin flips");
        }
    }
    expect(head_at_0.max_abs < 1e-12, "full element leaves aligned head-write norms at float dust");
    double peak = 0.0;
    for (const auto& s : head0) {
        for (double x : s.values) peak = std::max(peak, x);
    }
    const double dust = head_step * 1e-9;
    const long long peak_bin = bin_of(peak, head_step, 0.0);
    const long long inward_bin = bin_of(peak - dust, head_step, 0.0);
    std::printf("  largest head write %.16g is at %.16g steps, bin %lld; inward by 1e-9 steps -> bin %lld\n", peak,
                peak / head_step, peak_bin, inward_bin);
    std::printf("  aligned max|dx| %.3e. Offset 0 nearest edge %.3e (the rule parks max|x| on an edge).\n",
                head_at_0.max_abs, head_at_0.min_edge);
    expect(std::fabs(peak / head_step - 3.5) < 1e-12, "largest head write is at 3.5 steps");
    expect(edge_distance(peak, head_step, 0.0) == 0.0, "largest head write is exactly on a bin edge");
    expect(peak_bin != inward_bin, "a tiny inward move of the max sample flips its bin");
    expect(bin_of(peak, head_step, 0.01) == bin_of(peak - dust, head_step, 0.01),
           "offset 0.01 puts the max sample and its inward neighbor in one bin");
    expect(std::fabs(grid_step(head1) - head_step) / head_step < 1e-12,
           "refit head-write step matches across the full element");

    auto raw0 = drs::extract_series(drs::Channel::ResidualRaw, baseline, cfg);
    auto raw1 = drs::extract_series(drs::Channel::ResidualRaw, traces[0], cfg);
    const double raw_step = grid_step(raw0);
    const auto id = identity_map(static_cast<int>(raw0.size()));
    std::printf("Residual coordinates under R, frozen baseline step %.6f. A wide gap survives the offset shift.\n",
                raw_step);
    int orbit_flips = 0;
    for (double offset : offsets) {
        AlignStats st = compare_aligned(raw0, raw1, id, raw_step, offset);
        std::printf("  offset %+.4f  flips %d  max|dx| %.3e\n", offset, st.flips, st.max_abs);
        expect(st.flips > 0, "rotation keeps a raw-coordinate bin mismatch at this offset");
        if (offset == 0.0) orbit_flips = st.flips;
    }
    std::printf("  offset 0 flips %d on %d samples.\n", orbit_flips,
                cfg.n_layers * cfg.d_model * cfg.n_tokens);

    if (fails) {
        std::printf("%d FAIL(s) in grid invariance\n", fails);
        return 1;
    }
    std::printf("ALL GREEN (test_grid_invariance)\n");
    return 0;
}
