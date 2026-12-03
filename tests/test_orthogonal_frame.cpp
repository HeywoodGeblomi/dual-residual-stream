// O(d) frame elements: -I, a rotation times a Householder, and a pure Householder.
// det(-I) = (-1)^d, so on the toy width d = 8, -I is in SO(d), not a reflection.
// Compile:
//   g++ -std=c++17 -O2 -Iinclude -Ilegacy tests/test_orthogonal_frame.cpp -o test_orthogonal_frame
#include "drs/channel.hpp"
#include "drs/gauge.hpp"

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

static double max_abs_vec(const std::vector<double>& a) {
    return drs::max_abs(a);
}

static std::vector<double> flat_residual(const drs::Trace& tr) {
    std::vector<double> out;
    for (const auto& layer : tr.residual) out.insert(out.end(), layer.begin(), layer.end());
    return out;
}

static std::vector<double> flat_heads(const drs::Trace& tr) {
    std::vector<double> out;
    for (const auto& layer : tr.head_contrib_norm) out.insert(out.end(), layer.begin(), layer.end());
    return out;
}

static std::vector<double> flat_neurons(const drs::Trace& tr) {
    std::vector<double> out;
    for (const auto& layer : tr.neuron_contrib_norm) out.insert(out.end(), layer.begin(), layer.end());
    return out;
}

static std::vector<double> token_norms(const drs::Trace& tr, int d) {
    std::vector<double> out;
    for (const auto& layer : tr.residual) {
        int n = static_cast<int>(layer.size()) / d;
        for (int t = 0; t < n; ++t) out.push_back(drs::norm2(layer.data() + static_cast<std::size_t>(t * d), d));
    }
    return out;
}

static std::vector<double> consecutive_inner(const drs::Trace& tr, int d) {
    std::vector<double> out;
    for (const auto& layer : tr.residual) {
        int n = static_cast<int>(layer.size()) / d;
        for (int t = 0; t + 1 < n; ++t) {
            out.push_back(drs::dot(layer.data() + static_cast<std::size_t>(t * d),
                                    layer.data() + static_cast<std::size_t>((t + 1) * d), d));
        }
    }
    return out;
}

struct EvCounts {
    int n = 0;
    int sigma_changed = 0;
    int confirmed_changed = 0;
    int classical_changed = 0;
    int nonzero_sigma = 0;
    int not_odd = 0;
    int odd = 0;
};

static EvCounts compare_evidence(const std::vector<drs::MeasuredSeries>& a,
                                 const std::vector<drs::MeasuredSeries>& b) {
    EvCounts c;
    c.n = static_cast<int>(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        float sa = a[i].evidence.sigma_delta;
        float sb = b[i].evidence.sigma_delta;
        if (std::fabs(sa - sb) > 1e-5f) ++c.sigma_changed;
        if (a[i].evidence.confirmed != b[i].evidence.confirmed) ++c.confirmed_changed;
        if (std::fabs(a[i].evidence.classical - b[i].evidence.classical) > 1e-5f) ++c.classical_changed;
        if (std::fabs(sa) > 1e-5f) {
            ++c.nonzero_sigma;
            if (std::fabs(sb + sa) > 1e-4f) ++c.not_odd;
            else ++c.odd;
        }
    }
    return c;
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

    std::mt19937_64 rng(seed);
    drs::Params params;
    params.cfg = cfg;
    drs::init_random(params, rng, 0.18);
    std::vector<double> Z;
    drs::init_tokens(cfg, rng, Z, 0.6);
    drs::Trace baseline;
    drs::forward(params, Z, baseline);

    const int d = cfg.d_model;
    const double det_minus = drs::determinant(drs::minus_identity(d), d);
    std::printf("det(-I) at d=%d is %.1f. Even d puts -I in SO(d), not in the reflections.\n", d, det_minus);
    expect(d % 2 == 0, "toy width is even");
    expect(det_minus > 0.5, "det(-I) = +1 at even d");

    std::mt19937_64 frame_rng(seed);
    std::vector<double> house_v(static_cast<std::size_t>(d));
    for (int i = 0; i < d; ++i) house_v[static_cast<std::size_t>(i)] = static_cast<double>(i + 1);
    const auto H = drs::householder_reflection(house_v);
    const auto Q = drs::random_rotation(frame_rng, d);
    std::vector<double> generic(static_cast<std::size_t>(d * d));
    drs::matmul(Q.data(), H.data(), generic.data(), d, d, d);

    struct Item {
        const char* name;
        std::vector<double> R;
    };
    Item items[] = {
        {"minus_I", drs::minus_identity(d)},
        {"det_minus", generic},
        {"householder", H},
    };

    expect(drs::determinant(items[1].R, d) < -0.5, "generic element has det -1");
    expect(drs::determinant(items[2].R, d) < -0.5, "Householder has det -1");
    expect(orth_err(items[0].R, d) < 1e-12, "-I is orthogonal");
    expect(orth_err(items[1].R, d) < 1e-10, "generic reflection is orthogonal");
    expect(orth_err(items[2].R, d) < 1e-12, "Householder is orthogonal");

    const auto raw0 = drs::measure_channel(drs::Channel::ResidualRaw, baseline, cfg);
    double scale = 0.0;
    for (const auto& s : raw0) scale = std::max(scale, drs::max_abs(s.series.values));
    const double step = scale / 3.5;
    const auto q0 = drs::measure_channel(drs::Channel::ResidualRaw, baseline, cfg, step);
    const auto n0 = token_norms(baseline, d);
    const auto g0 = consecutive_inner(baseline, d);
    const auto h0 = flat_heads(baseline);
    const auto u0 = flat_neurons(baseline);
    const double hscale = max_abs_vec(h0);
    const double uscale = max_abs_vec(u0);

    std::printf("toy d=%d seed %llu  quantize step %.6g\n", d, static_cast<unsigned long long>(seed), step);
    std::printf("name  det  logit  raw  norm  inner  head_write  neuron_write  "
                "exact_dsigma  exact_dconf  quant_dsigma  quant_dconf  quant_nonzero  quant_not_odd\n");

    for (const auto& item : items) {
        drs::GaugeElement g = drs::identity_gauge(cfg);
        g.R = item.R;
        drs::Params transformed;
        drs::apply_gauge(g, params, transformed);
        drs::Trace tr;
        drs::forward(transformed, Z, tr);

        const double logit = drs::max_abs_diff(baseline.logits, tr.logits);
        const auto raw = flat_residual(tr);
        const auto base_raw = flat_residual(baseline);
        const double raw_move = drs::max_abs_diff(raw, base_raw);
        const double norm = drs::max_abs_diff(n0, token_norms(tr, d));
        const double inner = drs::max_abs_diff(g0, consecutive_inner(tr, d));
        const auto h1 = flat_heads(tr);
        const auto u1 = flat_neurons(tr);
        const double head = drs::max_abs_diff(h0, h1);
        const double neuron = drs::max_abs_diff(u0, u1);
        const double head_rel = head / std::max(hscale, 1e-30);
        const double neuron_rel = neuron / std::max(uscale, 1e-30);

        const auto exact = drs::measure_channel(drs::Channel::ResidualRaw, tr, cfg);
        const auto quant = drs::measure_channel(drs::Channel::ResidualRaw, tr, cfg, step);
        EvCounts ec = compare_evidence(raw0, exact);
        EvCounts qc = compare_evidence(q0, quant);

        std::printf("%-12s %+.0f  %.3e  %.3e  %.3e  %.3e  %.3e (rel %.3e)  %.3e (rel %.3e)  "
                    "%d/%d  %d/%d  %d/%d  %d/%d  %d  %d\n",
                    item.name, drs::determinant(item.R, d), logit, raw_move, norm, inner, head, head_rel,
                    neuron, neuron_rel, ec.sigma_changed, ec.n, ec.confirmed_changed, ec.n, qc.sigma_changed,
                    qc.n, qc.confirmed_changed, qc.n, qc.nonzero_sigma, qc.not_odd);

        expect(logit < 1e-8, std::string(item.name) + " logits");
        expect(norm < 1e-8, std::string(item.name) + " token norms");
        expect(inner < 1e-7, std::string(item.name) + " inner products");
        expect(head < 1e-8 && head_rel < 1e-8, std::string(item.name) + " head write norms");
        expect(neuron < 1e-8 && neuron_rel < 1e-8, std::string(item.name) + " neuron write norms");
        expect(raw_move > 0.1, std::string(item.name) + " moves raw coordinates");
        expect(ec.sigma_changed == 0 && ec.confirmed_changed == 0,
               std::string(item.name) + " exact evidence stays degenerate");
    }

    // -I negates every raw coordinate. Quantized sigma of that negation is not odd
    // when the grid creates flats; compare against the single-series negation.
    {
        drs::GaugeElement g = drs::identity_gauge(cfg);
        g.R = drs::minus_identity(d);
        drs::Params transformed;
        drs::apply_gauge(g, params, transformed);
        drs::Trace tr;
        drs::forward(transformed, Z, tr);
        const auto got = drs::measure_channel(drs::Channel::ResidualRaw, tr, cfg, step);
        int match_negation = 0;
        int not_odd = 0;
        int nonzero = 0;
        for (std::size_t i = 0; i < q0.size(); ++i) {
            // Negate the real series, then use the same grid. -I should reproduce that.
            std::vector<double> neg_real = raw0[i].series.values;
            for (double& v : neg_real) v = -v;
            for (double& v : neg_real) v = std::round(v / step);
            auto en = dual_residual::evidence(neg_real.data(), neg_real.size());
            if (std::fabs(en.sigma_delta - got[i].evidence.sigma_delta) < 1e-5f &&
                en.confirmed == got[i].evidence.confirmed) {
                ++match_negation;
            }
            if (std::fabs(q0[i].evidence.sigma_delta) > 1e-5f) {
                ++nonzero;
                if (std::fabs(got[i].evidence.sigma_delta + q0[i].evidence.sigma_delta) > 1e-4f) ++not_odd;
            }
        }
        std::printf("-I quantized series match single-series negation: %d / %zu\n", match_negation, q0.size());
        std::printf("-I quantized sigma not odd among nonzero baseline sigma: %d / %d\n", not_odd, nonzero);
        expect(match_negation == static_cast<int>(q0.size()),
               "-I reproduces single-series negation of each raw coordinate");
    }

    if (fails) {
        std::printf("%d FAIL(s) in orthogonal frame\n", fails);
        return 1;
    }
    std::printf("ALL GREEN (test_orthogonal_frame)\n");
    return 0;
}
