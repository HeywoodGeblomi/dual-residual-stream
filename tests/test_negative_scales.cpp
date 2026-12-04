// Negative and mixed-sign neuron scales. Paper (g2) allows lambda in R^x.
// The main sweep draws lambda > 0. This suite surveys the sign.
//
// SwiGLU as implemented in include/drs/decoder.hpp:
//   h = silu(gate · u) * (ell · u),   write = h * c
//   silu(z) = z / (1 + exp(-z))
// ell is linear. The gate is the SiLU argument. silu(z) - silu(-z) = z, so
// SiLU is not odd and a negative scale on the gate is not a symmetry.
// The gauge action is ell *= lambda, c /= lambda, gate fixed. That action
// multiplies h by lambda and leaves the write h*c unchanged for every
// lambda != 0, including negative and mixed signs.
//
// Compile:
//   g++ -std=c++17 -O2 -Iinclude -Ilegacy tests/test_negative_scales.cpp -o test_negative_scales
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

static int count_sign(const drs::GaugeElement& g, const drs::Config& cfg, int want) {
    int n = 0;
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int j = 0; j < cfg.d_ff; ++j) {
            double lam = g.lambda[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)];
            if (want < 0 && lam < 0.0) ++n;
            if (want > 0 && lam > 0.0) ++n;
        }
    }
    return n;
}

static double layer_row_err(const std::vector<double>& before, const std::vector<double>& after,
                            const std::vector<double>& lam, int n_rows, int d, bool divide) {
    double m = 0.0;
    for (int j = 0; j < n_rows; ++j) {
        double factor = divide ? (1.0 / lam[static_cast<std::size_t>(j)]) : lam[static_cast<std::size_t>(j)];
        for (int i = 0; i < d; ++i) {
            std::size_t k = static_cast<std::size_t>(j * d + i);
            m = std::max(m, std::fabs(after[k] - before[k] * factor));
        }
    }
    return m;
}

static double hidden_law(const drs::Trace& base, const drs::Trace& got, const drs::GaugeElement& g,
                         const drs::Config& cfg) {
    double m = 0.0;
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int j = 0; j < cfg.d_ff; ++j) {
            double lam = g.lambda[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)];
            for (int t = 0; t < cfg.n_tokens; ++t) {
                double expect_h = lam * base.neuron_h[static_cast<std::size_t>(layer)]
                                           [static_cast<std::size_t>(t * cfg.d_ff + j)];
                double got_h = got.neuron_h[static_cast<std::size_t>(layer)]
                                   [static_cast<std::size_t>(t * cfg.d_ff + j)];
                m = std::max(m, std::fabs(expect_h - got_h));
            }
        }
    }
    return m;
}

static double hidden_moved(const drs::Trace& base, const drs::Trace& got, const drs::Config& cfg) {
    double m = 0.0;
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        const auto& a = base.neuron_h[static_cast<std::size_t>(layer)];
        const auto& b = got.neuron_h[static_cast<std::size_t>(layer)];
        m = std::max(m, drs::max_abs_diff(a, b));
    }
    return m;
}

struct SignCheck {
    int neg_checked = 0;
    int neg_flipped = 0;
    int pos_checked = 0;
    int pos_kept = 0;
    double neg_peak = 0.0;
};

static SignCheck sign_check(const drs::Trace& base, const drs::Trace& got, const drs::GaugeElement& g,
                            const drs::Config& cfg) {
    SignCheck s;
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int j = 0; j < cfg.d_ff; ++j) {
            double lam = g.lambda[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)];
            int arg = 0;
            double peak = 0.0;
            for (int t = 0; t < cfg.n_tokens; ++t) {
                double h = base.neuron_h[static_cast<std::size_t>(layer)]
                               [static_cast<std::size_t>(t * cfg.d_ff + j)];
                if (std::fabs(h) > peak) {
                    peak = std::fabs(h);
                    arg = t;
                }
            }
            if (peak < 1e-8) continue;
            double h0 = base.neuron_h[static_cast<std::size_t>(layer)]
                            [static_cast<std::size_t>(arg * cfg.d_ff + j)];
            double h1 = got.neuron_h[static_cast<std::size_t>(layer)]
                            [static_cast<std::size_t>(arg * cfg.d_ff + j)];
            if (lam < 0.0) {
                ++s.neg_checked;
                s.neg_peak = std::max(s.neg_peak, peak);
                if (h0 * h1 < 0.0) ++s.neg_flipped;
            } else if (lam > 0.0) {
                ++s.pos_checked;
                if (h0 * h1 > 0.0) ++s.pos_kept;
            }
        }
    }
    return s;
}

static double flat_max(const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, drs::max_abs_diff(a[i], b[i]));
    return m;
}

static void fill_lambda(drs::GaugeElement& g, const drs::Config& cfg, double value) {
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int j = 0; j < cfg.d_ff; ++j) {
            g.lambda[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)] = value;
        }
    }
}

static void fill_matched(drs::GaugeElement& g, const drs::Config& cfg, bool mixed) {
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int j = 0; j < cfg.d_ff; ++j) {
            double mag = (j % 2 == 0) ? -1.7 : -(1.0 / 1.7);
            if (mixed && (j % 2 == 1)) mag = 1.0 / 1.7;
            g.lambda[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)] = mag;
        }
    }
}

// Magnitudes in the same band as the positive sweep, seeded by 20261203.
// Neuron 0 of each layer is forced negative and neuron 1 positive, so the
// draw cannot collapse to one sign. The remaining signs are the seed's coins.
static void fill_random_signed(drs::GaugeElement& g, const drs::Config& cfg, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> mag(1.6, 2.6);
    std::uniform_int_distribution<int> coin(0, 1);
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        for (int j = 0; j < cfg.d_ff; ++j) {
            double m = mag(rng);
            if (coin(rng)) m = 1.0 / m;
            double sign = coin(rng) ? 1.0 : -1.0;
            if (j == 0) sign = -1.0;
            if (j == 1) sign = 1.0;
            g.lambda[static_cast<std::size_t>(layer)][static_cast<std::size_t>(j)] = sign * m;
        }
    }
}

struct Row {
    const char* name;
    double logit;
    double stream;
    double hidden;
    double write;
    double moved;
    double gate_err;
    double ell_err;
    double c_err;
    int n_neg;
    int n_pos;
    SignCheck signs;
};

static Row eval_symmetry(const char* name, const drs::Params& params, const drs::Trace& baseline,
                         const std::vector<double>& Z, const drs::GaugeElement& g) {
    const drs::Config& cfg = params.cfg;
    drs::Params transformed;
    drs::apply_gauge(g, params, transformed);
    drs::Trace tr;
    drs::forward(transformed, Z, tr);
    Row row;
    row.name = name;
    row.logit = drs::max_abs_diff(baseline.logits, tr.logits);
    row.stream = flat_max(baseline.residual, tr.residual);
    row.hidden = hidden_law(baseline, tr, g, cfg);
    row.write = flat_max(baseline.neuron_contrib_norm, tr.neuron_contrib_norm);
    row.moved = hidden_moved(baseline, tr, cfg);
    row.gate_err = 0.0;
    row.ell_err = 0.0;
    row.c_err = 0.0;
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        const auto& src = params.layers[static_cast<std::size_t>(layer)];
        const auto& dst = transformed.layers[static_cast<std::size_t>(layer)];
        row.gate_err = std::max(row.gate_err, drs::max_abs_diff(src.gate, dst.gate));
        row.ell_err = std::max(
            row.ell_err, layer_row_err(src.ell, dst.ell, g.lambda[static_cast<std::size_t>(layer)], cfg.d_ff,
                                       cfg.d_model, false));
        row.c_err = std::max(
            row.c_err, layer_row_err(src.cdir, dst.cdir, g.lambda[static_cast<std::size_t>(layer)], cfg.d_ff,
                                     cfg.d_model, true));
    }
    row.n_neg = count_sign(g, cfg, -1);
    row.n_pos = count_sign(g, cfg, +1);
    row.signs = sign_check(baseline, tr, g, cfg);
    return row;
}

static void scale_rows(std::vector<double>& rows, int d, int j0, int j1, double factor) {
    for (int j = j0; j < j1; ++j) {
        for (int i = 0; i < d; ++i) {
            rows[static_cast<std::size_t>(j * d + i)] *= factor;
        }
    }
}

int main() {
    const double law_tol = 1e-6;
    std::printf("SwiGLU branch: h = silu(gate·u) * (ell·u), write = h * c.\n");
    std::printf("ell is linear. gate is the SiLU argument. Gauge scales ell and c, not the gate.\n");

    {
        const double zs[] = {-4.0, -1.7, -0.5, 0.3, 1.0, 2.5};
        double ident = 0.0;
        double odd_gap = 0.0;
        for (double z : zs) {
            ident = std::max(ident, std::fabs(drs::silu(z) - drs::silu(-z) - z));
            odd_gap = std::max(odd_gap, std::fabs(drs::silu(z) + drs::silu(-z)));
        }
        std::printf("silu(z)-silu(-z)-z max abs = %.3e; |silu(z)+silu(-z)| max = %.3e\n", ident, odd_gap);
        expect(ident < 1e-12, "silu(z) - silu(-z) = z");
        expect(odd_gap > 0.1, "silu is not odd");
    }

    {
        std::mt19937_64 rng(20261203ull);
        std::normal_distribution<double> nd(0.0, 1.0);
        const int d = 8;
        std::vector<double> u(d), gate(d), ell(d), c(d);
        for (int i = 0; i < d; ++i) {
            u[static_cast<std::size_t>(i)] = nd(rng);
            gate[static_cast<std::size_t>(i)] = nd(rng);
            ell[static_cast<std::size_t>(i)] = nd(rng);
            c[static_cast<std::size_t>(i)] = nd(rng);
        }
        const double lam = -1.7;
        double gz = drs::dot(gate.data(), u.data(), d);
        double lz = drs::dot(ell.data(), u.data(), d);
        double h = drs::silu(gz) * lz;
        std::vector<double> write(d);
        for (int i = 0; i < d; ++i) write[static_cast<std::size_t>(i)] = h * c[static_cast<std::size_t>(i)];
        double h_lin = drs::silu(gz) * (lam * lz);
        std::vector<double> write_lin(d);
        for (int i = 0; i < d; ++i) {
            write_lin[static_cast<std::size_t>(i)] = h_lin * (c[static_cast<std::size_t>(i)] / lam);
        }
        double h_gate = drs::silu(lam * gz) * lz;
        std::vector<double> write_gate(d);
        for (int i = 0; i < d; ++i) {
            write_gate[static_cast<std::size_t>(i)] = h_gate * (c[static_cast<std::size_t>(i)] / lam);
        }
        double lin_h = std::fabs(h_lin - lam * h);
        double lin_w = drs::max_abs_diff(write, write_lin);
        double gate_w = drs::max_abs_diff(write, write_gate);
        std::printf("formula lambda=-1.7 on ell: hidden law %.3e write %.3e\n", lin_h, lin_w);
        std::printf("formula lambda=-1.7 on the gate, down compensated: write moves %.3e\n", gate_w);
        expect(lin_h < 1e-12 && lin_w < 1e-12, "negative lambda on the linear branch preserves the write");
        expect(gate_w > 1e-3, "negative lambda on the SiLU branch does not preserve the write");
    }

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

    drs::GaugeElement single = drs::identity_gauge(cfg);
    single.lambda[0][0] = -1.7;
    drs::GaugeElement all_m1 = drs::identity_gauge(cfg);
    fill_lambda(all_m1, cfg, -1.0);
    drs::GaugeElement all_neg = drs::identity_gauge(cfg);
    fill_lambda(all_neg, cfg, -1.7);
    drs::GaugeElement all_small = drs::identity_gauge(cfg);
    fill_lambda(all_small, cfg, -1.0 / 1.7);
    drs::GaugeElement matched_neg = drs::identity_gauge(cfg);
    fill_matched(matched_neg, cfg, false);
    drs::GaugeElement matched_mixed = drs::identity_gauge(cfg);
    fill_matched(matched_mixed, cfg, true);
    drs::GaugeElement random_signed = drs::identity_gauge(cfg);
    std::mt19937_64 lam_rng(seed);
    fill_random_signed(random_signed, cfg, lam_rng);

    struct Item {
        const char* name;
        drs::GaugeElement g;
        int expect_neg;
        int expect_pos;
    };
    const int n_neuron = cfg.n_layers * cfg.d_ff;
    Item items[] = {
        {"single_-1.7", single, 1, n_neuron - 1},
        {"all_-1", all_m1, n_neuron, 0},
        {"all_-1.7", all_neg, n_neuron, 0},
        {"all_-1/1.7", all_small, n_neuron, 0},
        {"matched_neg", matched_neg, n_neuron, 0},
        {"matched_mixed", matched_mixed, n_neuron / 2, n_neuron / 2},
        {"random_signed", random_signed, -1, -1},
    };

    std::printf("toy d=%d ff=%d layers=%d seed %llu  law tol %.0e\n", cfg.d_model, cfg.d_ff, cfg.n_layers,
                static_cast<unsigned long long>(seed), law_tol);
    std::printf("name           neg/pos   logit     stream    hidden    write     moved     "
                "gate   ell    c    sign_flip sign_keep\n");

    for (const auto& item : items) {
        Row row = eval_symmetry(item.name, params, baseline, Z, item.g);
        if (item.expect_neg >= 0) {
            expect(row.n_neg == item.expect_neg && row.n_pos == item.expect_pos,
                   std::string(item.name) + " sign counts");
        } else {
            expect(row.n_neg > 0 && row.n_pos > 0, std::string(item.name) + " has both signs");
        }
        std::printf("%-14s %2d/%-2d  %.3e  %.3e  %.3e  %.3e  %.3e  %.1e %.1e %.1e  %d/%d %d/%d\n",
                    row.name, row.n_neg, row.n_pos, row.logit, row.stream, row.hidden, row.write, row.moved,
                    row.gate_err, row.ell_err, row.c_err, row.signs.neg_flipped, row.signs.neg_checked,
                    row.signs.pos_kept, row.signs.pos_checked);
        expect(row.logit < law_tol, std::string(item.name) + " logits");
        expect(row.stream < law_tol, std::string(item.name) + " residual stream");
        expect(row.hidden < law_tol, std::string(item.name) + " hidden scales by lambda");
        expect(row.write < law_tol, std::string(item.name) + " neuron write norms");
        expect(row.gate_err == 0.0, std::string(item.name) + " leaves the gate fixed");
        expect(row.ell_err < 1e-12, std::string(item.name) + " scales ell by lambda");
        expect(row.c_err < 1e-12, std::string(item.name) + " scales c by 1/lambda");
        expect(row.signs.neg_checked > 0 && row.signs.neg_flipped == row.signs.neg_checked,
               std::string(item.name) + " negative lambda flips the hidden sign");
        expect(row.signs.neg_peak > 1e-3, std::string(item.name) + " negative hidden is not ~0");
        if (row.n_pos > 0) {
            expect(row.signs.pos_checked > 0 && row.signs.pos_kept == row.signs.pos_checked,
                   std::string(item.name) + " positive lambda keeps the hidden sign");
        }
        // A scale other than +1 must move some hidden scalar.
        expect(row.moved > 1e-3, std::string(item.name) + " moves the hidden scalar");
    }

    auto gate_control = [&](const char* name, bool all_layers, int neuron, double gate_factor, bool compensate_down) {
        drs::Params transformed = params;
        for (int layer = 0; layer < cfg.n_layers; ++layer) {
            if (!all_layers && layer != 0) continue;
            auto& Lw = transformed.layers[static_cast<std::size_t>(layer)];
            int j0 = neuron < 0 ? 0 : neuron;
            int j1 = neuron < 0 ? cfg.d_ff : neuron + 1;
            scale_rows(Lw.gate, cfg.d_model, j0, j1, gate_factor);
            if (compensate_down) {
                scale_rows(Lw.cdir, cfg.d_model, j0, j1, 1.0 / gate_factor);
            }
        }
        drs::Trace tr;
        drs::forward(transformed, Z, tr);
        double logit = drs::max_abs_diff(baseline.logits, tr.logits);
        double stream = flat_max(baseline.residual, tr.residual);
        double write = flat_max(baseline.neuron_contrib_norm, tr.neuron_contrib_norm);
        std::printf("%-14s gate control  logit %.3e  stream %.3e  write %.3e\n", name, logit, stream, write);
        expect(logit > 1e-2, std::string(name) + " moves logits");
        expect(stream > 1e-2, std::string(name) + " moves the stream");
        return logit;
    };

    std::printf("\nGate controls (SiLU branch). These are not the gauge action.\n");
    gate_control("gate_one_-1", false, 0, -1.0, false);
    gate_control("gate_all_-1", true, -1, -1.0, false);
    gate_control("gate_comp_-1.7", true, -1, -1.7, true);

    if (fails) {
        std::printf("%d FAIL(s) in negative scales\n", fails);
        return 1;
    }
    std::printf("ALL GREEN (test_negative_scales)\n");
    return 0;
}
