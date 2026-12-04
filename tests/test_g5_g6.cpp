// (g5) logit shift and (g6) global scale, arXiv:2612.02679 §3.4.
//
// (g5) holds for probabilities when L is an independent tensor:
//      L <- L + 1 c^T moves every logit at a position by c · N(x) and leaves softmax fixed.
//      A tied parameter stores one matrix, so the same shift also moves E and the probabilities.
// (g6) holds for logits only when L is not scaled and eps = 0:
//      E, O_h, c_j <- alpha * those. N_0(alpha x) = N_0(x).
//      The same scale at eps > 0 moves logits. Scaling L with E (tied storage) multiplies logits by alpha.
//
// Compile:
//   g++ -std=c++17 -O2 -Iinclude -Ilegacy tests/test_g5_g6.cpp -o test_g5_g6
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

static std::vector<double> softmax_rows(const std::vector<double>& logits, int n, int V) {
    std::vector<double> out(logits.size(), 0.0);
    for (int t = 0; t < n; ++t) {
        const double* row = logits.data() + static_cast<std::size_t>(t * V);
        double m = row[0];
        for (int v = 1; v < V; ++v) m = std::max(m, row[v]);
        double sum = 0.0;
        double* dst = out.data() + static_cast<std::size_t>(t * V);
        for (int v = 0; v < V; ++v) {
            dst[v] = std::exp(row[v] - m);
            sum += dst[v];
        }
        for (int v = 0; v < V; ++v) dst[v] /= sum;
    }
    return out;
}

static double shift_spread(const std::vector<double>& a, const std::vector<double>& b, int n, int V) {
    double spread = 0.0;
    for (int t = 0; t < n; ++t) {
        double lo = 1e300;
        double hi = -1e300;
        for (int v = 0; v < V; ++v) {
            double d = b[static_cast<std::size_t>(t * V + v)] - a[static_cast<std::size_t>(t * V + v)];
            lo = std::min(lo, d);
            hi = std::max(hi, d);
        }
        spread = std::max(spread, hi - lo);
    }
    return spread;
}

// Logits are L N(x) with x the last residual. A pure row shift of L adds c · N(x) at each position.
static double shift_fit(const drs::Params& p, const drs::Trace& tr, const std::vector<double>& before,
                        const std::vector<double>& after, const std::vector<double>& c) {
    const int d = p.cfg.d_model;
    const int V = p.cfg.vocab;
    const int n = p.cfg.n_tokens;
    const std::vector<double>& last = tr.residual.back();
    std::vector<double> u(static_cast<std::size_t>(d), 0.0);
    double err = 0.0;
    for (int t = 0; t < n; ++t) {
        drs::rmsnorm(last.data() + static_cast<std::size_t>(t * d), u.data(), d, p.cfg.eps);
        const double shift = drs::dot(c.data(), u.data(), d);
        for (int v = 0; v < V; ++v) {
            double got = after[static_cast<std::size_t>(t * V + v)] - before[static_cast<std::size_t>(t * V + v)];
            err = std::max(err, std::fabs(got - shift));
        }
    }
    return err;
}

static double trace_scale_err(const std::vector<std::vector<double>>& a,
                              const std::vector<std::vector<double>>& b, double alpha) {
    double m = 0.0;
    for (std::size_t layer = 0; layer < a.size(); ++layer) {
        const auto& x = a[layer];
        const auto& y = b[layer];
        for (std::size_t i = 0; i < x.size(); ++i) {
            m = std::max(m, std::fabs(y[i] - alpha * x[i]));
        }
    }
    return m;
}

static double trace_max_abs(const std::vector<std::vector<double>>& a) {
    double m = 0.0;
    for (const auto& layer : a) m = std::max(m, drs::max_abs(layer));
    return m;
}

static double mean_residual_var(const drs::Trace& tr, int d) {
    double sum = 0.0;
    int count = 0;
    for (const auto& layer : tr.residual) {
        int n = static_cast<int>(layer.size()) / d;
        for (int t = 0; t < n; ++t) {
            sum += drs::dot(layer.data() + static_cast<std::size_t>(t * d),
                            layer.data() + static_cast<std::size_t>(t * d), d) /
                   static_cast<double>(d);
            ++count;
        }
    }
    return count ? sum / static_cast<double>(count) : 0.0;
}

struct Fixture {
    drs::Params params;
    std::vector<double> Z;
    drs::Trace base;
};

static Fixture make_fixture(double eps, bool tie) {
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
    cfg.eps = eps;
    cfg.rope_base = 10000.0;
    std::mt19937_64 rng(20261203ull);
    Fixture f;
    f.params.cfg = cfg;
    drs::init_random(f.params, rng, 0.18);
    if (tie) drs::tie_unembedding(f.params);
    drs::init_tokens(cfg, rng, f.Z, 0.6);
    drs::forward(f.params, f.Z, f.base);
    return f;
}

static std::vector<double> draw_c(int d) {
    std::mt19937_64 rng(20261203ull);
    std::normal_distribution<double> nd(0.0, 0.2);
    std::vector<double> c(static_cast<std::size_t>(d));
    for (double& x : c) x = nd(rng);
    return c;
}

int main() {
    const double alpha = 1.7;
    const uint64_t seed = 20261203ull;
    std::printf("toy g5/g6  seed %llu  alpha %.3f  c ~ N(0, 0.2) from the same seed\n",
                static_cast<unsigned long long>(seed), alpha);

    // --- (g5), untied L, the sweep's eps. Probabilities hold; logits move by c · N(x). ---
    {
        Fixture f = make_fixture(1e-5, false);
        const int d = f.params.cfg.d_model;
        const int V = f.params.cfg.vocab;
        const int n = f.params.cfg.n_tokens;
        const std::vector<double> c = draw_c(d);
        expect(!drs::unembedding_matches_embedding(f.params), "random init is untied");
        expect(drs::max_abs(c) > 0.05, "shift c is not tiny");

        drs::Params q = f.params;
        drs::shift_unembedding(q, c);
        expect(!drs::unembedding_matches_embedding(q), "g5 leaves L independent of E");
        drs::Trace tr;
        drs::forward(q, f.Z, tr);

        const double logit = drs::max_abs_diff(f.base.logits, tr.logits);
        const auto p0 = softmax_rows(f.base.logits, n, V);
        const auto p1 = softmax_rows(tr.logits, n, V);
        const double prob = drs::max_abs_diff(p0, p1);
        const double spread = shift_spread(f.base.logits, tr.logits, n, V);
        const double fit = shift_fit(f.params, f.base, f.base.logits, tr.logits, c);
        const double residual = trace_scale_err(f.base.residual, tr.residual, 1.0);
        std::printf("g5 untied eps=1e-5   logit %.3e  prob %.3e  spread %.3e  fit %.3e  residual %.3e\n",
                    logit, prob, spread, fit, residual);
        expect(prob < 1e-12, "g5 untied: softmax unchanged");
        expect(logit > 1e-2, "g5 untied: logits move");
        expect(spread < 1e-12, "g5 untied: logit shift is constant across the vocabulary");
        expect(fit < 1e-12, "g5 untied: logit shift equals c · N(x)");
        expect(residual == 0.0, "g5 untied: residual stream is untouched");
    }

    // Same map at eps = 0. (g5) does not need eps = 0; this only checks it still holds.
    {
        Fixture f = make_fixture(0.0, false);
        const int d = f.params.cfg.d_model;
        const int V = f.params.cfg.vocab;
        const int n = f.params.cfg.n_tokens;
        const std::vector<double> c = draw_c(d);
        drs::Params q = f.params;
        drs::shift_unembedding(q, c);
        drs::Trace tr;
        drs::forward(q, f.Z, tr);
        const double logit = drs::max_abs_diff(f.base.logits, tr.logits);
        const double prob = drs::max_abs_diff(softmax_rows(f.base.logits, n, V), softmax_rows(tr.logits, n, V));
        const double fit = shift_fit(f.params, f.base, f.base.logits, tr.logits, c);
        std::printf("g5 untied eps=0      logit %.3e  prob %.3e  fit %.3e\n", logit, prob, fit);
        expect(prob < 1e-12, "g5 untied eps=0: softmax unchanged");
        expect(logit > 1e-2, "g5 untied eps=0: logits move");
        expect(fit < 1e-12, "g5 untied eps=0: logit shift equals c · N(x)");
    }

    // Clone a tied head, then apply (g5) to the clone only. Probabilities match the tied model.
    // The stored parameter is no longer tied.
    {
        Fixture f = make_fixture(1e-5, true);
        const int d = f.params.cfg.d_model;
        const int V = f.params.cfg.vocab;
        const int n = f.params.cfg.n_tokens;
        expect(drs::unembedding_matches_embedding(f.params), "fixture starts tied");
        const std::vector<double> c = draw_c(d);
        drs::Params q = f.params;
        drs::shift_unembedding(q, c);
        expect(!drs::unembedding_matches_embedding(q), "shifting the cloned head breaks the tie");
        drs::Trace tr;
        drs::forward(q, f.Z, tr);
        const double logit = drs::max_abs_diff(f.base.logits, tr.logits);
        const double prob = drs::max_abs_diff(softmax_rows(f.base.logits, n, V), softmax_rows(tr.logits, n, V));
        const double fit = shift_fit(f.params, f.base, f.base.logits, tr.logits, c);
        std::printf("g5 cloned head       logit %.3e  prob %.3e  fit %.3e  tied_after 0\n", logit, prob, fit);
        expect(prob < 1e-12, "g5 cloned head: softmax matches the tied baseline");
        expect(logit > 1e-2, "g5 cloned head: logits move");
        expect(fit < 1e-12, "g5 cloned head: logit shift equals c · N(x)");
    }

    // The tied matrix itself. Adding c to every token vector moves the embedding, so probabilities move.
    {
        Fixture f = make_fixture(1e-5, true);
        const int d = f.params.cfg.d_model;
        const int V = f.params.cfg.vocab;
        const int n = f.params.cfg.n_tokens;
        const std::vector<double> c = draw_c(d);
        drs::Params q = f.params;
        drs::shift_tied_parameter(q, c);
        expect(drs::unembedding_matches_embedding(q), "tied shift keeps L = E^T");
        drs::Trace tr;
        drs::forward(q, f.Z, tr);
        const double logit = drs::max_abs_diff(f.base.logits, tr.logits);
        const double prob = drs::max_abs_diff(softmax_rows(f.base.logits, n, V), softmax_rows(tr.logits, n, V));
        const double residual = trace_scale_err(f.base.residual, tr.residual, 1.0);
        std::printf("g5 tied storage      logit %.3e  prob %.3e  residual %.3e\n", logit, prob, residual);
        expect(prob > 1e-3, "g5 tied storage: probabilities move");
        expect(logit > 1e-2, "g5 tied storage: logits move");
        expect(residual > 1e-3, "g5 tied storage: the residual moves with the embedding");
    }

    // --- (g6) at eps = 0, L not scaled. Logits hold. The stream scales by alpha. ---
    {
        Fixture f = make_fixture(0.0, false);
        drs::Params q = f.params;
        drs::scale_global(q, alpha);
        expect(!drs::unembedding_matches_embedding(q), "g6 does not scale L");
        drs::Trace tr;
        drs::forward(q, f.Z, tr);
        const double logit = drs::max_abs_diff(f.base.logits, tr.logits);
        const int n = f.params.cfg.n_tokens;
        const int V = f.params.cfg.vocab;
        const double prob = drs::max_abs_diff(softmax_rows(f.base.logits, n, V), softmax_rows(tr.logits, n, V));
        const double stream = trace_scale_err(f.base.residual, tr.residual, alpha);
        const double stream_id = trace_scale_err(f.base.residual, tr.residual, 1.0);
        const double heads = trace_scale_err(f.base.head_value, tr.head_value, 1.0);
        const double neurons = trace_scale_err(f.base.neuron_h, tr.neuron_h, 1.0);
        const double head_w = trace_scale_err(f.base.head_contrib_norm, tr.head_contrib_norm, alpha);
        const double neuron_w = trace_scale_err(f.base.neuron_contrib_norm, tr.neuron_contrib_norm, alpha);
        const double stream_max = trace_max_abs(f.base.residual);
        std::printf("g6 eps=0 untied      logit %.3e  prob %.3e  stream_x_alpha %.3e  stream_move %.3e  "
                    "head_value %.3e  neuron_h %.3e  head_write %.3e  neuron_write %.3e\n",
                    logit, prob, stream, stream_id, heads, neurons, head_w, neuron_w);
        expect(logit < 1e-8, "g6 eps=0 untied: logits unchanged");
        expect(prob < 1e-12, "g6 eps=0 untied: softmax unchanged");
        expect(stream < 1e-8 * std::max(1.0, stream_max), "g6 eps=0 untied: residual scales by alpha");
        expect(stream_id > 0.1, "g6 eps=0 untied: residual actually moves");
        expect(heads < 1e-8, "g6 eps=0 untied: value-space head outputs are unchanged");
        expect(neurons < 1e-8, "g6 eps=0 untied: neuron hiddens are unchanged");
        expect(head_w < 1e-8, "g6 eps=0 untied: head writes scale by alpha");
        expect(neuron_w < 1e-8, "g6 eps=0 untied: neuron writes scale by alpha");
    }

    // Same weights and the same alpha, at the sweep's eps. Not an exact symmetry.
// On this draw |x|^2/d is far above 1e-5, so the gap is small but far above the eps=0 rounding.
    {
        Fixture f = make_fixture(1e-5, false);
        drs::Params q = f.params;
        drs::scale_global(q, alpha);
        drs::Trace tr;
        drs::forward(q, f.Z, tr);
        const double logit = drs::max_abs_diff(f.base.logits, tr.logits);
        const int n = f.params.cfg.n_tokens;
        const int V = f.params.cfg.vocab;
        const double prob = drs::max_abs_diff(softmax_rows(f.base.logits, n, V), softmax_rows(tr.logits, n, V));
        const double stream = trace_scale_err(f.base.residual, tr.residual, alpha);
        const double mean_var = mean_residual_var(f.base, f.params.cfg.d_model);
        std::printf("g6 eps=1e-5 untied   logit %.3e  prob %.3e  stream_x_alpha %.3e  mean_|x|^2/d %.3e\n",
                    logit, prob, stream, mean_var);
        expect(mean_var > 1e-5, "sweep eps is below the residual variance on this draw");
        expect(logit > 1e-6, "g6 at the sweep eps moves logits by more than eps=0 rounding");
        expect(prob > 1e-8, "g6 at the sweep eps moves probabilities");
        expect(stream > 1e-6, "g6 at the sweep eps: residual is not alpha times the original");
    }

    // eps comparable to the residual variance. The same map then moves logits by a large amount.
    {
        Fixture f = make_fixture(1.0, false);
        drs::Params q = f.params;
        drs::scale_global(q, alpha);
        drs::Trace tr;
        drs::forward(q, f.Z, tr);
        const double logit = drs::max_abs_diff(f.base.logits, tr.logits);
        const int n = f.params.cfg.n_tokens;
        const int V = f.params.cfg.vocab;
        const double prob = drs::max_abs_diff(softmax_rows(f.base.logits, n, V), softmax_rows(tr.logits, n, V));
        const double stream = trace_scale_err(f.base.residual, tr.residual, alpha);
        const double mean_var = mean_residual_var(f.base, f.params.cfg.d_model);
        std::printf("g6 eps=1 untied      logit %.3e  prob %.3e  stream_x_alpha %.3e  mean_|x|^2/d %.3e\n",
                    logit, prob, stream, mean_var);
        expect(logit > 1e-2, "g6 at eps=1 moves logits");
        expect(prob > 1e-3, "g6 at eps=1 moves probabilities");
        expect(stream > 1e-2, "g6 at eps=1: residual is not alpha times the original");
    }

    // eps = 0 but the scale is applied to a tied matrix, so L scales with E.
    // Logits scale by alpha. They do not stay put.
    {
        Fixture f = make_fixture(0.0, true);
        expect(drs::unembedding_matches_embedding(f.params), "tied g6 fixture starts tied");
        drs::Params q = f.params;
        drs::scale_global(q, alpha);
        drs::scale_unembedding(q, alpha);
        expect(drs::unembedding_matches_embedding(q), "tied scale keeps L = E^T");
        drs::Trace tr;
        drs::forward(q, f.Z, tr);
        const double logit = drs::max_abs_diff(f.base.logits, tr.logits);
        std::vector<double> scaled = f.base.logits;
        for (double& x : scaled) x *= alpha;
        const double versus_alpha = drs::max_abs_diff(scaled, tr.logits);
        const double mag = std::max(1.0, drs::max_abs(tr.logits));
        std::printf("g6 eps=0 tied        logit %.3e  versus_alpha_logits %.3e  (rel %.3e)\n",
                    logit, versus_alpha, versus_alpha / mag);
        expect(logit > 1e-2, "g6 tied storage: logits move");
        expect(versus_alpha / mag < 1e-8, "g6 tied storage: logits scale by alpha");
    }

    // Paper's (g6) map starting from numerically tied weights, without scaling L.
    // Logits hold, and the result is not a tied parameter. This is a different model from the tied one.
    {
        Fixture f = make_fixture(0.0, true);
        drs::Params q = f.params;
        drs::scale_global(q, alpha);
        expect(!drs::unembedding_matches_embedding(q), "paper g6 unties a head that started as E^T");
        drs::Trace tr;
        drs::forward(q, f.Z, tr);
        const double logit = drs::max_abs_diff(f.base.logits, tr.logits);
        std::printf("g6 eps=0 from tied L logit %.3e  tied_after 0\n", logit);
        expect(logit < 1e-8, "g6 eps=0 from a tied value of L, L not scaled: logits unchanged");
    }

    // Scaling E alone is not (g6). At eps = 0 the logits still move, so the O and c scales are doing the work.
    {
        Fixture f = make_fixture(0.0, false);
        drs::Params q = f.params;
        for (double& x : q.E) x *= alpha;
        drs::Trace tr;
        drs::forward(q, f.Z, tr);
        const double logit = drs::max_abs_diff(f.base.logits, tr.logits);
        std::printf("g6 control E only    logit %.3e\n", logit);
        expect(logit > 1e-2, "scaling E alone at eps=0 moves logits");
    }

    if (fails) {
        std::printf("%d FAIL(s) in g5/g6\n", fails);
        return 1;
    }
    std::printf("ALL GREEN (test_g5_g6)\n");
    return 0;
}
