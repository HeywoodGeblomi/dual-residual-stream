// What sigma_delta does under negation. Legacy code is the definition.
// Compile:
//   g++ -std=c++17 -O2 -Ilegacy -Ilegacy/tests tests/test_sigma_negation.cpp -o test_sigma_negation
#include "dual_residual.hpp"
#include "generators.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

static int fails = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);             \
            ++fails;                                                                \
        }                                                                           \
    } while (0)

// Same predicate as detail::compute: a crossing is a change of `sample > center`.
static int crossings_above_zero(const float* s, int T) {
    int ne = 0;
    bool above = s[0] > 0.f;
    for (int t = 1; t < T; ++t) {
        bool now = s[t] > 0.f;
        if (now != above) {
            ++ne;
            above = now;
        }
    }
    return ne;
}

int main() {
    using dual_residual::detail::compute;
    using dual_residual::detail::polarity_stream_strided;

    auto raw = dual_residual_test::biased_walk_t2(1024, 8);
    std::vector<double> x(raw.begin(), raw.end());
    std::vector<double> neg = x;
    for (double& v : neg) v *= -2.5;

    // Integer order, negated, is exact in double. This is not a cast or a scale artifact.
    int order_mismatches = 0;
    for (std::size_t i = 0; i + 1 < x.size(); ++i) {
        int c = (x[i + 1] > x[i]) - (x[i + 1] < x[i]);
        int cn = (neg[i + 1] > neg[i]) - (neg[i + 1] < neg[i]);
        if (cn != -c) ++order_mismatches;
    }
    CHECK(order_mismatches == 0);

    auto e0 = dual_residual::evidence(raw.data(), raw.size());
    auto ex = dual_residual::evidence(x.data(), x.size());
    auto en = dual_residual::evidence(neg.data(), neg.size());
    CHECK(e0.confirmed == ex.confirmed);
    CHECK(e0.classical == ex.classical);
    CHECK(e0.sigma_delta == ex.sigma_delta);

    std::printf("biased_walk_t2(1024, 8)\n");
    std::printf("  original  classical=%.9g sigma=%.9g confirmed=%d\n", ex.classical, ex.sigma_delta,
                ex.confirmed ? 1 : 0);
    std::printf("  times -2.5 classical=%.9g sigma=%.9g confirmed=%d\n", en.classical, en.sigma_delta,
                en.confirmed ? 1 : 0);

    CHECK(std::fabs(ex.classical - 0.7832f) < 1e-3f);
    CHECK(en.classical == ex.classical);
    CHECK(std::fabs(ex.sigma_delta - 0.1897f) < 1e-3f);
    CHECK(en.sigma_delta == 0.f);
    CHECK(std::fabs(en.sigma_delta + ex.sigma_delta) > 0.1f);
    CHECK(ex.confirmed);
    CHECK(!en.confirmed);

    float pol[512], pol_neg[512];
    int tlen = polarity_stream_strided(x.data(), x.size(), 1, pol, 512);
    int tlen_neg = polarity_stream_strided(neg.data(), neg.size(), 1, pol_neg, 512);
    CHECK(tlen == 512);
    CHECK(tlen_neg == 512);
    int polarity_mismatches = 0;
    int zeros = 0;
    int first_zero = -1;
    for (int i = 0; i < tlen; ++i) {
        if (pol[i] != -pol_neg[i]) ++polarity_mismatches;
        if (pol[i] == 0.f) {
            ++zeros;
            if (first_zero < 0) first_zero = i;
        }
    }
    CHECK(polarity_mismatches == 0);
    CHECK(zeros == 111);
    CHECK(first_zero >= 0);
    // A tie is not above 0 on either side. A nonzero polarity flips its side.
    CHECK(!(pol[first_zero] > 0.f));
    CHECK(!(pol_neg[first_zero] > 0.f));
    int flipped_side = -1;
    for (int i = 0; i < tlen; ++i) {
        if (pol[i] != 0.f) {
            flipped_side = i;
            break;
        }
    }
    CHECK(flipped_side >= 0);
    CHECK((pol[flipped_side] > 0.f) != (pol_neg[flipped_side] > 0.f));

    int cross = crossings_above_zero(pol, tlen);
    int cross_neg = crossings_above_zero(pol_neg, tlen_neg);
    auto ev = compute(pol, tlen, 0.f);
    auto evn = compute(pol_neg, tlen_neg, 0.f);
    std::printf("  polarity zeros %d\n", zeros);
    std::printf("  crossings of (value > 0): %d -> %d\n", cross, cross_neg);
    std::printf("  n_events (even-indexed crossings) %d -> %d\n", ev.n_events, evn.n_events);
    std::printf("  even_mean %+.9g -> %+.9g  odd_mean %+.9g -> %+.9g\n", ev.even_mean, evn.even_mean,
                ev.odd_mean, evn.odd_mean);

    CHECK(cross == 232);
    CHECK(cross_neg == 150);
    CHECK(ev.n_events == 116);
    CHECK(evn.n_events == 75);
    CHECK(ev.n_events == cross / 2);
    CHECK(evn.n_events == cross_neg / 2);
    CHECK(std::fabs(ev.even_mean + 0.37931034f) < 1e-5f);
    CHECK(std::fabs(ev.odd_mean + 0.5689655f) < 1e-5f);
    CHECK(evn.even_mean == 1.f);
    CHECK(evn.odd_mean == 1.f);
    CHECK(std::fabs(ev.delta - ex.sigma_delta) < 1e-6f);
    CHECK(evn.delta == 0.f);

    // No polarity ties: the above-bit is complemented, so sigma negates.
    // On a strict ±1 stream that sigma is 0, and -0 is 0.
    float strict[8] = {1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f};
    float strict_neg[8];
    for (int i = 0; i < 8; ++i) strict_neg[i] = -strict[i];
    auto ss = compute(strict, 8, 0.f);
    auto ssn = compute(strict_neg, 8, 0.f);
    CHECK(ss.delta == 0.f);
    CHECK(ssn.delta == -ss.delta);
    CHECK(crossings_above_zero(strict, 8) == crossings_above_zero(strict_neg, 8));

    if (fails) {
        std::printf("%d FAIL(s) in sigma negation\n", fails);
        return 1;
    }
    std::printf("ALL GREEN (test_sigma_negation)\n");
    return 0;
}
