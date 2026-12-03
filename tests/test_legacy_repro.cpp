// The legacy 1-D path is the upstream primitive, unmodified.
// These vectors and goldens are the ones pinned in dual-residual
// tests/test_table_lock.cpp and verify/expected_results.json at the
// source commit recorded in the README.
//
// Compile:
//   g++ -std=c++17 -O2 -Iinclude -Ilegacy -Ilegacy/tests tests/test_legacy_repro.cpp -o test_legacy_repro

#include "drs/channel.hpp"
#include "dual_residual.hpp"
#include "dual_residual_prod.hpp"
#include "dual_residual_relational.hpp"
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

static bool same_evidence(const dual_residual::Evidence& a, const dual_residual::Evidence& b) {
    if (a.confirmed != b.confirmed) return false;
    if (a.suggested != b.suggested) return false;
    if (std::fabs(a.classical - b.classical) > 1e-6f) return false;
    if (std::fabs(a.sigma_delta - b.sigma_delta) > 1e-6f) return false;
    return true;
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

static void print_ev(const char* name, const dual_residual::Evidence& e) {
    std::printf("  %s confirmed=%d talent=%s classical=%.9g sigma_delta=%.9g\n", name,
                e.confirmed ? 1 : 0, talent_name(e.suggested), e.classical, e.sigma_delta);
}

// One residual coordinate carries the legacy array. The channel measurement
// must call the same primitive and match it.
static void check_channel_bridge(const std::vector<int64_t>& a, const dual_residual::Evidence& legacy) {
    drs::Config cfg;
    cfg.n_layers = 1;
    cfg.n_tokens = static_cast<int>(a.size());
    cfg.d_model = 1;
    cfg.n_heads = 1;
    cfg.n_groups = 1;
    cfg.d_k = 2;
    cfg.d_v = 1;
    cfg.d_ff = 1;
    cfg.vocab = 1;
    drs::Trace tr;
    tr.residual.assign(1, std::vector<double>(a.size(), 0.0));
    for (std::size_t i = 0; i < a.size(); ++i) tr.residual[0][i] = static_cast<double>(a[i]);
    auto measured = drs::measure_channel(drs::Channel::ResidualRaw, tr, cfg);
    CHECK(measured.size() == 1);
    if (measured.size() == 1) CHECK(same_evidence(measured[0].evidence, legacy));
}

int main() {
    using namespace dual_residual;
    using namespace dual_residual_test;

    {
        auto a = sorted(1024);
        auto e = evidence(a.data(), a.size());
        print_ev("sorted", e);
        CHECK(!e.confirmed);
        CHECK(e.suggested == Talent::None);
        CHECK(same_evidence(e, prod::evidence(a.data(), a.size())));
        CHECK(same_evidence(e, relational::evidence(a.data(), a.size())));
        check_channel_bridge(a, e);
    }
    {
        auto a = reverse(1024);
        auto e = evidence(a.data(), a.size());
        print_ev("reverse", e);
        CHECK(!e.confirmed);
        CHECK(e.suggested == Talent::None);
        check_channel_bridge(a, e);
    }
    {
        auto a = equal_heavy(1024);
        auto e = evidence(a.data(), a.size());
        print_ev("equal_heavy", e);
        CHECK(!e.confirmed);
        CHECK(e.suggested == Talent::None);
        check_channel_bridge(a, e);
    }
    {
        auto a = noisy_ramp_confirmed(1024, 42);
        auto e = evidence(a.data(), a.size());
        print_ev("noisy_ramp_confirmed_1024_seed_42", e);
        CHECK(e.confirmed);
        CHECK(e.suggested == Talent::T3);
        CHECK(std::fabs(e.classical - 0.962891f) < 1e-5f);
        CHECK(std::fabs(e.sigma_delta + 0.092215f) < 1e-4f);
        CHECK(same_evidence(e, prod::evidence(a.data(), a.size())));
        CHECK(same_evidence(e, relational::evidence(a.data(), a.size())));
        check_channel_bridge(a, e);
    }
    {
        auto a = biased_walk_t2(1024, 8);
        auto e = evidence(a.data(), a.size());
        print_ev("biased_walk_t2_1024_seed_8", e);
        CHECK(e.confirmed);
        CHECK(e.suggested == Talent::T2);
        CHECK(std::fabs(e.classical - 0.7832f) < 1e-3f);
        CHECK(std::fabs(e.sigma_delta - 0.1897f) < 1e-3f);
        check_channel_bridge(a, e);
    }
    {
        auto a = moderate_local_disorder(1024, 0xB0B0);
        auto e = evidence(a.data(), a.size());
        print_ev("moderate_local_disorder_1024_seed_0xB0B0", e);
        CHECK(!e.confirmed);
        CHECK(e.suggested == Talent::None);
        CHECK(std::fabs(e.classical - 1.0f) < 1e-6f);
        CHECK(std::fabs(e.sigma_delta) < 1e-6f);
        check_channel_bridge(a, e);
    }
    {
        auto a = all_ties(64);
        auto e = evidence(a.data(), a.size());
        print_ev("all_ties", e);
        CHECK(!e.confirmed);
        CHECK(e.classical == 0.f);
        CHECK(e.sigma_delta == 0.f);
        check_channel_bridge(a, e);
    }

    if (fails) {
        std::printf("%d FAIL(s) in legacy reproduction\n", fails);
        return 1;
    }
    std::printf("ALL GREEN (test_legacy_repro)\n");
    return 0;
}
