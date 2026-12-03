// Batch the legacy primitive over many 1-D series.
// Not part of `make test`. The checkpoint script compiles and calls this.
// Stdin: int32 nseries, int32 length, then nseries*length float64 values,
// series-major. Stdout: for each series, float32 classical, float32 sigma_delta,
// int32 confirmed, int32 talent.
#include "dual_residual.hpp"

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::int32_t nseries = 0, length = 0;
    std::cin.read(reinterpret_cast<char*>(&nseries), sizeof(nseries));
    std::cin.read(reinterpret_cast<char*>(&length), sizeof(length));
    if (!std::cin || nseries < 0 || length < 0) return 2;
    std::vector<double> series(static_cast<std::size_t>(nseries) * static_cast<std::size_t>(length));
    if (!series.empty()) {
        std::cin.read(reinterpret_cast<char*>(series.data()),
                      static_cast<std::streamsize>(series.size() * sizeof(double)));
        if (!std::cin) return 2;
    }
    for (std::int32_t s = 0; s < nseries; ++s) {
        const double* row = series.data() + static_cast<std::size_t>(s) * static_cast<std::size_t>(length);
        auto e = dual_residual::evidence(row, static_cast<std::size_t>(length));
        float classical = e.classical;
        float sigma = e.sigma_delta;
        std::int32_t confirmed = e.confirmed ? 1 : 0;
        std::int32_t talent = static_cast<std::int32_t>(e.suggested);
        std::cout.write(reinterpret_cast<char*>(&classical), sizeof(classical));
        std::cout.write(reinterpret_cast<char*>(&sigma), sizeof(sigma));
        std::cout.write(reinterpret_cast<char*>(&confirmed), sizeof(confirmed));
        std::cout.write(reinterpret_cast<char*>(&talent), sizeof(talent));
    }
    return 0;
}
