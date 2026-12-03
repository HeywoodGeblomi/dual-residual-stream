#pragma once
// Small row-major helpers for the toy decoder. No external dependencies.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace drs {

inline double dot(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline double norm2(const double* a, int n) {
    return std::sqrt(dot(a, a, n));
}

inline double max_abs(const double* a, std::size_t n) {
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i]));
    return m;
}

inline double max_abs(const std::vector<double>& a) {
    return max_abs(a.data(), a.size());
}

inline double max_abs_diff(const double* a, const double* b, std::size_t n) {
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

inline double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return 1e300;
    return max_abs_diff(a.data(), b.data(), a.size());
}

// C = A (m x k) * B (k x n)
inline void matmul(const double* A, const double* B, double* C, int m, int k, int n) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int t = 0; t < k; ++t) s += A[i * k + t] * B[t * n + j];
            C[i * n + j] = s;
        }
    }
}

// C = A (m x k) * B^T, where B is stored as (n x k).
inline void matmul_BT(const double* A, const double* B, double* C, int m, int k, int n) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            C[i * n + j] = dot(A + i * k, B + j * k, k);
        }
    }
}

// y = A (m x n) * x
inline void matvec(const double* A, const double* x, double* y, int m, int n) {
    for (int i = 0; i < m; ++i) y[i] = dot(A + i * n, x, n);
}

// y = A^T x, A is m x n, x is m, y is n
inline void matvec_T(const double* A, const double* x, double* y, int m, int n) {
    for (int j = 0; j < n; ++j) {
        double s = 0.0;
        for (int i = 0; i < m; ++i) s += A[i * n + j] * x[i];
        y[j] = s;
    }
}

inline void identity(std::vector<double>& M, int n) {
    M.assign(static_cast<std::size_t>(n * n), 0.0);
    for (int i = 0; i < n; ++i) M[static_cast<std::size_t>(i * n + i)] = 1.0;
}

// Gaussian elimination. Returns 0 if singular at the given pivot floor.
inline double determinant(std::vector<double> M, int n) {
    double det = 1.0;
    int sign = 1;
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r) {
            if (std::fabs(M[static_cast<std::size_t>(r * n + col)]) >
                std::fabs(M[static_cast<std::size_t>(piv * n + col)])) {
                piv = r;
            }
        }
        if (std::fabs(M[static_cast<std::size_t>(piv * n + col)]) < 1e-18) return 0.0;
        if (piv != col) {
            for (int j = 0; j < n; ++j) {
                std::swap(M[static_cast<std::size_t>(piv * n + j)],
                          M[static_cast<std::size_t>(col * n + j)]);
            }
            sign = -sign;
        }
        double p = M[static_cast<std::size_t>(col * n + col)];
        det *= p;
        for (int r = col + 1; r < n; ++r) {
            double f = M[static_cast<std::size_t>(r * n + col)] / p;
            for (int j = col; j < n; ++j) {
                M[static_cast<std::size_t>(r * n + j)] -=
                    f * M[static_cast<std::size_t>(col * n + j)];
            }
        }
    }
    return sign * det;
}

inline bool invert(const std::vector<double>& M, int n, std::vector<double>& inv) {
    const int w = 2 * n;
    std::vector<double> a(static_cast<std::size_t>(n * w), 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            a[static_cast<std::size_t>(i * w + j)] = M[static_cast<std::size_t>(i * n + j)];
        }
        a[static_cast<std::size_t>(i * w + n + i)] = 1.0;
    }
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r) {
            if (std::fabs(a[static_cast<std::size_t>(r * w + col)]) >
                std::fabs(a[static_cast<std::size_t>(piv * w + col)])) {
                piv = r;
            }
        }
        if (std::fabs(a[static_cast<std::size_t>(piv * w + col)]) < 1e-14) return false;
        if (piv != col) {
            for (int j = 0; j < w; ++j) {
                std::swap(a[static_cast<std::size_t>(piv * w + j)],
                          a[static_cast<std::size_t>(col * w + j)]);
            }
        }
        double p = a[static_cast<std::size_t>(col * w + col)];
        for (int j = 0; j < w; ++j) a[static_cast<std::size_t>(col * w + j)] /= p;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            double f = a[static_cast<std::size_t>(r * w + col)];
            for (int j = 0; j < w; ++j) {
                a[static_cast<std::size_t>(r * w + j)] -=
                    f * a[static_cast<std::size_t>(col * w + j)];
            }
        }
    }
    inv.assign(static_cast<std::size_t>(n * n), 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            inv[static_cast<std::size_t>(i * n + j)] =
                a[static_cast<std::size_t>(i * w + n + j)];
        }
    }
    return true;
}

}  // namespace drs
