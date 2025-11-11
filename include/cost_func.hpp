#pragma once

#include <functional>

#include "matrix.hpp"

struct CostFunc {
    std::function<double(const Matrix& out, const Matrix& expected)> func;
    std::function<Matrix(const Matrix& a, const Matrix& z, const Matrix& y)>
        delta;

    CostFunc() { *this = CostFunc::CROSS_ENTROPY; }
    CostFunc(
        std::function<double(const Matrix& out, const Matrix& expected)> _func,
        std::function<Matrix(const Matrix& a, const Matrix& z, const Matrix& y)>
            _delta) {
        func = _func;
        delta = _delta;
    }

    static const CostFunc QUADRATIC_COST;
    static const CostFunc CROSS_ENTROPY;
};

inline double sigmoid(double input) { return 1.0 / (1.0 + std::exp(-input)); }
inline double sigmoid_prime(double input) {
    return sigmoid(input) * (1 - sigmoid(input));
}