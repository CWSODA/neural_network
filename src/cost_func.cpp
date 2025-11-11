#include "cost_func.hpp"

double quad_cost_func(const Matrix& out, const Matrix& expected) {
    if (out.get_n_cols() != expected.get_n_cols() ||
        out.get_n_rows() != expected.get_n_rows())
        throw std::invalid_argument(
            "Error::Quad_Cost_Func: Sizes do not match!");
    double cost = (out - expected)
                      .run_per_element([](double val) { return val * val; })
                      .sum();
    return cost / 2.0 / out.get_n_rows() / out.get_n_cols();
}
Matrix quad_cost_delta(const Matrix& a, const Matrix& z, const Matrix& y) {
    return (a - y).hadamard(z.run_per_element(sigmoid_prime));
}

double cross_entropy_func(const Matrix& out, const Matrix& expected) {
    if (out.get_n_cols() != expected.get_n_cols() ||
        out.get_n_rows() != expected.get_n_rows()) {
        throw std::invalid_argument(
            "Error::Cross_Entropy_Func: Sizes do not match!");
    }

    // y * ln(a) + (1-y)*ln(1-a)
    double cost = 0.0;
    for (size_t r = 0; r < out.get_n_rows(); r++) {
        for (size_t c = 0; c < out.get_n_cols(); c++) {
            double y = expected.view(r, c);
            double a = out.view(r, c);
            cost += y * std::log(a) + (1.0 - y) * std::log(1.0 - a);
        }
    }

    // take negative average of sum
    return -cost / out.get_n_rows() / out.get_n_cols();
}
Matrix cross_entropy_delta(const Matrix& a, const Matrix& z, const Matrix& y) {
    return a - y;
}

const CostFunc CostFunc::QUADRATIC_COST =
    CostFunc(quad_cost_func, quad_cost_delta);
const CostFunc CostFunc::CROSS_ENTROPY =
    CostFunc(cross_entropy_func, cross_entropy_delta);