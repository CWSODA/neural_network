#pragma once

#include <limits>

#include "matrix.hpp"
#include "cost_func.hpp"

struct BackpropDelta {
    std::vector<Matrix> nabla_w, nabla_b;

    void operator+=(const BackpropDelta& other) {
        // assigns if vector is empty such as when the
        // default constructor is used
        if (nabla_w.size() == 0 || nabla_b.size() == 0) {
            nabla_w = other.nabla_w;
            nabla_b = other.nabla_b;
            return;
        }

        for (size_t i = 0; i < nabla_w.size(); i++) {
            nabla_w.at(i) += other.nabla_w.at(i);
            nabla_b.at(i) += other.nabla_b.at(i);
        }
    }
};

class NeuralNetwork {
   public:
    NeuralNetwork(const std::vector<size_t>& lvl_sizes);
    NeuralNetwork(const char* filename);

    // updates weights and biases based on training_data
    // returns the elapsed time in seconds
    double update(
        const std::vector<MatrixPair>& training_data, const double eta = 1.0,
        unsigned int batch_size = std::numeric_limits<unsigned int>::digits10);
    Matrix run(const Matrix& input) const;
    unsigned int test_success(const std::vector<MatrixPair>& test_data) const;
    double test_cost(const std::vector<MatrixPair>& test_data) const;

    void save_to_file(const char* filename) const;
    void print_wb() const;

    // set lambda to positive to enable l2 regularization
    void set_l2_lambda(double val) { l2_lambda = std::max(val, 0.0); }

    CostFunc cost_func;

   private:
    std::vector<Matrix> biases;
    std::vector<Matrix> weights;

    size_t input_size;
    size_t output_size;
    size_t n_lvls;

    // enables l2 regularization if non-zero
    double l2_lambda = 0.0;

    BackpropDelta backprop(const Matrix& input, const Matrix& tgt_output) const;
};