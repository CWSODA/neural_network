#pragma once

// Header to convert between numbers and one-hot encoding
#include "matrix.hpp"

// converts output, finds maximum value
inline unsigned int onehot_output_to_num(const Matrix& mat) {
    if (!mat.is_vector()) {
        throw std::invalid_argument(
            "Error: Input matrix is not one-hot encoding!");
    }

    unsigned int result = 0;
    double max = 0.0;

    for (size_t r = 0; r < mat.get_n_rows(); r++) {
        if (mat.view(r, 0) > max) {
            result = r;
            max = mat.view(r, 0);
        }
    }

    return result;
}

// converts from guarenteed onehot
inline unsigned int onehot_to_num(const Matrix& mat) {
    if (!mat.is_vector()) {
        throw std::invalid_argument(
            "Error: Input matrix is not one-hot encoding!");
    }

    for (size_t r = 0; r < mat.get_n_rows(); r++) {
        if (mat.view(r, 0) == 1.0) {
            return r;
        }
    }
    throw std::runtime_error("No hot bit!");
    return 0;
}

inline Matrix num_to_onehot(unsigned int num, size_t size) {
    Matrix result(size, 1);

    result.at(num, 0) = 1.0;

    return result;
}