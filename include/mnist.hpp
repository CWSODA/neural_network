#pragma once

#include "matrix.hpp"

std::vector<MatrixPair> load_mnist(size_t lim = 50'000, size_t skip = 0);

void display_mnist_img(const Matrix& mat);