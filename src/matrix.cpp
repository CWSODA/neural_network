#include "matrix.hpp"

#include <iostream>
#include <stdio.h>
#include <iomanip>
#include <random>

#include "random.hpp"

Matrix::Matrix(size_t r, size_t c) : n_rows(r), n_cols(c) {
    // notation as rows, then columns
    // accessed with matrix[row][col]
    data.resize(n_rows, std::vector<double>(n_cols, 0.0));
}

Matrix::Matrix(const std::vector<std::vector<double>>& input) {
    data = input;
    n_rows = input.size();

    // resize all rows to have same column size as the largest row
    n_cols = 0;
    for (auto const& vec : data) {
        if (vec.size() > n_cols) n_cols = vec.size();
    }
    for (auto& vec : data) {
        vec.resize(n_cols, 0.0);
    }
}

Matrix Matrix::from_vec(const std::vector<double>& vec) {
    Matrix output(vec.size(), 1);
    output.n_cols = 1;
    output.n_rows = vec.size();

    for (size_t i = 0; i < vec.size(); i++) {
        output.data.at(i) = {vec[i]};
    }

    return output;
}

Matrix Matrix::operator+(const Matrix& other) const {
    if (n_rows != other.n_rows || n_cols != other.n_cols) {
        throw std::invalid_argument("Matrix addition: Size mismatch");
    }

    Matrix result(n_rows, n_cols);
    for (size_t i = 0; i < n_rows; i++) {
        for (size_t j = 0; j < n_cols; j++) {
            result.data.at(i).at(j) = data.at(i).at(j) + other.data.at(i).at(j);
        }
    }
    return result;
}
void Matrix::operator+=(const Matrix& other) {
    if (n_rows != other.n_rows || n_cols != other.n_cols) {
        throw std::invalid_argument("Matrix addition in place: Size mismatch");
    }
    for (size_t i = 0; i < n_rows; i++) {
        for (size_t j = 0; j < n_cols; j++) {
            data.at(i).at(j) += other.data.at(i).at(j);
        }
    }
}
Matrix Matrix::operator-(const Matrix& other) const {
    if (n_rows != other.n_rows || n_cols != other.n_cols) {
        throw std::invalid_argument("Matrix subtraction: Size mismatch");
    }

    Matrix result(n_rows, n_cols);
    for (size_t i = 0; i < n_rows; i++) {
        for (size_t j = 0; j < n_cols; j++) {
            result.data.at(i).at(j) = data.at(i).at(j) - other.data.at(i).at(j);
        }
    }
    return result;
}
void Matrix::operator-=(const Matrix& other) {
    if (n_rows != other.n_rows || n_cols != other.n_cols) {
        throw std::invalid_argument(
            "Matrix subtraction in place: Size mismatch");
    }
    for (size_t i = 0; i < n_rows; i++) {
        for (size_t j = 0; j < n_cols; j++) {
            data.at(i).at(j) -= other.data.at(i).at(j);
        }
    }
}
Matrix Matrix::operator*(const Matrix& other) const {
    if (n_cols != other.n_rows) {
        throw std::invalid_argument("Matrix multiplication: Size mismatch");
    }

    Matrix result(n_rows, other.n_cols);
    // i is rows, j is column
    for (size_t r = 0; r < n_rows; r++) {
        for (size_t c = 0; c < other.n_cols; c++) {
            for (size_t k = 0; k < n_cols; k++) {
                result.data.at(r).at(c) +=  //
                    this->view(r, k) * other.view(k, c);
            }
        }
    }
    return result;
}
Matrix Matrix::scale(const double& factor) const {
    Matrix result(n_rows, n_cols);
    for (size_t r = 0; r < n_rows; r++) {
        for (size_t c = 0; c < n_cols; c++) {
            result.at(r, c) = this->view(r, c) * factor;
        }
    }

    return result;
}
void Matrix::scale_in_place(const double& factor) {
    for (size_t r = 0; r < n_rows; r++) {
        for (size_t c = 0; c < n_cols; c++) {
            this->at(r, c) = this->view(r, c) * factor;
        }
    }
}
Matrix Matrix::transpose() const {
    Matrix result(n_cols, n_rows);

    for (size_t r = 0; r < n_rows; r++) {
        for (size_t c = 0; c < n_cols; c++) {
            result.at(c, r) = this->view(r, c);
        }
    }

    return result;
}
Matrix Matrix::hadamard(const Matrix& other) const {
    if (n_rows != other.n_rows || n_cols != other.n_cols) {
        throw std::invalid_argument("Matrix hadamard product: Size mismatch");
    }

    Matrix result(n_rows, n_cols);
    for (size_t r = 0; r < n_rows; r++) {
        for (size_t c = 0; c < n_cols; c++) {
            result.at(r, c) = this->view(r, c) * other.view(r, c);
        }
    }
    return result;
}
Matrix Matrix::vectorize() const {
    Matrix result(this->get_n_cols() * this->get_n_rows(), 1);

    // vectorizes row by row
    size_t index = 0;
    for (const auto& row : this->data) {
        for (const auto& num : row) {
            result.at(index, 0) = num;
            index++;
        }
    }

    return result;
}
double Matrix::squared_diff(const Matrix& other) const {
    if (n_rows != other.n_rows || n_cols != other.n_cols) {
        throw std::invalid_argument("Matrix squared sum: Size mismatch");
    }

    double result;
    for (size_t r = 0; r < n_rows; r++) {
        for (size_t c = 0; c < n_cols; c++) {
            float dist = this->view(r, c) - other.view(r, c);
            result += dist * dist;
        }
    }
    return result;
}

double Matrix::sum() const {
    double result = 0.0;
    for (const auto& row : this->data) {
        for (const auto& num : row) {
            result += num;
        }
    }

    return result;
}

Matrix Matrix::run_per_element(std::function<double(double)> func) const {
    Matrix result(n_rows, n_cols);
    for (size_t r = 0; r < n_rows; r++) {
        for (size_t c = 0; c < n_cols; c++) {
            result.at(r, c) = func(this->view(r, c));
        }
    }

    return result;
}

void Matrix::run_per_element_in_place(std::function<double(double)> func) {
    for (size_t r = 0; r < n_rows; r++) {
        for (size_t c = 0; c < n_cols; c++) {
            this->at(r, c) = func(this->view(r, c));
        }
    }
}

void Matrix::print(unsigned int precision) const {
    std::cout << std::setprecision(precision) << std::fixed;
    for (auto& vec : data) {
        for (auto num : vec) {
            std::cout << num << " ";
        }
        std::cout << std::endl;
    }
}

std::string Matrix::display_size() const {
    return std::string("Matrix size: (") + std::to_string(n_rows) + ", " +
           std::to_string(n_cols) + ")";
}

bool Matrix::is_vector() const {
    if (this->get_n_cols() != 1 || this->get_n_rows() <= 0) return false;

    return true;
}