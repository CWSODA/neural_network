#pragma once

#include <vector>
#include <string>
#include <span>

using MatData = std::vector<std::vector<double>>;

class Matrix {
   public:
    Matrix(size_t r, size_t c);
    Matrix(const std::vector<std::vector<double>>& input);

    // creates a vector matrix with col = 1
    [[nodiscard]]
    static Matrix from_vec(const std::vector<double>& vec);

    // operations
    [[nodiscard]] Matrix operator+(const Matrix& other) const;
    void operator+=(const Matrix& other);
    [[nodiscard]] Matrix operator-(const Matrix& other) const;
    void operator-=(const Matrix& other);
    [[nodiscard]] Matrix operator*(const Matrix& other) const;
    [[nodiscard]] Matrix transpose() const;
    [[nodiscard]] Matrix hadamard(const Matrix& other) const;
    [[nodiscard]] Matrix scale(const double& factor) const;
    void scale_in_place(const double& factor);
    [[nodiscard]] Matrix vectorize() const;

    double squared_diff(const Matrix& other) const;

    // returns sum of all elements
    double sum() const;

    Matrix run_per_element(std::function<double(double)> func) const;
    void run_per_element_in_place(std::function<double(double)> func);

    // allows editing but disallows changing size
    double& at(size_t r, size_t c) { return data.at(r).at(c); }
    double view(size_t r, size_t c) const { return data.at(r).at(c); }
    size_t get_n_rows() const { return n_rows; }
    size_t get_n_cols() const { return n_cols; }
    bool is_vector() const;

    // prints the matrix out in row/col form
    void print(unsigned int precision = 3) const;
    // returns string with row/col size
    std::string display_size() const;

   private:
    std::vector<std::vector<double>> data;
    size_t n_rows, n_cols;
};

struct MatrixPair {
    Matrix a, b;
};