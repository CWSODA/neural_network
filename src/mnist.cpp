#include "mnist.hpp"

#include <iostream>
#include <fstream>
#include <string>

#include "onehot.hpp"

std::vector<MatrixPair> load_mnist(size_t lim, size_t skip) {
    std::ifstream img_file("../MNIST/train-images.idx3-ubyte",
                           std::ios::binary);
    std::ifstream label_file("../MNIST/train-labels.idx1-ubyte",
                             std::ios::binary);
    if (!img_file) {
        throw std::runtime_error("Unable to open MNIST image file");
    }
    if (!label_file) {
        throw std::runtime_error("Unable to open MNIST label file");
    }

    std::vector<MatrixPair> output;
    std::uint8_t val;
    std::uint8_t label;

    // ignore a few bytes
    img_file.seekg(16, std::ios::cur);
    label_file.seekg(8, std::ios::cur);
    if (skip != 0) {
        img_file.seekg(skip * 28 * 28, std::ios::cur);
        label_file.seekg(skip, std::ios::cur);
    }

    for (size_t i = 0; i < lim; i++) {
        size_t img_size = 28;
        Matrix img_mat(img_size, img_size);
        for (size_t r = 0; r < img_size; r++) {
            for (size_t c = 0; c < img_size; c++) {
                img_file.read(reinterpret_cast<char*>(&val), sizeof(val));
                img_mat.at(r, c) = val / 255.0;
            }
        }
        label_file.read(reinterpret_cast<char*>(&label), sizeof(label));
        output.push_back(
            MatrixPair(img_mat.vectorize(), num_to_onehot(label, 10)));
    }

    return output;
}

void display_mnist_img(const Matrix& mat) {
    static double threshold = 50.0 / 255.0;

    for (size_t r = 0; r < mat.get_n_rows(); r++) {
        for (size_t c = 0; c < mat.get_n_cols(); c++) {
            double val = mat.view(r, c);
            if (val > threshold)
                std::cout << "█";
            else
                std::cout << " ";
        }
        std::cout << std::endl;
    }
}