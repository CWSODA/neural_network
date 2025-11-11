#include "neural_network.hpp"

#include <string>
#include <sstream>
#include <iostream>
#include <fstream>
#include <limits>
#include <iomanip>

void NeuralNetwork::save_to_file(const char* filename) const {
    std::string path = "../data/";
    path += filename;
    std::fstream file(path, std::fstream::out | std::fstream::trunc);
    if (!file) {
        throw std::runtime_error("Unable to create file to save to!");
    }
    file.clear();

    // size_t: input_size, output_size, n_lvls
    file << input_size << ' ' << output_size << ' ' << n_lvls << '\n';

    // matrices: biases, weights
    // set precision to maximum for double
    // seperate each value with whitespace
    // seperate each matrix with ---
    file << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto& mat : biases) {
        for (size_t r = 0; r < mat.get_n_rows(); r++) {
            for (size_t c = 0; c < mat.get_n_cols(); c++) {
                file << mat.view(r, c) << ' ';
            }
            file << '\n';
        }
        file << "---\n";
    }
    for (const auto& mat : weights) {
        for (size_t r = 0; r < mat.get_n_rows(); r++) {
            for (size_t c = 0; c < mat.get_n_cols(); c++) {
                file << mat.view(r, c) << ' ';
            }
            file << '\n';
        }
        file << "---\n";
    }

    file.close();
}

NeuralNetwork::NeuralNetwork(const char* filename) {
    std::string path = "../data/";
    path += filename;
    std::fstream file(path);
    if (!file) {
        throw std::runtime_error("Unable to load neural network from file!");
    }

    std::string line;
    std::getline(file, line);
    // parse: input_size, output_size, n_lvls
    std::istringstream iss(line);
    iss >> input_size >> output_size >> n_lvls;
    if (iss.fail()) throw std::runtime_error("File contains non-numeric data");

    // parse biases and weights
    for (size_t bias = 0; bias < n_lvls - 1; bias++) {
        MatData input_data;
        // reads line by line and reconstructs matrix
        while (true) {
            std::getline(file, line);
            if (line == "---") break;  // next matrix

            std::istringstream iss(line);
            std::vector<double> row_data;
            double num = 0.0;
            while (iss >> num) {
                row_data.push_back(num);
            }
            input_data.push_back(std::move(row_data));
        }
        biases.push_back(std::move(input_data));
    }
    for (size_t weight = 0; weight < n_lvls - 1; weight++) {
        MatData input_data;
        // reads line by line and reconstructs matrix
        while (true) {
            std::getline(file, line);
            if (line == "---") break;  // next matrix

            std::istringstream iss(line);
            std::vector<double> row_data;
            double num = 0.0;
            while (iss >> num) {
                row_data.push_back(num);
            }
            input_data.push_back(std::move(row_data));
        }
        weights.push_back(std::move(input_data));
    }

    file.close();
}