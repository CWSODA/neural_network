#include "neural_network.hpp"

#include <stdio.h>
#include <functional>
#include <future>
#include <chrono>

#include "random.hpp"
#include "onehot.hpp"

// #define DEBUG_BATCH
// #define SINGLE_THREAD

NeuralNetwork::NeuralNetwork(const std::vector<size_t>& lvl_sizes) {
    if (lvl_sizes.size() < 2) {
        throw std::invalid_argument(
            "ERROR: Insufficient levels for neural network!");
    }
    // first and last level correspond to io
    input_size = lvl_sizes.front();
    output_size = lvl_sizes.back();
    n_lvls = lvl_sizes.size();

    // generate matrices for weights and bias
    for (size_t lvl = 1; lvl < n_lvls; lvl++) {
        size_t curr = lvl_sizes.at(lvl);
        size_t prev = lvl_sizes.at(lvl - 1);

        Matrix weight(curr, prev);
        Matrix bias(curr, 1);
        // initialize weights with small weights
        weight.run_per_element_in_place([prev](double x) {
            std::normal_distribution<double> dist(0.0, 1.0 / std::sqrt(prev));
            return dist(random_gen());
        });
        bias.run_per_element_in_place([](double x) {
            std::normal_distribution<double> dist(0.0, 1.0);
            return dist(random_gen());
        });
        weights.push_back(weight);
        biases.push_back(bias);
    }
}
double NeuralNetwork::update(const std::vector<MatrixPair>& training_data,
                             const double eta, unsigned int batch_size) {
    auto start_time = std::chrono::high_resolution_clock::now();
    if (eta <= 0) {
        printf(
            "WARNING: ETA must be greater than 0 (current value: %f), "
            "defaulting to 1.0!\n",
            eta);
    }

    if (batch_size == 0) {
        printf("WARNING: Batch size must be non-zero, defaulting to MAX!\n");
        batch_size = std::numeric_limits<unsigned int>::digits10;
    }

    // shuffles data:
    std::vector<std::reference_wrapper<const MatrixPair>> shuffled_data;
    for (const auto& data : training_data) {
        shuffled_data.push_back(data);
    }
    std::shuffle(shuffled_data.begin(), shuffled_data.end(), random_gen());

    // updates per batch
    size_t index = 0;
    while (index < shuffled_data.size()) {
        // actual number per batch
        size_t start = index;
        size_t end = std::min(index + batch_size - 1, shuffled_data.size() - 1);
        size_t n = end - start + 1;
        index = end + 1;

        // finds maximum threads allowed
        size_t n_threads = std::thread::hardware_concurrency();
        if (n_threads == 0) n_threads = 1;
#ifdef SINGLE_THREAD
        n_threads = 1;
#endif

        // sort batch into threads
        std::vector<std::future<BackpropDelta>> futures;
        // equilvalent to taking the ceil, ensuring only n_threads are needed
        size_t size_per_thread = (n + n_threads - 1) / n_threads;

        while (start <= end) {
            size_t chunk_start = start;
            size_t chunk_end = std::min(start + size_per_thread - 1, end);

            // starts the sub-threads asynchronously
            futures.emplace_back(std::async(
                std::launch::async,
                [this, chunk_start, chunk_end, &shuffled_data] {
                    BackpropDelta deltas;
                    for (size_t i = chunk_start; i <= chunk_end; i++) {
                        deltas += this->backprop(shuffled_data.at(i).get().a,
                                                 shuffled_data.at(i).get().b);
                    }
                    return deltas;
                }));
            start += size_per_thread;
        }

        // collect all futures
        BackpropDelta deltas;
        for (auto& f : futures) {
            deltas += f.get();
        }

        // updates network with deltas
        for (size_t i = 0; i < n_lvls - 1; i++) {
            // sees if l2 regularization should be applied
            if (l2_lambda > 0) {
                double l2_scaling = 1.0 - (eta * l2_lambda) / n;
                weights.at(i).scale_in_place(l2_scaling);
            }
            weights.at(i) -= deltas.nabla_w.at(i).scale(eta / n);
            biases.at(i) -= deltas.nabla_b.at(i).scale(eta / n);
        }

#ifdef DEBUG_BATCH
        printf("Batch completed!\n");
#endif
    }

    double elapsed_time =
        std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - start_time)
            .count();

    return elapsed_time;
}

BackpropDelta NeuralNetwork::backprop(const Matrix& input,
                                      const Matrix& tgt_output) const {
    if (input.get_n_rows() != input_size) {
        throw std::invalid_argument(
            "ERROR: Input dimensions in update function does not match the "
            "neural network!");
    }

    // stores all z vectors and activations
    Matrix z(0, 0);
    std::vector<Matrix> zs = {z};
    // includes input as the first element!
    std::vector<Matrix> activations = {input};
    Matrix activation = input;

    // gets an output
    for (size_t lvl = 0; lvl < n_lvls - 1; lvl++) {
        z = weights.at(lvl) * activation + biases.at(lvl);
        zs.push_back(z);
        activation = z.run_per_element(sigmoid);
        activations.push_back(activation);
    }

    // back prop
    std::vector<Matrix> nabla_w(weights.size(), Matrix(0, 0));
    std::vector<Matrix> nabla_b(biases.size(), Matrix(0, 0));

    // derivative of cost function
    Matrix delta =
        this->cost_func.delta(activations.back(), zs.back(), tgt_output);

    nabla_b.back() = delta;
    // using a(L-1) where L = n_lvls - 1
    nabla_w.back() = delta * activations.at(n_lvls - 2).transpose();

    // start from L-1 layer
    // index L = n_lvls - 1;
    // ex with 4 layers:
    // weights: 1,2,3 -> mapped layer - 1
    // a: 0,1,2,3
    for (int layer = static_cast<int>(n_lvls) - 2; layer >= 1; layer--) {
        z = zs.at(layer);
        // using weights(l+1), delta(l+1)
        // since weights is L - 1, simply use layer
        delta = (weights.at(layer).transpose() * delta)
                    .hadamard(z.run_per_element(sigmoid_prime));

        nabla_b.at(layer - 1) = delta;
        nabla_w.at(layer - 1) = delta * activations.at(layer - 1).transpose();
    }

    return BackpropDelta{nabla_w, nabla_b};
}

Matrix NeuralNetwork::run(const Matrix& input) const {
    if (input.get_n_rows() != input_size) {
        throw std::invalid_argument(
            "ERROR: Input dimensions in run function does not match the neural "
            "network!");
        return Matrix(0, 0);
    }

    // gets an output
    Matrix layer_output = input;
    for (size_t lvl = 0; lvl < n_lvls - 1; lvl++) {
        layer_output = weights.at(lvl) * layer_output + biases.at(lvl);
        layer_output = layer_output.run_per_element(sigmoid);
    }

    return layer_output;
}

unsigned int NeuralNetwork::test_success(
    const std::vector<MatrixPair>& test_data) const {
    std::vector<std::future<unsigned int>> futures;
    size_t n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) n_threads = 1;
#ifdef SINGLE_THREAD
    n_threads = 1;
#endif

    size_t size_per_thread = (test_data.size() + n_threads - 1) / n_threads;
    size_t index = 0;

    while (index < test_data.size()) {
        size_t start = index;
        size_t end =
            std::min(start + size_per_thread - 1, test_data.size() - 1);
        index = end + 1;

        // starts the sub-threads asynchronously
        futures.emplace_back(
            std::async(std::launch::async, [this, start, end, &test_data] {
                unsigned int success_count = 0;
                for (size_t i = start; i <= end; i++) {
                    Matrix output = this->run(test_data.at(i).a);
                    if (onehot_output_to_num(output) ==
                        onehot_to_num(test_data.at(i).b))
                        success_count++;
                }
                return success_count;
            }));
    }

    // collect all futures
    unsigned int success_count = 0;
    for (auto& f : futures) {
        success_count += f.get();
    }

    return success_count;
}

double NeuralNetwork::test_cost(
    const std::vector<MatrixPair>& test_data) const {
    std::vector<std::future<double>> futures;
    size_t n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) n_threads = 1;
#ifdef SINGLE_THREAD
    n_threads = 1;
#endif

    size_t size_per_thread = (test_data.size() + n_threads - 1) / n_threads;
    size_t index = 0;

    while (index < test_data.size()) {
        size_t start = index;
        size_t end =
            std::min(start + size_per_thread - 1, test_data.size() - 1);
        index = end + 1;

        // starts the sub-threads asynchronously
        futures.emplace_back(
            std::async(std::launch::async, [this, start, end, &test_data] {
                double cost = 0;
                for (size_t i = start; i <= end; i++) {
                    Matrix output = this->run(test_data.at(i).a);
                    cost += this->cost_func.func(output, test_data.at(i).b);
                }
                return cost;
            }));
    }

    // collect all futures
    double cost = 0;
    for (auto& f : futures) {
        cost += f.get();
    }

    return cost / test_data.size();
}

void NeuralNetwork::print_wb() const {
    printf("PRINTING NETWORK SETTINGS\n");
    for (size_t lvl = 0; lvl < n_lvls - 1; lvl++) {
        printf("Layer %zu weights: \n", lvl + 1);
        weights.at(lvl).print();
        printf("Layer %zu bias: \n", lvl + 1);
        biases.at(lvl).print();
    }
}