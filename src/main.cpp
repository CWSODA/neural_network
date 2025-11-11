#include <iostream>
#include <thread>

#include "matrix.hpp"
#include "neural_network.hpp"
#include "onehot.hpp"
#include "mnist.hpp"
#include "drawer.hpp"

// #define XOR
#define FOUR_BIT_DECODER
// #define MNIST
#define MNIST_OUTPUT

int main() {
    // set up glfw
    run_drawer(NeuralNetwork("mnist_60_50_l2"));
    return 0;

    printf("Launching neural network program\n");
    printf("Using all available %d cores\n",
           std::thread::hardware_concurrency());

#ifdef XOR
    //  train with xor
    NeuralNetwork net({2, 2, 1});
    std::vector<MatrixPair> training_data = {
        MatrixPair(Matrix::from_vec({0, 0}), Matrix::from_vec({0})),
        MatrixPair(Matrix::from_vec({0, 1}), Matrix::from_vec({1})),
        MatrixPair(Matrix::from_vec({1, 0}), Matrix::from_vec({1})),
        MatrixPair(Matrix::from_vec({1, 1}), Matrix::from_vec({0})),
    };
    auto& test_data = training_data;
#endif

#ifdef FOUR_BIT_DECODER
    // train with 4-bit decoder
    NeuralNetwork net({4, 4, 16});
    std::vector<MatrixPair> training_data = {
        // clang-format off
        MatrixPair(Matrix::from_vec({0, 0, 0, 0}), num_to_onehot(0,16)), 
        MatrixPair(Matrix::from_vec({0, 0, 0, 1}), num_to_onehot(1,16)), 
        MatrixPair(Matrix::from_vec({0, 0, 1, 0}), num_to_onehot(1,16)), 
        MatrixPair(Matrix::from_vec({0, 0, 1, 1}), num_to_onehot(5,16)),

        MatrixPair(Matrix::from_vec({0, 1, 0, 0}), num_to_onehot(15,16)), 
        MatrixPair(Matrix::from_vec({0, 1, 0, 1}), num_to_onehot(8,16)), 
        MatrixPair(Matrix::from_vec({0, 1, 1, 0}), num_to_onehot(0,16)), 
        MatrixPair(Matrix::from_vec({0, 1, 1, 1}), num_to_onehot(10,16)),

        MatrixPair(Matrix::from_vec({1, 0, 0, 0}), num_to_onehot(9,16)), 
        MatrixPair(Matrix::from_vec({1, 0, 0, 1}), num_to_onehot(3,16)), 
        MatrixPair(Matrix::from_vec({1, 0, 1, 0}), num_to_onehot(4,16)), 
        MatrixPair(Matrix::from_vec({1, 0, 1, 1}), num_to_onehot(6,16)),

        MatrixPair(Matrix::from_vec({1, 1, 0, 0}), num_to_onehot(12,16)), 
        MatrixPair(Matrix::from_vec({1, 1, 0, 1}), num_to_onehot(11,16)), 
        MatrixPair(Matrix::from_vec({1, 1, 1, 0}), num_to_onehot(2,16)), 
        MatrixPair(Matrix::from_vec({1, 1, 1, 1}), num_to_onehot(14,16)),
        // clang-format on
    };
    auto& test_data = training_data;
#endif

#ifdef MNIST
    printf("Loading MNIST dataset!\n");
    const unsigned int training_size = 50'000;
    const unsigned int test_size = 10'000;

    auto training_data = load_mnist(training_size);
    auto test_data = load_mnist(test_size, training_size);
    // auto& test_data = training_data;

    // create network from file or from scratch
    // NeuralNetwork net({28 * 28, 60, 50, 10});
    NeuralNetwork net({28 * 28, 16, 16, 10});
    // NeuralNetwork net("mnist_16_16");
    // NeuralNetwork net("mnist_16_16_l2");
    // NeuralNetwork net("mnist_60_50_l2");
    net.set_l2_lambda(1e-3);

    printf("Finished loading MNIST data\n");
    printf("Pretraining Run | Success Rate: (%d/%zu)\n",
           net.test_success(test_data), test_data.size());
#endif

    printf("Updating neural network!\n");
    double eta = 0.3;
    size_t batch_size = 1;
    unsigned int epoch_count = 0;
    unsigned int epoch_limit = 10'000;
    while (true) {
        double elasped_time = net.update(training_data, eta, batch_size);

        unsigned int success_count = net.test_success(test_data);
        if (epoch_count % 1 == 0) {
            printf("Epoch: %3d | Success Rate: (%d/%zu) | Elapsed Time: %fs\n",
                   epoch_count, success_count, test_data.size(), elasped_time);
        }

#if defined(MNIST) && defined(MNIST_OUTPUT)
        net.save_to_file(
            (std::string("mnist_temp/mnist") + std::to_string(epoch_count))
                .c_str());
#endif
        if (success_count == test_data.size()) break;
        if (epoch_count == epoch_limit) break;
        epoch_count++;
    }

    printf("Training completed!\n");

    // unsigned int count = 0;
    // printf("Printing outputs: \n");
    // for (auto& pair : training_data) {
    //     Matrix output = net.run(pair.a);
    //     printf("Output for data point (%u): %u\n", ++count,
    //            onehot_output_to_num(output));
    // }

    net.save_to_file("test");

    return 0;
}