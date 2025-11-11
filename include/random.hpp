#pragma once

#include <random>

// a central RNG
inline std::mt19937& random_gen() {
    // provides a random seed
    static std::random_device rd;

    // generates pseudo-random bits based on seed
    static std::mt19937 gen(rd());

    return gen;
}