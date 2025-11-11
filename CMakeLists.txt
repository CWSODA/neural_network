cmake_minimum_required(VERSION 3.10)

project(neural)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# Include ImGui as subdir
add_subdirectory(imgui)

# Add glad as lib
add_library(glad src/third_party/glad.c)

# Find GLFW
find_package(glfw3 REQUIRED)

# app is the executable
add_executable(neural 
    src/main.cpp 
    src/matrix.cpp
    src/neural_network.cpp
    src/nn_file.cpp
    src/mnist.cpp
    src/cost_func.cpp
)

include_directories(neural PRIVATE include)

# Link libs
target_link_libraries(neural 
    PRIVATE
    glad 
    glfw 
    imgui
)

target_include_directories(imgui PRIVATE /opt/homebrew/include)