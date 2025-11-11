#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <vector>

const unsigned int WIN_SIZE = 28 * 20;

class Drawing {
   public:
    static Drawing& get_instance() {
        static Drawing instance;
        return instance;
    }

    double view(size_t x, size_t y) const { return data_.at(x).at(y); }
    double& at(size_t x, size_t y) { return data_.at(x).at(y); }

    std::vector<std::vector<double>> get_data() const { return data_; }

    void clear() {
        for (auto& vec : data_) {
            for (auto& val : vec) {
                val = 0.0;
            }
        }
    }

    double pen_color = 1.0f;

   private:
    // 2D array storing pixel data as greyscale
    std::vector<std::vector<double>> data_;

    Drawing() { data_ = std::vector(28, std::vector<double>(28, 0.0f)); }
};

void framebuffer_size_callback(GLFWwindow* window, int width, int height) {
    glViewport(0, 0, width, height);
}

void cursor_callback(GLFWwindow* window, double xpos, double ypos) {}

void process_input(GLFWwindow* window) {
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
        glfwSetWindowShouldClose(window, true);
    }

    if (glfwGetKey(window, GLFW_KEY_C) == GLFW_PRESS) {
        Drawing::get_instance().clear();
    }

    static bool e_key_toggle = false;
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS && !e_key_toggle) {
        Drawing::get_instance().pen_color =
            std::abs(Drawing::get_instance().pen_color - 1.0);
        e_key_toggle = true;
    }
    if (glfwGetKey(window, GLFW_KEY_E) != GLFW_PRESS) {
        e_key_toggle = false;
    }

    if (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
        double x, y;
        glfwGetCursorPos(window, &x, &y);

        if (x <= WIN_SIZE && y <= WIN_SIZE && x >= 0 && y >= 0) {
            // convert (0 -> WIN_SIZE) to (0 -> 28)
            float pixel_size = WIN_SIZE / 28.0;
            x = x / pixel_size;
            y = y / pixel_size;

            // hard cap
            size_t p_x = std::min(static_cast<size_t>(x), 27ul);
            size_t p_y = std::min(static_cast<size_t>(y), 27ul);

            Drawing::get_instance().at(p_x, p_y) =
                Drawing::get_instance().pen_color;
        }
    }
}