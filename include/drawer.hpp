#pragma once

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include "win_manager.hpp"
#include "shader.hpp"
#include "mnist.hpp"

void run_drawer(const NeuralNetwork& net) {
    if (!glfwInit()) throw std::runtime_error("Unable to start glfw!");

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_RESIZABLE, GL_FALSE);

    GLFWwindow* window =
        glfwCreateWindow(WIN_SIZE, WIN_SIZE, "LING DRAWER", NULL, NULL);
    GLFWwindow* imgui_window =
        glfwCreateWindow(WIN_SIZE, WIN_SIZE, "DRAWER INFO", NULL, NULL);
    if (!window || !imgui_window) {
        const char* description;
        int code = glfwGetError(&description);
        printf("GLFW Error: %s (Code %d)\n", description, code);
        glfwTerminate();
        throw std::runtime_error("ERROR");
    }
    glfwMakeContextCurrent(window);

    int x_pos_start = 150;
    int y_pos_start = 150;
    glfwSetWindowPos(window, x_pos_start, y_pos_start);
    glfwSetWindowPos(imgui_window, x_pos_start + WIN_SIZE, y_pos_start);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
        throw std::runtime_error("Failed to initialize GLAD!");

    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    glfwSetCursorPosCallback(window, cursor_callback);
    gladLoadGL();
    /* END OF WINDOW CREATION */

    /* SETUP IMGUI */
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    ImGui_ImplGlfw_InitForOpenGL(imgui_window, true);
    ImGui_ImplOpenGL3_Init();

    // FRAME BUFFERS
    unsigned int fbo, frame_tex;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenTextures(1, &frame_tex);
    glBindTexture(GL_TEXTURE_2D, frame_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, 28, 28, 0, GL_RGB, GL_UNSIGNED_BYTE,
                 NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           frame_tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("Framebuffer error");
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // SETUP BUFFERS
    // point buffer
    unsigned int VAO;
    glGenVertexArrays(1, &VAO);
    glBindVertexArray(VAO);

    // grid line buffer
    std::vector<float> h_line_verts = {-1.0f, 0.0f, 1.0f, 0.0f};
    unsigned int h_line_VAO, h_line_VBO;
    glGenVertexArrays(1, &h_line_VAO);
    glBindVertexArray(h_line_VAO);
    glGenBuffers(1, &h_line_VBO);
    glBindBuffer(GL_ARRAY_BUFFER, h_line_VBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(float) * h_line_verts.size(),
                 h_line_verts.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(float) * 2,
                          (void*)0);
    glEnableVertexAttribArray(0);

    std::vector<float> v_line_verts = {0.0f, -1.0f, 0.0f, 1.0f};
    unsigned int v_line_VAO, v_line_VBO;
    glGenVertexArrays(1, &v_line_VAO);
    glBindVertexArray(v_line_VAO);
    glGenBuffers(1, &v_line_VBO);
    glBindBuffer(GL_ARRAY_BUFFER, v_line_VBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(float) * v_line_verts.size(),
                 v_line_verts.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(float) * 2,
                          (void*)0);
    glEnableVertexAttribArray(0);

    // SETUP SHADERS
    Shader simple_shader("../src/shaders/vert/simple.vert",
                         "../src/shaders/frag/simple.frag");
    Shader line_shader("../src/shaders/vert/line.vert",
                       "../src/shaders/frag/simple.frag");

    while (!glfwWindowShouldClose(window)) {
        glfwMakeContextCurrent(window);
        glDisable(GL_DEPTH_TEST);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glViewport(0, 0, 28, 28);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        // RENDER
        // draw points
        glBindVertexArray(VAO);
        simple_shader.use();
        glPointSize(1.0f);
        for (size_t x = 0; x < 28; x++) {
            for (size_t y = 0; y < 28; y++) {
                double color = Drawing::get_instance().view(x, y);

                // position is in screen space of -1 to 1
                // map (0 -> 28) to (-1 -> 1)
                // note that screen space y increases up the screen
                // this is opposite the direction the indexing works
                glm::vec2 pos;
                pos.x = (static_cast<float>(x) - 13.5f) / 13.5f;
                pos.y = -(static_cast<float>(y) - 13.5f) / 13.5f;
                simple_shader.set_vec2("a_pos", pos);

                // black lines are stored as high so color is inverted
                simple_shader.set_vec3("a_color", glm::vec3(1.0 - color));
                glDrawArrays(GL_POINTS, 0, 1);
            }
        }

        // blit to default framebuffer
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        glBlitFramebuffer(0, 0, 28, 28, 0, 0, WIN_SIZE * 2, WIN_SIZE * 2,
                          GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, WIN_SIZE * 2, WIN_SIZE * 2);

        // Draw grid lines
        line_shader.use();
        line_shader.set_vec3("a_color", glm::vec3(0.2f));
        glLineWidth(10.0f);

        glBindVertexArray(h_line_VAO);
        for (int i = 0; i <= 27; i++) {
            // 28 pixels, 27 lines to split the screen
            float offset = i / 28.0;
            offset = 2.0 * (offset - 0.5);
            line_shader.set_vec2("offset", glm::vec2(0.0f, offset));
            glDrawArrays(GL_LINES, 0, 2);
        }
        glBindVertexArray(v_line_VAO);
        for (int i = 0; i <= 27; i++) {
            // 28 pixels, 27 lines to split the screen
            float offset = i / 28.0;
            offset = 2.0 * (offset - 0.5);
            line_shader.set_vec2("offset", glm::vec2(offset, 0.0f));
            glDrawArrays(GL_LINES, 0, 2);
        }

        // Classify number
        Matrix input(Drawing::get_instance().get_data());
        input = input.transpose().vectorize();
        int guess = onehot_output_to_num(net.run(input));

        // IMGUI STUFF
        glfwMakeContextCurrent(imgui_window);
        glDisable(GL_DEPTH_TEST);
        glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        // new IMGUI frame
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(WIN_SIZE, WIN_SIZE));

        ImGui::Begin("Drawer", NULL,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                         ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                         ImGuiWindowFlags_NoBringToFrontOnFocus |
                         ImGuiWindowFlags_NoNavFocus);
        ImGui::SetWindowFontScale(1.5f);
        ImGui::Text("START DRAWING!");
        ImGui::Separator();
        ImGui::Text("Super Smart AI Guess:");
        ImGui::SetWindowFontScale(40.0f);
        float text_x = (WIN_SIZE - ImGui::CalcTextSize("9").x) * 0.5f;
        ImGui::SetCursorPosX(text_x);
        ImGui::Text("%d", guess);
        ImGui::End();

        // IMGUI RENDER
        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwPollEvents();
        glfwSwapBuffers(window);
        glfwSwapBuffers(imgui_window);
        process_input(window);
    }

    // IMGUI Shutdown
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}