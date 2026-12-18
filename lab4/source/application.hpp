#pragma once

#include "graphics_internal.hpp"
#include <GLFW/glfw3.h>
namespace application {

bool initialize();
void shutdown();

void update(double time, GLFWwindow* window);
void render(const graphics::internal::FrameData& fd);
void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods);
void cursorPositionCallback(GLFWwindow* window, double xpos, double ypos);
}
