#version 450

layout(location = 0) in vec3 inPosition;

layout(set = 0, binding = 0, std140) uniform UniformData {
    mat4 viewProjection;
    mat4 model;
    mat4 normalMatrix;
    mat4 lightViewProjection;
} ubo;

void main() {
    gl_Position = ubo.lightViewProjection * ubo.model * vec4(inPosition, 1.0);
}
