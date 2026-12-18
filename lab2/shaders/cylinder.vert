#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;

layout(set = 0, binding = 0, std140) uniform UniformData {
    mat4 viewProjection;
    mat4 model;
    mat4 normalMatrix;
    vec4 cameraPosition;
    vec4 ambientColorIntensity;
    vec4 directionalDirection;
    vec4 directionalColorIntensity;
    vec4 albedo;
    vec4 specularShininess;
} ubo;

layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;

void main() {
    vec4 world = ubo.model * vec4(inPosition, 1.0);
    worldPosition = world.xyz;
    worldNormal = normalize(mat3(ubo.normalMatrix) * inNormal);
    gl_Position = ubo.viewProjection * world;
}
