#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;

layout(set = 0, binding = 0, std140) uniform UniformData {
    mat4 viewProjection;
    mat4 model;
    mat4 normalMatrix;
    mat4 lightViewProjection;
    vec4 cameraPosition;
    vec4 ambientColorIntensity;
    vec4 lightPosition;
    vec4 lightDirection;
    vec4 lightColorIntensity;
    vec4 spotlightParameters;
    vec4 specularShininess;
    vec4 materialTintUseTexture;
} ubo;

layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;
layout(location = 2) out vec2 textureCoordinate;

void main() {
    vec4 world = ubo.model * vec4(inPosition, 1.0);
    worldPosition = world.xyz;
    worldNormal = normalize(mat3(ubo.normalMatrix) * inNormal);
    textureCoordinate = inTexCoord;
    gl_Position = ubo.viewProjection * world;
}
