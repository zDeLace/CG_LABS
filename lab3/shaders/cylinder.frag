#version 450

layout(set = 0, binding = 0, std140) uniform UniformData {
    mat4 viewProjection;
    mat4 model;
    mat4 normalMatrix;
    vec4 cameraPosition;
    vec4 ambientColorIntensity;
    vec4 directionalDirection;
    vec4 directionalColorIntensity;
    vec4 specularShininess;
} ubo;

layout(set = 0, binding = 1) uniform sampler2D albedoTexture;

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec2 textureCoordinate;
layout(location = 0) out vec4 outColor;

void main() {
    vec3 albedo = texture(albedoTexture, textureCoordinate).rgb;
    vec3 N = normalize(worldNormal);
    vec3 V = normalize(ubo.cameraPosition.xyz - worldPosition);

    vec3 ambient = albedo *
                   ubo.ambientColorIntensity.rgb *
                   ubo.ambientColorIntensity.a;

    vec3 L = normalize(-ubo.directionalDirection.xyz);
    float diffuseFactor = max(dot(N, L), 0.0);

    vec3 halfSum = L + V;
    float halfLengthSquared = dot(halfSum, halfSum);
    float shininess = max(ubo.specularShininess.w, 1.0);
    float specularFactor = 0.0;
    if (diffuseFactor > 0.0 && halfLengthSquared > 1.0e-8) {
        vec3 H = halfSum * inversesqrt(halfLengthSquared);
        specularFactor = pow(max(dot(N, H), 0.0), shininess);
    }

    vec3 diffuse = albedo *
                   ubo.directionalColorIntensity.rgb * diffuseFactor;
    vec3 specular = ubo.specularShininess.rgb *
                    ubo.directionalColorIntensity.rgb * specularFactor;

    vec3 result = ambient +
                  (diffuse + specular) * ubo.directionalColorIntensity.a;
    outColor = vec4(result, 1.0);
}
