#version 450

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

layout(set = 0, binding = 1) uniform sampler2D albedoTexture;
layout(set = 0, binding = 2) uniform sampler2DShadow shadowMap;

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec2 textureCoordinate;
layout(location = 0) out vec4 outColor;

float calculateShadow(vec3 position) {
    vec4 lightClip = ubo.lightViewProjection * vec4(position, 1.0);
    if (lightClip.w <= 0.0)
        return 1.0;

    vec3 lightNdc = lightClip.xyz / lightClip.w;
    vec2 shadowUv = lightNdc.xy * 0.5 + 0.5;
    if (lightNdc.z < 0.0 || lightNdc.z > 1.0 ||
        shadowUv.x < 0.0 || shadowUv.x > 1.0 ||
        shadowUv.y < 0.0 || shadowUv.y > 1.0) {
        return 1.0;
    }

    return texture(shadowMap, vec3(shadowUv, lightNdc.z));
}

void main() {
    if (ubo.materialTintUseTexture.w < -0.5) {
        outColor = vec4(ubo.materialTintUseTexture.rgb, 1.0);
        return;
    }

    vec3 albedo = ubo.materialTintUseTexture.w > 0.5
        ? texture(albedoTexture, textureCoordinate).rgb
        : ubo.materialTintUseTexture.rgb;

    vec3 N = normalize(worldNormal);
    vec3 V = normalize(ubo.cameraPosition.xyz - worldPosition);

    vec3 toLight = ubo.lightPosition.xyz - worldPosition;
    float distanceToLight = length(toLight);
    vec3 L = toLight / max(distanceToLight, 1.0e-4);
    vec3 fromLight = -L;
    vec3 spotDirection = normalize(ubo.lightDirection.xyz);

    float coneCosine = dot(fromLight, spotDirection);
    float spotFactor = smoothstep(
        ubo.spotlightParameters.y,
        ubo.spotlightParameters.x,
        coneCosine
    );
    float rangeFactor = clamp(
        1.0 - distanceToLight / max(ubo.spotlightParameters.z, 1.0e-3),
        0.0,
        1.0
    );
    float attenuation = 1.0 / (
        1.0 + 0.09 * distanceToLight +
        0.032 * distanceToLight * distanceToLight
    );

    vec3 ambient = albedo *
                   ubo.ambientColorIntensity.rgb *
                   ubo.ambientColorIntensity.a;

    float diffuseFactor = max(dot(N, L), 0.0);
    vec3 halfSum = L + V;
    float halfLengthSquared = dot(halfSum, halfSum);
    float shininess = max(ubo.specularShininess.w, 1.0);
    float specularFactor = 0.0;
    if (diffuseFactor > 0.0 && halfLengthSquared > 1.0e-8) {
        vec3 H = halfSum * inversesqrt(halfLengthSquared);
        specularFactor = pow(max(dot(N, H), 0.0), shininess);
    }

    float shadowVisibility = calculateShadow(worldPosition);
    vec3 diffuse = albedo * ubo.lightColorIntensity.rgb * diffuseFactor;
    vec3 specular = ubo.specularShininess.rgb *
                    ubo.lightColorIntensity.rgb * specularFactor;
    float directLight = ubo.lightColorIntensity.a *
                        spotFactor * rangeFactor * attenuation *
                        shadowVisibility;

    vec3 result = ambient + (diffuse + specular) * directLight;
    outColor = vec4(result, 1.0);
}
