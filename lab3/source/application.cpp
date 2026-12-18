#define GLFW_INCLUDE_NONE
#include "application.hpp"

#include <imgui.h>
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <GLFW/glfw3.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <vector>

namespace application {
namespace {

constexpr uint32_t CYLINDER_SEGMENTS = 50;
constexpr uint32_t MODEL_COUNT = 1;
constexpr float PI = 3.14159265358979323846f;
constexpr float CAMERA_NEAR = 0.1f;
constexpr float CAMERA_FAR = 100.0f;
constexpr const char* TEXTURE_PATH = "textures/cylinder.png";

struct Vec3 { float x, y, z; };
struct alignas(16) Mat4 { float v[16]{}; };

struct Vertex {
    float position[3];
    float normal[3];
    float texCoord[2];
};

struct alignas(16) UniformData {
    Mat4 viewProjection;
    Mat4 model;
    Mat4 normalMatrix;
    float cameraPosition[4];
    float ambientColorIntensity[4];
    float directionalDirection[4];
    float directionalColorIntensity[4];
    float specularShininess[4];
};

static_assert(sizeof(Vec3) == 12);
static_assert(sizeof(Vertex) == 32);
static_assert(sizeof(Mat4) == 64);
static_assert(offsetof(UniformData, viewProjection) == 0);
static_assert(offsetof(UniformData, model) == 64);
static_assert(offsetof(UniformData, normalMatrix) == 128);
static_assert(offsetof(UniformData, cameraPosition) == 192);
static_assert(offsetof(UniformData, ambientColorIntensity) == 208);
static_assert(offsetof(UniformData, directionalDirection) == 224);
static_assert(offsetof(UniformData, directionalColorIntensity) == 240);
static_assert(offsetof(UniformData, specularShininess) == 256);
static_assert(sizeof(UniformData) == 272);

VkBuffer vertexBuffer = VK_NULL_HANDLE;
VmaAllocation vertexAllocation = VK_NULL_HANDLE;
VkBuffer indexBuffer = VK_NULL_HANDLE;
VmaAllocation indexAllocation = VK_NULL_HANDLE;
uint32_t indexCount = 0;

VkBuffer uniformBuffer = VK_NULL_HANDLE;
VmaAllocation uniformAllocation = VK_NULL_HANDLE;
void* uniformMapped = nullptr;
VkDeviceSize uniformStride = 0;
VkDeviceSize uniformBufferSize = 0;

VkImage textureImage = VK_NULL_HANDLE;
VmaAllocation textureAllocation = VK_NULL_HANDLE;
VkImageView textureImageView = VK_NULL_HANDLE;
VkSampler textureSampler = VK_NULL_HANDLE;

VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

Vec3 cameraPosition{0.0f, 0.0f, 5.0f};
float cameraYaw = -90.0f;
float cameraPitch = 0.0f;
float cameraFov = 60.0f;
float mouseSensitivity = 0.12f;
float cameraMoveSpeed = 3.0f;
bool isDragging = false;
double lastMouseX = 0.0;
double lastMouseY = 0.0;

Vec3 directionalDirection{-0.4f, -1.0f, -0.3f};
Vec3 directionalColor{1.0f, 0.94f, 0.82f};
float directionalIntensity = 1.4f;
bool directionalEnabled = true;

Vec3 ambientColor{0.22f, 0.25f, 0.32f};
float ambientIntensity = 0.22f;
bool ambientEnabled = true;

Vec3 materialSpecular{1.0f, 1.0f, 1.0f};
float materialShininess = 48.0f;

Vec3 add(Vec3 a, Vec3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3 sub(Vec3 a, Vec3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3 mul(Vec3 a, float s) {
    return {a.x * s, a.y * s, a.z * s};
}

float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(Vec3 a, Vec3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

float length(Vec3 a) {
    return std::sqrt(dot(a, a));
}

Vec3 normalize(Vec3 a) {
    const float len = length(a);
    if (len < 1.0e-6f)
        return {0.0f, -1.0f, 0.0f};
    return mul(a, 1.0f / len);
}

float radians(float degrees) {
    return degrees * PI / 180.0f;
}

Mat4 identity() {
    Mat4 m{};
    m.v[0] = m.v[5] = m.v[10] = m.v[15] = 1.0f;
    return m;
}

Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 result{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            for (int k = 0; k < 4; ++k) {
                result.v[col * 4 + row] +=
                    a.v[k * 4 + row] * b.v[col * 4 + k];
            }
        }
    }
    return result;
}

Mat4 perspective(float fovy, float aspect, float nearZ, float farZ) {
    Mat4 m{};
    const float f = 1.0f / std::tan(fovy * 0.5f);
    m.v[0] = f / aspect;
    m.v[5] = -f;
    m.v[10] = farZ / (nearZ - farZ);
    m.v[11] = -1.0f;
    m.v[14] = (farZ * nearZ) / (nearZ - farZ);
    return m;
}

Vec3 cameraForward() {
    const float yaw = radians(cameraYaw);
    const float pitch = radians(cameraPitch);
    return normalize({
        std::cos(yaw) * std::cos(pitch),
        std::sin(pitch),
        std::sin(yaw) * std::cos(pitch)
    });
}

Mat4 lookAt(Vec3 eye, Vec3 center, Vec3 worldUp) {
    const Vec3 forward = normalize(sub(center, eye));
    const Vec3 right = normalize(cross(forward, worldUp));
    const Vec3 up = cross(right, forward);

    Mat4 m = identity();
    m.v[0] = right.x;    m.v[4] = right.y;    m.v[8]  = right.z;
    m.v[1] = up.x;       m.v[5] = up.y;       m.v[9]  = up.z;
    m.v[2] = -forward.x; m.v[6] = -forward.y; m.v[10] = -forward.z;
    m.v[12] = -dot(right, eye);
    m.v[13] = -dot(up, eye);
    m.v[14] = dot(forward, eye);
    return m;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                  VkBuffer& buffer, VmaAllocation& allocation,
                  void** mapped = nullptr) {
    auto& context = graphics::internal::context;

    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = std::max<VkDeviceSize>(size, 16);
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
    if (mapped)
        allocationInfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VmaAllocationInfo resultInfo{};
    if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocationInfo,
                        &buffer, &allocation, &resultInfo) != VK_SUCCESS) {
        return false;
    }

    if (mapped) {
        *mapped = resultInfo.pMappedData;
        if (*mapped == nullptr) {
            vmaDestroyBuffer(context.allocator, buffer, allocation);
            buffer = VK_NULL_HANDLE;
            allocation = VK_NULL_HANDLE;
            return false;
        }
    }

    return true;
}

bool uploadBuffer(VmaAllocation allocation, const void* source, VkDeviceSize size) {
    auto& context = graphics::internal::context;
    void* destination = nullptr;

    if (vmaMapMemory(context.allocator, allocation, &destination) != VK_SUCCESS)
        return false;

    std::memcpy(destination, source, static_cast<size_t>(size));
    const VkResult flushResult =
        vmaFlushAllocation(context.allocator, allocation, 0, size);
    vmaUnmapMemory(context.allocator, allocation);
    return flushResult == VK_SUCCESS;
}

bool immediateSubmit(const std::function<void(VkCommandBuffer)>& record) {
    auto& context = graphics::internal::context;

    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = context.graphics_queue_index;
    if (vkCreateCommandPool(context.device, &poolInfo, nullptr,
                            &commandPool) != VK_SUCCESS) {
        return false;
    }

    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo allocateInfo{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
    };
    allocateInfo.commandPool = commandPool;
    allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocateInfo.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(context.device, &allocateInfo,
                                 &commandBuffer) != VK_SUCCESS) {
        vkDestroyCommandPool(context.device, commandPool, nullptr);
        return false;
    }

    VkCommandBufferBeginInfo beginInfo{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
        vkDestroyCommandPool(context.device, commandPool, nullptr);
        return false;
    }

    record(commandBuffer);

    if (vkEndCommandBuffer(commandBuffer) != VK_SUCCESS) {
        vkDestroyCommandPool(context.device, commandPool, nullptr);
        return false;
    }

    VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;

    const VkResult submitResult = vkQueueSubmit(
        context.graphics_queue, 1, &submitInfo, VK_NULL_HANDLE);
    const VkResult waitResult = submitResult == VK_SUCCESS
        ? vkQueueWaitIdle(context.graphics_queue)
        : submitResult;

    vkDestroyCommandPool(context.device, commandPool, nullptr);
    return waitResult == VK_SUCCESS;
}

bool copyBuffer(VkBuffer source, VkBuffer destination, VkDeviceSize size) {
    return immediateSubmit([&](VkCommandBuffer commandBuffer) {
        VkBufferCopy copyRegion{};
        copyRegion.srcOffset = 0;
        copyRegion.dstOffset = 0;
        copyRegion.size = size;
        vkCmdCopyBuffer(commandBuffer, source, destination, 1, &copyRegion);
    });
}

bool createDeviceLocalBuffer(const void* source, VkDeviceSize size,
                             VkBufferUsageFlags finalUsage,
                             VkBuffer& buffer, VmaAllocation& allocation) {
    auto& context = graphics::internal::context;

    VkBuffer stagingBuffer = VK_NULL_HANDLE;
    VmaAllocation stagingAllocation = VK_NULL_HANDLE;
    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      stagingBuffer, stagingAllocation)) {
        return false;
    }

    if (!uploadBuffer(stagingAllocation, source, size)) {
        vmaDestroyBuffer(context.allocator, stagingBuffer, stagingAllocation);
        return false;
    }

    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = size;
    bufferInfo.usage = finalUsage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocationInfo,
                        &buffer, &allocation, nullptr) != VK_SUCCESS) {
        vmaDestroyBuffer(context.allocator, stagingBuffer, stagingAllocation);
        return false;
    }

    const bool copied = copyBuffer(stagingBuffer, buffer, size);
    vmaDestroyBuffer(context.allocator, stagingBuffer, stagingAllocation);

    if (!copied) {
        vmaDestroyBuffer(context.allocator, buffer, allocation);
        buffer = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;
        return false;
    }

    return true;
}

bool createCylinderGeometry() {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    constexpr uint32_t SIDE_RING_SIZE = CYLINDER_SEGMENTS + 1;

    vertices.reserve(SIDE_RING_SIZE * 2 + CYLINDER_SEGMENTS * 2 + 2);
    indices.reserve(CYLINDER_SEGMENTS * 12);

    for (uint32_t ring = 0; ring < 2; ++ring) {
        const float y = ring == 0 ? -1.0f : 1.0f;
        for (uint32_t i = 0; i <= CYLINDER_SEGMENTS; ++i) {
            const float u = static_cast<float>(i) /
                            static_cast<float>(CYLINDER_SEGMENTS);
            const float angle = 2.0f * PI * u;
            const float x = std::cos(angle);
            const float z = std::sin(angle);
            vertices.push_back({{x, y, z}, {x, 0.0f, z}, {u, static_cast<float>(ring)}});
        }
    }

    const uint32_t bottomRingStart = static_cast<uint32_t>(vertices.size());
    for (uint32_t i = 0; i < CYLINDER_SEGMENTS; ++i) {
        const float angle = 2.0f * PI * static_cast<float>(i) /
                            static_cast<float>(CYLINDER_SEGMENTS);
        const float x = std::cos(angle);
        const float z = std::sin(angle);
        vertices.push_back({{x, -1.0f, z}, {0.0f, -1.0f, 0.0f},
                            {0.5f + x * 0.5f, 0.5f + z * 0.5f}});
    }
    const uint32_t bottomCenter = static_cast<uint32_t>(vertices.size());
    vertices.push_back({{0.0f, -1.0f, 0.0f}, {0.0f, -1.0f, 0.0f}, {0.5f, 0.5f}});

    const uint32_t topRingStart = static_cast<uint32_t>(vertices.size());
    for (uint32_t i = 0; i < CYLINDER_SEGMENTS; ++i) {
        const float angle = 2.0f * PI * static_cast<float>(i) /
                            static_cast<float>(CYLINDER_SEGMENTS);
        const float x = std::cos(angle);
        const float z = std::sin(angle);
        vertices.push_back({{x, 1.0f, z}, {0.0f, 1.0f, 0.0f},
                            {0.5f + x * 0.5f, 0.5f + z * 0.5f}});
    }
    const uint32_t topCenter = static_cast<uint32_t>(vertices.size());
    vertices.push_back({{0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.5f, 0.5f}});

    for (uint32_t i = 0; i < CYLINDER_SEGMENTS; ++i) {
        const uint32_t next = i + 1;
        const uint32_t top = SIDE_RING_SIZE + i;
        const uint32_t topNext = SIDE_RING_SIZE + next;

        indices.insert(indices.end(), {i, top, topNext, i, topNext, next});

        const uint32_t capNext = (i + 1) % CYLINDER_SEGMENTS;
        indices.insert(indices.end(), {bottomCenter,
                                       bottomRingStart + i,
                                       bottomRingStart + capNext});
        indices.insert(indices.end(), {topCenter,
                                       topRingStart + capNext,
                                       topRingStart + i});
    }

    indexCount = static_cast<uint32_t>(indices.size());

    if (!createDeviceLocalBuffer(vertices.data(),
                                 vertices.size() * sizeof(Vertex),
                                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                 vertexBuffer, vertexAllocation)) {
        return false;
    }

    if (!createDeviceLocalBuffer(indices.data(),
                                 indices.size() * sizeof(uint32_t),
                                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                 indexBuffer, indexAllocation)) {
        return false;
    }

    std::cout << "Cylinder geometry: " << vertices.size() << " vertices, "
              << indexCount / 3 << " triangles in device-local memory\n";
    return true;
}

bool createTextureResources() {
    auto& context = graphics::internal::context;

    stbi_set_flip_vertically_on_load(1);
    int width = 0;
    int height = 0;
    int sourceChannels = 0;
    stbi_uc* pixels = stbi_load(TEXTURE_PATH, &width, &height,
                                &sourceChannels, STBI_rgb_alpha);
    if (pixels == nullptr || width <= 0 || height <= 0) {
        std::cerr << "Failed to load texture " << TEXTURE_PATH << ": "
                  << stbi_failure_reason() << '\n';
        if (pixels)
            stbi_image_free(pixels);
        return false;
    }

    const VkDeviceSize imageSize = static_cast<VkDeviceSize>(width) *
                                   static_cast<VkDeviceSize>(height) * 4;

    VkBuffer stagingBuffer = VK_NULL_HANDLE;
    VmaAllocation stagingAllocation = VK_NULL_HANDLE;
    if (!createBuffer(imageSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      stagingBuffer, stagingAllocation)) {
        stbi_image_free(pixels);
        return false;
    }

    if (!uploadBuffer(stagingAllocation, pixels, imageSize)) {
        stbi_image_free(pixels);
        vmaDestroyBuffer(context.allocator, stagingBuffer, stagingAllocation);
        return false;
    }
    stbi_image_free(pixels);

    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
    imageInfo.extent = {
        static_cast<uint32_t>(width),
        static_cast<uint32_t>(height),
        1
    };
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo imageAllocationInfo{};
    imageAllocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    if (vmaCreateImage(context.allocator, &imageInfo, &imageAllocationInfo,
                       &textureImage, &textureAllocation, nullptr) != VK_SUCCESS) {
        vmaDestroyBuffer(context.allocator, stagingBuffer, stagingAllocation);
        return false;
    }

    const bool uploaded = immediateSubmit([&](VkCommandBuffer commandBuffer) {
        VkImageMemoryBarrier toTransfer{
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER
        };
        toTransfer.srcAccessMask = 0;
        toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toTransfer.image = textureImage;
        toTransfer.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        toTransfer.subresourceRange.baseMipLevel = 0;
        toTransfer.subresourceRange.levelCount = 1;
        toTransfer.subresourceRange.baseArrayLayer = 0;
        toTransfer.subresourceRange.layerCount = 1;

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &toTransfer);

        VkBufferImageCopy copyRegion{};
        copyRegion.bufferOffset = 0;
        copyRegion.bufferRowLength = 0;
        copyRegion.bufferImageHeight = 0;
        copyRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copyRegion.imageSubresource.mipLevel = 0;
        copyRegion.imageSubresource.baseArrayLayer = 0;
        copyRegion.imageSubresource.layerCount = 1;
        copyRegion.imageOffset = {0, 0, 0};
        copyRegion.imageExtent = {
            static_cast<uint32_t>(width),
            static_cast<uint32_t>(height),
            1
        };

        vkCmdCopyBufferToImage(commandBuffer, stagingBuffer, textureImage,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &copyRegion);

        VkImageMemoryBarrier toShader{
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER
        };
        toShader.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        toShader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        toShader.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        toShader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        toShader.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toShader.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toShader.image = textureImage;
        toShader.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        toShader.subresourceRange.baseMipLevel = 0;
        toShader.subresourceRange.levelCount = 1;
        toShader.subresourceRange.baseArrayLayer = 0;
        toShader.subresourceRange.layerCount = 1;

        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &toShader);
    });

    vmaDestroyBuffer(context.allocator, stagingBuffer, stagingAllocation);
    if (!uploaded) {
        std::cerr << "Failed to upload texture to GPU memory\n";
        return false;
    }

    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = textureImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    if (vkCreateImageView(context.device, &viewInfo, nullptr,
                          &textureImageView) != VK_SUCCESS) {
        std::cerr << "Failed to create texture image view\n";
        return false;
    }

    VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.mipLodBias = 0.0f;
    samplerInfo.anisotropyEnable = VK_FALSE;
    samplerInfo.maxAnisotropy = 1.0f;
    samplerInfo.compareEnable = VK_FALSE;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = 0.0f;
    samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
    samplerInfo.unnormalizedCoordinates = VK_FALSE;

    if (vkCreateSampler(context.device, &samplerInfo, nullptr,
                        &textureSampler) != VK_SUCCESS) {
        std::cerr << "Failed to create texture sampler\n";
        return false;
    }

    std::cout << "Loaded texture " << TEXTURE_PATH << " ("
              << width << "x" << height << ")\n";
    return true;
}

VkShaderModule loadShader(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        std::cerr << "Cannot open shader: " << path << '\n';
        return VK_NULL_HANDLE;
    }

    const std::streamoff byteCount = file.tellg();
    if (byteCount <= 0 || byteCount % 4 != 0) {
        std::cerr << "Invalid SPIR-V shader size: " << path << '\n';
        return VK_NULL_HANDLE;
    }

    std::vector<uint32_t> code(static_cast<size_t>(byteCount) / sizeof(uint32_t));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(code.data()),
               static_cast<std::streamsize>(byteCount));
    if (!file) {
        std::cerr << "Cannot read shader: " << path << '\n';
        return VK_NULL_HANDLE;
    }

    VkShaderModuleCreateInfo createInfo{
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO
    };
    createInfo.codeSize = static_cast<size_t>(byteCount);
    createInfo.pCode = code.data();

    VkShaderModule shader = VK_NULL_HANDLE;
    if (vkCreateShaderModule(graphics::internal::context.device,
                             &createInfo, nullptr, &shader) != VK_SUCCESS) {
        std::cerr << "Cannot create shader module: " << path << '\n';
        return VK_NULL_HANDLE;
    }
    return shader;
}

bool createUniformResources() {
    auto& context = graphics::internal::context;

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(context.physical_device, &properties);
    const VkDeviceSize alignment = std::max<VkDeviceSize>(
        1, properties.limits.minUniformBufferOffsetAlignment);
    uniformStride = (sizeof(UniformData) + alignment - 1) / alignment * alignment;
    uniformBufferSize = uniformStride * MODEL_COUNT;

    if (!createBuffer(uniformBufferSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                      uniformBuffer, uniformAllocation, &uniformMapped)) {
        std::cerr << "Failed to create dynamic uniform buffer\n";
        return false;
    }

    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT |
                             VK_SHADER_STAGE_FRAGMENT_BIT;

    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO
    };
    layoutInfo.bindingCount = 2;
    layoutInfo.pBindings = bindings;

    if (vkCreateDescriptorSetLayout(context.device, &layoutInfo, nullptr,
                                    &descriptorSetLayout) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor set layout\n";
        return false;
    }

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO
    };
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;

    if (vkCreatePipelineLayout(context.device, &pipelineLayoutInfo, nullptr,
                               &pipelineLayout) != VK_SUCCESS) {
        std::cerr << "Failed to create pipeline layout\n";
        return false;
    }

    VkDescriptorPoolSize poolSizes[2]{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    poolSizes[0].descriptorCount = 1;
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSizes[1].descriptorCount = 1;

    VkDescriptorPoolCreateInfo poolInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO
    };
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = poolSizes;

    if (vkCreateDescriptorPool(context.device, &poolInfo, nullptr,
                               &descriptorPool) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor pool\n";
        return false;
    }

    VkDescriptorSetAllocateInfo allocateInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
    };
    allocateInfo.descriptorPool = descriptorPool;
    allocateInfo.descriptorSetCount = 1;
    allocateInfo.pSetLayouts = &descriptorSetLayout;

    if (vkAllocateDescriptorSets(context.device, &allocateInfo,
                                 &descriptorSet) != VK_SUCCESS) {
        std::cerr << "Failed to allocate descriptor set\n";
        return false;
    }

    VkDescriptorBufferInfo bufferInfo{};
    bufferInfo.buffer = uniformBuffer;
    bufferInfo.offset = 0;
    bufferInfo.range = sizeof(UniformData);

    VkDescriptorImageInfo imageInfo{};
    imageInfo.sampler = textureSampler;
    imageInfo.imageView = textureImageView;
    imageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = descriptorSet;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    writes[0].pBufferInfo = &bufferInfo;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = descriptorSet;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &imageInfo;

    vkUpdateDescriptorSets(context.device, 2, writes, 0, nullptr);
    return true;
}

bool createPipeline() {
    auto& context = graphics::internal::context;

    if (!createUniformResources())
        return false;

    VkShaderModule vertexShader = loadShader("shaders/cylinder.vert.spv");
    VkShaderModule fragmentShader = loadShader("shaders/cylinder.frag.spv");
    if (vertexShader == VK_NULL_HANDLE || fragmentShader == VK_NULL_HANDLE) {
        if (vertexShader)
            vkDestroyShaderModule(context.device, vertexShader, nullptr);
        if (fragmentShader)
            vkDestroyShaderModule(context.device, fragmentShader, nullptr);
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertexShader;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragmentShader;
    stages[1].pName = "main";

    VkVertexInputBindingDescription vertexBinding{};
    vertexBinding.binding = 0;
    vertexBinding.stride = sizeof(Vertex);
    vertexBinding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription attributes[3]{};
    attributes[0].location = 0;
    attributes[0].binding = 0;
    attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[0].offset = static_cast<uint32_t>(offsetof(Vertex, position));
    attributes[1].location = 1;
    attributes[1].binding = 0;
    attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[1].offset = static_cast<uint32_t>(offsetof(Vertex, normal));
    attributes[2].location = 2;
    attributes[2].binding = 0;
    attributes[2].format = VK_FORMAT_R32G32_SFLOAT;
    attributes[2].offset = static_cast<uint32_t>(offsetof(Vertex, texCoord));

    VkPipelineVertexInputStateCreateInfo vertexInput{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO
    };
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &vertexBinding;
    vertexInput.vertexAttributeDescriptionCount = 3;
    vertexInput.pVertexAttributeDescriptions = attributes;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO
    };
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO
    };
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    const VkDynamicState dynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };
    VkPipelineDynamicStateCreateInfo dynamicState{
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO
    };
    dynamicState.dynamicStateCount = 2;
    dynamicState.pDynamicStates = dynamicStates;

    VkPipelineRasterizationStateCreateInfo rasterization{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO
    };
    rasterization.polygonMode = VK_POLYGON_MODE_FILL;
    rasterization.cullMode = VK_CULL_MODE_NONE;
    rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterization.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisampling{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO
    };
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO
    };
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState blendAttachment{};
    blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                                     VK_COLOR_COMPONENT_G_BIT |
                                     VK_COLOR_COMPONENT_B_BIT |
                                     VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo colorBlend{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO
    };
    colorBlend.attachmentCount = 1;
    colorBlend.pAttachments = &blendAttachment;

    VkGraphicsPipelineCreateInfo pipelineInfo{
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO
    };
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = stages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterization;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlend;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.renderPass = context.render_pass;
    pipelineInfo.subpass = 0;

    const VkResult result = vkCreateGraphicsPipelines(
        context.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline);

    vkDestroyShaderModule(context.device, vertexShader, nullptr);
    vkDestroyShaderModule(context.device, fragmentShader, nullptr);

    if (result != VK_SUCCESS) {
        std::cerr << "Failed to create graphics pipeline\n";
        return false;
    }

    return true;
}

void destroyResources() {
    auto& context = graphics::internal::context;
    if (context.device == VK_NULL_HANDLE)
        return;

    vkDeviceWaitIdle(context.device);

    if (descriptorPool)
        vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
    if (pipeline)
        vkDestroyPipeline(context.device, pipeline, nullptr);
    if (pipelineLayout)
        vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
    if (descriptorSetLayout)
        vkDestroyDescriptorSetLayout(context.device, descriptorSetLayout, nullptr);
    if (uniformAllocation)
        vmaDestroyBuffer(context.allocator, uniformBuffer, uniformAllocation);
    if (indexAllocation)
        vmaDestroyBuffer(context.allocator, indexBuffer, indexAllocation);
    if (vertexAllocation)
        vmaDestroyBuffer(context.allocator, vertexBuffer, vertexAllocation);
    if (textureSampler)
        vkDestroySampler(context.device, textureSampler, nullptr);
    if (textureImageView)
        vkDestroyImageView(context.device, textureImageView, nullptr);
    if (textureAllocation)
        vmaDestroyImage(context.allocator, textureImage, textureAllocation);

    descriptorPool = VK_NULL_HANDLE;
    descriptorSet = VK_NULL_HANDLE;
    pipeline = VK_NULL_HANDLE;
    pipelineLayout = VK_NULL_HANDLE;
    descriptorSetLayout = VK_NULL_HANDLE;
    uniformBuffer = VK_NULL_HANDLE;
    uniformAllocation = VK_NULL_HANDLE;
    uniformMapped = nullptr;
    uniformStride = 0;
    uniformBufferSize = 0;
    indexBuffer = VK_NULL_HANDLE;
    indexAllocation = VK_NULL_HANDLE;
    vertexBuffer = VK_NULL_HANDLE;
    vertexAllocation = VK_NULL_HANDLE;
    indexCount = 0;
    textureSampler = VK_NULL_HANDLE;
    textureImageView = VK_NULL_HANDLE;
    textureImage = VK_NULL_HANDLE;
    textureAllocation = VK_NULL_HANDLE;
}

}

bool initialize() {
    if (!createCylinderGeometry()) {
        std::cerr << "Failed to create cylinder geometry\n";
        destroyResources();
        return false;
    }

    if (!createTextureResources()) {
        std::cerr << "Failed to create cylinder texture\n";
        destroyResources();
        return false;
    }

    if (!createPipeline()) {
        std::cerr << "Failed to create textured Blinn-Phong pipeline\n";
        destroyResources();
        return false;
    }

    std::cout << "Lab 3 basic task initialized: one albedo texture\n";
    return true;
}

void shutdown() {
    destroyResources();
}

void update(double time, GLFWwindow* window) {
    static double previousUpdateTime = -1.0;
    double deltaTime = 0.0;
    if (previousUpdateTime >= 0.0)
        deltaTime = time - previousUpdateTime;
    previousUpdateTime = time;
    deltaTime = std::clamp(deltaTime, 0.0, 0.1);

    const bool keyboardCaptured =
        ImGui::GetCurrentContext() != nullptr && ImGui::GetIO().WantCaptureKeyboard;

    if (window != nullptr && !keyboardCaptured && deltaTime > 0.0) {
        Vec3 forward = cameraForward();
        forward.y = 0.0f;
        forward = normalize(forward);
        const Vec3 right = normalize(cross(forward, {0.0f, 1.0f, 0.0f}));

        Vec3 movement{0.0f, 0.0f, 0.0f};
        if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
            movement = add(movement, forward);
        if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
            movement = sub(movement, forward);
        if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
            movement = add(movement, right);
        if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
            movement = sub(movement, right);
        if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS)
            movement.y += 1.0f;
        if (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS)
            movement.y -= 1.0f;

        const float movementLength = length(movement);
        if (movementLength > 1.0e-6f) {
            movement = mul(movement, 1.0f / movementLength);
            const float fastMultiplier =
                glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ? 2.5f : 1.0f;
            cameraPosition = add(
                cameraPosition,
                mul(movement, cameraMoveSpeed * fastMultiplier *
                              static_cast<float>(deltaTime))
            );
        }
    }

    ImGui::Begin("Laboratory 3 - Texturing");

    if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::DragFloat3("Position", &cameraPosition.x, 0.05f);
        ImGui::SliderFloat("Yaw", &cameraYaw, -180.0f, 180.0f, "%.1f deg");
        ImGui::SliderFloat("Pitch", &cameraPitch, -89.0f, 89.0f, "%.1f deg");
        ImGui::SliderFloat("Field of view", &cameraFov, 20.0f, 100.0f, "%.1f deg");
        ImGui::SliderFloat("Movement speed", &cameraMoveSpeed, 0.2f, 12.0f, "%.1f");
    }

    if (ImGui::CollapsingHeader("Texture", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::TextUnformatted("Albedo: textures/cylinder.png");
    }

    if (ImGui::CollapsingHeader("Ambient light", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button(ambientEnabled ? "Remove ambient light" : "Add ambient light"))
            ambientEnabled = !ambientEnabled;
        ImGui::SameLine();
        ImGui::TextUnformatted(ambientEnabled ? "Enabled" : "Disabled");

        ImGui::BeginDisabled(!ambientEnabled);
        ImGui::ColorEdit3("Ambient color", &ambientColor.x);
        ImGui::SliderFloat("Ambient intensity", &ambientIntensity, 0.0f, 2.0f);
        ImGui::EndDisabled();
    }

    if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button(directionalEnabled ? "Remove directional light" : "Add directional light"))
            directionalEnabled = !directionalEnabled;
        ImGui::SameLine();
        ImGui::TextUnformatted(directionalEnabled ? "Enabled" : "Disabled");

        ImGui::BeginDisabled(!directionalEnabled);
        ImGui::SliderFloat3("Ray direction XYZ", &directionalDirection.x,
                            -1.0f, 1.0f, "%.2f");
        if (length(directionalDirection) < 1.0e-4f)
            directionalDirection = {0.0f, -1.0f, 0.0f};
        ImGui::ColorEdit3("Light color", &directionalColor.x);
        ImGui::SliderFloat("Light intensity", &directionalIntensity, 0.0f, 10.0f);
        ImGui::EndDisabled();
    }

    if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Specular color", &materialSpecular.x);
        ImGui::SliderFloat("Shininess", &materialShininess, 1.0f, 256.0f, "%.1f");
    }

    ImGui::End();
}

void render(const graphics::internal::FrameData& frame) {
    if (frame.command_buffer == VK_NULL_HANDLE ||
        frame.framebuffer == VK_NULL_HANDLE ||
        pipeline == VK_NULL_HANDLE ||
        uniformMapped == nullptr ||
        textureImageView == VK_NULL_HANDLE ||
        textureSampler == VK_NULL_HANDLE) {
        return;
    }

    auto& context = graphics::internal::context;

    const float width = static_cast<float>(context.swapchain_extent.width);
    const float height = static_cast<float>(std::max(context.swapchain_extent.height, 1u));
    const float aspect = width / height;

    const Mat4 projection = perspective(
        radians(cameraFov), aspect, CAMERA_NEAR, CAMERA_FAR);
    const Vec3 forward = cameraForward();
    const Mat4 view = lookAt(
        cameraPosition,
        add(cameraPosition, forward),
        {0.0f, 1.0f, 0.0f}
    );

    UniformData uniform{};
    uniform.viewProjection = multiply(projection, view);
    uniform.model = identity();
    uniform.normalMatrix = identity();

    uniform.cameraPosition[0] = cameraPosition.x;
    uniform.cameraPosition[1] = cameraPosition.y;
    uniform.cameraPosition[2] = cameraPosition.z;
    uniform.cameraPosition[3] = 1.0f;

    uniform.ambientColorIntensity[0] = ambientColor.x;
    uniform.ambientColorIntensity[1] = ambientColor.y;
    uniform.ambientColorIntensity[2] = ambientColor.z;
    uniform.ambientColorIntensity[3] = ambientEnabled ? ambientIntensity : 0.0f;

    const Vec3 lightDirection = normalize(directionalDirection);
    uniform.directionalDirection[0] = lightDirection.x;
    uniform.directionalDirection[1] = lightDirection.y;
    uniform.directionalDirection[2] = lightDirection.z;
    uniform.directionalDirection[3] = 0.0f;

    uniform.directionalColorIntensity[0] = directionalColor.x;
    uniform.directionalColorIntensity[1] = directionalColor.y;
    uniform.directionalColorIntensity[2] = directionalColor.z;
    uniform.directionalColorIntensity[3] =
        directionalEnabled ? directionalIntensity : 0.0f;

    uniform.specularShininess[0] = materialSpecular.x;
    uniform.specularShininess[1] = materialSpecular.y;
    uniform.specularShininess[2] = materialSpecular.z;
    uniform.specularShininess[3] = materialShininess;

    const std::array<UniformData, MODEL_COUNT> modelProperties{uniform};
    for (uint32_t i = 0; i < MODEL_COUNT; ++i) {
        auto* destination = static_cast<std::byte*>(uniformMapped) + uniformStride * i;
        std::memcpy(destination, &modelProperties[i], sizeof(UniformData));
    }

    if (vmaFlushAllocation(context.allocator, uniformAllocation,
                           0, uniformBufferSize) != VK_SUCCESS) {
        std::cerr << "Failed to flush dynamic uniform buffer\n";
        return;
    }

    const VkClearValue clearValues[2] = {
        {.color = {{0.018f, 0.022f, 0.035f, 1.0f}}},
        {.depthStencil = {1.0f, 0}}
    };

    VkRenderPassBeginInfo renderPassBegin{
        VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO
    };
    renderPassBegin.renderPass = context.render_pass;
    renderPassBegin.framebuffer = frame.framebuffer;
    renderPassBegin.renderArea = {{0, 0}, context.swapchain_extent};
    renderPassBegin.clearValueCount = 2;
    renderPassBegin.pClearValues = clearValues;

    vkCmdBeginRenderPass(frame.command_buffer, &renderPassBegin,
                         VK_SUBPASS_CONTENTS_INLINE);

    VkViewport viewport{
        0.0f, 0.0f,
        static_cast<float>(context.swapchain_extent.width),
        static_cast<float>(context.swapchain_extent.height),
        0.0f, 1.0f
    };
    VkRect2D scissor{{0, 0}, context.swapchain_extent};
    vkCmdSetViewport(frame.command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(frame.command_buffer, 0, 1, &scissor);

    vkCmdBindPipeline(frame.command_buffer,
                      VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    const uint32_t dynamicOffset = 0;
    vkCmdBindDescriptorSets(frame.command_buffer,
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            pipelineLayout, 0, 1, &descriptorSet,
                            1, &dynamicOffset);

    const VkDeviceSize vertexOffset = 0;
    vkCmdBindVertexBuffers(frame.command_buffer, 0, 1,
                           &vertexBuffer, &vertexOffset);
    vkCmdBindIndexBuffer(frame.command_buffer, indexBuffer, 0,
                         VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(frame.command_buffer, indexCount, 1, 0, 0, 0);

    vkCmdEndRenderPass(frame.command_buffer);
}

void mouseButtonCallback(GLFWwindow* window, int button, int action, int) {
    if (button != GLFW_MOUSE_BUTTON_LEFT)
        return;

    if (ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureMouse) {
        isDragging = false;
        return;
    }

    isDragging = action == GLFW_PRESS;
    if (isDragging)
        glfwGetCursorPos(window, &lastMouseX, &lastMouseY);
}

void cursorPositionCallback(GLFWwindow*, double xpos, double ypos) {
    if (!isDragging)
        return;

    if (ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureMouse)
        return;

    const double deltaX = xpos - lastMouseX;
    const double deltaY = ypos - lastMouseY;
    lastMouseX = xpos;
    lastMouseY = ypos;

    cameraYaw += static_cast<float>(deltaX) * mouseSensitivity;
    cameraPitch -= static_cast<float>(deltaY) * mouseSensitivity;
    cameraPitch = std::clamp(cameraPitch, -89.0f, 89.0f);

    if (cameraYaw > 180.0f) cameraYaw -= 360.0f;
    if (cameraYaw < -180.0f) cameraYaw += 360.0f;
}

}
