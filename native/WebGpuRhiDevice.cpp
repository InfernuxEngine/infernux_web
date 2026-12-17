#include "WebGpuRhiDevice.h"

#include <emscripten.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <core/types/ShaderBuildStatistics.h>
#include <function/renderer/rhi/RhiTextureBufferCopy.h>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace infernux::web
{
namespace
{

EM_ASYNC_JS(void, WaitForDeviceCallback, (uintptr_t token), {
    const waiters = Module.infernuxDeviceWaiters ??= new Map();
    await new Promise(resolve => waiters.set(token, resolve));
});

EM_JS(void, SignalDeviceCallback, (uintptr_t token), {
    const waiters = Module.infernuxDeviceWaiters;
    const resolve = waiters?.get(token);
    if (resolve) {
        waiters.delete(token);
        resolve();
    }
});

wgpu::ShaderStage ToWebShaderStage(rhi::ShaderStage stages)
{
    wgpu::ShaderStage result = wgpu::ShaderStage::None;
    if (rhi::HasShaderStage(stages, rhi::ShaderStage::Vertex))
        result |= wgpu::ShaderStage::Vertex;
    if (rhi::HasShaderStage(stages, rhi::ShaderStage::Fragment))
        result |= wgpu::ShaderStage::Fragment;
    if (rhi::HasShaderStage(stages, rhi::ShaderStage::Compute))
        result |= wgpu::ShaderStage::Compute;
    return result;
}

wgpu::TextureFormat ToWebFormat(rhi::PixelFormat format)
{
    switch (format) {
    case rhi::PixelFormat::R8UNorm:
        return wgpu::TextureFormat::R8Unorm;
    case rhi::PixelFormat::RG8UNorm:
        return wgpu::TextureFormat::RG8Unorm;
    case rhi::PixelFormat::RGBA8UNorm:
        return wgpu::TextureFormat::RGBA8Unorm;
    case rhi::PixelFormat::RGBA8Srgb:
        return wgpu::TextureFormat::RGBA8UnormSrgb;
    case rhi::PixelFormat::BGRA8UNorm:
        return wgpu::TextureFormat::BGRA8Unorm;
    case rhi::PixelFormat::BGRA8Srgb:
        return wgpu::TextureFormat::BGRA8UnormSrgb;
    case rhi::PixelFormat::R16SFloat:
        return wgpu::TextureFormat::R16Float;
    case rhi::PixelFormat::RG16SFloat:
        return wgpu::TextureFormat::RG16Float;
    case rhi::PixelFormat::RGBA16SFloat:
        return wgpu::TextureFormat::RGBA16Float;
    case rhi::PixelFormat::R32SFloat:
        return wgpu::TextureFormat::R32Float;
    case rhi::PixelFormat::RG32UInt:
        return wgpu::TextureFormat::RG32Uint;
    case rhi::PixelFormat::RGBA32UInt:
        return wgpu::TextureFormat::RGBA32Uint;
    case rhi::PixelFormat::RGBA32SFloat:
        return wgpu::TextureFormat::RGBA32Float;
    case rhi::PixelFormat::RGB10A2UNorm:
        return wgpu::TextureFormat::RGB10A2Unorm;
    case rhi::PixelFormat::BC1RgbaUNorm:
        return wgpu::TextureFormat::BC1RGBAUnorm;
    case rhi::PixelFormat::BC1RgbaSrgb:
        return wgpu::TextureFormat::BC1RGBAUnormSrgb;
    case rhi::PixelFormat::BC3UNorm:
        return wgpu::TextureFormat::BC3RGBAUnorm;
    case rhi::PixelFormat::BC3Srgb:
        return wgpu::TextureFormat::BC3RGBAUnormSrgb;
    case rhi::PixelFormat::BC4UNorm:
        return wgpu::TextureFormat::BC4RUnorm;
    case rhi::PixelFormat::BC5UNorm:
        return wgpu::TextureFormat::BC5RGUnorm;
    case rhi::PixelFormat::BC6HUFloat:
        return wgpu::TextureFormat::BC6HRGBUfloat;
    case rhi::PixelFormat::BC7UNorm:
        return wgpu::TextureFormat::BC7RGBAUnorm;
    case rhi::PixelFormat::BC7Srgb:
        return wgpu::TextureFormat::BC7RGBAUnormSrgb;
    case rhi::PixelFormat::D32SFloat:
        return wgpu::TextureFormat::Depth32Float;
    case rhi::PixelFormat::D24UNormS8UInt:
        return wgpu::TextureFormat::Depth24PlusStencil8;
    default:
        return wgpu::TextureFormat::Undefined;
    }
}

wgpu::BufferUsage ToWebBufferUsage(const rhi::BufferDesc &desc)
{
    wgpu::BufferUsage usage = wgpu::BufferUsage::None;
    if (rhi::HasBufferUsage(desc.usage, rhi::BufferUsageFlags::Storage))
        usage |= wgpu::BufferUsage::Storage;
    if (rhi::HasBufferUsage(desc.usage, rhi::BufferUsageFlags::Uniform))
        usage |= wgpu::BufferUsage::Uniform;
    if (rhi::HasBufferUsage(desc.usage, rhi::BufferUsageFlags::Vertex))
        usage |= wgpu::BufferUsage::Vertex;
    if (rhi::HasBufferUsage(desc.usage, rhi::BufferUsageFlags::Index))
        usage |= wgpu::BufferUsage::Index;
    if (rhi::HasBufferUsage(desc.usage, rhi::BufferUsageFlags::Indirect))
        usage |= wgpu::BufferUsage::Indirect;
    if (rhi::HasBufferUsage(desc.usage, rhi::BufferUsageFlags::TransferSource))
        usage |= wgpu::BufferUsage::CopySrc;
    // Device::WriteBuffer is part of the backend-neutral contract, so every
    // WebGPU buffer must accept queue writes even when callers did not model
    // them as an explicit transfer operation.
    usage |= wgpu::BufferUsage::CopyDst;
    if (desc.memory == rhi::BufferMemory::Readback)
        usage |= wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    return usage;
}

wgpu::TextureUsage ToWebTextureUsage(rhi::TextureUsageFlags usage)
{
    wgpu::TextureUsage result = wgpu::TextureUsage::None;
    if (rhi::HasTextureUsage(usage, rhi::TextureUsageFlags::Sampled))
        result |= wgpu::TextureUsage::TextureBinding;
    if (rhi::HasTextureUsage(usage, rhi::TextureUsageFlags::Storage))
        result |= wgpu::TextureUsage::StorageBinding;
    if (rhi::HasTextureUsage(usage, rhi::TextureUsageFlags::ColorAttachment) ||
        rhi::HasTextureUsage(usage, rhi::TextureUsageFlags::DepthStencilAttachment))
        result |= wgpu::TextureUsage::RenderAttachment;
    if (rhi::HasTextureUsage(usage, rhi::TextureUsageFlags::TransferSource))
        result |= wgpu::TextureUsage::CopySrc;
    if (rhi::HasTextureUsage(usage, rhi::TextureUsageFlags::TransferDestination))
        result |= wgpu::TextureUsage::CopyDst;
    return result;
}

wgpu::TextureDimension ToWebTextureDimension(rhi::TextureDimension dimension)
{
    switch (dimension) {
    case rhi::TextureDimension::Texture1D:
        return wgpu::TextureDimension::e1D;
    case rhi::TextureDimension::Texture2D:
        return wgpu::TextureDimension::e2D;
    case rhi::TextureDimension::Texture3D:
        return wgpu::TextureDimension::e3D;
    }
    return wgpu::TextureDimension::Undefined;
}

wgpu::TextureViewDimension ToWebViewDimension(rhi::TextureViewDimension dimension)
{
    switch (dimension) {
    case rhi::TextureViewDimension::Texture1D:
        return wgpu::TextureViewDimension::e1D;
    case rhi::TextureViewDimension::Texture1DArray:
        return wgpu::TextureViewDimension::Undefined;
    case rhi::TextureViewDimension::Texture2D:
        return wgpu::TextureViewDimension::e2D;
    case rhi::TextureViewDimension::Texture2DArray:
        return wgpu::TextureViewDimension::e2DArray;
    case rhi::TextureViewDimension::Texture3D:
        return wgpu::TextureViewDimension::e3D;
    case rhi::TextureViewDimension::Cube:
        return wgpu::TextureViewDimension::Cube;
    case rhi::TextureViewDimension::CubeArray:
        return wgpu::TextureViewDimension::CubeArray;
    }
    return wgpu::TextureViewDimension::Undefined;
}

wgpu::TextureAspect ToWebAspect(rhi::TextureAspect aspect)
{
    switch (aspect) {
    case rhi::TextureAspect::Color:
        return wgpu::TextureAspect::All;
    case rhi::TextureAspect::Depth:
        return wgpu::TextureAspect::DepthOnly;
    case rhi::TextureAspect::Stencil:
        return wgpu::TextureAspect::StencilOnly;
    case rhi::TextureAspect::DepthStencil:
        return wgpu::TextureAspect::All;
    }
    return wgpu::TextureAspect::Undefined;
}

wgpu::FilterMode ToWebFilter(rhi::FilterMode mode)
{
    return mode == rhi::FilterMode::Nearest ? wgpu::FilterMode::Nearest : wgpu::FilterMode::Linear;
}

wgpu::MipmapFilterMode ToWebMipmapFilter(rhi::FilterMode mode)
{
    return mode == rhi::FilterMode::Nearest ? wgpu::MipmapFilterMode::Nearest : wgpu::MipmapFilterMode::Linear;
}

wgpu::AddressMode ToWebAddress(rhi::AddressMode mode)
{
    switch (mode) {
    case rhi::AddressMode::Repeat:
        return wgpu::AddressMode::Repeat;
    case rhi::AddressMode::MirroredRepeat:
        return wgpu::AddressMode::MirrorRepeat;
    case rhi::AddressMode::ClampToEdge:
        return wgpu::AddressMode::ClampToEdge;
    }
    return wgpu::AddressMode::Undefined;
}

wgpu::PrimitiveTopology ToWebTopology(rhi::PrimitiveTopology topology)
{
    switch (topology) {
    case rhi::PrimitiveTopology::TriangleList:
        return wgpu::PrimitiveTopology::TriangleList;
    case rhi::PrimitiveTopology::TriangleStrip:
        return wgpu::PrimitiveTopology::TriangleStrip;
    case rhi::PrimitiveTopology::LineList:
        return wgpu::PrimitiveTopology::LineList;
    case rhi::PrimitiveTopology::PointList:
        return wgpu::PrimitiveTopology::PointList;
    case rhi::PrimitiveTopology::LineStrip:
        return wgpu::PrimitiveTopology::LineStrip;
    }
    return wgpu::PrimitiveTopology::Undefined;
}

wgpu::CullMode ToWebCull(rhi::CullMode mode)
{
    switch (mode) {
    case rhi::CullMode::None:
        return wgpu::CullMode::None;
    case rhi::CullMode::Front:
        return wgpu::CullMode::Front;
    case rhi::CullMode::Back:
        return wgpu::CullMode::Back;
    case rhi::CullMode::FrontAndBack:
        break; // Culled draws are removed by the renderer before device creation.
    }
    return wgpu::CullMode::Undefined;
}

wgpu::FrontFace ToWebFrontFace(rhi::FrontFace face)
{
    return face == rhi::FrontFace::Clockwise ? wgpu::FrontFace::CW : wgpu::FrontFace::CCW;
}

wgpu::CompareFunction ToWebCompare(rhi::CompareFunction compare)
{
    switch (compare) {
    case rhi::CompareFunction::Never:
        return wgpu::CompareFunction::Never;
    case rhi::CompareFunction::Less:
        return wgpu::CompareFunction::Less;
    case rhi::CompareFunction::Equal:
        return wgpu::CompareFunction::Equal;
    case rhi::CompareFunction::LessEqual:
        return wgpu::CompareFunction::LessEqual;
    case rhi::CompareFunction::Greater:
        return wgpu::CompareFunction::Greater;
    case rhi::CompareFunction::NotEqual:
        return wgpu::CompareFunction::NotEqual;
    case rhi::CompareFunction::GreaterEqual:
        return wgpu::CompareFunction::GreaterEqual;
    case rhi::CompareFunction::Always:
        return wgpu::CompareFunction::Always;
    }
    return wgpu::CompareFunction::Undefined;
}

uint64_t AlignedUniformSize(uint32_t byteSize)
{
    return std::max<uint64_t>(16, (static_cast<uint64_t>(byteSize) + 15u) & ~15ull);
}

wgpu::BlendComponent ToWebBlend(const rhi::BlendComponent &source)
{
    constexpr std::array factors{wgpu::BlendFactor::Zero,
                                 wgpu::BlendFactor::One,
                                 wgpu::BlendFactor::Src,
                                 wgpu::BlendFactor::OneMinusSrc,
                                 wgpu::BlendFactor::Dst,
                                 wgpu::BlendFactor::OneMinusDst,
                                 wgpu::BlendFactor::SrcAlpha,
                                 wgpu::BlendFactor::OneMinusSrcAlpha,
                                 wgpu::BlendFactor::DstAlpha,
                                 wgpu::BlendFactor::OneMinusDstAlpha,
                                 wgpu::BlendFactor::Constant,
                                 wgpu::BlendFactor::OneMinusConstant,
                                 wgpu::BlendFactor::Constant,
                                 wgpu::BlendFactor::OneMinusConstant,
                                 wgpu::BlendFactor::SrcAlphaSaturated};
    constexpr std::array operations{wgpu::BlendOperation::Add, wgpu::BlendOperation::Subtract,
                                    wgpu::BlendOperation::ReverseSubtract, wgpu::BlendOperation::Min,
                                    wgpu::BlendOperation::Max};
    wgpu::BlendComponent result;
    result.srcFactor = factors[static_cast<size_t>(source.source)];
    result.dstFactor = factors[static_cast<size_t>(source.destination)];
    result.operation = operations[static_cast<size_t>(source.operation)];
    // WebGPU requires One/One for min/max; both APIs ignore these factors.
    if (source.operation == rhi::BlendOperation::Minimum || source.operation == rhi::BlendOperation::Maximum)
        result.srcFactor = result.dstFactor = wgpu::BlendFactor::One;
    return result;
}

wgpu::StencilFaceState ToWebStencil(const rhi::StencilFaceState &source)
{
    constexpr std::array operations{wgpu::StencilOperation::Keep,           wgpu::StencilOperation::Zero,
                                    wgpu::StencilOperation::Replace,        wgpu::StencilOperation::IncrementClamp,
                                    wgpu::StencilOperation::DecrementClamp, wgpu::StencilOperation::Invert,
                                    wgpu::StencilOperation::IncrementWrap,  wgpu::StencilOperation::DecrementWrap};
    wgpu::StencilFaceState result;
    result.compare = ToWebCompare(source.compare);
    result.failOp = operations[static_cast<size_t>(source.fail)];
    result.passOp = operations[static_cast<size_t>(source.pass)];
    result.depthFailOp = operations[static_cast<size_t>(source.depthFail)];
    return result;
}

} // namespace

const rhi::GraphicsCommandEncoder::Dispatch WebGpuRhiDevice::s_graphicsDispatch = {
    &WebGpuRhiDevice::BindPipeline,        &WebGpuRhiDevice::BindGroup,
    &WebGpuRhiDevice::PushConstants,       &WebGpuRhiDevice::Draw,
    &WebGpuRhiDevice::DrawIndirect,        &WebGpuRhiDevice::BindVertexBuffer,
    &WebGpuRhiDevice::BindIndexBuffer,     &WebGpuRhiDevice::DrawIndexed,
    &WebGpuRhiDevice::DrawIndexedIndirect, &WebGpuRhiDevice::BindGroupDynamic,
    &WebGpuRhiDevice::SetScissor,          &WebGpuRhiDevice::SetViewport,
};

const rhi::ComputeCommandEncoder::DispatchTable WebGpuRhiDevice::s_computeDispatch = {
    &WebGpuRhiDevice::BindComputePipeline,  &WebGpuRhiDevice::BindComputeGroup,
    &WebGpuRhiDevice::PushComputeConstants, &WebGpuRhiDevice::Dispatch,
    &WebGpuRhiDevice::DispatchIndirect,     &WebGpuRhiDevice::CanRecordCompute,
};

const rhi::TransferCommandEncoder::DispatchTable WebGpuRhiDevice::s_transferDispatch = {
    &WebGpuRhiDevice::CopyBuffer,          &WebGpuRhiDevice::CopyTexture,  &WebGpuRhiDevice::ResolveTexture,
    &WebGpuRhiDevice::FillBuffer,          &WebGpuRhiDevice::UpdateBuffer, &WebGpuRhiDevice::CopyTextureToBuffer,
    &WebGpuRhiDevice::CopyBufferToTexture,
};

const rhi::CommandEncoder::DispatchTable WebGpuRhiDevice::s_commandDispatch = {
    &WebGpuRhiDevice::BeginRasterPass,
    &WebGpuRhiDevice::BeginComputePass,
    &WebGpuRhiDevice::RecordTransfer,
};

WebGpuRhiDevice::WebGpuRhiDevice(wgpu::Device device, wgpu::Queue queue, uint32_t maxStorageBuffersPerStage)
    : m_deviceId(rhi::AllocateDeviceId()), m_device(std::move(device)), m_queue(std::move(queue))
{
    wgpu::Limits limits;
    if (!m_device || !m_device.GetLimits(&limits))
        throw std::runtime_error("WebGPU RHI requires the negotiated logical-device limits");
    if (limits.maxStorageBuffersPerShaderStage != maxStorageBuffersPerStage)
        throw std::runtime_error("WebGPU RHI storage-buffer limit differs from device negotiation");
    m_capabilities.SetBackendId("webgpu");
    m_capabilities.SetAdapterName("WebGPU browser adapter");
    m_capabilities.apiVersionMajor = 1;
    m_capabilities.limits.maxTextureDimension1D = limits.maxTextureDimension1D;
    m_capabilities.limits.maxTextureDimension2D = limits.maxTextureDimension2D;
    m_capabilities.limits.maxTextureDimension3D = limits.maxTextureDimension3D;
    m_capabilities.limits.maxTextureArrayLayers = limits.maxTextureArrayLayers;
    m_capabilities.limits.maxColorAttachments = limits.maxColorAttachments;
    m_capabilities.limits.maxColorAttachmentBytesPerSample = limits.maxColorAttachmentBytesPerSample;
    // The plugin emulates push constants with an upload-backed uniform group.
    m_capabilities.limits.maxPushConstantBytes = 256;
    // The sample_index fragment builtin is part of core WebGPU.
    m_capabilities.features.sampleRateShading = true;
    m_capabilities.features.samplerAnisotropy = true;
    m_capabilities.limits.maxBindingLayouts = limits.maxBindGroups;
    m_capabilities.limits.maxSampledTexturesPerStage = limits.maxSampledTexturesPerShaderStage;
    m_capabilities.limits.maxStorageBuffersPerStage = limits.maxStorageBuffersPerShaderStage;
    m_capabilities.limits.minStorageBufferOffsetAlignment = limits.minStorageBufferOffsetAlignment;
    m_capabilities.limits.maxSamplerAnisotropy = 16.0f;
    auto &portable = m_capabilities.portable;
    portable.storageTextures = limits.maxStorageTexturesPerShaderStage > 0;
    portable.maxWorkgroupSize[0] = limits.maxComputeWorkgroupSizeX;
    portable.maxWorkgroupSize[1] = limits.maxComputeWorkgroupSizeY;
    portable.maxWorkgroupSize[2] = limits.maxComputeWorkgroupSizeZ;
    portable.maxWorkgroupInvocations = limits.maxComputeInvocationsPerWorkgroup;
    portable.maxStorageBufferBinding = limits.maxStorageBufferBindingSize;
    portable.maxBufferSize = limits.maxBufferSize;
    portable.pushConstantBytes = 256;
    if (m_device.HasFeature(wgpu::FeatureName::ShaderF16)) {
        portable.shaderFloat16 = true;
        portable.storageBuffer16BitAccess = true;
        portable.uniformAndStorageBuffer16BitAccess = true;
    }
    if (m_device.HasFeature(wgpu::FeatureName::Subgroups)) {
        portable.subgroupSize = 32;
        portable.minSubgroupSize = 4;
        portable.maxSubgroupSize = 128;
        portable.subgroupComputeArithmetic = true;
        portable.subgroupComputeShuffle = true;
        portable.subgroupComputeBallot = true;
    }
    if (m_device.HasFeature(wgpu::FeatureName::TimestampQuery)) {
        m_capabilities.timestampQueries.supported = true;
        m_capabilities.timestampQueries.graphicsAndCompute = true;
        m_capabilities.timestampQueries.validBits = 64;
        m_capabilities.timestampQueries.nanosecondsPerTick = 1.0f;
    }
    std::copy_n(portable.maxWorkgroupSize, 3, m_capabilities.limits.maxComputeWorkgroupSize);
    std::fill_n(m_capabilities.limits.maxComputeWorkgroupCount, 3, limits.maxComputeWorkgroupsPerDimension);
    m_capabilities.limits.maxComputeWorkgroupInvocations = portable.maxWorkgroupInvocations;
    m_capabilities.limits.maxComputeWorkgroupStorageSize = limits.maxComputeWorkgroupStorageSize;
    // No synchronous readback, numeric extensions, external-memory export or
    // bindless table is implemented by the browser adapter. Their caps stay false.

    for (size_t index = 1; index < rhi::kPixelFormatCount; ++index) {
        const auto format = static_cast<rhi::PixelFormat>(index);
        // BC formats require the optional texture-compression-bc device
        // feature. The baseline Web Player does not request optional adapter
        // features yet, so cooked textures must remain portable/uncompressed.
        if (rhi::IsBlockCompressedFormat(format) || ToWebFormat(format) == wgpu::TextureFormat::Undefined)
            continue;
        auto &caps = m_capabilities.formats[index];
        caps.format = format;
        caps.optimalTiling =
            rhi::FormatFeature::Sampled | rhi::FormatFeature::TransferSource | rhi::FormatFeature::TransferDestination;
        caps.optimalTiling |= rhi::IsDepthFormat(format) ? rhi::FormatFeature::DepthStencilAttachment
                                                         : rhi::FormatFeature::ColorAttachment;
        // Core WebGPU filterable color formats. Float32 filtering is an
        // optional device feature and is not requested by this host.
        switch (format) {
        case rhi::PixelFormat::R8UNorm:
        case rhi::PixelFormat::RG8UNorm:
        case rhi::PixelFormat::RGBA8UNorm:
        case rhi::PixelFormat::RGBA8Srgb:
        case rhi::PixelFormat::BGRA8UNorm:
        case rhi::PixelFormat::BGRA8Srgb:
        case rhi::PixelFormat::R16SFloat:
        case rhi::PixelFormat::RG16SFloat:
        case rhi::PixelFormat::RGBA16SFloat:
        case rhi::PixelFormat::RGB10A2UNorm:
            caps.optimalTiling |= rhi::FormatFeature::FilterLinear;
            break;
        default:
            break;
        }
        switch (format) {
        case rhi::PixelFormat::RGBA8UNorm:
        case rhi::PixelFormat::RGBA16SFloat:
        case rhi::PixelFormat::R32SFloat:
        case rhi::PixelFormat::RGBA32SFloat:
        case rhi::PixelFormat::RG32UInt:
        case rhi::PixelFormat::RGBA32UInt:
            caps.optimalTiling |= rhi::FormatFeature::Storage;
            break;
        default:
            break;
        }
        caps.sampleCounts = rhi::SampleCountBit(rhi::SampleCount::One);
        // Core WebGPU multisampling covers normalized/half-float colors,
        // r32float and depth-stencil, but not the 32-bit vector formats.
        if (format != rhi::PixelFormat::RG32UInt && format != rhi::PixelFormat::RGBA32UInt &&
            format != rhi::PixelFormat::RGBA32SFloat)
            caps.sampleCounts |= rhi::SampleCountBit(rhi::SampleCount::Four);
    }
}

WebGpuRhiDevice::~WebGpuRhiDevice()
{
    if (m_lifetime) {
        std::unique_lock lock(m_lifetime->gate);
        m_lifetime->alive.store(false, std::memory_order_release);
    }
}

rhi::DeviceId WebGpuRhiDevice::GetDeviceId() const noexcept
{
    return m_deviceId;
}

const rhi::DeviceCaps &WebGpuRhiDevice::GetCapabilities() const noexcept
{
    return m_capabilities;
}

std::shared_ptr<rhi::DeviceLifetime> WebGpuRhiDevice::GetLifetime() const noexcept
{
    return m_lifetime;
}

template <typename HandleType, typename Payload>
HandleType WebGpuRhiDevice::Register(std::vector<Slot<Payload>> &slots, uint32_t &freeHead, Payload payload)
{
    uint32_t index = 0;
    if (freeHead != UINT32_MAX) {
        index = freeHead;
        auto &slot = slots[index];
        freeHead = slot.nextFree;
        slot.nextFree = UINT32_MAX;
        slot.payload = std::move(payload);
        slot.occupied = true;
    } else {
        if (slots.size() >= std::numeric_limits<uint32_t>::max())
            return {};
        index = static_cast<uint32_t>(slots.size());
        slots.push_back({std::move(payload), 1, UINT32_MAX, true});
    }
    return {index, rhi::ComposeHandleGeneration(m_deviceId, slots[index].generation)};
}

template <typename HandleType, typename Payload>
void WebGpuRhiDevice::ReleaseSlot(std::vector<Slot<Payload>> &slots, uint32_t &freeHead, HandleType handle) noexcept
{
    if (handle.Device() != m_deviceId || handle.index >= slots.size())
        return;
    auto &slot = slots[handle.index];
    if (!slot.occupied || slot.generation != handle.Version())
        return;
    slot.payload = {};
    slot.occupied = false;
    if (!rhi::AdvanceHandleVersion(slot.generation)) {
        slot.nextFree = UINT32_MAX;
        return;
    }
    slot.nextFree = freeHead;
    freeHead = handle.index;
}

template <typename HandleType, typename Payload>
Payload *WebGpuRhiDevice::Resolve(std::vector<Slot<Payload>> &slots, HandleType handle) noexcept
{
    if (handle.Device() != m_deviceId || handle.index >= slots.size())
        return nullptr;
    auto &slot = slots[handle.index];
    return slot.occupied && slot.generation == handle.Version() ? &slot.payload : nullptr;
}

template <typename HandleType, typename Payload>
const Payload *WebGpuRhiDevice::Resolve(const std::vector<Slot<Payload>> &slots, HandleType handle) const noexcept
{
    if (handle.Device() != m_deviceId || handle.index >= slots.size())
        return nullptr;
    const auto &slot = slots[handle.index];
    return slot.occupied && slot.generation == handle.Version() ? &slot.payload : nullptr;
}

rhi::BufferHandle WebGpuRhiDevice::CreateBuffer(const rhi::BufferDesc &desc)
{
    if (desc.byteSize == 0 || desc.initialDataBytes > desc.byteSize ||
        (desc.initialDataBytes > 0 && desc.initialData == nullptr)) {
        SetError("invalid WebGPU buffer descriptor");
        return {};
    }
    wgpu::BufferDescriptor native;
    native.size = desc.byteSize;
    native.usage = ToWebBufferUsage(desc);
    if (native.usage == wgpu::BufferUsage::None) {
        SetError("WebGPU buffer has no usable flags");
        return {};
    }
    if (desc.memory == rhi::BufferMemory::Readback && desc.initialDataBytes == 0) {
        for (size_t index = m_readbackPool.size(); index-- > 0;) {
            if (m_readbackPool[index].byteSize == desc.byteSize && m_readbackPool[index].usage == desc.usage) {
                auto recycled = std::move(m_readbackPool[index]);
                recycled.recyclableReadback = false;
                m_readbackPool.erase(m_readbackPool.begin() + static_cast<std::ptrdiff_t>(index));
                return Register<rhi::BufferHandle>(m_buffers, m_freeBuffer, std::move(recycled));
            }
        }
    }
    auto buffer = m_device.CreateBuffer(&native);
    if (!buffer) {
        SetError("WebGPU failed to create buffer");
        return {};
    }
    if (desc.initialDataBytes > 0)
        m_queue.WriteBuffer(buffer, 0, desc.initialData, static_cast<size_t>(desc.initialDataBytes));
    return Register<rhi::BufferHandle>(m_buffers, m_freeBuffer, {std::move(buffer), desc.byteSize, desc.usage, false});
}

rhi::TextureHandle WebGpuRhiDevice::CreateTexture(const rhi::TextureDesc &desc)
{
    const auto format = ToWebFormat(desc.format);
    if (format == wgpu::TextureFormat::Undefined || desc.width == 0 || desc.height == 0 || desc.depthOrLayers == 0 ||
        desc.mipLevels == 0 || !m_capabilities.CheckSampleCount(desc.format, desc.samples).IsSupported()) {
        SetError("invalid or unsupported WebGPU texture descriptor");
        return {};
    }
    wgpu::TextureDescriptor native;
    native.dimension = ToWebTextureDimension(desc.dimension);
    native.size = {desc.width, desc.height, desc.depthOrLayers};
    native.format = format;
    native.mipLevelCount = desc.mipLevels;
    native.sampleCount = static_cast<uint32_t>(desc.samples);
    native.usage = ToWebTextureUsage(desc.usage);
    std::array<wgpu::TextureFormat, 1> viewFormats{};
    if (desc.mutableFormat) {
        rhi::PixelFormat alternate = rhi::PixelFormat::Undefined;
        if (rhi::IsSrgbFormat(desc.format))
            alternate = rhi::LinearColorFormat(desc.format);
        else if (desc.format == rhi::PixelFormat::RGBA8UNorm)
            alternate = rhi::PixelFormat::RGBA8Srgb;
        else if (desc.format == rhi::PixelFormat::BGRA8UNorm)
            alternate = rhi::PixelFormat::BGRA8Srgb;
        viewFormats[0] = ToWebFormat(alternate);
        if (viewFormats[0] != wgpu::TextureFormat::Undefined && viewFormats[0] != format) {
            native.viewFormatCount = 1;
            native.viewFormats = viewFormats.data();
        }
    }
    auto texture = m_device.CreateTexture(&native);
    if (!texture) {
        SetError("WebGPU failed to create texture");
        return {};
    }
    return Register<rhi::TextureHandle>(m_textures, m_freeTexture, {std::move(texture), desc});
}

bool WebGpuRhiDevice::GetTextureDesc(rhi::TextureHandle handle, rhi::TextureDesc &desc) const noexcept
{
    const auto *texture = Resolve(m_textures, handle);
    if (!texture)
        return false;
    desc = texture->desc;
    return true;
}

rhi::TextureViewHandle WebGpuRhiDevice::CreateTextureView(const rhi::TextureViewDesc &desc)
{
    const auto *texture = Resolve(m_textures, desc.texture);
    if (!texture) {
        SetError("invalid WebGPU texture handle for view");
        return {};
    }
    wgpu::TextureViewDescriptor native;
    native.dimension = ToWebViewDimension(desc.dimension);
    if (native.dimension == wgpu::TextureViewDimension::Undefined) {
        SetError("WebGPU does not support this texture view dimension");
        return {};
    }
    native.format = ToWebFormat(desc.format == rhi::PixelFormat::Undefined ? texture->desc.format : desc.format);
    native.aspect = ToWebAspect(desc.aspect);
    native.baseMipLevel = desc.baseMip;
    native.mipLevelCount = desc.mipCount;
    native.baseArrayLayer = desc.baseLayer;
    native.arrayLayerCount = desc.layerCount;
    if (desc.usage != rhi::TextureUsageFlags::None && !rhi::HasTextureUsage(texture->desc.usage, desc.usage)) {
        SetError("WebGPU texture view usage must be a subset of its allocation");
        return {};
    }
    native.usage = ToWebTextureUsage(desc.usage == rhi::TextureUsageFlags::None ? texture->desc.usage : desc.usage);
    auto view = texture->texture.CreateView(&native);
    if (!view) {
        SetError("WebGPU failed to create texture view");
        return {};
    }
    return Register<rhi::TextureViewHandle>(m_textureViews, m_freeTextureView, {std::move(view)});
}

std::shared_ptr<rhi::TextureResource> WebGpuRhiDevice::UploadTexture(const rhi::TextureUploadRequest &request)
{
    uint64_t residentBytes = 0;
    for (uint32_t index = 0; index < request.subresourceCount; ++index)
        residentBytes += request.subresources[index].byteSize;
    const auto texture = CreateTexture(request.texture);
    if (!texture.IsValid())
        return {};
    auto viewDesc = request.view;
    viewDesc.texture = texture;
    const auto view = CreateTextureView(viewDesc);
    const auto sampler = CreateSampler(request.sampler);
    auto resource = std::make_shared<rhi::TextureResource>(*this, texture, view, sampler, residentBytes,
                                                           request.texture.format, viewDesc);
    if (!view.IsValid() || !sampler.IsValid())
        return {};
    const auto &native = Resolve(m_textures, texture)->texture;
    for (uint32_t index = 0; index < request.subresourceCount; ++index) {
        const auto &mip = request.subresources[index];
        if (mip.rowPitch == 0 || mip.rowPitch > std::numeric_limits<uint32_t>::max() ||
            mip.slicePitch / mip.rowPitch > std::numeric_limits<uint32_t>::max()) {
            SetError("imported texture stride exceeds the WebGPU upload range");
            return {};
        }
        wgpu::TexelCopyTextureInfo destination;
        destination.texture = native;
        destination.mipLevel = mip.mipLevel;
        destination.origin.z = mip.baseLayer;
        wgpu::TexelCopyBufferLayout layout;
        layout.bytesPerRow = static_cast<uint32_t>(mip.rowPitch);
        layout.rowsPerImage = static_cast<uint32_t>(mip.slicePitch / mip.rowPitch);
        const wgpu::Extent3D extent{mip.width, mip.height, mip.depth * mip.layerCount};
        m_queue.WriteTexture(&destination, mip.data, mip.byteSize, &layout, &extent);
    }
    return resource;
}

rhi::SamplerHandle WebGpuRhiDevice::CreateSampler(const rhi::SamplerDesc &desc)
{
    wgpu::SamplerDescriptor native;
    native.minFilter = ToWebFilter(desc.minFilter);
    native.magFilter = ToWebFilter(desc.magFilter);
    native.mipmapFilter = ToWebMipmapFilter(desc.mipFilter);
    native.addressModeU = ToWebAddress(desc.addressU);
    native.addressModeV = ToWebAddress(desc.addressV);
    native.addressModeW = ToWebAddress(desc.addressW);
    native.lodMinClamp = desc.minLod;
    native.lodMaxClamp = std::max(desc.minLod, desc.maxLod);
    native.maxAnisotropy = static_cast<uint16_t>(std::clamp(std::lround(desc.maxAnisotropy), 1l, 16l));
    native.compare = desc.compareEnabled ? ToWebCompare(desc.compare) : wgpu::CompareFunction::Undefined;
    auto sampler = m_device.CreateSampler(&native);
    if (!sampler) {
        SetError("WebGPU failed to create sampler");
        return {};
    }
    return Register<rhi::SamplerHandle>(m_samplers, m_freeSampler, {std::move(sampler)});
}

rhi::ShaderModuleHandle WebGpuRhiDevice::CreateShaderModule(const rhi::ShaderModuleDesc &desc)
{
    if (desc.language != rhi::ShaderSourceLanguage::Wgsl || desc.code == nullptr || desc.byteSize == 0) {
        SetError("WebGPU shader modules require cooked WGSL");
        return {};
    }
    wgpu::ShaderSourceWGSL source;
    source.code = wgpu::StringView(static_cast<const char *>(desc.code), desc.byteSize);
    wgpu::ShaderModuleDescriptor native;
    native.nextInChain = &source;
    auto module = m_device.CreateShaderModule(&native);
    if (!module) {
        SetError("WebGPU failed to create WGSL shader module");
        return {};
    }
    return Register<rhi::ShaderModuleHandle>(m_shaderModules, m_freeShaderModule, {std::move(module)});
}

wgpu::BindGroupLayout WebGpuRhiDevice::CreateNativeBindingLayout(const rhi::BindingLayoutDesc &desc,
                                                               bool includePushConstant,
                                                               std::optional<uint32_t> dynamicUniformBinding)
{
    constexpr std::array sampleTypes{wgpu::TextureSampleType::Float, wgpu::TextureSampleType::UnfilterableFloat,
                                     wgpu::TextureSampleType::Sint, wgpu::TextureSampleType::Uint};
    constexpr std::array samplerTypes{wgpu::SamplerBindingType::Filtering, wgpu::SamplerBindingType::NonFiltering,
                                      wgpu::SamplerBindingType::Comparison};
    constexpr std::array storageAccess{wgpu::StorageTextureAccess::WriteOnly, wgpu::StorageTextureAccess::ReadOnly,
                                       wgpu::StorageTextureAccess::ReadWrite};
    std::vector<wgpu::BindGroupLayoutEntry> entries;
    entries.reserve(desc.entryCount * 2 + (includePushConstant ? 1 : 0));
    for (uint32_t index = 0; index < desc.entryCount; ++index) {
        const auto &source = desc.entries[index];
        const bool isDynamicUniform =
            dynamicUniformBinding == source.binding && source.type == rhi::BindingType::UniformBuffer;
        const bool dynamicRoot = isDynamicUniform && source.binding == WebPushConstantBinding;
        if (source.count != 1 || (source.binding >= WebSamplerBindingBase && !dynamicRoot)) {
            SetError("WebGPU binding arrays and reserved bindings are not supported by this ABI");
            return {};
        }
        wgpu::BindGroupLayoutEntry entry;
        entry.binding = source.binding;
        entry.visibility = ToWebShaderStage(source.visibility);
        switch (source.type) {
        case rhi::BindingType::UniformBuffer:
            entry.buffer.type = wgpu::BufferBindingType::Uniform;
            entry.buffer.minBindingSize = source.minBufferBindingSize;
            entry.buffer.hasDynamicOffset = isDynamicUniform;
            break;
        case rhi::BindingType::StorageBuffer:
            entry.buffer.type =
                source.readOnlyStorage ? wgpu::BufferBindingType::ReadOnlyStorage : wgpu::BufferBindingType::Storage;
            entry.buffer.minBindingSize = source.minBufferBindingSize;
            break;
        case rhi::BindingType::SampledTexture:
            entry.texture.sampleType =
                source.depthRead ? wgpu::TextureSampleType::Depth : sampleTypes[static_cast<size_t>(source.sampleType)];
            entry.texture.viewDimension = ToWebViewDimension(source.viewDimension);
            entry.texture.multisampled = source.multisampled;
            break;
        case rhi::BindingType::Sampler:
            entry.sampler.type = samplerTypes[static_cast<size_t>(source.samplerType)];
            break;
        case rhi::BindingType::CombinedTextureSampler: {
            entry.texture.sampleType =
                source.depthRead ? wgpu::TextureSampleType::Depth : sampleTypes[static_cast<size_t>(source.sampleType)];
            entry.texture.viewDimension = ToWebViewDimension(source.viewDimension);
            entry.texture.multisampled = source.multisampled;
            entries.push_back(entry);
            wgpu::BindGroupLayoutEntry sampler;
            sampler.binding = WebSamplerBinding(source.binding);
            sampler.visibility = entry.visibility;
            sampler.sampler.type =
                source.depthRead ? wgpu::SamplerBindingType::NonFiltering : wgpu::SamplerBindingType::Filtering;
            entries.push_back(sampler);
            continue;
        }
        case rhi::BindingType::StorageTexture:
            entry.storageTexture.access = storageAccess[static_cast<size_t>(source.storageAccess)];
            entry.storageTexture.format = ToWebFormat(source.storageFormat);
            entry.storageTexture.viewDimension = ToWebViewDimension(source.viewDimension);
            break;
        }
        entries.push_back(entry);
    }
    if (includePushConstant) {
        wgpu::BindGroupLayoutEntry push;
        push.binding = WebPushConstantBinding;
        push.visibility = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment | wgpu::ShaderStage::Compute;
        push.buffer.type = wgpu::BufferBindingType::Uniform;
        push.buffer.hasDynamicOffset = true;
        push.buffer.minBindingSize = 0;
        entries.push_back(push);
    }
    wgpu::BindGroupLayoutDescriptor native;
    native.entryCount = entries.size();
    native.entries = entries.data();
    return m_device.CreateBindGroupLayout(&native);
}

rhi::BindingLayoutHandle WebGpuRhiDevice::CreateBindingLayout(const rhi::BindingLayoutDesc &desc)
{
    return CreateBindingLayout(desc, std::nullopt);
}

rhi::BindingLayoutHandle WebGpuRhiDevice::CreateBindingLayout(const rhi::BindingLayoutDesc &desc,
                                                            std::optional<uint32_t> dynamicUniformBinding)
{
    if (desc.entryCount > desc.entries.size()) {
        SetError("WebGPU binding layout has too many entries");
        return {};
    }
    // Program preparation supplies the actual reflected layout. The backend
    // owns its immutable native object; it never reconstructs shader semantics
    // by scanning target text or recreates this layout on every draw.
    auto layout = CreateNativeBindingLayout(desc, false, dynamicUniformBinding);
    if (!layout)
        return {};
    return Register<rhi::BindingLayoutHandle>(m_bindingLayouts, m_freeBindingLayout,
                                              {std::move(layout), desc, dynamicUniformBinding});
}

wgpu::BindGroup WebGpuRhiDevice::CreateNativeBindGroup(const rhi::BindGroupDesc *desc, wgpu::BindGroupLayout layout,
                                                       wgpu::Buffer pushConstantBuffer)
{
    std::vector<wgpu::BindGroupEntry> entries;
    if (desc) {
        entries.reserve(desc->bufferCount + desc->textureCount * 2 + (pushConstantBuffer ? 1 : 0));
        for (uint32_t index = 0; index < desc->bufferCount; ++index) {
            const auto &source = desc->buffers[index];
            const auto *buffer = Resolve(m_buffers, source.buffer);
            if (!buffer) {
                SetError("invalid WebGPU buffer binding");
                return {};
            }
            wgpu::BindGroupEntry entry;
            entry.binding = source.binding;
            entry.buffer = buffer->buffer;
            entry.offset = source.offset;
            entry.size = source.byteSize == 0 ? wgpu::kWholeSize : source.byteSize;
            entries.push_back(entry);
        }
        for (uint32_t index = 0; index < desc->textureCount; ++index) {
            const auto &source = desc->textures[index];
            if (source.type != rhi::BindingType::Sampler) {
                const auto *view = Resolve(m_textureViews, source.texture);
                if (!view) {
                    SetError("invalid WebGPU texture binding");
                    return {};
                }
                wgpu::BindGroupEntry texture;
                texture.binding = source.binding;
                texture.textureView = view->view;
                entries.push_back(texture);
            }
            if (source.type == rhi::BindingType::CombinedTextureSampler || source.type == rhi::BindingType::Sampler) {
                const auto *sampler = Resolve(m_samplers, source.sampler);
                if (!sampler) {
                    SetError("invalid WebGPU sampler binding");
                    return {};
                }
                wgpu::BindGroupEntry samplerEntry;
                samplerEntry.binding = source.type == rhi::BindingType::CombinedTextureSampler
                                           ? WebSamplerBinding(source.binding)
                                           : source.binding;
                samplerEntry.sampler = sampler->sampler;
                entries.push_back(samplerEntry);
            }
        }
    }
    if (pushConstantBuffer) {
        wgpu::BindGroupEntry push;
        push.binding = WebPushConstantBinding;
        push.buffer = pushConstantBuffer;
        push.offset = 0;
        push.size = 256;
        entries.push_back(push);
    }
    wgpu::BindGroupDescriptor native;
    native.layout = layout;
    native.entryCount = entries.size();
    native.entries = entries.data();
    return m_device.CreateBindGroup(&native);
}

rhi::BindGroupHandle WebGpuRhiDevice::CreateBindGroup(const rhi::BindGroupDesc &desc)
{
    if (desc.bufferCount > desc.buffers.size() || desc.textureCount > desc.textures.size()) {
        SetError("WebGPU bind group has too many entries");
        return {};
    }
    const auto *layout = Resolve(m_bindingLayouts, desc.layout);
    if (!layout) {
        SetError("invalid WebGPU binding layout handle");
        return {};
    }
    auto group = CreateNativeBindGroup(&desc, layout->layout, {});
    if (!group)
        return {};
    return Register<rhi::BindGroupHandle>(m_bindGroups, m_freeBindGroup,
                                          {std::move(group), desc, m_nextBindGroupUid++});
}

rhi::GraphicsPipelineHandle WebGpuRhiDevice::CreateGraphicsPipeline(const rhi::GraphicsPipelineDesc &desc)
{
    return CreateGraphicsPipeline(desc, nullptr);
}

rhi::GraphicsPipelinePreparation WebGpuRhiDevice::PrepareGraphicsPipeline(const rhi::GraphicsPipelineDesc &desc)
{
    std::shared_ptr<PendingPipeline<GraphicsPipelinePayload>> pending;
    (void)CreateGraphicsPipeline(desc, &pending);
    if (!pending)
        return {};
    return {{}, [this, pending] {
                if (!pending->error.empty())
                    throw std::runtime_error("WebGPU graphics pipeline preparation failed: " + pending->error);
                if (!pending->payload.pipeline)
                    return rhi::GraphicsPipelineHandle{};
                return Register<rhi::GraphicsPipelineHandle>(m_graphicsPipelines, m_freeGraphicsPipeline,
                                                             std::move(pending->payload));
            },
            [pending] { return pending->complete; },
            [pending] { WaitForDeviceCallback(reinterpret_cast<uintptr_t>(pending.get())); }};
}

rhi::GraphicsPipelineHandle WebGpuRhiDevice::CreateGraphicsPipeline(
    const rhi::GraphicsPipelineDesc &desc, std::shared_ptr<PendingPipeline<GraphicsPipelinePayload>> *preparation)
{
    if (desc.raster.polygonMode != rhi::PolygonMode::Fill || desc.raster.lineWidth != 1.0f ||
        desc.raster.cullMode == rhi::CullMode::FrontAndBack) {
        SetError("WebGPU does not support this polygon raster state");
        return {};
    }
    if (!std::isfinite(desc.raster.depthBias) || std::trunc(desc.raster.depthBias) != desc.raster.depthBias ||
        double(desc.raster.depthBias) < std::numeric_limits<int32_t>::min() ||
        double(desc.raster.depthBias) > std::numeric_limits<int32_t>::max()) {
        SetError("WebGPU requires an integer depth-bias constant");
        return {};
    }
    if (desc.stencil.enabled && (desc.stencil.front.readMask != desc.stencil.back.readMask ||
                                 desc.stencil.front.writeMask != desc.stencil.back.writeMask ||
                                 desc.stencil.front.reference != desc.stencil.back.reference)) {
        SetError("WebGPU requires common front/back stencil masks and reference");
        return {};
    }
    if (!desc.vertexInput.IsValid()) {
        SetError("invalid WebGPU vertex input layout");
        return {};
    }
    const auto *vertex = Resolve(m_shaderModules, desc.vertexShader);
    const auto *fragment = Resolve(m_shaderModules, desc.fragmentShader);
    if (!vertex || !fragment || !desc.useDynamicRendering || !desc.HasValidRenderingContract() ||
        desc.bindingLayoutCount > desc.bindingLayouts.size() || desc.pushConstantBytes > 256) {
        SetError("invalid WebGPU graphics pipeline contract");
        return {};
    }

    GraphicsPipelinePayload payload;
    payload.stencilReference = desc.stencil.front.reference;
    payload.layoutCount = desc.bindingLayoutCount;
    payload.pushConstantBytes = desc.pushConstantBytes;
    for (uint32_t index = 0; index < desc.bindingLayoutCount; ++index) {
        const auto *layout = Resolve(m_bindingLayouts, desc.bindingLayouts[index]);
        if (!layout) {
            SetError("invalid WebGPU graphics binding layout");
            return {};
        }
        payload.layoutHandles[index] = desc.bindingLayouts[index];
        if (index == WebPushConstantGroup) {
            payload.rootHasResources = layout->desc.entryCount != 0;
            payload.rootHasDynamicUniform = layout->dynamicUniformBinding.has_value();
        }
        if (index == WebPushConstantGroup && desc.pushConstantBytes > 0) {
            payload.layouts[index] = CreateNativeBindingLayout(layout->desc, true, layout->dynamicUniformBinding);
            payload.rootLayoutId = m_nextRootLayoutId++;
        } else {
            payload.layouts[index] = layout->layout;
        }
        if (!payload.layouts[index])
            return {};
    }
    if (desc.pushConstantBytes > 0 && payload.layoutCount == 0) {
        rhi::BindingLayoutDesc empty;
        payload.layouts[0] = CreateNativeBindingLayout(empty, true);
        payload.rootLayoutId = m_nextRootLayoutId++;
        payload.layoutCount = 1;
    }

    wgpu::PipelineLayoutDescriptor layoutDesc;
    layoutDesc.bindGroupLayoutCount = payload.layoutCount;
    layoutDesc.bindGroupLayouts = payload.layouts.data();
    auto pipelineLayout = m_device.CreatePipelineLayout(&layoutDesc);

    std::array<wgpu::BlendState, rhi::GraphicsPipelineDesc::MaxColorTargets> blends{};
    std::array<wgpu::ColorTargetState, rhi::GraphicsPipelineDesc::MaxColorTargets> targets{};
    for (uint32_t index = 0; index < desc.colorTargetCount; ++index) {
        const auto &source = desc.colorTargets[index];
        targets[index].format = ToWebFormat(source.format);
        targets[index].writeMask = static_cast<wgpu::ColorWriteMask>(source.writeMask);
        if (source.blendEnabled) {
            auto &blend = blends[index];
            blend.color = ToWebBlend(source.colorBlend);
            blend.alpha = ToWebBlend(source.alphaBlend);
            targets[index].blend = &blend;
        }
    }

    wgpu::FragmentState fragmentState;
    fragmentState.module = fragment->module;
    fragmentState.entryPoint = desc.fragmentEntryPoint;
    fragmentState.targetCount = desc.colorTargetCount;
    fragmentState.targets = targets.data();

    wgpu::DepthStencilState depthState;
    depthState.format = ToWebFormat(desc.renderingSignature.depthFormat);
    depthState.depthWriteEnabled = desc.depth.writeEnabled ? wgpu::OptionalBool::True : wgpu::OptionalBool::False;
    depthState.depthCompare = desc.depth.testEnabled ? ToWebCompare(desc.depth.compare) : wgpu::CompareFunction::Always;
    depthState.depthBias = static_cast<int32_t>(desc.raster.depthBias);
    depthState.depthBiasSlopeScale = desc.raster.depthBiasSlope;
    depthState.depthBiasClamp = desc.raster.depthBiasClamp;
    if (desc.stencil.enabled) {
        depthState.stencilFront = ToWebStencil(desc.stencil.front);
        depthState.stencilBack = ToWebStencil(desc.stencil.back);
        depthState.stencilReadMask = desc.stencil.front.readMask;
        depthState.stencilWriteMask = desc.stencil.front.writeMask;
    }

    wgpu::RenderPipelineDescriptor native;
    native.layout = pipelineLayout;
    native.vertex.module = vertex->module;
    native.vertex.entryPoint = desc.vertexEntryPoint;
    const auto &input = desc.vertexInput;
    constexpr std::array<wgpu::VertexFormat, 18> vertexFormats{
        wgpu::VertexFormat::Float32,   wgpu::VertexFormat::Float32x2, wgpu::VertexFormat::Float32x3,
        wgpu::VertexFormat::Float32x4, wgpu::VertexFormat::Sint32,    wgpu::VertexFormat::Sint32x2,
        wgpu::VertexFormat::Sint32x3,  wgpu::VertexFormat::Sint32x4,  wgpu::VertexFormat::Uint32,
        wgpu::VertexFormat::Uint32x2,  wgpu::VertexFormat::Uint32x3,  wgpu::VertexFormat::Uint32x4,
        wgpu::VertexFormat::Float16x2, wgpu::VertexFormat::Float16x4, wgpu::VertexFormat::Unorm8x4,
        wgpu::VertexFormat::Snorm8x4,  wgpu::VertexFormat::Uint16x4,  wgpu::VertexFormat::Unorm16x4};
    std::array<wgpu::VertexBufferLayout, rhi::VertexInputLayout::MaxBuffers> vertexBuffers{};
    std::array<wgpu::VertexAttribute, rhi::VertexInputLayout::MaxAttributes> vertexAttributes{};
    uint32_t nextAttribute = 0;
    for (uint32_t slot = 0; slot < input.bufferCount; ++slot) {
        auto &layout = vertexBuffers[slot];
        layout.arrayStride = input.buffers[slot].stride;
        layout.stepMode = input.buffers[slot].stepMode == rhi::VertexStepMode::Vertex ? wgpu::VertexStepMode::Vertex
                                                                                      : wgpu::VertexStepMode::Instance;
        layout.attributes = vertexAttributes.data() + nextAttribute;
        for (uint32_t index = 0; index < input.attributeCount; ++index) {
            const auto &attribute = input.attributes[index];
            if (attribute.bufferSlot != slot)
                continue;
            auto &nativeAttribute = vertexAttributes[nextAttribute++];
            nativeAttribute.shaderLocation = attribute.location;
            nativeAttribute.format = vertexFormats[static_cast<size_t>(attribute.format)];
            nativeAttribute.offset = attribute.offset;
            ++layout.attributeCount;
        }
    }
    native.vertex.bufferCount = input.bufferCount;
    native.vertex.buffers = vertexBuffers.data();
    native.fragment = &fragmentState;
    native.primitive.topology = ToWebTopology(desc.topology);
    native.primitive.frontFace = ToWebFrontFace(desc.raster.frontFace);
    native.primitive.cullMode = ToWebCull(desc.raster.cullMode);
    native.multisample.count = static_cast<uint32_t>(desc.samples);
    if (desc.renderingSignature.depthFormat != rhi::PixelFormat::Undefined)
        native.depthStencil = &depthState;
    RecordGraphicsPipelineCreationAttempt();
    if (preparation) {
        auto pending = std::make_shared<PendingPipeline<GraphicsPipelinePayload>>();
        pending->payload = std::move(payload);
        *preparation = pending;
        MeasureShaderBuild(ShaderBuildPhase::GraphicsPipeline, [&] {
            return m_device.CreateRenderPipelineAsync(
                &native, wgpu::CallbackMode::AllowSpontaneous,
                [pending](wgpu::CreatePipelineAsyncStatus status, wgpu::RenderPipeline pipeline,
                          wgpu::StringView message) {
                    if (status == wgpu::CreatePipelineAsyncStatus::Success)
                        pending->payload.pipeline = std::move(pipeline);
                    else
                        pending->error.assign(message.data, message.length);
                    pending->complete = true;
                    SignalDeviceCallback(reinterpret_cast<uintptr_t>(pending.get()));
                    EM_ASM({ Module.infernuxWakeFrame?.(); });
                });
        });
        return {};
    }
    payload.pipeline = MeasureShaderBuild(ShaderBuildPhase::GraphicsPipeline,
                                          [&] { return m_device.CreateRenderPipeline(&native); });
    if (!payload.pipeline) {
        SetError("WebGPU failed to create graphics pipeline");
        return {};
    }
    return Register<rhi::GraphicsPipelineHandle>(m_graphicsPipelines, m_freeGraphicsPipeline, std::move(payload));
}

rhi::ComputePipelineHandle WebGpuRhiDevice::CreateComputePipeline(const rhi::ComputePipelineDesc &desc)
{
    return CreateComputePipeline(desc, nullptr);
}

rhi::ComputePipelinePreparation WebGpuRhiDevice::PrepareComputePipeline(const rhi::ComputePipelineDesc &desc)
{
    std::shared_ptr<PendingPipeline<ComputePipelinePayload>> pending;
    (void)CreateComputePipeline(desc, &pending);
    if (!pending)
        return {};
    return {{}, [this, pending] {
                if (!pending->error.empty())
                    throw std::runtime_error("WebGPU compute pipeline preparation failed: " + pending->error);
                if (!pending->payload.pipeline)
                    return rhi::ComputePipelineHandle{};
                return Register<rhi::ComputePipelineHandle>(m_computePipelines, m_freeComputePipeline,
                                                            std::move(pending->payload));
            },
            [pending] { return pending->complete; },
            [pending] { WaitForDeviceCallback(reinterpret_cast<uintptr_t>(pending.get())); }};
}

rhi::ComputePipelineHandle WebGpuRhiDevice::CreateComputePipeline(
    const rhi::ComputePipelineDesc &desc, std::shared_ptr<PendingPipeline<ComputePipelinePayload>> *preparation)
{
    const auto *shader = Resolve(m_shaderModules, desc.computeShader);
    if (!shader || desc.bindingLayoutCount > desc.bindingLayouts.size() || desc.pushConstantBytes > 256) {
        SetError("invalid WebGPU compute pipeline contract");
        return {};
    }
    ComputePipelinePayload payload;
    payload.resourceLayout = desc.bindingLayouts[0];
    payload.layoutCount = desc.bindingLayoutCount;
    payload.pushConstantBytes = desc.pushConstantBytes;
    for (uint32_t index = 0; index < desc.bindingLayoutCount; ++index) {
        const auto *layout = Resolve(m_bindingLayouts, desc.bindingLayouts[index]);
        if (!layout) {
            SetError("invalid WebGPU compute binding layout");
            return {};
        }
        payload.layoutHandles[index] = desc.bindingLayouts[index];
        if (index == WebPushConstantGroup)
            payload.rootHasResources = layout->desc.entryCount != 0;
        if (index == WebPushConstantGroup && desc.pushConstantBytes > 0) {
            payload.layouts[index] = CreateNativeBindingLayout(layout->desc, true);
            payload.rootLayoutId = m_nextRootLayoutId++;
        } else {
            payload.layouts[index] = layout->layout;
        }
    }
    if (desc.pushConstantBytes > 0 && payload.layoutCount == 0) {
        rhi::BindingLayoutDesc empty;
        payload.layouts[0] = CreateNativeBindingLayout(empty, true);
        payload.rootLayoutId = m_nextRootLayoutId++;
        payload.layoutCount = 1;
    }
    wgpu::PipelineLayoutDescriptor layoutDesc;
    layoutDesc.bindGroupLayoutCount = payload.layoutCount;
    layoutDesc.bindGroupLayouts = payload.layouts.data();
    wgpu::ComputePipelineDescriptor native;
    native.layout = m_device.CreatePipelineLayout(&layoutDesc);
    native.compute.module = shader->module;
    native.compute.entryPoint = desc.entryPoint;
    RecordComputePipelineCreationAttempt();
    if (preparation) {
        auto pending = std::make_shared<PendingPipeline<ComputePipelinePayload>>();
        pending->payload = std::move(payload);
        *preparation = pending;
        MeasureShaderBuild(ShaderBuildPhase::ComputePipeline, [&] {
            return m_device.CreateComputePipelineAsync(
                &native, wgpu::CallbackMode::AllowSpontaneous,
                [pending](wgpu::CreatePipelineAsyncStatus status, wgpu::ComputePipeline pipeline,
                          wgpu::StringView message) {
                    if (status == wgpu::CreatePipelineAsyncStatus::Success)
                        pending->payload.pipeline = std::move(pipeline);
                    else if (message.length)
                        pending->error.assign(message.data, message.length);
                    pending->complete = true;
                    SignalDeviceCallback(reinterpret_cast<uintptr_t>(pending.get()));
                    EM_ASM({ Module.infernuxWakeFrame?.(); });
                });
        });
        return {};
    }
    payload.pipeline = MeasureShaderBuild(ShaderBuildPhase::ComputePipeline,
                                          [&] { return m_device.CreateComputePipeline(&native); });
    if (!payload.pipeline) {
        SetError("WebGPU failed to create compute pipeline");
        return {};
    }
    return Register<rhi::ComputePipelineHandle>(m_computePipelines, m_freeComputePipeline, std::move(payload));
}

bool WebGpuRhiDevice::WriteBuffer(rhi::BufferHandle handle, uint64_t offset, const void *data, uint64_t byteSize)
{
    const auto *buffer = Resolve(m_buffers, handle);
    if (!buffer || !data || byteSize == 0 || offset > buffer->byteSize || byteSize > buffer->byteSize - offset) {
        SetError("invalid WebGPU buffer write");
        return false;
    }
    m_queue.WriteBuffer(buffer->buffer, offset, data, static_cast<size_t>(byteSize));
    return true;
}

bool WebGpuRhiDevice::ReadBuffer(rhi::BufferHandle handle, uint64_t offset, void *data, uint64_t byteSize)
{
    const auto *payload = Resolve(m_buffers, handle);
    if (!payload || !data || !byteSize || offset % 4 || byteSize % 4 || offset > payload->byteSize ||
        byteSize > payload->byteSize - offset || !(payload->buffer.GetUsage() & wgpu::BufferUsage::MapRead)) {
        SetError("invalid WebGPU readback buffer range");
        return false;
    }
    // Keep the native buffer, not a pointer into the resource table, across
    // the browser event-loop yield. Mapping has an eight-byte offset alignment.
    const auto buffer = payload->buffer;
    const auto mapOffset = offset & ~uint64_t{7};
    const auto mapBytes = byteSize + offset - mapOffset;
    wgpu::MapAsyncStatus status = wgpu::MapAsyncStatus::Error;
    bool ready = false;
    const auto token = reinterpret_cast<uintptr_t>(&ready);
    buffer.MapAsync(wgpu::MapMode::Read, mapOffset, mapBytes, wgpu::CallbackMode::AllowSpontaneous,
                    [&, token](wgpu::MapAsyncStatus value, wgpu::StringView) {
                        status = value;
                        ready = true;
                        SignalDeviceCallback(token);
                    });
    if (!ready)
        WaitForDeviceCallback(token);
    if (status != wgpu::MapAsyncStatus::Success) {
        SetError("WebGPU readback mapping failed");
        return false;
    }
    const auto *mapped = static_cast<const uint8_t *>(buffer.GetConstMappedRange(mapOffset, mapBytes));
    const bool copied = mapped != nullptr;
    if (copied)
        std::memcpy(data, mapped + offset - mapOffset, static_cast<size_t>(byteSize));
    buffer.Unmap();
    if (!copied) {
        SetError("WebGPU mapped readback copy failed");
        return false;
    }
    if (auto *livePayload = Resolve(m_buffers, handle))
        livePayload->recyclableReadback = true;
    return true;
}

void WebGpuRhiDevice::Release(rhi::BufferHandle handle) noexcept
{
    if (auto *payload = Resolve(m_buffers, handle)) {
        constexpr size_t kMaxPooledReadbackBuffers = 16;
        if (payload->recyclableReadback && m_readbackPool.size() < kMaxPooledReadbackBuffers) {
            payload->recyclableReadback = false;
            m_readbackPool.push_back({std::move(payload->buffer), payload->byteSize, payload->usage, false});
        }
    }
    ReleaseSlot(m_buffers, m_freeBuffer, handle);
}

void WebGpuRhiDevice::Release(rhi::BindGroupHandle handle) noexcept
{
    if (const auto *payload = Resolve(m_bindGroups, handle)) {
        const uint64_t uid = payload->uid;
        for (auto it = m_pushConstantBindGroups.begin(); it != m_pushConstantBindGroups.end();) {
            if (it->first.groupUid == uid)
                it = m_pushConstantBindGroups.erase(it);
            else
                ++it;
        }
    }
    ReleaseSlot(m_bindGroups, m_freeBindGroup, handle);
}

void WebGpuRhiDevice::Release(rhi::GraphicsPipelineHandle handle) noexcept
{
    if (const auto *payload = Resolve(m_graphicsPipelines, handle); payload && payload->rootLayoutId != 0) {
        const uint64_t rootLayoutId = payload->rootLayoutId;
        for (auto it = m_pushConstantBindGroups.begin(); it != m_pushConstantBindGroups.end();) {
            if (it->first.rootLayoutId == rootLayoutId)
                it = m_pushConstantBindGroups.erase(it);
            else
                ++it;
        }
    }
    ReleaseSlot(m_graphicsPipelines, m_freeGraphicsPipeline, handle);
}

void WebGpuRhiDevice::Release(rhi::ComputePipelineHandle handle) noexcept
{
    if (const auto *payload = Resolve(m_computePipelines, handle); payload && payload->rootLayoutId != 0) {
        const uint64_t rootLayoutId = payload->rootLayoutId;
        for (auto it = m_pushConstantBindGroups.begin(); it != m_pushConstantBindGroups.end();) {
            if (it->first.rootLayoutId == rootLayoutId)
                it = m_pushConstantBindGroups.erase(it);
            else
                ++it;
        }
    }
    ReleaseSlot(m_computePipelines, m_freeComputePipeline, handle);
}

#define INFERNUX_WEB_RELEASE(Type, member, freeMember)                                                                 \
    void WebGpuRhiDevice::Release(rhi::Type##Handle handle) noexcept                                                   \
    {                                                                                                                  \
        ReleaseSlot(member, freeMember, handle);                                                                       \
    }

INFERNUX_WEB_RELEASE(Texture, m_textures, m_freeTexture)
INFERNUX_WEB_RELEASE(TextureView, m_textureViews, m_freeTextureView)
INFERNUX_WEB_RELEASE(Sampler, m_samplers, m_freeSampler)
INFERNUX_WEB_RELEASE(ShaderModule, m_shaderModules, m_freeShaderModule)
INFERNUX_WEB_RELEASE(BindingLayout, m_bindingLayouts, m_freeBindingLayout)

#undef INFERNUX_WEB_RELEASE

void WebGpuRhiDevice::PrepareRasterPass(const rhi::RasterPassDescription &description, WebGpuRasterPass &result) const
{
    if (description.colorCount > description.colors.size())
        throw std::invalid_argument("Raster pass exceeds the color attachment limit");
    result = {};
    for (uint32_t i = 0; i < description.colorCount; ++i) {
        const auto &source = description.colors[i];
        auto &attachment = result.colors[i];
        attachment.view = GetNativeTextureView(source.view);
        attachment.resolveTarget = GetNativeTextureView(source.resolve);
        attachment.loadOp = source.load == rhi::AttachmentLoad::Load ? wgpu::LoadOp::Load : wgpu::LoadOp::Clear;
        attachment.storeOp =
            source.store == rhi::AttachmentStore::Store ? wgpu::StoreOp::Store : wgpu::StoreOp::Discard;
        std::array<double, 4> clear;
        for (size_t channel = 0; channel < clear.size(); ++channel)
            clear[channel] =
                rhi::IsIntegerFormat(source.format)
                    ? double(static_cast<uint32_t>(std::clamp(double{source.clear[channel]}, 0.0, double{UINT32_MAX})))
                    : double{source.clear[channel]};
        attachment.clearValue = {clear[0], clear[1], clear[2], clear[3]};
    }
    result.descriptor.colorAttachmentCount = description.colorCount;
    result.descriptor.colorAttachments = description.colorCount ? result.colors.data() : nullptr;
    const auto &depth = description.depth;
    if (depth.view.IsValid()) {
        auto &attachment = result.depth;
        attachment.view = GetNativeTextureView(depth.view);
        attachment.depthReadOnly = depth.readOnly;
        attachment.depthClearValue = depth.clear;
        // WebGPU requires absent load/store operations for read-only aspects.
        // A zero-initialized native descriptor has Undefined, not Load/Store.
        if (!depth.readOnly) {
            attachment.depthLoadOp =
                depth.load == rhi::AttachmentLoad::Clear ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
            attachment.depthStoreOp =
                depth.store == rhi::AttachmentStore::Store ? wgpu::StoreOp::Store : wgpu::StoreOp::Discard;
        }
        if (rhi::IsStencilFormat(depth.format)) {
            attachment.stencilReadOnly = depth.readOnly;
            attachment.stencilClearValue = depth.clearStencil;
            if (!depth.readOnly) {
                attachment.stencilLoadOp = attachment.depthLoadOp;
                attachment.stencilStoreOp = attachment.depthStoreOp;
            }
        }
        result.descriptor.depthStencilAttachment = &attachment;
    }
}

WebGpuCommandEncoderContext::~WebGpuCommandEncoderContext()
{
    Reset();
}

void WebGpuCommandEncoderContext::Reset() noexcept
{
    for (const auto slab : pushConstantSlabs)
        device->m_pushConstantSlabs[slab].inUse = false;
    pushConstantSlabs.clear();
    nextPushConstantSlot = 0;
    encoder = nullptr;
    device = nullptr;
}

rhi::CommandEncoder WebGpuRhiDevice::MakeCommandEncoder(WebGpuCommandEncoderContext &context)
{
    if (!context.encoder) {
        context.device = this;
        context.encoder = m_device.CreateCommandEncoder();
    }
    return {&context, &s_commandDispatch};
}

rhi::GraphicsCommandEncoder WebGpuRhiDevice::MakeGraphicsCommandEncoder(WebGpuGraphicsCommandContext &context,
                                                                        WebGpuCommandEncoderContext &recording,
                                                                        wgpu::RenderPassEncoder pass) noexcept
{
    context = {};
    context.device = this;
    context.recording = &recording;
    context.pass = std::move(pass);
    return {&context, &s_graphicsDispatch};
}

rhi::ComputeCommandEncoder WebGpuRhiDevice::MakeComputeCommandEncoder(WebGpuComputeCommandContext &context,
                                                                      WebGpuCommandEncoderContext &recording,
                                                                      wgpu::ComputePassEncoder pass) noexcept
{
    context = {};
    context.device = this;
    context.recording = &recording;
    context.pass = std::move(pass);
    return {&context, &s_computeDispatch};
}

rhi::TransferCommandEncoder WebGpuRhiDevice::MakeTransferCommandEncoder(WebGpuTransferCommandContext &context,
                                                                        wgpu::CommandEncoder encoder) noexcept
{
    context = {};
    context.device = this;
    context.encoder = std::move(encoder);
    return {&context, &s_transferDispatch};
}

void WebGpuRhiDevice::BeginRasterPass(void *raw, const rhi::RasterPassDescription &description, const char *label,
                                      void *callbackContext, rhi::CommandEncoder::RasterCallback callback)
{
    auto &context = *static_cast<WebGpuCommandEncoderContext *>(raw);
    if (!context.device || !context.encoder || !callback)
        return;
    WebGpuRasterPass native;
    context.device->PrepareRasterPass(description, native);
    native.descriptor.label = label;
    auto pass = context.encoder.BeginRenderPass(&native.descriptor);
    WebGpuGraphicsCommandContext graphicsContext;
    const auto commands = context.device->MakeGraphicsCommandEncoder(graphicsContext, context, pass);
    callback(callbackContext, commands);
    pass.End();
}

void WebGpuRhiDevice::BeginComputePass(void *raw, const char *label, void *callbackContext,
                                       rhi::CommandEncoder::ComputeCallback callback)
{
    auto &context = *static_cast<WebGpuCommandEncoderContext *>(raw);
    if (!context.device || !context.encoder || !callback)
        return;
    wgpu::ComputePassDescriptor native;
    native.label = label;
    auto pass = context.encoder.BeginComputePass(&native);
    WebGpuComputeCommandContext computeContext;
    const auto commands = context.device->MakeComputeCommandEncoder(computeContext, context, pass);
    callback(callbackContext, commands);
    pass.End();
}

void WebGpuRhiDevice::RecordTransfer(void *raw, void *callbackContext, rhi::CommandEncoder::TransferCallback callback)
{
    auto &context = *static_cast<WebGpuCommandEncoderContext *>(raw);
    if (!context.device || !context.encoder || !callback)
        return;
    WebGpuTransferCommandContext transferContext;
    const auto commands = context.device->MakeTransferCommandEncoder(transferContext, context.encoder);
    callback(callbackContext, commands);
}

wgpu::Buffer WebGpuRhiDevice::GetNativeBuffer(rhi::BufferHandle handle) const noexcept
{
    const auto *payload = Resolve(m_buffers, handle);
    return payload ? payload->buffer : wgpu::Buffer{};
}

wgpu::Texture WebGpuRhiDevice::GetNativeTexture(rhi::TextureHandle handle) const noexcept
{
    const auto *payload = Resolve(m_textures, handle);
    return payload ? payload->texture : wgpu::Texture{};
}

wgpu::TextureView WebGpuRhiDevice::GetNativeTextureView(rhi::TextureViewHandle handle) const noexcept
{
    const auto *payload = Resolve(m_textureViews, handle);
    return payload ? payload->view : wgpu::TextureView{};
}

wgpu::Sampler WebGpuRhiDevice::GetNativeSampler(rhi::SamplerHandle handle) const noexcept
{
    const auto *payload = Resolve(m_samplers, handle);
    return payload ? payload->sampler : wgpu::Sampler{};
}

std::pair<uint32_t, uint32_t> WebGpuRhiDevice::AllocatePushConstantSlice(WebGpuCommandEncoderContext &recording,
                                                                     uint32_t byteSize, const void *data)
{
    constexpr uint32_t kPushConstantStride = 256;
    constexpr uint32_t kPushConstantSlotsPerSlab = 4096;

    if (recording.pushConstantSlabs.empty() || recording.nextPushConstantSlot == kPushConstantSlotsPerSlab) {
        const auto available = std::find_if(m_pushConstantSlabs.begin(), m_pushConstantSlabs.end(),
                                            [](const auto &slab) { return !slab.inUse; });
        const auto index = static_cast<uint32_t>(available - m_pushConstantSlabs.begin());
        if (available == m_pushConstantSlabs.end()) {
            wgpu::BufferDescriptor desc;
            desc.size = uint64_t{kPushConstantSlotsPerSlab} * kPushConstantStride;
            desc.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
            auto buffer = m_device.CreateBuffer(&desc);
            if (!buffer)
                return {UINT32_MAX, 0};
            m_pushConstantSlabs.push_back({std::move(buffer)});
        }
        recording.pushConstantSlabs.push_back(index);
        m_pushConstantSlabs[index].inUse = true;
        recording.nextPushConstantSlot = 0;
    }

    const auto index = recording.pushConstantSlabs.back();
    const auto &slab = m_pushConstantSlabs[index];
    const uint32_t offset = recording.nextPushConstantSlot++ * kPushConstantStride;
    if (data && byteSize > 0) {
        const uint32_t alignedBytes = static_cast<uint32_t>(AlignedUniformSize(byteSize));
        if (alignedBytes == byteSize) {
            m_queue.WriteBuffer(slab.buffer, offset, data, byteSize);
        } else {
            std::array<uint8_t, kPushConstantStride> scratch{};
            std::memcpy(scratch.data(), data, byteSize);
            m_queue.WriteBuffer(slab.buffer, offset, scratch.data(), alignedBytes);
        }
    }
    return {index, offset};
}

wgpu::BindGroup WebGpuRhiDevice::AcquirePushConstantBindGroup(uint64_t rootLayoutId, wgpu::BindGroupLayout layout,
                                                              const BindGroupPayload *group, uint32_t slabIndex)
{
    if (slabIndex >= m_pushConstantSlabs.size())
        return {};
    const PushBindGroupKey key{rootLayoutId, group ? group->uid : 0, slabIndex};
    const auto found = m_pushConstantBindGroups.find(key);
    if (found != m_pushConstantBindGroups.end())
        return found->second;
    auto created = CreateNativeBindGroup(group ? &group->desc : nullptr, layout, m_pushConstantSlabs[slabIndex].buffer);
    if (!created)
        return {};
    m_pushConstantBindGroups.emplace(key, created);
    return created;
}

wgpu::Buffer WebGpuRhiDevice::EnsureCopyScratch(uint64_t byteSize)
{
    if (m_copyScratch && m_copyScratchBytes >= byteSize)
        return m_copyScratch;
    const uint64_t allocBytes = std::max<uint64_t>(byteSize, 64 * 1024);
    wgpu::BufferDescriptor descriptor;
    descriptor.size = allocBytes;
    descriptor.usage = wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst;
    m_copyScratch = m_device.CreateBuffer(&descriptor);
    m_copyScratchBytes = m_copyScratch ? allocBytes : 0;
    return m_copyScratch;
}

void WebGpuRhiDevice::BindGraphicsGroup(WebGpuGraphicsCommandContext &context, uint32_t setIndex)
{
    const auto *pipeline = Resolve(m_graphicsPipelines, context.pipeline);
    if (!pipeline || setIndex >= pipeline->layoutCount)
        return;
    const auto handle = context.groups[setIndex];
    const auto *group = Resolve(m_bindGroups, handle);
    if (setIndex == WebPushConstantGroup && pipeline->pushConstantBytes > 0) {
        if (context.pushConstantSlab == UINT32_MAX || (pipeline->rootHasResources && !group))
            return;
        if (pipeline->rootHasDynamicUniform && !context.groupOffsets[setIndex])
            return;
        auto native = AcquirePushConstantBindGroup(pipeline->rootLayoutId, pipeline->layouts[setIndex], group,
                                                   context.pushConstantSlab);
        if (!native)
            return;
        if (pipeline->rootHasDynamicUniform) {
            const std::array<uint32_t, 2> offsets{*context.groupOffsets[setIndex], context.pushConstantOffset};
            context.pass.SetBindGroup(setIndex, native, static_cast<size_t>(offsets.size()), offsets.data());
        } else {
            context.pass.SetBindGroup(setIndex, native, 1u, &context.pushConstantOffset);
        }
    } else if (group) {
        const auto &offset = context.groupOffsets[setIndex];
        context.pass.SetBindGroup(setIndex, group->group, offset ? 1u : 0u, offset ? &*offset : nullptr);
    }
}

void WebGpuRhiDevice::BindComputeGroup(WebGpuComputeCommandContext &context, uint32_t setIndex)
{
    const auto *pipeline = Resolve(m_computePipelines, context.pipeline);
    if (!pipeline || setIndex >= pipeline->layoutCount)
        return;
    const auto *group = Resolve(m_bindGroups, context.groups[setIndex]);
    if (setIndex == WebPushConstantGroup && pipeline->pushConstantBytes > 0) {
        if (context.pushConstantSlab == UINT32_MAX || (pipeline->rootHasResources && !group))
            return;
        auto native = AcquirePushConstantBindGroup(pipeline->rootLayoutId, pipeline->layouts[setIndex], group,
                                                   context.pushConstantSlab);
        if (native)
            context.pass.SetBindGroup(setIndex, native, 1u, &context.pushConstantOffset);
    } else if (group) {
        context.pass.SetBindGroup(setIndex, group->group);
    }
}

void WebGpuRhiDevice::BindPipeline(void *raw, rhi::GraphicsPipelineHandle pipeline)
{
    auto &context = *static_cast<WebGpuGraphicsCommandContext *>(raw);
    if (context.pipeline == pipeline)
        return;
    const auto *payload = context.device->Resolve(context.device->m_graphicsPipelines, pipeline);
    if (!payload)
        return;
    context.pipeline = pipeline;
    context.pass.SetPipeline(payload->pipeline);
    context.pass.SetStencilReference(payload->stencilReference);
    for (uint32_t index = 0; index < payload->layoutCount; ++index) {
        const auto *group = context.device->Resolve(context.device->m_bindGroups, context.groups[index]);
        if (group && payload->layoutHandles[index].IsValid() && group->desc.layout != payload->layoutHandles[index]) {
            context.groups[index] = {};
            context.groupOffsets[index].reset();
            continue;
        }
        context.device->BindGraphicsGroup(context, index);
    }
}

void WebGpuRhiDevice::BindGroup(void *raw, rhi::GraphicsPipelineHandle pipeline, uint32_t setIndex,
                                rhi::BindGroupHandle group)
{
    auto &context = *static_cast<WebGpuGraphicsCommandContext *>(raw);
    if (pipeline != context.pipeline || setIndex >= context.groups.size())
        return;
    if (context.groups[setIndex] == group && !context.groupOffsets[setIndex])
        return;
    context.groups[setIndex] = group;
    context.groupOffsets[setIndex].reset();
    context.device->BindGraphicsGroup(context, setIndex);
}

void WebGpuRhiDevice::BindGroupDynamic(void *raw, rhi::GraphicsPipelineHandle pipeline, uint32_t setIndex,
                                       rhi::BindGroupHandle group, uint32_t offset)
{
    auto &context = *static_cast<WebGpuGraphicsCommandContext *>(raw);
    if (pipeline != context.pipeline || setIndex >= context.groups.size())
        return;
    if (context.groups[setIndex] == group && context.groupOffsets[setIndex] == offset)
        return;
    context.groups[setIndex] = group;
    context.groupOffsets[setIndex] = offset;
    context.device->BindGraphicsGroup(context, setIndex);
}

void WebGpuRhiDevice::SetScissor(void *raw, uint32_t x, uint32_t y, uint32_t width, uint32_t height)
{
    static_cast<WebGpuGraphicsCommandContext *>(raw)->pass.SetScissorRect(x, y, width, height);
}

void WebGpuRhiDevice::SetViewport(void *raw, float x, float y, float width, float height, float minDepth,
                                  float maxDepth)
{
    static_cast<WebGpuGraphicsCommandContext *>(raw)->pass.SetViewport(x, y, width, height, minDepth, maxDepth);
}

void WebGpuRhiDevice::PushConstants(void *raw, rhi::GraphicsPipelineHandle pipeline, rhi::ShaderStage,
                                    uint32_t byteSize, const void *data)
{
    auto &context = *static_cast<WebGpuGraphicsCommandContext *>(raw);
    const auto *payload = context.device->Resolve(context.device->m_graphicsPipelines, pipeline);
    if (!payload || pipeline != context.pipeline || byteSize > payload->pushConstantBytes)
        return;
    const auto [slabIndex, offset] = context.device->AllocatePushConstantSlice(*context.recording, byteSize, data);
    context.pushConstantSlab = slabIndex;
    context.pushConstantOffset = offset;
    context.pushConstantBytes = byteSize;
    context.device->BindGraphicsGroup(context, WebPushConstantGroup);
}

void WebGpuRhiDevice::Draw(void *raw, uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                           uint32_t firstInstance)
{
    static_cast<WebGpuGraphicsCommandContext *>(raw)->pass.Draw(vertexCount, instanceCount, firstVertex, firstInstance);
}

void WebGpuRhiDevice::BindVertexBuffer(void *raw, uint32_t slot, rhi::BufferHandle handle, uint64_t offset,
                                       uint64_t byteSize)
{
    auto &context = *static_cast<WebGpuGraphicsCommandContext *>(raw);
    const auto *buffer = context.device->Resolve(context.device->m_buffers, handle);
    assert(buffer);
    const uint64_t resolvedSize = byteSize ? byteSize : buffer->byteSize - offset;
    if (slot < context.vertexBuffers.size()) {
        auto &bound = context.vertexBuffers[slot];
        if (bound.valid && bound.buffer == handle && bound.offset == offset && bound.byteSize == resolvedSize)
            return;
        bound = {handle, offset, resolvedSize, true};
    }
    context.pass.SetVertexBuffer(slot, buffer->buffer, offset, resolvedSize);
}

void WebGpuRhiDevice::BindIndexBuffer(void *raw, rhi::BufferHandle handle, rhi::IndexFormat format, uint64_t offset,
                                      uint64_t byteSize)
{
    auto &context = *static_cast<WebGpuGraphicsCommandContext *>(raw);
    const auto *buffer = context.device->Resolve(context.device->m_buffers, handle);
    assert(buffer);
    const uint64_t resolvedSize = byteSize ? byteSize : buffer->byteSize - offset;
    if (context.indexBound && context.indexBuffer == handle && context.indexFormat == format &&
        context.indexOffset == offset && context.indexByteSize == resolvedSize)
        return;
    context.indexBuffer = handle;
    context.indexFormat = format;
    context.indexOffset = offset;
    context.indexByteSize = resolvedSize;
    context.indexBound = true;
    context.pass.SetIndexBuffer(
        buffer->buffer, format == rhi::IndexFormat::Uint16 ? wgpu::IndexFormat::Uint16 : wgpu::IndexFormat::Uint32,
        offset, resolvedSize);
}

void WebGpuRhiDevice::DrawIndexed(void *raw, uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                                  int32_t baseVertex, uint32_t firstInstance)
{
    static_cast<WebGpuGraphicsCommandContext *>(raw)->pass.DrawIndexed(indexCount, instanceCount, firstIndex,
                                                                       baseVertex, firstInstance);
}

void WebGpuRhiDevice::DrawIndexedIndirect(void *raw, rhi::BufferHandle arguments, uint64_t offset, uint32_t drawCount,
                                          uint32_t stride)
{
    auto &context = *static_cast<WebGpuGraphicsCommandContext *>(raw);
    const auto *buffer = context.device->Resolve(context.device->m_buffers, arguments);
    assert(buffer);
    for (uint32_t index = 0; index < drawCount; ++index)
        context.pass.DrawIndexedIndirect(buffer->buffer, offset + static_cast<uint64_t>(index) * stride);
}

void WebGpuRhiDevice::DrawIndirect(void *raw, rhi::BufferHandle arguments, uint64_t offset, uint32_t drawCount,
                                   uint32_t stride)
{
    auto &context = *static_cast<WebGpuGraphicsCommandContext *>(raw);
    const auto *buffer = context.device->Resolve(context.device->m_buffers, arguments);
    if (!buffer)
        return;
    for (uint32_t index = 0; index < drawCount; ++index)
        context.pass.DrawIndirect(buffer->buffer, offset + static_cast<uint64_t>(index) * stride);
}

void WebGpuRhiDevice::BindComputePipeline(void *raw, rhi::ComputePipelineHandle pipeline)
{
    auto &context = *static_cast<WebGpuComputeCommandContext *>(raw);
    if (context.pipeline == pipeline)
        return;
    const auto *payload = context.device->Resolve(context.device->m_computePipelines, pipeline);
    if (!payload)
        return;
    context.pipeline = pipeline;
    context.pass.SetPipeline(payload->pipeline);
    for (uint32_t index = 0; index < payload->layoutCount; ++index) {
        const auto *group = context.device->Resolve(context.device->m_bindGroups, context.groups[index]);
        if (group && payload->layoutHandles[index].IsValid() && group->desc.layout != payload->layoutHandles[index]) {
            context.groups[index] = {};
            continue;
        }
        context.device->BindComputeGroup(context, index);
    }
}

bool WebGpuRhiDevice::CanRecordCompute(void *raw, rhi::ComputePipelineHandle pipeline, rhi::BindGroupHandle group)
{
    const auto &context = *static_cast<WebGpuComputeCommandContext *>(raw);
    if (!context.device || !context.pass)
        return false;
    const auto *program = context.device->Resolve(context.device->m_computePipelines, pipeline);
    const auto *bindings = context.device->Resolve(context.device->m_bindGroups, group);
    return program && bindings && program->resourceLayout == bindings->desc.layout;
}

void WebGpuRhiDevice::BindComputeGroup(void *raw, rhi::ComputePipelineHandle pipeline, uint32_t setIndex,
                                       rhi::BindGroupHandle group)
{
    auto &context = *static_cast<WebGpuComputeCommandContext *>(raw);
    if (pipeline != context.pipeline || setIndex >= context.groups.size())
        return;
    const auto *payload = context.device->Resolve(context.device->m_computePipelines, pipeline);
    if (context.groups[setIndex] == group &&
        !(setIndex == WebPushConstantGroup && payload && payload->pushConstantBytes > 0))
        return;
    context.groups[setIndex] = group;
    context.device->BindComputeGroup(context, setIndex);
}

void WebGpuRhiDevice::PushComputeConstants(void *raw, rhi::ComputePipelineHandle pipeline, uint32_t byteSize,
                                           const void *data)
{
    auto &context = *static_cast<WebGpuComputeCommandContext *>(raw);
    const auto *payload = context.device->Resolve(context.device->m_computePipelines, pipeline);
    if (!payload || pipeline != context.pipeline || byteSize > payload->pushConstantBytes)
        return;
    const auto [slabIndex, offset] = context.device->AllocatePushConstantSlice(*context.recording, byteSize, data);
    context.pushConstantSlab = slabIndex;
    context.pushConstantOffset = offset;
    context.pushConstantBytes = byteSize;
    context.device->BindComputeGroup(context, WebPushConstantGroup);
}

void WebGpuRhiDevice::Dispatch(void *raw, uint32_t x, uint32_t y, uint32_t z)
{
    static_cast<WebGpuComputeCommandContext *>(raw)->pass.DispatchWorkgroups(x, y, z);
}

void WebGpuRhiDevice::DispatchIndirect(void *raw, rhi::BufferHandle arguments, uint64_t offset)
{
    auto &context = *static_cast<WebGpuComputeCommandContext *>(raw);
    const auto *buffer = context.device->Resolve(context.device->m_buffers, arguments);
    if (buffer)
        context.pass.DispatchWorkgroupsIndirect(buffer->buffer, offset);
}

void WebGpuRhiDevice::CopyBuffer(void *raw, rhi::BufferHandle source, rhi::BufferHandle destination,
                                 const rhi::BufferCopyRegion &region)
{
    auto &context = *static_cast<WebGpuTransferCommandContext *>(raw);
    const auto *src = context.device->Resolve(context.device->m_buffers, source);
    const auto *dst = context.device->Resolve(context.device->m_buffers, destination);
    if (!src || !dst)
        return;
    if (src == dst) {
        // WebGPU requires distinct buffers even for disjoint range copies.
        const auto temporary = context.device->EnsureCopyScratch(region.byteSize);
        if (!temporary)
            return;
        context.encoder.CopyBufferToBuffer(src->buffer, region.sourceOffset, temporary, 0, region.byteSize);
        context.encoder.CopyBufferToBuffer(temporary, 0, dst->buffer, region.destinationOffset, region.byteSize);
        return;
    }
    context.encoder.CopyBufferToBuffer(src->buffer, region.sourceOffset, dst->buffer, region.destinationOffset,
                                       region.byteSize);
}

bool WebGpuRhiDevice::UpdateBuffer(void *raw, rhi::BufferHandle destination, uint64_t offset, const void *data,
                                   uint64_t byteSize)
{
    auto &context = *static_cast<WebGpuTransferCommandContext *>(raw);
    const auto *target = context.device ? context.device->Resolve(context.device->m_buffers, destination) : nullptr;
    if (!context.encoder || !target || byteSize > std::numeric_limits<size_t>::max() || offset > target->byteSize ||
        byteSize > target->byteSize - offset)
        return false;
    wgpu::BufferDescriptor desc;
    desc.size = byteSize;
    desc.usage = wgpu::BufferUsage::CopySrc;
    desc.mappedAtCreation = true;
    const auto snapshot = context.device->m_device.CreateBuffer(&desc);
    if (!snapshot)
        return false;
    void *mapped = snapshot.GetMappedRange(0, byteSize);
    if (!mapped)
        return false;
    std::memcpy(mapped, data, static_cast<size_t>(byteSize));
    snapshot.Unmap();
    context.encoder.CopyBufferToBuffer(snapshot, 0, target->buffer, offset, byteSize);
    context.uploadStagingBytes += byteSize;
    ++context.uploadAllocations;
    // The encoded copy retains its own reference. Do not Destroy the buffer
    // while that command may still execute.
    return true;
}

bool WebGpuRhiDevice::FillBuffer(void *raw, rhi::BufferHandle destination, uint64_t offset, uint64_t byteSize,
                                 uint32_t value)
{
    auto &context = *static_cast<WebGpuTransferCommandContext *>(raw);
    const auto *buffer = context.device->Resolve(context.device->m_buffers, destination);
    if (!buffer || offset > buffer->byteSize || byteSize > buffer->byteSize - offset)
        return false;
    if (value == 0) {
        context.encoder.ClearBuffer(buffer->buffer, offset, byteSize);
        return true;
    }
    // WebGPU exposes only zero clears. A nonzero fill is an explicit upload
    // snapshot; common activation/gradient clears stay on the device.
    const std::vector<uint32_t> values(static_cast<size_t>(byteSize / 4), value);
    return UpdateBuffer(raw, destination, offset, values.data(), byteSize);
}

bool WebGpuRhiDevice::CopyTextureToBuffer(void *raw, rhi::TextureHandle source, rhi::BufferHandle destination,
                                          const rhi::TextureBufferCopyRegion &region)
{
    return CopyTextureBuffer(raw, source, destination, region, true);
}

bool WebGpuRhiDevice::CopyBufferToTexture(void *raw, rhi::BufferHandle source, rhi::TextureHandle destination,
                                          const rhi::TextureBufferCopyRegion &region)
{
    return CopyTextureBuffer(raw, destination, source, region, false);
}

bool WebGpuRhiDevice::CopyTextureBuffer(void *raw, rhi::TextureHandle texture, rhi::BufferHandle handle,
                                        const rhi::TextureBufferCopyRegion &region, bool toBuffer)
{
    auto &context = *static_cast<WebGpuTransferCommandContext *>(raw);
    const auto *image = context.device->Resolve(context.device->m_textures, texture);
    const auto *buffer = context.device->Resolve(context.device->m_buffers, handle);
    const auto layout = image && buffer ? rhi::PrepareTextureBufferCopy(image->desc, buffer->usage, buffer->byteSize,
                                                                         region, toBuffer)
                                        : std::nullopt;
    if (!layout) {
        context.device->SetError("invalid WebGPU texture-buffer copy region");
        return false;
    }
    const bool depth = region.aspect == rhi::TextureAspect::Depth;
    if (depth && !toBuffer) {
        context.device->SetError("WebGPU cannot copy a buffer into this depth format");
        return false;
    }
    const bool wholeMip = region.textureX == 0 && region.textureY == 0 && region.width == layout->mipWidth &&
                          region.height == layout->mipHeight;
    constexpr uint32_t kRowAlignment = 256;
    const auto rowStride = layout->rowStride;
    wgpu::TexelCopyBufferInfo copyBuffer;
    copyBuffer.buffer = buffer->buffer;
    copyBuffer.layout.offset = region.bufferOffset;
    if (region.height > 1)
        copyBuffer.layout.bytesPerRow = rowStride;
    wgpu::TexelCopyTextureInfo copyTexture;
    copyTexture.texture = image->texture;
    copyTexture.mipLevel = region.textureMip;
    copyTexture.origin = {region.textureX, region.textureY, region.textureLayer};
    copyTexture.aspect = ToWebAspect(region.aspect);
    wgpu::Extent3D size{region.width, region.height, 1};
    const auto copy = [&]() {
        if (toBuffer)
            context.encoder.CopyTextureToBuffer(&copyTexture, &copyBuffer, &size);
        else
            context.encoder.CopyBufferToTexture(&copyBuffer, &copyTexture, &size);
    };
    if ((!depth || wholeMip) && (region.height == 1 || rowStride % kRowAlignment == 0)) {
        copy();
    } else if (!depth) {
        // Each one-row copy has an implicit stride and writes the exact packed
        // range. The caller's logical layout is identical on both devices.
        copyBuffer.layout.bytesPerRow = wgpu::kCopyStrideUndefined;
        size.height = 1;
        for (uint32_t row = 0; row < region.height; ++row) {
            copyBuffer.layout.offset = region.bufferOffset + uint64_t(row) * rowStride;
            copyTexture.origin.y = region.textureY + row;
            copy();
        }
    } else {
        // WebGPU reads a whole depth mip layer. Pack only the requested
        // rectangle into the caller's destination, on the same command encoder.
        const auto texelBytes = rhi::TextureBufferCopyRegion::TexelBytes(image->desc.format);
        const uint64_t mipRowBytes = uint64_t{layout->mipWidth} * texelBytes;
        const uint64_t alignedStride = (mipRowBytes + kRowAlignment - 1) & ~(uint64_t{kRowAlignment} - 1);
        const uint64_t sourceOffset = region.textureY * alignedStride + uint64_t{region.textureX} * texelBytes;
        if (alignedStride > UINT32_MAX || sourceOffset % 4 || layout->rowBytes % 4 || rowStride % 4) {
            context.device->SetError("WebGPU packed depth copy requires four-byte buffer rows");
            return false;
        }
        const auto scratch = context.device->EnsureCopyScratch(alignedStride * layout->mipHeight);
        if (!scratch)
            return false;
        copyBuffer.buffer = scratch;
        copyBuffer.layout.offset = 0;
        copyBuffer.layout.bytesPerRow = static_cast<uint32_t>(alignedStride);
        copyTexture.origin.x = 0;
        copyTexture.origin.y = 0;
        size.width = layout->mipWidth;
        size.height = layout->mipHeight;
        copy();
        for (uint32_t row = 0; row < region.height; ++row)
            context.encoder.CopyBufferToBuffer(scratch, sourceOffset + row * alignedStride, buffer->buffer,
                                               region.bufferOffset + uint64_t{row} * rowStride, layout->rowBytes);
    }
    return true;
}

void WebGpuRhiDevice::CopyTexture(void *raw, rhi::TextureHandle source, rhi::TextureHandle destination,
                                  const rhi::TextureCopyRegion &region)
{
    auto &context = *static_cast<WebGpuTransferCommandContext *>(raw);
    const auto *src = context.device->Resolve(context.device->m_textures, source);
    const auto *dst = context.device->Resolve(context.device->m_textures, destination);
    if (!src || !dst)
        return;
    wgpu::TexelCopyTextureInfo srcInfo;
    srcInfo.texture = src->texture;
    srcInfo.mipLevel = region.sourceMip;
    srcInfo.origin = {region.sourceX, region.sourceY, region.sourceLayer + region.sourceZ};
    srcInfo.aspect = ToWebAspect(region.aspect);
    wgpu::TexelCopyTextureInfo dstInfo;
    dstInfo.texture = dst->texture;
    dstInfo.mipLevel = region.destinationMip;
    dstInfo.origin = {region.destinationX, region.destinationY, region.destinationLayer + region.destinationZ};
    dstInfo.aspect = ToWebAspect(region.aspect);
    wgpu::Extent3D size{region.width, region.height, region.depth};
    context.encoder.CopyTextureToTexture(&srcInfo, &dstInfo, &size);
}

void WebGpuRhiDevice::ResolveTexture(void *raw, rhi::TextureHandle, rhi::TextureHandle,
                                     const rhi::TextureResolveRegion &)
{
    static_cast<WebGpuTransferCommandContext *>(raw)->device->SetError(
        "WebGPU multisample resolves must be declared on a render-pass attachment");
}

const std::string &WebGpuRhiDevice::LastError() const noexcept
{
    return m_lastError;
}

wgpu::TextureFormat WebGpuRhiDevice::NativeFormat(rhi::PixelFormat format) noexcept
{
    return ToWebFormat(format);
}

void WebGpuRhiDevice::ClearError() noexcept
{
    m_lastError.clear();
}

void WebGpuRhiDevice::SetError(std::string message)
{
    m_lastError = std::move(message);
}

} // namespace infernux::web
