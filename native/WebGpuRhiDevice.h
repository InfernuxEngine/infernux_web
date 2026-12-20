#pragma once

#include <function/renderer/rhi/RhiCommand.h>
#include <function/renderer/rhi/RhiDevice.h>
#include <function/renderer/rhi/RhiPipelinePreparation.h>
#include <function/renderer/rhi/RhiRasterPass.h>
#include <function/renderer/rhi/RhiTexture.h>
#include <function/renderer/rhi/RhiUpload.h>

#include <webgpu/webgpu_cpp.h>

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernux::web
{

inline constexpr uint32_t WebSamplerBindingBase = 500;
inline constexpr uint32_t WebPushConstantGroup = rhi::RootConstantGroup;
inline constexpr uint32_t WebPushConstantBinding = rhi::RootConstantBinding;

[[nodiscard]] constexpr uint32_t WebSamplerBinding(uint32_t textureBinding) noexcept
{
    return WebSamplerBindingBase + textureBinding;
}

class WebGpuRhiDevice;
struct WebGpuCommandEncoderContext;

struct WebGpuRasterPass
{
    std::array<wgpu::RenderPassColorAttachment, rhi::RasterPassDescription::MaxColorTargets> colors{};
    wgpu::RenderPassDepthStencilAttachment depth{};
    wgpu::RenderPassDescriptor descriptor{};
};

struct WebGpuGraphicsCommandContext final
{
    struct BoundVertexBuffer final
    {
        rhi::BufferHandle buffer;
        uint64_t offset = 0;
        uint64_t byteSize = 0;
        bool valid = false;
    };

    WebGpuRhiDevice *device = nullptr;
    WebGpuCommandEncoderContext *recording = nullptr;
    wgpu::RenderPassEncoder pass;
    rhi::GraphicsPipelineHandle pipeline;
    std::array<rhi::BindGroupHandle, rhi::GraphicsPipelineDesc::MaxBindingLayouts> groups{};
    std::array<std::optional<uint32_t>, rhi::GraphicsPipelineDesc::MaxBindingLayouts> groupOffsets{};
    std::array<BoundVertexBuffer, rhi::VertexInputLayout::MaxBuffers> vertexBuffers{};
    rhi::BufferHandle indexBuffer;
    rhi::IndexFormat indexFormat = rhi::IndexFormat::Uint16;
    uint64_t indexOffset = 0;
    uint64_t indexByteSize = 0;
    bool indexBound = false;
    uint32_t pushConstantSlab = UINT32_MAX;
    uint32_t pushConstantOffset = 0;
    uint32_t pushConstantBytes = 0;
};

struct WebGpuComputeCommandContext final
{
    WebGpuRhiDevice *device = nullptr;
    WebGpuCommandEncoderContext *recording = nullptr;
    wgpu::ComputePassEncoder pass;
    rhi::ComputePipelineHandle pipeline;
    std::array<rhi::BindGroupHandle, rhi::ComputePipelineDesc::MaxBindingLayouts> groups{};
    uint32_t pushConstantSlab = UINT32_MAX;
    uint32_t pushConstantOffset = 0;
    uint32_t pushConstantBytes = 0;
};

struct WebGpuTransferCommandContext final
{
    WebGpuRhiDevice *device = nullptr;
    wgpu::CommandEncoder encoder;
    uint64_t uploadStagingBytes = 0;
    uint64_t uploadAllocations = 0;
};

struct WebGpuCommandEncoderContext final
{
    WebGpuCommandEncoderContext() = default;
    ~WebGpuCommandEncoderContext();
    WebGpuCommandEncoderContext(const WebGpuCommandEncoderContext &) = delete;
    WebGpuCommandEncoderContext &operator=(const WebGpuCommandEncoderContext &) = delete;

    explicit operator bool() const noexcept { return static_cast<bool>(encoder); }
    [[nodiscard]] const wgpu::CommandEncoder &NativeEncoder() const noexcept { return encoder; }
    [[nodiscard]] wgpu::CommandBuffer Finish() const { return encoder.Finish(); }
    // After queue submission, subsequent writes on that queue can reuse the
    // slabs. A recording discarded without submission can return them as well.
    void Reset() noexcept;

  private:
    friend class WebGpuRhiDevice;
    WebGpuRhiDevice *device = nullptr;
    wgpu::CommandEncoder encoder;
    std::vector<uint32_t> pushConstantSlabs;
    uint32_t nextPushConstantSlot = 0;
};

class WebGpuRhiDevice final : public rhi::Device
{
  public:
    WebGpuRhiDevice(wgpu::Device device, wgpu::Queue queue, uint32_t maxStorageBuffersPerStage);
    ~WebGpuRhiDevice() override;

    [[nodiscard]] rhi::ShaderSourceLanguage GetShaderSourceLanguage() const noexcept override
    {
        return rhi::ShaderSourceLanguage::Wgsl;
    }

    WebGpuRhiDevice(const WebGpuRhiDevice &) = delete;
    WebGpuRhiDevice &operator=(const WebGpuRhiDevice &) = delete;

    [[nodiscard]] rhi::DeviceId GetDeviceId() const noexcept override;
    [[nodiscard]] const rhi::DeviceCaps &GetCapabilities() const noexcept override;
    [[nodiscard]] std::shared_ptr<rhi::DeviceLifetime> GetLifetime() const noexcept override;

    [[nodiscard]] rhi::BufferHandle CreateBuffer(const rhi::BufferDesc &desc) override;
    [[nodiscard]] rhi::TextureHandle CreateTexture(const rhi::TextureDesc &desc) override;
    [[nodiscard]] bool GetTextureDesc(rhi::TextureHandle handle, rhi::TextureDesc &desc) const noexcept override;
    [[nodiscard]] rhi::TextureViewHandle CreateTextureView(const rhi::TextureViewDesc &desc) override;
    [[nodiscard]] rhi::SamplerHandle CreateSampler(const rhi::SamplerDesc &desc) override;
    [[nodiscard]] rhi::ShaderModuleHandle CreateShaderModule(const rhi::ShaderModuleDesc &desc) override;
    [[nodiscard]] rhi::BindingLayoutHandle CreateBindingLayout(const rhi::BindingLayoutDesc &desc) override;
    [[nodiscard]] rhi::BindingLayoutHandle
    CreateBindingLayout(const rhi::BindingLayoutDesc &desc, std::optional<uint32_t> dynamicUniformBinding) override;
    [[nodiscard]] rhi::BindGroupHandle CreateBindGroup(const rhi::BindGroupDesc &desc) override;
    [[nodiscard]] rhi::GraphicsPipelineHandle CreateGraphicsPipeline(const rhi::GraphicsPipelineDesc &desc) override;
    [[nodiscard]] rhi::GraphicsPipelinePreparation PrepareGraphicsPipeline(const rhi::GraphicsPipelineDesc &desc) override;
    [[nodiscard]] rhi::ComputePipelineHandle CreateComputePipeline(const rhi::ComputePipelineDesc &desc) override;
    [[nodiscard]] rhi::ComputePipelinePreparation PrepareComputePipeline(const rhi::ComputePipelineDesc &desc) override;

    bool WriteBuffer(rhi::BufferHandle handle, uint64_t offset, const void *data, uint64_t byteSize) override;
    /// Queue imported mip payloads before subsequent draws. Browser queue writes
    /// capture their input bytes immediately; no CPU completion wait is needed.
    [[nodiscard]] std::shared_ptr<rhi::TextureResource> UploadTexture(const rhi::TextureUploadRequest &request) override;
    [[nodiscard]] bool ReadBuffer(rhi::BufferHandle handle, uint64_t offset, void *data, uint64_t byteSize) override;

    void Release(rhi::BufferHandle handle) noexcept override;
    void Release(rhi::TextureHandle handle) noexcept override;
    void Release(rhi::TextureViewHandle handle) noexcept override;
    void Release(rhi::SamplerHandle handle) noexcept override;
    void Release(rhi::ShaderModuleHandle handle) noexcept override;
    void Release(rhi::BindingLayoutHandle handle) noexcept override;
    void Release(rhi::BindGroupHandle handle) noexcept override;
    void Release(rhi::GraphicsPipelineHandle handle) noexcept override;
    void Release(rhi::ComputePipelineHandle handle) noexcept override;

    void PrepareRasterPass(const rhi::RasterPassDescription &description, WebGpuRasterPass &result) const;
    [[nodiscard]] rhi::CommandEncoder MakeCommandEncoder(WebGpuCommandEncoderContext &context);
    [[nodiscard]] rhi::GraphicsCommandEncoder MakeGraphicsCommandEncoder(WebGpuGraphicsCommandContext &context,
                                                                         WebGpuCommandEncoderContext &recording,
                                                                         wgpu::RenderPassEncoder pass) noexcept;
    [[nodiscard]] rhi::ComputeCommandEncoder MakeComputeCommandEncoder(WebGpuComputeCommandContext &context,
                                                                       WebGpuCommandEncoderContext &recording,
                                                                       wgpu::ComputePassEncoder pass) noexcept;
    [[nodiscard]] rhi::TransferCommandEncoder MakeTransferCommandEncoder(WebGpuTransferCommandContext &context,
                                                                         wgpu::CommandEncoder encoder) noexcept;

    /// Narrow bridge for browser-native render passes that consume buffers
    /// produced by backend-neutral compute systems.
    [[nodiscard]] wgpu::Buffer GetNativeBuffer(rhi::BufferHandle handle) const noexcept;
    [[nodiscard]] wgpu::Texture GetNativeTexture(rhi::TextureHandle handle) const noexcept;
    [[nodiscard]] wgpu::TextureView GetNativeTextureView(rhi::TextureViewHandle handle) const noexcept;
    [[nodiscard]] wgpu::Sampler GetNativeSampler(rhi::SamplerHandle handle) const noexcept;
    [[nodiscard]] wgpu::Device NativeDevice() const noexcept
    {
        return m_device;
    }
    [[nodiscard]] wgpu::Queue NativeQueue() const noexcept
    {
        return m_queue;
    }

    [[nodiscard]] const std::string &LastError() const noexcept;
    [[nodiscard]] static wgpu::TextureFormat NativeFormat(rhi::PixelFormat format) noexcept;
    void ClearError() noexcept;

  private:
    struct BufferPayload final
    {
        wgpu::Buffer buffer;
        uint64_t byteSize = 0;
        rhi::BufferUsageFlags usage = rhi::BufferUsageFlags::None;
        bool recyclableReadback = false;
    };

    struct TexturePayload final
    {
        wgpu::Texture texture;
        rhi::TextureDesc desc{};
    };

    struct TextureViewPayload final
    {
        wgpu::TextureView view;
    };

    struct SamplerPayload final
    {
        wgpu::Sampler sampler;
    };

    struct ShaderModulePayload final
    {
        wgpu::ShaderModule module;
    };

    struct BindingLayoutPayload final
    {
        wgpu::BindGroupLayout layout;
        rhi::BindingLayoutDesc desc{};
        std::optional<uint32_t> dynamicUniformBinding;
    };

    struct BindGroupPayload final
    {
        wgpu::BindGroup group;
        rhi::BindGroupDesc desc{};
        uint64_t uid = 0;
    };

    struct GraphicsPipelinePayload final
    {
        wgpu::RenderPipeline pipeline;
        std::array<wgpu::BindGroupLayout, rhi::GraphicsPipelineDesc::MaxBindingLayouts> layouts{};
        std::array<rhi::BindingLayoutHandle, rhi::GraphicsPipelineDesc::MaxBindingLayouts> layoutHandles{};
        uint32_t layoutCount = 0;
        uint32_t pushConstantBytes = 0;
        uint64_t rootLayoutId = 0;
        bool rootHasResources = false;
        bool rootHasDynamicUniform = false;
        uint32_t stencilReference = 0;
    };

    template <typename Payload> struct PendingPipeline final
    {
        Payload payload;
        std::string error;
        bool complete = false;
    };

    [[nodiscard]] rhi::GraphicsPipelineHandle
    CreateGraphicsPipeline(const rhi::GraphicsPipelineDesc &desc,
                           std::shared_ptr<PendingPipeline<GraphicsPipelinePayload>> *preparation);

    struct ComputePipelinePayload final
    {
        wgpu::ComputePipeline pipeline;
        std::array<wgpu::BindGroupLayout, rhi::ComputePipelineDesc::MaxBindingLayouts> layouts{};
        std::array<rhi::BindingLayoutHandle, rhi::ComputePipelineDesc::MaxBindingLayouts> layoutHandles{};
        uint32_t layoutCount = 0;
        uint32_t pushConstantBytes = 0;
        uint64_t rootLayoutId = 0;
        bool rootHasResources = false;
        rhi::BindingLayoutHandle resourceLayout;
    };

    [[nodiscard]] rhi::ComputePipelineHandle
    CreateComputePipeline(const rhi::ComputePipelineDesc &desc,
                          std::shared_ptr<PendingPipeline<ComputePipelinePayload>> *preparation);

    struct PushConstantSlab final
    {
        wgpu::Buffer buffer;
        bool inUse = false;
    };

    struct PushBindGroupKey final
    {
        uint64_t rootLayoutId = 0;
        uint64_t groupUid = 0;
        uint32_t slabIndex = 0;

        bool operator==(const PushBindGroupKey &other) const noexcept
        {
            return rootLayoutId == other.rootLayoutId && groupUid == other.groupUid && slabIndex == other.slabIndex;
        }
    };

    struct PushBindGroupKeyHash final
    {
        size_t operator()(const PushBindGroupKey &key) const noexcept
        {
            size_t h = std::hash<uint64_t>{}(key.rootLayoutId);
            h ^= std::hash<uint64_t>{}(key.groupUid) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<uint32_t>{}(key.slabIndex) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };

    template <typename Payload> struct Slot final
    {
        Payload payload{};
        uint16_t generation = 1; // Zero permanently retires this slot.
        uint32_t nextFree = UINT32_MAX;
        bool occupied = false;
    };

    template <typename HandleType, typename Payload>
    [[nodiscard]] HandleType Register(std::vector<Slot<Payload>> &slots, uint32_t &freeHead, Payload payload);
    template <typename HandleType, typename Payload>
    void ReleaseSlot(std::vector<Slot<Payload>> &slots, uint32_t &freeHead, HandleType handle) noexcept;
    template <typename HandleType, typename Payload>
    [[nodiscard]] Payload *Resolve(std::vector<Slot<Payload>> &slots, HandleType handle) noexcept;
    template <typename HandleType, typename Payload>
    [[nodiscard]] const Payload *Resolve(const std::vector<Slot<Payload>> &slots, HandleType handle) const noexcept;

    [[nodiscard]] wgpu::BindGroupLayout CreateNativeBindingLayout(const rhi::BindingLayoutDesc &desc,
                                                                  bool includePushConstant,
                                                                  std::optional<uint32_t> dynamicUniformBinding = {});
    [[nodiscard]] wgpu::BindGroup CreateNativeBindGroup(const rhi::BindGroupDesc *desc, wgpu::BindGroupLayout layout,
                                                        wgpu::Buffer pushConstantBuffer);
    friend struct WebGpuCommandEncoderContext;
    [[nodiscard]] std::pair<uint32_t, uint32_t> AllocatePushConstantSlice(WebGpuCommandEncoderContext &recording,
                                                                       uint32_t byteSize, const void *data);
    [[nodiscard]] wgpu::BindGroup AcquirePushConstantBindGroup(uint64_t rootLayoutId, wgpu::BindGroupLayout layout,
                                                               const BindGroupPayload *group, uint32_t slabIndex);
    [[nodiscard]] wgpu::Buffer EnsureCopyScratch(uint64_t byteSize);
    void BindGraphicsGroup(WebGpuGraphicsCommandContext &context, uint32_t setIndex);
    void BindComputeGroup(WebGpuComputeCommandContext &context, uint32_t setIndex);
    void SetError(std::string message);

    static void BindPipeline(void *context, rhi::GraphicsPipelineHandle pipeline);
    static void BindGroup(void *context, rhi::GraphicsPipelineHandle pipeline, uint32_t setIndex,
                          rhi::BindGroupHandle group);
    static void BindGroupDynamic(void *context, rhi::GraphicsPipelineHandle pipeline, uint32_t setIndex,
                                 rhi::BindGroupHandle group, uint32_t offset);
    static void SetScissor(void *context, uint32_t x, uint32_t y, uint32_t width, uint32_t height);
    static void SetViewport(void *context, float x, float y, float width, float height, float minDepth,
                            float maxDepth);
    static void BeginRasterPass(void *context, const rhi::RasterPassDescription &description, const char *label,
                                void *callbackContext, rhi::CommandEncoder::RasterCallback callback);
    static void BeginComputePass(void *context, const char *label, void *callbackContext,
                                 rhi::CommandEncoder::ComputeCallback callback);
    static void RecordTransfer(void *context, void *callbackContext, rhi::CommandEncoder::TransferCallback callback);
    static void PushConstants(void *context, rhi::GraphicsPipelineHandle pipeline, rhi::ShaderStage stages,
                              uint32_t byteSize, const void *data);
    static void Draw(void *context, uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex,
                     uint32_t firstInstance);
    static void DrawIndirect(void *context, rhi::BufferHandle arguments, uint64_t offset, uint32_t drawCount,
                             uint32_t stride);
    static void BindVertexBuffer(void *context, uint32_t slot, rhi::BufferHandle buffer, uint64_t offset,
                                 uint64_t byteSize);
    static void BindIndexBuffer(void *context, rhi::BufferHandle buffer, rhi::IndexFormat format, uint64_t offset,
                                uint64_t byteSize);
    static void DrawIndexed(void *context, uint32_t indexCount, uint32_t instanceCount, uint32_t firstIndex,
                            int32_t baseVertex, uint32_t firstInstance);
    static void DrawIndexedIndirect(void *context, rhi::BufferHandle arguments, uint64_t offset, uint32_t drawCount,
                                    uint32_t stride);

    static void BindComputePipeline(void *context, rhi::ComputePipelineHandle pipeline);
    static bool CanRecordCompute(void *context, rhi::ComputePipelineHandle pipeline, rhi::BindGroupHandle group);
    static void BindComputeGroup(void *context, rhi::ComputePipelineHandle pipeline, uint32_t setIndex,
                                 rhi::BindGroupHandle group);
    static void PushComputeConstants(void *context, rhi::ComputePipelineHandle pipeline, uint32_t byteSize,
                                     const void *data);
    static void Dispatch(void *context, uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ);
    static void DispatchIndirect(void *context, rhi::BufferHandle arguments, uint64_t offset);

    static void CopyBuffer(void *context, rhi::BufferHandle source, rhi::BufferHandle destination,
                           const rhi::BufferCopyRegion &region);
    static bool UpdateBuffer(void *context, rhi::BufferHandle destination, uint64_t offset, const void *data,
                             uint64_t byteSize);
    static bool FillBuffer(void *context, rhi::BufferHandle destination, uint64_t offset, uint64_t byteSize,
                           uint32_t value);
    static bool CopyTextureToBuffer(void *context, rhi::TextureHandle source, rhi::BufferHandle destination,
                                    const rhi::TextureBufferCopyRegion &region);
    static bool CopyBufferToTexture(void *context, rhi::BufferHandle source, rhi::TextureHandle destination,
                                    const rhi::TextureBufferCopyRegion &region);
    static bool CopyTextureBuffer(void *context, rhi::TextureHandle texture, rhi::BufferHandle buffer,
                                  const rhi::TextureBufferCopyRegion &region, bool toBuffer);
    static void CopyTexture(void *context, rhi::TextureHandle source, rhi::TextureHandle destination,
                            const rhi::TextureCopyRegion &region);
    static void ResolveTexture(void *context, rhi::TextureHandle source, rhi::TextureHandle destination,
                               const rhi::TextureResolveRegion &region);

    static const rhi::GraphicsCommandEncoder::Dispatch s_graphicsDispatch;
    static const rhi::ComputeCommandEncoder::DispatchTable s_computeDispatch;
    static const rhi::TransferCommandEncoder::DispatchTable s_transferDispatch;
    static const rhi::CommandEncoder::DispatchTable s_commandDispatch;

    rhi::DeviceId m_deviceId = rhi::InvalidDeviceId;
    wgpu::Device m_device;
    wgpu::Queue m_queue;
    rhi::DeviceCaps m_capabilities{};
    std::shared_ptr<rhi::DeviceLifetime> m_lifetime = std::make_shared<rhi::DeviceLifetime>();
    std::string m_lastError;

    std::vector<Slot<BufferPayload>> m_buffers;
    std::vector<BufferPayload> m_readbackPool;
    std::vector<Slot<TexturePayload>> m_textures;
    std::vector<Slot<TextureViewPayload>> m_textureViews;
    std::vector<Slot<SamplerPayload>> m_samplers;
    std::vector<Slot<ShaderModulePayload>> m_shaderModules;
    std::vector<Slot<BindingLayoutPayload>> m_bindingLayouts;
    std::vector<Slot<BindGroupPayload>> m_bindGroups;
    std::vector<Slot<GraphicsPipelinePayload>> m_graphicsPipelines;
    std::vector<Slot<ComputePipelinePayload>> m_computePipelines;

    uint32_t m_freeBuffer = UINT32_MAX;
    uint32_t m_freeTexture = UINT32_MAX;
    uint32_t m_freeTextureView = UINT32_MAX;
    uint32_t m_freeSampler = UINT32_MAX;
    uint32_t m_freeShaderModule = UINT32_MAX;
    uint32_t m_freeBindingLayout = UINT32_MAX;
    uint32_t m_freeBindGroup = UINT32_MAX;
    uint32_t m_freeGraphicsPipeline = UINT32_MAX;
    uint32_t m_freeComputePipeline = UINT32_MAX;

    uint64_t m_nextRootLayoutId = 1;
    uint64_t m_nextBindGroupUid = 1;
    std::vector<PushConstantSlab> m_pushConstantSlabs;
    std::unordered_map<PushBindGroupKey, wgpu::BindGroup, PushBindGroupKeyHash> m_pushConstantBindGroups;
    wgpu::Buffer m_copyScratch;
    uint64_t m_copyScratchBytes = 0;
};

} // namespace infernux::web
