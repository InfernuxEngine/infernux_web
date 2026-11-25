#pragma once

#include <core/types/ShaderProgramArtifact.h>
#include <function/renderer/EngineGlobals.h>
#include <function/renderer/MaterialPassPipeline.h>
#include <function/renderer/gui/UIRasterPipeline.h>
#include <function/renderer/gui/UIRenderTypes.h>
#include <function/renderer/rhi/RhiCommand.h>
#include <function/renderer/rhi/RhiTexture.h>

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernux
{
struct RenderViewData;
struct MaterialTextureSampler;
struct ShaderStageSelection;
} // namespace infernux

namespace infernux::rhi
{
class BufferResource;
}

namespace infernux::web
{

class WebGpuRhiDevice;

/// Typed UI programs consume the same asset, material values and engine view
/// ABI as native graphics. WebGPU owns only target objects and their bindings.
class WebUIMaterialCache final
{
  public:
    struct Prepared;
    using Material = std::shared_ptr<Prepared>;
    struct BindingGroup
    {
        rhi::Device &device;
        rhi::BindGroupHandle handle;
        BindingGroup(WebGpuRhiDevice &device, const rhi::BindGroupDesc &desc);
        ~BindingGroup();
        BindingGroup(const BindingGroup &) = delete;
        BindingGroup &operator=(const BindingGroup &) = delete;
    };
    using Group = std::shared_ptr<const BindingGroup>;
    using TextureResolver = std::function<std::shared_ptr<const rhi::TextureResource>(
        const std::string &, const MaterialTextureSampler *)>;

    WebUIMaterialCache();
    ~WebUIMaterialCache();
    void Initialize(WebGpuRhiDevice &device, TextureResolver textures);
    void Prune(const std::unordered_set<std::string> &activeMaterials);
    void StageFrame(const EngineGlobalsUBO &frame, uint32_t width, uint32_t height);
    void StageCamera(const RenderViewData &camera);
    [[nodiscard]] Group CreateSampledGroup(const rhi::TextureGpuView &texture) const;
    [[nodiscard]] Material Capture(const UIShaderMaterialBinding &binding, bool world);
    void Bind(rhi::GraphicsCommandEncoder commands, Prepared &prepared, bool alwaysOnTop,
              rhi::BufferHandle constants, uint32_t rootOwner, uint32_t dynamicOffset,
              const MaterialPassPipelineDescriptor &target, rhi::BindGroupHandle texture);

  private:
    struct Program;
    Material Resolve(const UIShaderMaterialBinding &binding, bool world);
    [[nodiscard]] std::shared_ptr<Program> PrepareProgram(const std::vector<ShaderStageSelection> &stages, bool world);
    [[nodiscard]] rhi::GraphicsPipelineHandle CreatePipeline(const Program &program, bool alwaysOnTop,
                                                             const MaterialPassPipelineDescriptor &target);
    [[nodiscard]] rhi::BindGroupHandle RootGroup(Prepared &prepared, rhi::BufferHandle constants, uint32_t rootOwner);

    WebGpuRhiDevice *m_rhi = nullptr;
    TextureResolver m_textures;
    EngineGlobalsUBO m_frameGlobals;
    std::shared_ptr<rhi::BufferResource> m_cameraBuffer, m_globalsBuffer;
    Group m_cameraGroup, m_globalsGroup;
    std::array<rhi::BindingLayoutHandle, 3> m_sharedLayouts;
    std::array<Material, 2> m_defaults;
    std::unordered_map<std::string, Material> m_prepared;
    std::unordered_map<ShaderProgramKey, std::weak_ptr<Program>, ShaderProgramKeyHash> m_programs;
};

} // namespace infernux::web
