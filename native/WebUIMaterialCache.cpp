#include "WebUIMaterialCache.h"
#include "WebGpuRhiDevice.h"

#include <function/renderer/InxRenderStruct.h>
#include <function/renderer/RenderWorld.h>
#include <function/renderer/gui/UIMaterialValues.h>
#include <function/renderer/rhi/RhiBuffer.h>
#include <function/renderer/shader/DeviceShaderProgram.h>
#include <function/renderer/shader/MaterialUniformLayout.h>
#include <function/resources/AssetDatabase/AssetDatabase.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/ShaderAsset/ShaderAsset.h>
#include <function/resources/ShaderAsset/SlangNativeModule.h>
#include <function/resources/ShaderAsset/SlangUIModule.h>
#include <function/scene/SceneManager.h>
#include <glm/gtc/matrix_inverse.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace infernux::web
{
namespace
{
constexpr auto kGraphicsStages = rhi::ShaderStage::Vertex | rhi::ShaderStage::Fragment;

std::shared_ptr<rhi::BufferResource> UniformBuffer(rhi::Device &device, uint64_t size, const void *data = nullptr)
{
    rhi::BufferDesc desc;
    desc.byteSize = size;
    desc.usage = rhi::BufferUsageFlags::Uniform | rhi::BufferUsageFlags::TransferDestination;
    desc.initialData = data;
    desc.initialDataBytes = data ? size : 0;
    const auto handle = device.CreateBuffer(desc);
    if (!handle.IsValid())
        throw UIShaderMaterialError("UI uniform buffer creation failed");
    return std::make_shared<rhi::BufferResource>(device, handle, size);
}

rhi::BindingLayoutEntry UniformBinding(uint32_t binding, uint64_t size)
{
    rhi::BindingLayoutEntry entry{binding, rhi::BindingType::UniformBuffer, kGraphicsStages};
    entry.minBufferBindingSize = size;
    return entry;
}

WebUIMaterialCache::Group UniformGroup(WebGpuRhiDevice &device, rhi::BindingLayoutHandle &layout, uint32_t binding,
                                      const rhi::BufferResource &buffer)
{
    rhi::BindingLayoutDesc desc;
    desc.entries[desc.entryCount++] = UniformBinding(binding, buffer.GetByteSize());
    layout = device.CreateBindingLayout(desc);
    rhi::BindGroupDesc group;
    group.layout = layout;
    group.buffers[group.bufferCount++] = {binding, rhi::BindingType::UniformBuffer, buffer.GetBuffer(), 0,
                                         buffer.GetByteSize()};
    return std::make_shared<WebUIMaterialCache::BindingGroup>(device, group);
}
} // namespace

WebUIMaterialCache::BindingGroup::BindingGroup(WebGpuRhiDevice &owner, const rhi::BindGroupDesc &desc)
    : device(owner), handle(device.CreateBindGroup(desc))
{
    if (!handle.IsValid())
        throw UIShaderMaterialError("UI resource binding failed: " + owner.LastError());
}

WebUIMaterialCache::BindingGroup::~BindingGroup()
{
    device.Release(handle);
}

struct WebUIMaterialCache::Prepared
{
    struct Program
    {
        explicit Program(rhi::Device &owner) : device(owner) {}
        ~Program()
        {
            for (const auto &variant : pipelines)
                for (auto pipeline : variant.second)
                    device.Release(pipeline);
            shaders.reset();
            device.Release(rootLayout);
        }

        rhi::Device &device;
        rhi::BindingLayoutHandle rootLayout;
        std::unique_ptr<DeviceShaderProgram> shaders;
        std::unordered_map<MaterialPassPipelineDescriptor, std::array<rhi::GraphicsPipelineHandle, 2>,
                           MaterialPassPipelineDescriptorHash> pipelines;
    };
    struct TextureField
    {
        std::string name, guid;
        std::shared_ptr<const rhi::TextureResource> texture;
    };
    struct Root
    {
        rhi::BufferHandle buffer;
        Group group;
    };
    uint64_t generation = 0, shaderVersion = 0;
    std::string shaderGuid;
    std::shared_ptr<Program> program;
    std::shared_ptr<const InxMaterial> values;
    std::vector<ShaderResourceLayout> resources;
    std::vector<TextureField> textures;
    std::vector<uint32_t> resourceTextures;
    std::shared_ptr<rhi::BufferResource> uniform;
    uint64_t uniformBytes = 0, rootBytes = 0;
    std::array<Root, 3> roots;
    bool world = false;
};

WebUIMaterialCache::WebUIMaterialCache() = default;
WebUIMaterialCache::~WebUIMaterialCache()
{
    if (m_rhi) {
        m_prepared.clear();
        m_defaults = {};
        m_cameraGroup.reset();
        m_globalsGroup.reset();
        for (auto layout : m_sharedLayouts)
            m_rhi->Release(layout);
    }
}

void WebUIMaterialCache::Initialize(WebGpuRhiDevice &rhi, TextureResolver textures)
{
    m_rhi = &rhi;
    m_textures = std::move(textures);
    m_cameraBuffer = UniformBuffer(rhi, sizeof(UniformBufferObject));
    m_globalsBuffer = UniformBuffer(rhi, sizeof(EngineGlobalsUBO));
    m_cameraGroup = UniformGroup(rhi, m_sharedLayouts[0], 5, *m_cameraBuffer);
    m_globalsGroup = UniformGroup(rhi, m_sharedLayouts[1], 0, *m_globalsBuffer);
    rhi::BindingLayoutDesc images;
    images.entries[images.entryCount++] = {0, rhi::BindingType::SampledTexture, rhi::ShaderStage::Fragment};
    images.entries[images.entryCount++] = {1, rhi::BindingType::Sampler, rhi::ShaderStage::Fragment};
    m_sharedLayouts[2] = rhi.CreateBindingLayout(images);
    for (size_t index = 0; index < m_defaults.size(); ++index) {
        const auto &source = index == 0 ? GetSlangScreenUIModule() : GetSlangWorldUIModule();
        const auto &code = CompileSlangNativeModule(source, ShaderCodeTarget::Wgsl);
        auto prepared = std::make_shared<Prepared>();
        PrepareProgram(*prepared, SelectGraphicsShaderEntries(code), index != 0);
        m_defaults[index] = std::move(prepared);
    }
}

void WebUIMaterialCache::Prune(const std::unordered_set<std::string> &activeMaterials)
{
    for (auto entry = m_prepared.begin(); entry != m_prepared.end();) {
        if (activeMaterials.count(entry->first))
            ++entry;
        else
            entry = m_prepared.erase(entry);
    }
}

WebUIMaterialCache::Group WebUIMaterialCache::CreateSampledGroup(const rhi::TextureGpuView &texture) const
{
    rhi::BindGroupDesc group;
    group.layout = m_sharedLayouts[2];
    group.textures[group.textureCount++] = {0, rhi::BindingType::SampledTexture, texture.GetView(), {}};
    group.textures[group.textureCount++] = {1, rhi::BindingType::Sampler, {}, texture.GetSampler()};
    return std::make_shared<BindingGroup>(*m_rhi, group);
}

void WebUIMaterialCache::StageFrame(const EngineGlobalsUBO &frame, uint32_t width, uint32_t height)
{
    m_frameGlobals = frame;
    m_frameGlobals.screenParams = glm::vec4(float(width), float(height), 1.0f / float(width), 1.0f / float(height));
    m_rhi->WriteBuffer(m_globalsBuffer->GetBuffer(), 0, &m_frameGlobals, sizeof(m_frameGlobals));
    UniformBufferObject viewport{};
    viewport.model = viewport.view = viewport.proj = viewport.previousViewProj = viewport.inverseViewProj =
        glm::mat4(1);
    m_rhi->WriteBuffer(m_cameraBuffer->GetBuffer(), 0, &viewport, sizeof(viewport));
}

void WebUIMaterialCache::StageCamera(const RenderViewData &camera)
{
    UniformBufferObject view{};
    view.model = glm::mat4(1);
    view.view = camera.view;
    view.proj = camera.projection;
    view.previousViewProj = camera.viewProjection;
    view.inverseViewProj = glm::inverse(view.previousViewProj);
    const float nearClip = camera.nearClip, farClip = camera.farClip;
    view.projectionParams = glm::vec4(nearClip, farClip, 1.0f / farClip, nearClip / farClip);
    view.zBufferParams = depth::LinearizationParams(nearClip, farClip);
    auto globals = m_frameGlobals;
    globals.worldSpaceCameraPos = glm::vec4(camera.position, 1);
    globals.projectionParams = view.projectionParams;
    globals.zBufferParams = view.zBufferParams;
    globals.viewOptions = MakeViewOptions(camera.dithering, camera.stopNaNs, false);
    m_rhi->WriteBuffer(m_cameraBuffer->GetBuffer(), 0, &view, sizeof(view));
    m_rhi->WriteBuffer(m_globalsBuffer->GetBuffer(), 0, &globals, sizeof(globals));
}

void WebUIMaterialCache::PrepareProgram(Prepared &result, const std::vector<ShaderStageSelection> &stages,
                                        bool world)
{
    result.world = world;
    const auto linked = LinkShaderStages(stages);
    result.rootBytes = linked.rootConstants->byteSize;
    rhi::BindingLayoutDesc layout;
    for (const auto &resource : linked.resources) {
        if (resource.set != 0 || resource.binding.binding == rhi::RootConstantBinding)
            continue;
        auto entry = resource.binding;
        switch (entry.type) {
        case rhi::BindingType::UniformBuffer:
            entry.minBufferBindingSize = resource.value.byteSize;
            result.uniformBytes = (resource.value.byteSize + 15u) & ~uint64_t{15u};
            break;
        case rhi::BindingType::SampledTexture:
        case rhi::BindingType::Sampler:
            break;
        default:
            throw UIShaderMaterialError("Unsupported compiled UI material resource: " + resource.name);
        }
        result.resources.push_back(resource);
        if (layout.entryCount + 1 >= layout.entries.size())
            throw UIShaderMaterialError("UI material exceeds the root layout binding capacity");
        layout.entries[layout.entryCount++] = entry;
    }
    layout.entries[layout.entryCount++] = UniformBinding(rhi::RootConstantBinding, result.rootBytes);
    auto program = std::make_shared<Prepared::Program>(*m_rhi);
    program->rootLayout = m_rhi->CreateBindingLayout(layout, rhi::RootConstantBinding);
    if (!program->rootLayout.IsValid())
        throw UIShaderMaterialError("UI root binding layout creation failed: " + m_rhi->LastError());
    program->shaders = std::make_unique<DeviceShaderProgram>(
        *m_rhi, stages, std::vector<rhi::BindingLayoutHandle>{program->rootLayout, m_sharedLayouts[0],
                                                           m_sharedLayouts[1], m_sharedLayouts[2]});
    result.program = std::move(program);
}

WebUIMaterialCache::Material WebUIMaterialCache::Resolve(const UIShaderMaterialBinding &binding, bool world)
{
    if (binding.materialGuid.empty())
        return m_defaults[world ? 1 : 0];
    auto &registry = AssetRegistry::Instance();
    const auto material = registry.GetAsset<InxMaterial>(binding.materialGuid);
    if (!material || material->IsDeleted() || material->GetVersion() != binding.generation)
        throw UIShaderMaterialError("UI material generation changed: " + binding.materialGuid);
    const auto found = m_prepared.find(binding.materialGuid);
    if (found != m_prepared.end() && found->second->generation == binding.generation &&
        registry.GetAssetVersion(found->second->shaderGuid) == found->second->shaderVersion) {
        const auto &cached = found->second;
        if (cached->world != world)
            throw ShaderProgramDomainMismatch(world ? ShaderProgramDomain::WorldUI : ShaderProgramDomain::ScreenUI,
                                              cached->world ? ShaderProgramDomain::WorldUI
                                                            : ShaderProgramDomain::ScreenUI);
        return cached;
    }
    const auto &reference = material->GetFragShaderReference();
    if (reference.guid.empty() && reference.shaderId.empty())
        return m_defaults[world ? 1 : 0];
    auto *database = registry.GetAssetDatabase();
    const auto path = reference.guid.empty() ? database->FindShaderPathById(reference.shaderId, "fragment")
                                             : database->GetPathFromGuid(reference.guid);
    const auto shaderGuid = reference.guid.empty() ? database->GetGuidFromPath(path) : reference.guid;
    const auto shader = registry.LoadAsset<ShaderAsset>(shaderGuid, ResourceType::Shader);
    if (!shader)
        throw UIShaderMaterialError("UI fragment asset is unavailable: " + path);
    if (shader->programDomain != ShaderProgramDomain::ScreenUI && shader->programDomain != ShaderProgramDomain::WorldUI)
        return m_defaults[world ? 1 : 0]; // Ordinary material supplies the shared UI tint/texture contract.
    const auto expected = world ? ShaderProgramDomain::WorldUI : ShaderProgramDomain::ScreenUI;
    if (shader->programDomain != expected)
        throw ShaderProgramDomainMismatch(expected, *shader->programDomain);
    if (!material->GetVertShaderReference().guid.empty() || !material->GetVertShaderReference().shaderId.empty())
        throw UIShaderMaterialError("UI geometry belongs to its producer; remove the material vertex selection");
    const auto stages =
        SelectMaterialShaderEntries(*shader->materialProgram, ShaderCompileTarget::Forward, ShaderCodeTarget::Wgsl);
    auto next = std::make_shared<Prepared>();
    PrepareProgram(*next, stages, world);
    next->generation = binding.generation;
    next->shaderGuid = shaderGuid;
    next->shaderVersion = registry.GetAssetVersion(shaderGuid);
    auto values = std::make_shared<InxMaterial>(*material);
    PrepareUIMaterialValues(*values, *shader->materialProgram);
    next->values = values;
    if (next->uniformBytes) {
        std::vector<std::byte> bytes(next->uniformBytes);
        for (const auto &resource : next->resources) {
            if (resource.binding.type != rhi::BindingType::UniformBuffer)
                continue;
            MaterialUniformLayout(resource.value.fields).Write(bytes.data(), *values);
        }
        next->uniform = UniformBuffer(*m_rhi, bytes.size(), bytes.data());
    }
    next->resourceTextures.resize(next->resources.size());
    std::unordered_map<std::string, uint32_t> textureIndices;
    for (size_t index = 0; index < next->resources.size(); ++index) {
        const auto &resource = next->resources[index];
        if (resource.binding.type == rhi::BindingType::UniformBuffer)
            continue;
        const auto [texture, inserted] =
            textureIndices.emplace(resource.name, static_cast<uint32_t>(next->textures.size()));
        if (inserted)
            next->textures.push_back({resource.name, ResolveUIMaterialTextureGuid(*values, resource.name), {}});
        next->resourceTextures[index] = texture->second;
    }
    const auto accepted = m_prepared.insert_or_assign(binding.materialGuid, std::move(next));
    return accepted.first->second;
}

rhi::GraphicsPipelineHandle WebUIMaterialCache::CreatePipeline(const Prepared &prepared, bool world,
                                                                bool alwaysOnTop,
                                                                const MaterialPassPipelineDescriptor &target)
{
    auto desc = DescribeUIRasterPipeline(target.RenderingSignature(), world, alwaysOnTop);
    prepared.program->shaders->Apply(desc);
    // The dynamic uniform range is already in the imported layout. The
    // generic encoder's push emission would allocate a second uniform.
    desc.pushConstantBytes = 0;
    desc.pushConstantStages = rhi::ShaderStage::None;
    desc.bindingLayouts = {prepared.program->rootLayout, m_sharedLayouts[0], m_sharedLayouts[1], m_sharedLayouts[2]};
    desc.bindingLayoutCount = 4;
    const auto pipeline = m_rhi->CreateGraphicsPipeline(desc);
    if (!pipeline.IsValid())
        throw UIShaderMaterialError("WebGPU failed to create the reflected UI pipeline: " + m_rhi->LastError());
    return pipeline;
}

WebUIMaterialCache::Material WebUIMaterialCache::Capture(const UIShaderMaterialBinding &binding, bool world)
{
    auto prepared = Resolve(binding, world);
    Material updated;
    auto &scene = SceneManager::Instance();
    scene.ObservePresentationAsset(binding.materialGuid);
    scene.ObservePresentationAsset(prepared->shaderGuid);
    for (size_t index = 0; index < prepared->textures.size(); ++index) {
        const auto &field = prepared->textures[index];
        scene.ObservePresentationAsset(field.guid);
        auto texture = m_textures(field.guid, prepared->values->GetTextureSampler(field.name));
        if (!texture)
            return {};
        if (field.texture != texture) {
            if (!updated) {
                updated = std::make_shared<Prepared>(*prepared);
                updated->roots = {};
            }
            updated->textures[index].texture = std::move(texture);
        }
    }
    if (!updated)
        return prepared;
    m_prepared.insert_or_assign(binding.materialGuid, updated);
    return updated;
}

rhi::BindGroupHandle WebUIMaterialCache::RootGroup(Prepared &prepared, rhi::BufferHandle constants, uint32_t rootOwner)
{
    auto &root = prepared.roots[rootOwner];
    if (root.buffer == constants && root.group)
        return root.group->handle;
    rhi::BindGroupDesc group;
    group.layout = prepared.program->rootLayout;
    for (size_t index = 0; index < prepared.resources.size(); ++index) {
        const auto &resource = prepared.resources[index];
        const auto &binding = resource.binding;
        if (binding.type == rhi::BindingType::UniformBuffer) {
            group.buffers[group.bufferCount++] = {binding.binding, binding.type, prepared.uniform->GetBuffer(),
                                                 0, prepared.uniform->GetByteSize()};
        } else {
            const auto &texture = prepared.textures[prepared.resourceTextures[index]].texture;
            group.textures[group.textureCount++] = {binding.binding, binding.type, texture->GetView(),
                                                   texture->GetSampler(), binding.depthRead};
        }
    }
    group.buffers[group.bufferCount++] = {rhi::RootConstantBinding, rhi::BindingType::UniformBuffer, constants,
                                         0, prepared.rootBytes};
    root = {constants, std::make_shared<BindingGroup>(*m_rhi, group)};
    return root.group->handle;
}

void WebUIMaterialCache::Bind(rhi::GraphicsCommandEncoder commands, Prepared &prepared, bool alwaysOnTop,
                              rhi::BufferHandle constants, uint32_t rootOwner,
                              uint32_t dynamicOffset, const MaterialPassPipelineDescriptor &target,
                              rhi::BindGroupHandle texture)
{
    auto &pipeline = prepared.program->pipelines[target][alwaysOnTop ? 1 : 0];
    if (!pipeline.IsValid())
        pipeline = CreatePipeline(prepared, prepared.world, alwaysOnTop, target);
    commands.BindPipeline(pipeline);
    commands.BindGroup(pipeline, 0, RootGroup(prepared, constants, rootOwner), dynamicOffset);
    commands.BindGroup(pipeline, 1, m_cameraGroup->handle);
    commands.BindGroup(pipeline, 2, m_globalsGroup->handle);
    commands.BindGroup(pipeline, 3, texture);
}

} // namespace infernux::web
