#include "WebSceneRenderer.h"
#include <function/renderer/CameraRenderOutput.h>
#include "WebGpuRhiDevice.h"
#include "WebIndexPacking.h"
#include "WebRenderGraph.h"
#include "WebTextureAssetLoad.h"
#include "WebTextureUpload.h"
#include <function/renderer/MeshVertexLayout.h>
#include <function/renderer/RendererSelection.h>
#include <function/renderer/SceneDrawRouting.h>
#include <function/renderer/SceneMeshVisibility.h>
#include <function/renderer/SceneShadowMeshDemand.h>
#include <function/renderer/lighting/ForwardPlusLightGrid.h>
#include <function/renderer/lighting/ViewLighting.h>
#include <function/renderer/shader/BuiltinSceneProgram.h>
#include <function/renderer/shader/ShaderViewBindings.h>

#include <core/math/DepthConvention.h>
#include <core/types/ColorSpace.h>
#include <function/renderer/MaterialSamplerState.h>
#include <function/renderer/MaterialBufferBinding.h>
#include <function/renderer/RenderInstanceHistory.h>
#include <function/renderer/RenderSurfaceRecords.h>
#include <function/renderer/RenderViewHistory.h>
#include <function/renderer/RenderWorld.h>
#include <function/renderer/SceneMaterialPass.h>
#include <function/renderer/TextureUploadBuilder.h>
#include <function/renderer/lighting/CanonicalLightGpuBuffer.h>
#include <function/renderer/rhi/RenderTextureRegistry.h>
#include <function/renderer/rhi/RhiBuffer.h>
#include <function/renderer/rhi/RhiComputeHost.h>
#include <function/renderer/rhi/RhiRenderTexture.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxTexture/InxTexture.h>
#include <function/resources/ShaderAsset/ShaderLoader.h>
#include <function/scene/Camera.h>
#include <function/scene/LightingData.h>
#include <function/scene/PrimitiveMeshes.h>
#include <function/scene/SceneManager.h>
#include <function/scene/SceneRenderBridge.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace infernux::web
{
namespace
{
using Buffer = std::shared_ptr<rhi::BufferResource>;
using Texture = std::shared_ptr<const rhi::TextureResource>;

std::string SamplerIdentity(const MaterialTextureSampler &sampler)
{
    return std::to_string(static_cast<uint32_t>(sampler.minFilter)) + ":" +
           std::to_string(static_cast<uint32_t>(sampler.magFilter)) + ":" +
           std::to_string(static_cast<uint32_t>(sampler.mipFilter)) + ":" +
           std::to_string(static_cast<uint32_t>(sampler.addressU)) + ":" +
           std::to_string(static_cast<uint32_t>(sampler.addressV)) + ":" +
           std::to_string(static_cast<uint32_t>(sampler.addressW));
}

SceneDrawMaterialBinding SelectPassDraw(const GraphCommandDesc &command, const DrawCall &draw, bool sky,
                                       bool gpuVisibility = false)
{
    const bool shadow = command.type == GraphCommandType::DrawShadowCasters;
    if (!draw.material || sky != (command.type == GraphCommandType::DrawSkybox) ||
        (shadow ? !draw.castsShadows : !gpuVisibility && !draw.frustumVisible))
        return {};
    const auto &source = draw.material;
    const bool hasOverride = command.rendererSelection || command.overrideMaterialValue;
    if (!sky && !SceneDrawMatchesSource(source->GetRenderQueue(), source->GetPassTag(), command.queueMin,
                                        command.queueMax, command.passTag, hasOverride))
        return {};
    const auto binding = ResolveSceneDrawMaterial(draw, source, command.rendererSelection.get(),
                                                  command.overrideMaterialValue);
    if (!binding.material)
        return {};
    const auto &material = *binding.material;
    if (material->GetRenderState().cullMode == MaterialCullMode::FrontAndBack)
        return {};
    const auto &artifact = material->GetSelectedShaderArtifact();
    if (!artifact || (shadow && !artifact->FindVariant(ShaderCompileTarget::Shadow)) ||
        !SceneDrawMatchesMaterial(command.materialFilter, artifact.get()))
        return {};
    return binding;
}

UniformBufferObject CameraUniform(const RenderViewData &view, const glm::mat4 &projection,
                                  const glm::mat4 &previousViewProjection)
{
    UniformBufferObject value{};
    value.model = glm::mat4(1);
    value.view = view.view;
    value.proj = projection;
    value.previousViewProj = previousViewProjection;
    value.inverseViewProj = glm::inverse(projection * view.view);
    value.projectionParams = {view.nearClip, view.farClip, 1.0f / view.farClip, view.nearClip / view.farClip};
    value.zBufferParams = depth::LinearizationParams(view.nearClip, view.farClip);
    return value;
}
} // namespace

struct WebSceneRenderer::Impl
{
    WebGpuRhiDevice *device = nullptr;
    rhi::BindingLayoutHandle viewLayout;
    uint32_t width = 0, height = 0;
    uint32_t shadowResolution = 0;
    Texture depth;
    Texture white, black, normal, defaultShadow;
    bool skyEnabled = true, shadowsEnabled = true;
    uint64_t frameIndex = 0;
    EngineGlobalsUBO frameGlobals;
    std::shared_ptr<const RenderWorldFrame> frame;
    std::shared_ptr<const RenderViewData> view;
    rhi::RenderTextureRegistry renderTextures;
    uint32_t outputWidth = 1, outputHeight = 1;
    std::shared_ptr<const lighting::ForwardPlusGridPipeline> gridProgram;
    std::shared_ptr<const SceneMeshVisibilityProgram> visibilityProgram;
    Buffer dummy;
    std::vector<glm::mat4> modelValues, boneValues;
    std::vector<GPUSkinInstanceData> skinValues;
    std::vector<GPUInstanceAuxData> instanceValues;
    std::vector<SceneMeshInstanceSeed> instanceSeeds;

    struct TextureEntry
    {
        WebTextureAssetLoad load;
        Texture image;
        std::shared_ptr<const rhi::TextureGpuView> rayView;
    };
    std::unordered_map<std::string, TextureEntry> textures;
    struct Geometry
    {
        std::shared_ptr<const void> owner;
        const std::vector<Vertex> *sourceVertices = nullptr;
        const std::vector<uint32_t> *sourceIndices = nullptr;
        uint64_t revision = 0, lastFrame = 0;
        size_t vertexCount = 0, indexCount = 0;
        MeshIndexFormat sourceFormat = MeshIndexFormat::Auto;
        MeshIndexFormat format = MeshIndexFormat::Auto;
        Buffer vertices, indices;
    };
    std::unordered_map<const std::vector<Vertex> *, Geometry> geometry;
    // Private inline snapshots can rotate addresses as immutable RenderWorld
    // frames are recycled. Their renderer lifetime is the persistent identity.
    std::unordered_map<RenderDrawIdentity, Geometry, RenderDrawIdentityHash> ownedGeometry;
    struct Material
    {
        std::shared_ptr<const ShaderProgramArtifact> artifact;
        RenderState state;
        bool invertCulling = false;
        uint64_t lastFrame = 0;
        struct Program
        {
            std::shared_ptr<const ShaderProgramArtifact> artifact;
            RenderState state;
            MaterialPassPipelineDescriptor pass;
            std::unique_ptr<SceneMaterialPass> pipeline;
        };
        std::unordered_map<const GraphCommandDesc *, std::array<Program, 2>> programs;
    };
    struct ViewResources
    {
        Buffer camera, globals, lighting, canonicalLights, models, skins, bones, instances;
        lighting::ViewLighting viewLighting;
        std::optional<RenderEnvironmentPanorama> environmentSource;
        Texture environmentPanorama;
        bool environmentPending = false;
        uint64_t canonicalGeneration = 0;
        std::shared_ptr<const rhi::BufferResource> surfaceRecords;
        std::vector<Buffer> shadowCameras, shadowParameters;
        Texture shadow;
        rhi::BindGroupDesc particleViewDescription;
        rhi::BindGroupHandle particleDefaultGroup, particleMaskGroup;
        rhi::TextureViewHandle particleMaskView;
        FullscreenViewBindings fullscreenBindings;
        std::array<rhi::BufferHandle, 6> fullscreenBuffers{};
        std::unique_ptr<lighting::ForwardPlusLightGrid> grid;
        std::unique_ptr<SceneMeshVisibilityFrame> visibility;
        bool usesGrid = false;
        rhi::TextureViewHandle fullscreenShadow;
        std::shared_ptr<const RenderGraphDescription> graph;
        std::shared_ptr<const RenderViewData> acceptedView;
        glm::mat4 previousViewProjection{1.0f};
        glm::vec2 previousJitter{0.0f};
        float previousTime = 0.f;
        uint32_t temporalSample = 0;
        bool useMotion = false;
        RenderInstanceHistory motion;
        std::unordered_map<RenderDrawIdentity, Material, RenderDrawIdentityHash> materials;
    };
    std::unordered_map<uint64_t, ViewResources> views;
    ViewResources *current = nullptr;
    struct Draw
    {
        DrawCall source;
        Buffer vertices, indices;
        std::shared_ptr<rhi::ComputeBuffer> residentVertices;
        rhi::BufferHandle vertexBuffer;
        uint64_t vertexBytes = 0;
        MeshIndexFormat indexFormat;
        Material *material = nullptr;
        std::shared_ptr<const RenderPoseValue> previousPose;
        uint32_t instance = 0;
        uint32_t directInstance = 0;
        uint32_t visibilityBatch = UINT32_MAX;
        bool sky = false, gpuVisibility = false, visibilityHead = false;
    };
    glm::mat4 preparedProjection{1.0f};
    glm::mat4 preparedViewProjection{1.0f};
    glm::vec2 preparedJitter{0.0f};
    std::vector<Draw> draws;
    struct OrderedDraw
    {
        size_t index;
        float depth;
        SceneDrawMaterialBinding binding;
    };
    std::vector<OrderedDraw> orderedDraws;
    SceneMeshVisibilityPlan visibilityPlan;

    ~Impl()
    {
        if (!device)
            return;
        for (auto &[id, view] : views) {
            device->Release(view.particleDefaultGroup);
            device->Release(view.particleMaskGroup);
        }
        device->Release(viewLayout);
    }

    void PrepareLighting(const RenderViewData &view, WebRenderGraph &graph,
                         std::initializer_list<lighting::ViewLighting::ReceiverList> receivers)
    {
        auto &resources = *current;
        const auto &source = frame->Lighting();
        const auto &panorama = source->environmentPanorama;
        if (resources.environmentSource != panorama) {
            resources.environmentSource = panorama;
            resources.environmentPanorama.reset();
            resources.environmentPending = panorama.has_value();
        }
        bool environmentReady = false;
        if (resources.environmentPending) {
            const MaterialTextureSampler sampler;
            const auto &guid = panorama->textureGuid;
            auto &entry = textures[guid + '\x1e' + SamplerIdentity(sampler)];
            const auto status = PollTexture(entry, guid, sampler);
            resources.environmentPending = status == WebTextureAssetLoad::Result::Pending;
            if ((status == WebTextureAssetLoad::Result::Ready || status == WebTextureAssetLoad::Result::Settled) &&
                AssetRegistry::Instance().GetAssetContentGeneration(guid) == panorama->contentGeneration) {
                resources.environmentPanorama = entry.image;
                environmentReady = resources.environmentPanorama != nullptr;
                if (environmentReady)
                    graph.InvalidateHistory();
            }
        }
        const bool lightingChanged =
            resources.viewLighting.Prepare(source, view, shadowsEnabled ? shadowResolution : 0, receivers);
        if (!lightingChanged && !environmentReady)
            return;

        const auto &lights = resources.viewLighting.Lights();
        auto lighting = lights.GetShaderLightingUBO();
        const auto &image = resources.environmentPanorama ? resources.environmentPanorama : black;
        resources.fullscreenBindings.textures[kEnvironmentPanoramaViewBinding] = {
            kEnvironmentPanoramaViewBinding, rhi::BindingType::SampledTexture, image->GetView()};
        if (resources.environmentPanorama)
            lighting.environmentPanorama = panorama->radianceAndRotation;
        Uniform(resources.lighting, lighting);
        const auto &snapshot = lights.GetCanonicalLightSnapshot();
        if (snapshot.generation != resources.canonicalGeneration) {
            const auto upload = lighting::BuildCanonicalLightUpload(snapshot);
            Upload(resources.canonicalLights, upload.bytes.data(), upload.bytes.size(), rhi::BufferUsageFlags::Storage);
            resources.canonicalGeneration = snapshot.generation;
        }
        const auto &shadows = lights.GetShadowFrame();
        resources.shadowCameras.resize(shadows.views.size());
        resources.shadowParameters.resize(shadows.views.size());
        for (size_t i = 0; i < shadows.views.size(); ++i) {
            const auto &shadow = shadows.views[i];
            UniformBufferObject lightView{};
            lightView.model = lightView.view = glm::mat4(1);
            lightView.proj = shadow.viewProjection;
            lightView.previousViewProj = shadow.viewProjection;
            lightView.inverseViewProj = glm::inverse(shadow.viewProjection);
            Uniform(resources.shadowCameras[i], lightView);
            Uniform(resources.shadowParameters[i], shadow.PassParameters());
        }
    }

    void PrepareFullscreenView()
    {
        const std::array<Buffer, 6> buffers{current->canonicalLights, dummy,           dummy,
                                            current->lighting,        current->camera, current->camera};
        std::array<rhi::BufferHandle, 6> handles;
        for (size_t index = 0; index < buffers.size(); ++index)
            handles[index] = buffers[index]->GetBuffer();
        if (current->usesGrid) {
            handles[1] = current->grid->Frame(0).headers;
            handles[2] = current->grid->Frame(0).lightMasks;
        }
        const auto shadow = current->shadow->GetView();
        if (handles == current->fullscreenBuffers && current->fullscreenShadow == shadow)
            return;
        rhi::BindGroupDesc group;
        group.layout = viewLayout;
        group.textureCount = 3;
        group.textures[0] = {0, rhi::BindingType::SampledTexture, shadow, {}, true};
        group.textures[1] = {6, rhi::BindingType::Sampler, {}, current->shadow->GetSampler(), false};
        group.textures[2] = SunShadowMaskBinding(white->GetView());
        const std::array<uint32_t, 6> bindings{1, 2, 3, 4, 5, 7};
        for (size_t index = 0; index < buffers.size(); ++index) {
            const auto &buffer = buffers[index];
            group.buffers[group.bufferCount++] = {
                bindings[index], index < 3 ? rhi::BindingType::StorageBuffer : rhi::BindingType::UniformBuffer,
                handles[index], 0, buffer->GetByteSize()};
            if (current->usesGrid && (index == 1 || index == 2))
                group.buffers[group.bufferCount - 1].byteSize = index == 1 ? current->grid->Frame(0).headerCapacityBytes
                                                                           : current->grid->Frame(0).maskCapacityBytes;
        }
        for (uint32_t index = 0; index < group.bufferCount; ++index) {
            const auto &binding = group.buffers[index];
            current->fullscreenBindings.buffers[binding.binding] = binding;
        }
        for (uint32_t index = 0; index < group.textureCount; ++index) {
            const auto &binding = group.textures[index];
            current->fullscreenBindings.textures[binding.binding] = binding;
        }
        device->Release(current->particleDefaultGroup);
        device->Release(current->particleMaskGroup);
        current->particleViewDescription = group;
        current->particleDefaultGroup = {};
        current->particleMaskGroup = {};
        current->particleMaskView = {};
        current->fullscreenBuffers = handles;
        current->fullscreenShadow = shadow;
    }

    void Upload(Buffer &buffer, const void *data, uint64_t bytes, rhi::BufferUsageFlags usage)
    {
        if (!buffer || buffer->GetByteSize() < bytes) {
            rhi::BufferDesc description;
            description.byteSize = std::max<uint64_t>(256, bytes);
            description.usage = usage | rhi::BufferUsageFlags::TransferDestination;
            description.memory = rhi::BufferMemory::Upload;
            buffer =
                std::make_shared<rhi::BufferResource>(*device, device->CreateBuffer(description), description.byteSize);
        }
        if (!device->WriteBuffer(buffer->GetBuffer(), 0, data, bytes))
            throw std::runtime_error("Scene resource upload failed");
    }
    template <typename T> void Uniform(Buffer &buffer, const T &value)
    {
        Upload(buffer, &value, sizeof(value), rhi::BufferUsageFlags::Uniform);
    }
    template <typename T> void Storage(Buffer &buffer, const std::vector<T> &values)
    {
        Upload(buffer, values.data(), values.size() * sizeof(T), rhi::BufferUsageFlags::Storage);
    }
    Texture Attachment(uint32_t w, uint32_t h, uint32_t count, bool sampled)
    {
        rhi::TextureDesc description;
        description.width = w;
        description.height = h;
        description.format = rhi::PixelFormat::D32SFloat;
        description.samples = static_cast<rhi::SampleCount>(count);
        description.usage = rhi::TextureUsageFlags::DepthStencilAttachment | rhi::TextureUsageFlags::Sampled;
        const auto image = device->CreateTexture(description);
        rhi::TextureViewDesc view;
        view.texture = image;
        view.format = description.format;
        view.aspect = rhi::TextureAspect::Depth;
        rhi::SamplerHandle sampler;
        if (sampled) {
            rhi::SamplerDesc settings;
            settings.minFilter = settings.magFilter = settings.mipFilter = rhi::FilterMode::Nearest;
            settings.addressU = settings.addressV = settings.addressW = rhi::AddressMode::ClampToEdge;
            sampler = device->CreateSampler(settings);
        }
        return std::make_shared<rhi::TextureResource>(*device, image, device->CreateTextureView(view), sampler,
                                                      uint64_t(w) * h * 4 * count, description.format, view);
    }
    Texture UploadTexture(const TextureCpuData &data, const std::string &filter, const std::string &wrap,
                          int anisotropy, const MaterialTextureSampler &override = {})
    {
        std::optional<TextureCpuData> decoded;
        const auto *source = &data;
        if (TextureFormatIsBlockCompressed(data.format)) {
            decoded = DecodeBcTextureToRgba8(data);
            if (!decoded)
                throw std::runtime_error("Cannot decode imported scene texture");
            source = &*decoded;
        }
        auto sampler = MaterialSamplerDescription(filter, wrap, anisotropy, source->mipLevels.size(),
                                                  device->GetCapabilities(), override);
        TextureUploadBatch upload(*source, sampler);
        return device->UploadTexture(upload.GetRequest());
    }
    WebTextureAssetLoad::Result PollTexture(TextureEntry &entry, const std::string &guid,
                                            const MaterialTextureSampler &sampler)
    {
        const auto status = entry.load.Poll(guid);
        if (status == WebTextureAssetLoad::Result::Ready) {
            auto data = entry.load.TakeData();
            entry.image = UploadTexture(data.texture, data.filterMode, data.wrapMode, data.anisoLevel, sampler);
            entry.rayView.reset();
        } else if (status == WebTextureAssetLoad::Result::Missing) {
            entry.image.reset();
            entry.rayView.reset();
        }
        return status;
    }
    Texture ResolveTexture(const std::string &guid, const MaterialTextureSampler &sampler, bool requiredAsset = false)
    {
        if (guid.empty() || guid == "white" || guid == "White")
            return white;
        if (guid == "black" || guid == "Black")
            return black;
        if (guid == "normal" || guid == "Normal")
            return normal;
        auto &entry = textures[guid + '\x1e' + SamplerIdentity(sampler)];
        if (PollTexture(entry, guid, sampler) == WebTextureAssetLoad::Result::Missing && requiredAsset)
            throw std::invalid_argument("Render graph texture asset is unavailable: " + guid);
        return entry.image;
    }
    rhi::BufferHandle AcceptedBuffer(const std::shared_ptr<rhi::ComputeBuffer> &value) const
    {
        if (value->GetHost().GetDeviceId() != device->GetDeviceId() || !value->GetLastWriteSubmission().IsValid())
            throw std::invalid_argument("Scene input must be an accepted value on the rendering device");
        return value->GetBuffer();
    }
    Geometry &ResolveGeometry(const DrawCall &draw)
    {
        const bool privateInline = draw.meshDataOwner && draw.meshAssetGuid.empty() && draw.identity.IsValid();
        auto &result = privateInline ? ownedGeometry[draw.identity] : geometry[draw.meshVertices];
        // Shared engine primitives have one geometry publication, independent
        // of the renderer-local inline version (as on the native mesh path).
        const uint64_t revision = IsBuiltinMeshGuid(draw.meshAssetGuid) ? uint64_t{1} : draw.meshRuntimeVersion;
        const bool changed =
            !result.indices || result.owner != draw.meshDataOwner || result.revision != revision ||
            result.sourceVertices != draw.meshVertices || result.sourceIndices != draw.meshIndices ||
            result.sourceFormat != draw.meshIndexFormat || result.vertexCount != draw.meshVertices->size() ||
            result.indexCount != draw.meshIndices->size() || (draw.forceBufferUpdate && result.lastFrame != frameIndex);
        if (changed) {
            // Earlier draws captured during this Prepare must retain their
            // bytes. Otherwise queue-ordered writes can reuse the allocation:
            // earlier submitted WebGPU commands retain the old native owner.
            if (result.vertices && result.vertices.use_count() > 1)
                result.vertices.reset();
            if (result.indices && result.indices.use_count() > 1)
                result.indices.reset();
            result.owner = draw.meshDataOwner;
            result.sourceVertices = draw.meshVertices;
            result.sourceIndices = draw.meshIndices;
            result.revision = revision;
            result.sourceFormat = draw.meshIndexFormat;
            result.vertexCount = draw.meshVertices->size();
            result.indexCount = draw.meshIndices->size();
            WebPackedIndexStreams packed;
            auto range = PackWebIndexRange(packed, draw.meshIndexFormat, 0, result.vertexCount, *draw.meshIndices, 0,
                                           result.indexCount);
            result.format = range.format;
            if (range.format == MeshIndexFormat::UInt16)
                Upload(result.indices, packed.uint16Indices.data(), packed.uint16Indices.size() * sizeof(uint16_t),
                       rhi::BufferUsageFlags::Index);
            else
                Upload(result.indices, packed.uint32Indices.data(), packed.uint32Indices.size() * sizeof(uint32_t),
                       rhi::BufferUsageFlags::Index);
        }
        if (!draw.meshVertexBuffer && (changed || !result.vertices))
            Upload(result.vertices, draw.meshVertices->data(), result.vertexCount * sizeof(Vertex),
                   rhi::BufferUsageFlags::Vertex);
        result.lastFrame = frameIndex;
        return result;
    }
    Material &ResolveMaterial(const DrawCall &draw, bool sky)
    {
        auto &result = current->materials[draw.identity];
        const auto &material = *draw.material;
        const bool invertCulling = view->invertCulling;
        if (result.artifact != material.GetSelectedShaderArtifact() || !(result.state == material.GetRenderState()) ||
            result.invertCulling != invertCulling) {
            result = {};
            result.artifact = material.GetSelectedShaderArtifact();
            result.state = material.GetRenderState();
            result.invertCulling = invertCulling;
        }
        result.lastFrame = frameIndex;
        return result;
    }
    void AddDraw(const DrawCall &source, bool sky = false, bool cameraVisible = true, bool gpuVisibility = false)
    {
        if (!source.meshVertices || !source.meshIndices || !source.indexCount || !source.material)
            return;
        auto &mesh = ResolveGeometry(source);
        Draw draw;
        draw.source = source;
        draw.source.frustumVisible = cameraVisible;
        draw.sky = sky;
        draw.gpuVisibility = gpuVisibility;
        draw.material = &ResolveMaterial(source, sky);
        draw.vertices = mesh.vertices;
        draw.indices = mesh.indices;
        draw.indexFormat = mesh.format;
        draw.vertexBytes = mesh.vertexCount * sizeof(Vertex);
        if (source.meshVertexBuffer) {
            draw.residentVertices = source.meshVertexBuffer->Freeze();
            draw.vertexBuffer = AcceptedBuffer(draw.residentVertices);
        } else
            draw.vertexBuffer = mesh.vertices->GetBuffer();
        draw.instance = static_cast<uint32_t>(draws.size());
        if (current->useMotion)
            if (const auto *previous = current->motion.Previous(source.identity, source.skinContinuity, source.devicePose))
                draw.previousPose = previous->devicePose.value;
        draws.push_back(std::move(draw));
    }

    void PrepareDirectInstance(Draw &draw)
    {
        const auto &source = draw.source;
        draw.directInstance = static_cast<uint32_t>(modelValues.size());
        modelValues.push_back(source.worldMatrix);
        const auto *previous = current->useMotion
                                   ? current->motion.Previous(source.identity, source.skinContinuity, source.devicePose)
                                   : nullptr;
        GPUSkinInstanceData skin;
        if (source.skinBoneMatrices && !source.skinBoneMatrices->empty()) {
            const auto appendPalette = [&](const std::vector<glm::mat4> &palette) {
                const auto offset = static_cast<uint32_t>(boneValues.size());
                boneValues.insert(boneValues.end(), palette.begin(), palette.end());
                return offset;
            };
            skin.boneOffset = appendPalette(*source.skinBoneMatrices);
            skin.previousBoneOffset = previous && previous->skin && previous->skin != source.skinBoneMatrices
                                          ? appendPalette(*previous->skin)
                                          : skin.boneOffset;
            skin.boneCount = static_cast<uint32_t>(source.skinBoneMatrices->size());
            skin.flags = kGPUSkinFlagEnabled;
        }
        skinValues.push_back(skin);
        const auto id = source.pickingObjectId ? source.pickingObjectId : source.objectId;
        GPUInstanceAuxData auxiliary{previous ? previous->model : source.worldMatrix, PackGPUObjectId(id),
                                     (previous ? kGPUInstanceAuxFlagValidHistory : 0u) |
                                         (source.receivesShadows ? 0u : kGPUInstanceAuxFlagNoReceiveShadows),
                                     source.layerMask};
        auxiliary.poseIndices.w = source.surfaceId;
        ApplyDevicePose(auxiliary, source.devicePose, previous ? &previous->devicePose : nullptr);
        instanceValues.push_back(auxiliary);
    }

    void PrepareVisibility(const RenderViewData &camera)
    {
        visibilityPlan.Clear();
        instanceSeeds.clear();
        for (auto &draw : draws) {
            if (!draw.gpuVisibility) {
                visibilityPlan.BreakBatch();
                continue;
            }
            const auto &source = draw.source;
            const auto location =
                visibilityPlan.Add(source, static_cast<uint32_t>(instanceSeeds.size()),
                                   {source.material.get(), source.parameterBlock.get(),
                                    PoseAllocations(source.devicePose, {draw.previousPose}),
                                    SceneMeshBufferKey(draw.vertexBuffer),
                                    SceneMeshBufferKey(draw.indices->GetBuffer()),
                                    draw.indexFormat, source.indexCount, source.indexStart, source.vertexStart});
            draw.visibilityBatch = location.batch;
            draw.visibilityHead = location.head;
            instanceSeeds.push_back(MakeSceneMeshInstanceSeed(source, current->useMotion ? &current->motion : nullptr));
        }
        if (!visibilityPlan.FitsDevice(device->GetCapabilities())) {
            for (auto &draw : draws)
                draw.gpuVisibility = false;
            visibilityPlan.Clear();
            instanceSeeds.clear();
        }
        if (!visibilityPlan.candidates.empty() && !current->visibility) {
            if (!visibilityProgram)
                visibilityProgram = std::make_shared<SceneMeshVisibilityProgram>(
                    *device, LoadBuiltinSceneProgram(BuiltinSceneProgram::MeshVisibility));
            current->visibility = std::make_unique<SceneMeshVisibilityFrame>(visibilityProgram);
        }
        if (current->visibility) {
            Frustum frustum;
            frustum.ExtractFromMatrix(camera.viewProjection);
            const auto &culler = SceneRenderBridge::Instance().GetSceneRenderer();
            current->visibility->Prepare(visibilityPlan.candidates, visibilityPlan.batches, frustum, camera.cullingMask,
                                         culler.IsFrustumCullingEnabled() ? (1u << Frustum::Count) - 1u : 0u,
                                         visibilityPlan.batchBounds, instanceSeeds);
        }
    }
    bool BindResources(const Draw &draw, uint32_t shadowView, bool visibleInstances,
                       const rhi::TextureResource *sunShadowMask, const ShaderResourceLayout &resource,
                       rhi::BindGroupDesc &group)
    {
        const auto &binding = resource.binding;
        const auto addBuffer = [&](rhi::BufferHandle handle, uint64_t bytes) {
            group.buffers[group.bufferCount++] = {binding.binding, binding.type, handle, 0, bytes};
        };
        const auto addOwned = [&](const Buffer &buffer) { addBuffer(buffer->GetBuffer(), buffer->GetByteSize()); };
        if (resource.set == 0) {
            const auto &material = *draw.source.material;
            const MaterialProperty *property = material.GetProperty(resource.name);
            if (draw.source.parameterBlock) {
                const auto found = draw.source.parameterBlock->properties.find(resource.name);
                if (found != draw.source.parameterBlock->properties.end())
                    property = &found->second;
            }
            if (binding.type == rhi::BindingType::StorageBuffer) {
                const auto buffer = ResolveMaterialBuffer(material, draw.source.parameterBlock.get(), resource.name);
                if (!buffer || !buffer->GetLastWriteSubmission().IsValid())
                    return false;
                ValidateMaterialBufferBinding(resource, *buffer);
                addBuffer(AcceptedBuffer(buffer), buffer->GetByteSize());
                return true;
            }
            const auto &guid = std::get<std::string>(property->value);
            const auto *sampler = material.GetTextureSampler(resource.name);
            Texture texture;
            if (auto target = material.GetRenderTextureGeneration(resource.name))
                texture = target->color;
            else
                texture = ResolveTexture(guid.empty() ? std::string(material.GetTextureDefault(resource.name)) : guid,
                                         sampler ? *sampler : MaterialTextureSampler{});
            // Imported textures publish asynchronously. The caller skips a draw
            // until all its declared resources are available.
            if (!texture)
                return false;
            group.textures[group.textureCount++] = {binding.binding, binding.type, texture->GetView(),
                                                    texture->GetSampler(), binding.depthRead};
            return true;
        }
        if (resource.set == 1) {
            switch (binding.binding) {
            case 0:
            case 6:
                group.textures[group.textureCount++] = {binding.binding, binding.type, current->shadow->GetView(),
                                                        current->shadow->GetSampler(), binding.depthRead};
                return true;
            case 1:
                addOwned(current->canonicalLights);
                return true;
            case 2:
            case 3:
                if (current->usesGrid) {
                    const auto &grid = current->grid->Frame(0);
                    addBuffer(binding.binding == 2 ? grid.headers : grid.lightMasks,
                              binding.binding == 2 ? grid.headerCapacityBytes : grid.maskCapacityBytes);
                } else
                    addOwned(dummy);
                return true;
            case 4:
                addOwned(current->lighting);
                return true;
            case 5:
                addOwned(shadowView == UINT32_MAX ? current->camera : current->shadowCameras[shadowView]);
                return true;
            case 7:
                addOwned(current->shadowParameters[shadowView]);
                return true;
            case kSunShadowMaskViewBinding:
                group.textures[group.textureCount++] = {
                    binding.binding, binding.type, (sunShadowMask ? sunShadowMask : white.get())->GetView(), {}, false};
                return true;
            }
        }
        if (resource.set == 2) {
            const auto &pose =
                binding.binding == 5 && draw.previousPose ? draw.previousPose : draw.source.devicePose.value;
            switch (binding.binding) {
            case 0:
                addOwned(current->globals);
                return true;
            case 1:
            case 5:
                if (pose)
                    addBuffer(AcceptedBuffer(pose->models), pose->models->GetByteSize());
                else if (visibleInstances)
                    addBuffer(current->visibility->GetBuffer(visibility::InstanceModels),
                              current->visibility->GetBufferSize(visibility::InstanceModels));
                else
                    addOwned(current->models);
                return true;
            case 2:
                if (visibleInstances)
                    addBuffer(current->visibility->GetBuffer(visibility::InstanceSkins),
                              current->visibility->GetBufferSize(visibility::InstanceSkins));
                else
                    addOwned(current->skins);
                return true;
            case 3:
                addOwned(current->bones);
                return true;
            case 4:
                if (visibleInstances)
                    addBuffer(current->visibility->GetBuffer(visibility::InstanceAux),
                              current->visibility->GetBufferSize(visibility::InstanceAux));
                else
                    addOwned(current->instances);
                return true;
            case 6:
                if (pose)
                    addBuffer(AcceptedBuffer(pose->bounds), pose->bounds->GetByteSize());
                else
                    addOwned(dummy);
                return true;
            }
        }
        throw std::invalid_argument("Unsupported scene resource: " + resource.name);
    }
    void RecordDraw(const rhi::GraphicsCommandEncoder &commands, const Draw &draw, const GraphCommandDesc &command,
                    const SceneDrawMaterialBinding &binding, MaterialPassPipelineDescriptor descriptor,
                    const rhi::TextureResource *sunShadowMask,
                    uint32_t shadowView = UINT32_MAX,
                    bool visibleInstances = false)
    {
        const auto &material = *binding.material;
        const auto parameters = binding.parameters ? *binding.parameters : nullptr;
        descriptor.target = command.shaderTarget;
        if (command.type == GraphCommandType::DrawShadowCasters)
            descriptor.target = ShaderCompileTarget::Shadow;
        else
            descriptor.invertCulling = view->invertCulling;
        auto &program = draw.material->programs[&command][visibleInstances];
        if (!program.pipeline || program.artifact != material->GetSelectedShaderArtifact() ||
            !(program.state == material->GetRenderState()) || program.pass != descriptor) {
            program.artifact = material->GetSelectedShaderArtifact();
            program.state = material->GetRenderState();
            program.pass = descriptor;
            program.pipeline = std::make_unique<SceneMaterialPass>(*device, program.artifact, program.state, descriptor,
                                                                   visibleInstances);
        }
        const uint32_t slot = shadowView == UINT32_MAX ? 0 : shadowView;
        Draw bound = draw;
        bound.source.material = material;
        bound.source.parameterBlock = parameters;
        if (!program.pipeline->Prepare(
                material, parameters,
                [&](const auto &resource, auto &group) {
                    return BindResources(bound, shadowView, visibleInstances, sunShadowMask, resource, group);
                },
                slot))
            return;
        program.pipeline->Bind(commands, slot);
        commands.BindVertexBuffer(0, draw.vertexBuffer, 0, draw.vertexBytes);
        commands.BindIndexBuffer(draw.indices->GetBuffer(), draw.indexFormat == MeshIndexFormat::UInt16
                                                                ? rhi::IndexFormat::Uint16
                                                                : rhi::IndexFormat::Uint32);
        if (visibleInstances)
            current->visibility->DrawIndexed(draw.visibilityBatch, commands);
        else
            commands.DrawIndexed(draw.source.indexCount, 1, draw.source.indexStart, draw.source.vertexStart,
                                 draw.directInstance);
        if (UsesInstanceMotion(descriptor.target)) {
            const auto count = visibleInstances ? visibilityPlan.batches[draw.visibilityBatch].instanceCount : 1u;
            for (uint32_t index = draw.instance; index < draw.instance + count; ++index) {
                const auto &source = draws[index].source;
                current->motion.Record(source.identity, source.worldMatrix, source.skinBoneMatrices,
                                       source.skinContinuity, source.devicePose);
            }
        }
    }
};

WebSceneRenderer::WebSceneRenderer() : m_impl(std::make_unique<Impl>())
{
}
WebSceneRenderer::~WebSceneRenderer() = default;

bool WebSceneRenderer::Initialize(WebGpuRhiDevice &device)
{
    auto &s = *m_impl;
    s.device = &device;
    rhi::BindingLayoutDesc viewLayout;
    viewLayout.entryCount = kSunShadowMaskViewBinding + 1;
    for (uint32_t binding = 0; binding < 8; ++binding) {
        auto &entry = viewLayout.entries[binding];
        entry.binding = binding;
        entry.visibility = rhi::ShaderStage::Fragment;
        entry.type = binding == 0   ? rhi::BindingType::SampledTexture
                     : binding <= 3 ? rhi::BindingType::StorageBuffer
                     : binding == 6 ? rhi::BindingType::Sampler
                                    : rhi::BindingType::UniformBuffer;
        entry.depthRead = binding == 0;
        entry.readOnlyStorage = binding >= 1 && binding <= 3;
    }
    viewLayout.entries[5].visibility = rhi::ShaderStage::Vertex | rhi::ShaderStage::Fragment;
    viewLayout.entries[6].samplerType = rhi::SamplerBindingType::NonFiltering;
    viewLayout.entries[7].visibility = rhi::ShaderStage::Vertex;
    viewLayout.entries[kSunShadowMaskViewBinding].binding = kSunShadowMaskViewBinding;
    viewLayout.entries[kSunShadowMaskViewBinding].type = rhi::BindingType::SampledTexture;
    viewLayout.entries[kSunShadowMaskViewBinding].visibility = rhi::ShaderStage::Fragment;
    s.viewLayout = device.CreateBindingLayout(viewLayout);
    SceneRenderExtractor::SetMaterialPreparation(
        [this](const std::shared_ptr<InxMaterial> &material) { PrepareMaterial(*material); });
    const auto solid = [&](std::array<uint8_t, 4> pixel, bool srgb) {
        TextureCpuData data;
        data.dimension = TextureDimension::Texture2D;
        data.semantic = TextureSemantic::Color;
        data.format = srgb ? TextureFormat::Rgba8Srgb : TextureFormat::Rgba8UNorm;
        data.mipLevels.push_back({1, 1, 1, 0, 4, 4, 4});
        data.bytes.assign(pixel.begin(), pixel.end());
        return s.UploadTexture(data, "linear", "repeat", 1);
    };
    s.white = solid({255, 255, 255, 255}, true);
    s.black = solid({0, 0, 0, 255}, true);
    s.normal = solid({128, 128, 255, 255}, false);
    std::array<uint32_t, 16> zero{};
    s.Upload(s.dummy, zero.data(), sizeof(zero), rhi::BufferUsageFlags::Storage);
    return true;
}
void WebSceneRenderer::SetOutputSize(uint32_t width, uint32_t height)
{
    auto &s = *m_impl;
    if (s.outputWidth == width && s.outputHeight == height)
        return;
    s.renderTextures.Resize(std::nullopt, width, height);
    s.outputWidth = width;
    s.outputHeight = height;
}

std::shared_ptr<rhi::RenderTexture> WebSceneRenderer::CreateRenderTexture(const rhi::RenderTextureDesc &description)
{
    auto &s = *m_impl;
    return s.renderTextures.Create(*s.device, description, SceneManager::Instance().CurrentWorld().id, s.outputWidth,
                                   s.outputHeight);
}

std::shared_ptr<rhi::RenderTexture> WebSceneRenderer::LoadRenderTexture(const std::string &guid)
{
    auto description = AssetRegistry::Instance().LoadAsset<rhi::RenderTextureDesc>(guid, ResourceType::RenderTexture);
    if (!description)
        throw std::invalid_argument("RenderTexture requires an imported asset GUID: " + guid);
    auto &s = *m_impl;
    return s.renderTextures.Load(*s.device, guid, std::move(description), SceneManager::Instance().CurrentWorld().id,
                                 s.outputWidth, s.outputHeight);
}

void WebSceneRenderer::PrepareMaterial(InxMaterial &material)
{
    ShaderLoader::PrepareMaterial(material);
    if (material.NeedsTextureAssetResolution())
        material.ResolveRenderTextureAssets([this](const std::string &guid) { return LoadRenderTexture(guid); });
}

void WebSceneRenderer::StageFrame(const EngineGlobalsUBO &frame)
{
    auto &s = *m_impl;
    s.frameGlobals = frame;
    ++s.frameIndex;
    // Retire only after every view of the previous frame has been seen. A
    // camera must not evict another camera's geometry during its own Prepare.
    const auto retireUnused = [&](auto &values) {
        for (auto it = values.begin(); it != values.end();)
            it = it->second.lastFrame + 1 < s.frameIndex ? values.erase(it) : std::next(it);
    };
    retireUnused(s.geometry);
    retireUnused(s.ownedGeometry);
    for (auto &[id, view] : s.views)
        retireUnused(view.materials);
    s.current = nullptr;
}
void WebSceneRenderer::SetSkyEnabledForDiagnostics(bool enabled) noexcept
{
    m_impl->skyEnabled = enabled;
}
void WebSceneRenderer::SetShadowsEnabledForDiagnostics(bool enabled) noexcept
{
    m_impl->shadowsEnabled = enabled;
}
std::shared_ptr<const rhi::TextureResource>
WebSceneRenderer::ResolveSampledTexture(const std::string &guid, const MaterialTextureSampler *sampler)
{
    return m_impl->ResolveTexture(guid, sampler ? *sampler : MaterialTextureSampler{});
}

std::shared_ptr<const rhi::TextureResource> WebSceneRenderer::ResolveGraphTextureAsset(const std::string &guid)
{
    return m_impl->ResolveTexture(guid, {}, true);
}

std::optional<raytracing::RayLitTexture>
WebSceneRenderer::ResolveRayLitTexture(const InxMaterial &material, const RendererParameterBlock *parameters,
                                       std::string_view name)
{
    using namespace raytracing;
    const auto reference = ResolveRayLitTextureReference(material, parameters, name);
    if (const auto *solid = std::get_if<RayLitSolidTexture>(&reference))
        return *solid;
    const auto &guid = std::get<std::string>(reference);
    const auto *authoredSampler = material.GetTextureSampler(std::string(name));
    const auto sampler = authoredSampler ? *authoredSampler : MaterialTextureSampler{};
    auto &s = *m_impl;
    auto &entry = s.textures[guid + '\x1e' + SamplerIdentity(sampler)];
    // Raster can keep the previous image during an asset reload. Publish ray
    // pages only from the current asset version.
    if (s.PollTexture(entry, guid, sampler) == WebTextureAssetLoad::Result::Pending)
        return std::nullopt;
    if (!entry.image)
        throw std::invalid_argument("Ray Lit texture asset is unavailable: " + guid);
    const auto &registry = AssetRegistry::Instance();
    if (!entry.rayView) {
        const auto &image = *entry.image;
        entry.rayView = std::make_shared<const rhi::TextureGpuView>(
            guid, registry.GetAssetVersion(guid), image.GetTexture(), image.GetView(), image.GetSampler(),
            image.GetResidentBytes(), entry.image, image.GetFormat(), image.GetViewDesc(), image.GetUploadSubmission());
    }
    const auto pageClass =
        rhi::IsSrgbFormat(entry.rayView->GetFormat()) ? RayTexturePageClass::Color : RayTexturePageClass::Data;
    return CaptureRayTexturePageSource(*s.device, entry.rayView, registry.GetAssetContentGeneration(guid), pageClass);
}

void WebSceneRenderer::ConfigureCamera(Camera &camera)
{
    auto &s = *m_impl;
    const auto output = PrepareCameraRenderOutput(camera, *s.device,
                                                  [this](const std::string &guid) { return LoadRenderTexture(guid); });
    const auto target = output ? output->Acquire() : nullptr;
    ConfigureCameraRenderExtent(camera, target.get(), s.outputWidth, s.outputHeight);
}

bool WebSceneRenderer::CaptureViews(RenderWorldPublication &publication, const RenderWorldPublication *previous,
                                    RenderPipelineCallback &pipeline, const FullscreenPipelineCache &programs)
{
    RenderViewCaptureServices services;
    services.culler = &SceneRenderBridge::Instance().GetSceneRenderer();
    services.includeShadowCasters = m_impl->shadowsEnabled;
    services.prepareMaterial = [this](const auto &material) { PrepareMaterial(*material); };
    services.acquireProgram = [&programs](const auto &name) { return programs.AcquireProgram(name); };
    for (const auto &view : publication.world->Views()) {
        if (view.editorView || publication.plans.count(view.cameraId))
            continue;
        auto selected = publication.viewParticipation.find(view.cameraId);
        if (selected == publication.viewParticipation.end()) {
            const bool visible = previous && previous->viewParticipation.count(view.cameraId)
                                     ? previous->viewParticipation.at(view.cameraId)
                                     : pipeline.ShouldRenderView(view);
            selected = publication.viewParticipation.emplace(view.cameraId, visible).first;
        }
        if (!selected->second || (view.renderToTexture && !view.outputGeneration)) {
            ScriptableRenderContext context(publication.world, view, services, true);
            context.SkipView();
            publication.plans.emplace(view.cameraId, context.CapturePlan());
        }
    }
    if (!publication.PrepareWorldUI(pipeline, previous))
        return false;
    if (publication.world->IsPausedAuthorPresentation()) {
        for (const auto &view : publication.world->Views()) {
            if (view.editorView || publication.plans.count(view.cameraId))
                continue;
            ScriptableRenderContext context(publication.world, view, services, true);
            if (!publication.PrepareViewUI(pipeline, context))
                return false;
        }
    }
    for (const auto &view : publication.world->Views()) {
        if (view.editorView || publication.plans.count(view.cameraId))
            continue;
        ScriptableRenderContext context(publication.world, view, services, true);
        context.SetWorldUISnapshot(publication.worldUI);
        if (auto prepared = publication.preparedUI.find(view.cameraId); prepared != publication.preparedUI.end())
            context.SetScreenUISnapshot(prepared->second);
        pipeline.Render(context, context.GetView());
        const auto plan = context.CapturePlan();
        if (plan->state == RenderViewPlanState::Pending) {
            if (plan->ui)
                publication.preparedUI.insert_or_assign(view.cameraId, plan->ui);
            return false;
        }
        if (plan->state == RenderViewPlanState::Submitted && !plan->ui)
            return false;
        publication.plans.emplace(view.cameraId, plan);
    }
    return true;
}

std::vector<MaterialTextureRead> WebSceneRenderer::CollectMaterialTextureReads(const RenderViewPlan &plan,
                                                                               const RenderGraphDescription &graph) const
{
    std::vector<MaterialTextureRead> reads;
    for (const auto &pass : graph.passes) {
        const auto *command = pass.PrimaryCommand();
        if (!command)
            continue;
        const auto visitMaterial = [&](const std::shared_ptr<InxMaterial> &material) {
            if (!material)
                return;
            for (const auto &[name, texture] : material->GetRenderTextures()) {
                auto generation = material->GetRenderTextureGeneration(name);
                if (generation && std::none_of(reads.begin(), reads.end(), [&](const auto &item) {
                        return item.passName == pass.name && item.generation == generation;
                    }))
                    reads.push_back({pass.name, texture, std::move(generation)});
            }
        };
        const auto visit = [&](const DrawCall &draw) {
            const auto binding = SelectPassDraw(*command, draw, false);
            if (binding.material)
                visitMaterial(*binding.material);
        };
        switch (command->type) {
        case GraphCommandType::DrawRenderers:
            for (const auto &draw : plan.culling.visibleRenderers.DrawCalls())
                visit(draw);
            for (const auto &draw : plan.draws)
                visit(draw);
            break;
        case GraphCommandType::DrawShadowCasters:
            if (m_impl->shadowsEnabled)
                for (const auto &draw : plan.culling.shadowCasters.DrawCalls())
                    visit(draw);
            break;
        case GraphCommandType::DrawSkybox:
            if (m_impl->skyEnabled && plan.view->clearFlags == CameraClearFlags::Skybox)
                visitMaterial(plan.world->Lighting()->skyboxMaterial);
            break;
        default:
            break;
        }
    }
    CanonicalizeMaterialTextureReads(reads);
    return reads;
}

void WebSceneRenderer::Prepare(const RenderViewPlan &plan, WebRenderGraph &graph)
{
    auto &s = *m_impl;
    s.frame = plan.world;
    s.view = plan.view;
    const auto &view = *s.view;
    s.current = &s.views[view.cameraId];
    s.width = view.pixelWidth;
    s.height = view.pixelHeight;
    const uint32_t width = s.width, height = s.height;
    auto &resources = *s.current;
    const auto &attachments = graph.GetViewAttachments();
    const bool newGraph = resources.graph != plan.graph;
    if (newGraph) {
        const bool topologyChanged = !resources.graph || !RenderGraphTopologyEquals(*resources.graph, *plan.graph);
        resources.materials.clear();
        resources.graph = plan.graph;
        if (topologyChanged)
            resources.acceptedView.reset();
        resources.useMotion =
            std::any_of(graph.ExecutionOrder().begin(), graph.ExecutionOrder().end(), [&](uint32_t pass) {
                const auto *command = graph.Description().passes[pass].PrimaryCommand();
                return command && UsesInstanceMotion(command->shaderTarget);
            });
    }
    if (!resources.acceptedView || resources.acceptedView->pixelWidth != width ||
        resources.acceptedView->pixelHeight != height || IsRenderViewCut(*resources.acceptedView, view)) {
        resources.acceptedView.reset();
        resources.motion.Clear();
        graph.InvalidateHistory();
        resources.temporalSample = 0;
    }
    if (resources.useMotion)
        resources.motion.BeginFrame();
    s.depth = attachments.depth;
    s.shadowResolution = attachments.shadowResolution;
    resources.shadow = attachments.shadowAtlas;
    if (!resources.shadow) {
        if (!s.defaultShadow)
            s.defaultShadow = s.Attachment(1, 1, 1, true);
        resources.shadow = s.defaultShadow;
    }
    s.draws.clear();
    s.modelValues.clear();
    s.skinValues.clear();
    s.instanceValues.clear();
    s.boneValues.assign(1, glm::mat4(1));
    const auto &visible = plan.culling.visibleRenderers.DrawCalls();
    s.PrepareLighting(view, graph, {visible, plan.draws});
    const auto &shadowFrame = resources.viewLighting.Lights().GetShadowFrame();
    const SceneShadowMeshDemand shadowDemand(shadowFrame);
    const bool useVisibility =
        std::any_of(graph.ExecutionOrder().begin(), graph.ExecutionOrder().end(), [&](const auto index) {
            const auto *command = graph.Description().passes[index].PrimaryCommand();
            return command && UsesUnorderedSceneMeshBatches(*command);
        });
    std::unordered_set<RenderDrawIdentity, RenderDrawIdentityHash> visibleDraws;
    visibleDraws.reserve(visible.size());
    for (const auto &draw : visible)
        if (draw.frustumVisible)
            visibleDraws.insert(draw.identity);
    for (const auto &draw : plan.world->DrawCalls().drawCalls) {
        if (!draw.material)
            continue;
        const bool gpuVisibility = useVisibility && !draw.skinBoneMatrices && IsSceneMeshVisibilityMaterial(*draw.material);
        const bool cameraVisible = visibleDraws.find(draw.identity) != visibleDraws.end();
        if (cameraVisible || shadowDemand.Includes(draw))
            s.AddDraw(draw, false, cameraVisible, gpuVisibility);
    }
    for (const auto &draw : plan.draws)
        s.AddDraw(draw, false, draw.frustumVisible);
    if (s.skyEnabled && view.clearFlags == CameraClearFlags::Skybox && s.frame->Lighting()->skyboxMaterial) {
        DrawCall sky;
        sky.material = s.frame->Lighting()->skyboxMaterial;
        sky.objectId = 0xFFFFFFFFFFFFFF00ULL;
        sky.identity = RenderProxyHandle::Synthetic(RenderDomain::Skybox, sky.objectId).MakeDrawIdentity();
        sky.meshVertices = &PrimitiveMeshes::GetSkyboxCubeVertices();
        sky.meshIndices = &PrimitiveMeshes::GetSkyboxCubeIndices();
        sky.indexCount = sky.meshIndices->size();
        sky.castsShadows = false;
        s.AddDraw(sky, true);
    }
    s.PrepareVisibility(view);
    std::vector<const GraphCommandDesc *> directPasses;
    for (const auto index : graph.ExecutionOrder()) {
        const auto *command = graph.Description().passes[index].PrimaryCommand();
        if (command && command->type == GraphCommandType::DrawRenderers && !UsesUnorderedSceneMeshBatches(*command))
            directPasses.push_back(command);
    }
    for (auto &draw : s.draws)
        if (!draw.gpuVisibility || (!shadowFrame.views.empty() && draw.source.castsShadows) ||
            std::any_of(directPasses.begin(), directPasses.end(), [&](const auto *command) {
                return SelectPassDraw(*command, draw.source, draw.sky).material != nullptr;
            }))
            s.PrepareDirectInstance(draw);
    // Empty scenes still have a defined storage contract for the sky and view.
    if (s.modelValues.empty()) {
        s.modelValues.emplace_back(1);
        s.skinValues.emplace_back();
        s.instanceValues.emplace_back();
    }
    s.Storage(s.current->models, s.modelValues);
    s.Storage(s.current->skins, s.skinValues);
    s.Storage(s.current->bones, s.boneValues);
    s.Storage(s.current->instances, s.instanceValues);
    s.preparedJitter =
        plan.graph->temporalJitter ? RenderViewJitterNdc(resources.temporalSample, width, height) : glm::vec2(0.0f);
    s.preparedProjection = JitterRenderViewProjection(view.projection, s.preparedJitter);
    s.preparedViewProjection = s.preparedProjection * view.view;
    const auto &previousProjection =
        resources.acceptedView ? resources.previousViewProjection : s.preparedViewProjection;
    const auto viewport = CameraUniform(view, s.preparedProjection, previousProjection);
    s.Uniform(resources.camera, viewport);
    auto globals = s.frameGlobals;
    globals.screenParams = {float(width), float(height), 1.0f / width, 1.0f / height};
    globals.worldSpaceCameraPos = glm::vec4(view.position, 1.0f);
    globals.projectionParams = viewport.projectionParams;
    globals.zBufferParams = viewport.zBufferParams;
    globals.frameParams.w = resources.acceptedView ? resources.previousTime : globals.time.x;
    globals.viewOptions =
        MakeViewOptions(view.dithering, view.stopNaNs, true, graph.AcceptedRayGeometry(), graph.AcceptedSampleIndex(),
                        resources.acceptedView ? s.preparedJitter - resources.previousJitter : glm::vec2(0.0f));
    globals.viewOptions.x |= graph.RayViewFlags();
    globals.rasterJitterPixels = s.preparedJitter * glm::vec2(width, height) * 0.5f;
    s.Uniform(s.current->globals, globals);
    const auto &buffers = graph.Description().buffers;
    if (std::any_of(buffers.begin(), buffers.end(),
                    [](const auto &buffer) { return buffer.frameBuffer == GraphFrameBuffer::WorldSurfaces; })) {
        const auto &records = plan.world->SurfaceRecords();
        if (!records)
            throw std::runtime_error("Surface records require an acquired RenderWorld");
        resources.surfaceRecords = records->Acquire(*s.device);
    } else {
        resources.surfaceRecords.reset();
    }
    s.current->usesGrid = GraphUsesForwardPlus(*plan.graph);
    if (s.current->usesGrid) {
        if (!s.gridProgram)
            s.gridProgram = lighting::ForwardPlusLightGrid::CreateProgram(
                *s.device, LoadBuiltinSceneProgram(BuiltinSceneProgram::ForwardPlusGrid));
        if (!s.current->grid) {
            s.current->grid = std::make_unique<lighting::ForwardPlusLightGrid>();
            if (!s.current->grid->Initialize(s.gridProgram, 1))
                throw std::runtime_error("Forward+ view initialization failed");
        }
        const auto localCount = resources.viewLighting.Lights().GetCanonicalLightSnapshot().localLights.size();
        if (!s.current->grid->PrepareFrame(0, width, height, static_cast<uint32_t>(localCount),
                                           CanonicalLightAffectsGeometry, s.current->canonicalLights->GetBuffer()))
            throw std::runtime_error("Forward+ view preparation failed");
        for (const auto &retired : s.current->grid->TakeRetiredResources()) {
            s.device->Release(retired.bindGroup);
            s.device->Release(retired.consumerBindGroup);
            s.device->Release(retired.headers);
            s.device->Release(retired.lightMasks);
        }
    }
    s.PrepareFullscreenView();
}

void WebSceneRenderer::AcceptView()
{
    auto &s = *m_impl;
    auto &resources = *s.current;
    resources.acceptedView = s.view;
    resources.previousViewProjection = s.preparedViewProjection;
    resources.previousJitter = s.preparedJitter;
    resources.previousTime = s.frameGlobals.time.x;
    if (resources.useMotion)
        resources.motion.CommitFrame();
    if (resources.graph->temporalJitter)
        resources.temporalSample = (resources.temporalSample + 1u) % kTemporalJitterSampleCount;
}

void WebSceneRenderer::ReleaseView(uint64_t cameraId)
{
    auto &s = *m_impl;
    if (const auto entry = s.views.find(cameraId); entry != s.views.end()) {
        if (s.current == &entry->second) {
            s.current = nullptr;
            s.frame.reset();
            s.view.reset();
            s.depth.reset();
            s.draws.clear();
            s.orderedDraws.clear();
        }
        s.device->Release(entry->second.particleDefaultGroup);
        s.device->Release(entry->second.particleMaskGroup);
        s.views.erase(entry);
    }
}

bool WebSceneRenderer::HasPreviousViewSample() const noexcept
{
    return m_impl->current && m_impl->current->acceptedView;
}

std::shared_ptr<GraphEventViewSample> WebSceneRenderer::CaptureViewSample() const
{
    const auto &s = *m_impl;
    return std::make_shared<GraphEventViewSample>(GraphEventViewSample{
        s.width, s.height, s.preparedJitter, s.view->view, s.preparedProjection, s.view->projection,
        s.current->acceptedView ? std::optional{s.current->previousViewProjection} : std::nullopt});
}

void WebSceneRenderer::RecordPreparation(wgpu::CommandEncoder encoder)
{
    auto &s = *m_impl;
    if (s.current->visibility) {
        for (const auto stage :
             {SceneVisibilityStage::InitializeInstances, SceneVisibilityStage::Classify,
              SceneVisibilityStage::PrepareDraws, SceneVisibilityStage::Scatter}) {
            if (!s.current->visibility->HasWork(stage))
                continue;
            auto pass = encoder.BeginComputePass();
            WebGpuComputeCommandContext context;
            s.current->visibility->Record(stage, s.device->MakeComputeCommandEncoder(context, pass));
            pass.End();
        }
    }
    if (!s.current->usesGrid)
        return;
    const auto &view = *s.view;
    lighting::ForwardPlusGridConstants constants{};
    std::memcpy(constants.viewProjection, &s.preparedViewProjection[0][0], sizeof(constants.viewProjection));
    constants.viewportAndProjectionScale[2] = std::abs(view.projection[0][0]);
    constants.viewportAndProjectionScale[3] = std::abs(view.projection[1][1]);
    auto pass = encoder.BeginComputePass();
    WebGpuComputeCommandContext context;
    s.current->grid->Record(0, s.device->MakeComputeCommandEncoder(context, pass), constants);
    pass.End();
}

void WebSceneRenderer::Record(wgpu::RenderPassEncoder pass, const GraphCommandDesc &command,
                              const MaterialPassPipelineDescriptor &pipeline, const rhi::TextureResource *sunShadowMask)
{
    auto &s = *m_impl;
    const bool shadow = command.type == GraphCommandType::DrawShadowCasters;
    const bool useVisibility = UsesUnorderedSceneMeshBatches(command);
    const bool transparent = command.sortMode == "back_to_front";
    s.orderedDraws.clear();
    for (size_t index = 0; index < s.draws.size(); ++index) {
        const auto &draw = s.draws[index];
        const bool indirect = useVisibility && draw.gpuVisibility;
        if (indirect && !draw.visibilityHead)
            continue;
        const auto binding = SelectPassDraw(command, draw.source, draw.sky, indirect);
        if (!binding.material)
            continue;
        if (transparent && draw.source.devicePose.value)
            throw std::invalid_argument("Device poses require a device-side transparent sort");
        const float depth = transparent ? SceneDrawViewDepth(draw.source, s.view->view) : 0.0f;
        s.orderedDraws.push_back({index, depth, binding});
    }
    if (transparent)
        SortSceneDrawsBackToFront(s.orderedDraws, &Impl::OrderedDraw::depth,
                                  [&](const auto &entry) -> const DrawCall & { return s.draws[entry.index].source; });
    WebGpuGraphicsCommandContext context;
    const auto commands = s.device->MakeGraphicsCommandEncoder(context, pass);
    if (shadow) {
        const auto &shadows = s.current->viewLighting.Lights().GetShadowFrame();
        for (uint32_t index = 0; index < shadows.views.size(); ++index) {
            const auto &light = shadows.views[index];
            const auto &rect = light.atlas;
            pass.SetViewport(rect.x + rect.guard, rect.y + rect.guard, rect.InnerSize(), rect.InnerSize(), 0, 1);
            pass.SetScissorRect(rect.x + rect.guard, rect.y + rect.guard, rect.InnerSize(), rect.InnerSize());
            for (const auto &selected : s.orderedDraws) {
                const auto &draw = s.draws[selected.index];
                if (draw.source.layerMask & light.cullingMask)
                    s.RecordDraw(commands, draw, command, selected.binding, pipeline, sunShadowMask, index);
            }
        }
    } else {
        for (const auto &selected : s.orderedDraws) {
            const auto &draw = s.draws[selected.index];
            s.RecordDraw(commands, draw, command, selected.binding, pipeline, sunShadowMask, UINT32_MAX,
                         useVisibility && draw.gpuVisibility);
        }
    }
}

const RenderViewData &WebSceneRenderer::View() const noexcept
{
    return *m_impl->view;
}

rhi::BindingLayoutHandle WebSceneRenderer::ViewLayout() const noexcept
{
    return m_impl->viewLayout;
}

ShaderViewBindings WebSceneRenderer::ParticleView(const rhi::TextureResource *sunShadowMask)
{
    auto &s = *m_impl;
    auto &view = *s.current;
    if (!sunShadowMask) {
        if (!view.particleDefaultGroup.IsValid())
            view.particleDefaultGroup = s.device->CreateBindGroup(view.particleViewDescription);
        return {s.viewLayout, view.particleDefaultGroup, view.globals->GetBuffer()};
    }
    if (!view.particleMaskGroup.IsValid() || view.particleMaskView != sunShadowMask->GetView()) {
        auto group = view.particleViewDescription;
        group.textures[2].texture = sunShadowMask->GetView();
        s.device->Release(view.particleMaskGroup);
        view.particleMaskGroup = s.device->CreateBindGroup(group);
        view.particleMaskView = sunShadowMask->GetView();
    }
    return {s.viewLayout, view.particleMaskGroup, view.globals->GetBuffer()};
}

FullscreenViewResources WebSceneRenderer::FullscreenView() const noexcept
{
    const auto &view = *m_impl->current;
    const auto &surfaces = view.surfaceRecords;
    return {
        {0, rhi::BindingType::UniformBuffer, view.globals->GetBuffer(), 0, sizeof(EngineGlobalsUBO)},
        &view.fullscreenBindings,
        {1, rhi::BindingType::StorageBuffer, view.canonicalLights->GetBuffer(), 0, view.canonicalLights->GetByteSize()},
        surfaces
            ? rhi::BufferBinding{0, rhi::BindingType::StorageBuffer, surfaces->GetBuffer(), 0, surfaces->GetByteSize()}
            : rhi::BufferBinding{}};
}

wgpu::TextureView WebSceneRenderer::GetDepthView() const noexcept
{
    return m_impl->depth ? m_impl->device->GetNativeTextureView(m_impl->depth->GetView()) : wgpu::TextureView{};
}
} // namespace infernux::web
