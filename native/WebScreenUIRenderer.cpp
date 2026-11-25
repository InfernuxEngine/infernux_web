#include "WebScreenUIRenderer.h"
#include "WebGpuRhiDevice.h"
#include "WebSceneRenderer.h"
#include "WebTextureUpload.h"
#include <function/renderer/MaterialSamplerState.h>
#include <function/renderer/RenderWorld.h>
#include <function/renderer/TextureUploadBuilder.h>
#include <function/renderer/rhi/RhiBuffer.h>

#include "InfernuxWebHostModule.h"
#include <function/renderer/gui/InxTextGeometry.h>
#include <function/renderer/gui/InxTextLayout.h>
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/resources/InxMaterial/InxMaterial.h>
#include <function/resources/InxTexture/InxTexture.h>
#include <function/resources/ShaderAsset/SlangNativeModule.h>
#include <function/resources/ShaderAsset/SlangUIModule.h>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <imgui_internal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace infernux::web
{
namespace
{
constexpr uint64_t kFontTextureId = 1;
constexpr float kPi = 3.14159265358979323846f;
constexpr auto kIndexFormat = sizeof(ImDrawIdx) == 2 ? rhi::IndexFormat::Uint16 : rhi::IndexFormat::Uint32;

void CommandBoundary(const ImDrawList *, const ImDrawCmd *)
{
}

uint64_t GrowCapacity(uint64_t required)
{
    uint64_t capacity = 4096;
    while (capacity < required)
        capacity *= 2;
    return capacity;
}

void ResetDrawList(ImDrawList &drawList, uint32_t width, uint32_t height)
{
    drawList._ResetForNewFrame();
    drawList.PushTextureID(ImGui::GetIO().Fonts->TexRef);
    drawList.PushClipRect({0.0f, 0.0f}, {static_cast<float>(width), static_cast<float>(height)});
}

void TransformVertices(ImDrawList &drawList, int firstVertex, float minX, float minY, float maxX, float maxY,
                       float rotation, bool mirrorH, bool mirrorV)
{
    rotation = std::fmod(rotation, 360.0f);
    if (!mirrorH && !mirrorV && std::abs(rotation) < 0.001f)
        return;
    const float radians = rotation * kPi / 180.0f;
    const float cosine = std::cos(radians);
    const float sine = std::sin(radians);
    const ImVec2 pivot{(minX + maxX) * 0.5f, (minY + maxY) * 0.5f};
    for (int index = firstVertex; index < drawList.VtxBuffer.Size; ++index) {
        ImVec2 local{drawList.VtxBuffer[index].pos.x - pivot.x, drawList.VtxBuffer[index].pos.y - pivot.y};
        if (mirrorH)
            local.x = -local.x;
        if (mirrorV)
            local.y = -local.y;
        drawList.VtxBuffer[index].pos = {pivot.x + local.x * cosine - local.y * sine,
                                         pivot.y + local.x * sine + local.y * cosine};
    }
}
} // namespace

WebScreenUIRenderer::WebScreenUIRenderer() = default;

WebScreenUIRenderer::~WebScreenUIRenderer()
{
    if (m_context)
        ImGui::SetCurrentContext(m_context);
    if (m_camera)
        IM_DELETE(m_camera);
    if (m_overlay)
        IM_DELETE(m_overlay);
    if (m_world)
        IM_DELETE(m_world);
    if (m_ownsContext && m_context) {
        textlayout::SetDefaultFont(nullptr);
        textlayout::ClearFontCache();
        ImGui::DestroyContext(m_context);
    }
}

void WebScreenUIRenderer::Initialize(WebGpuRhiDevice &device, WebSceneRenderer &scene)
{
    m_rhi = &device;
    m_materials = std::make_unique<WebUIMaterialCache>();
    m_materials->Initialize(device,
                            [&scene](const std::string &guid, const MaterialTextureSampler *sampler) {
                                return scene.ResolveSampledTexture(guid, sampler);
                            });
    m_context = ImGui::GetCurrentContext();
    if (!m_context) {
        m_context = ImGui::CreateContext();
        m_ownsContext = true;
    }
    ImGui::SetCurrentContext(m_context);
    ImGuiIO &io = ImGui::GetIO();
    io.DisplaySize = {1280.0f, 720.0f};
    io.DeltaTime = 1.0f / 60.0f;
}

bool WebScreenUIRenderer::SetDefaultFont(const std::string &path, const std::string &cjkPath)
{
    ImGui::SetCurrentContext(m_context);
    ImFont *font = textlayout::LoadEngineFont(path, {cjkPath}, 18.0f);
    if (!font)
        return false;
    textlayout::SetDefaultFont(font);
    ImGuiIO &io = ImGui::GetIO();
    io.FontDefault = font;
    if (!UploadFontAtlas())
        return false;
    io.Fonts->SetTexID(static_cast<ImTextureID>(kFontTextureId));
    if (!m_camera) {
        ImGui::NewFrame();
        ImGui::EndFrame();
        m_camera = IM_NEW(ImDrawList)(ImGui::GetDrawListSharedData());
        m_overlay = IM_NEW(ImDrawList)(ImGui::GetDrawListSharedData());
        m_world = IM_NEW(ImDrawList)(ImGui::GetDrawListSharedData());
    }
    return true;
}

bool WebScreenUIRenderer::UploadFontAtlas()
{
    unsigned char *pixels = nullptr;
    int width = 0, height = 0;
    ImGui::GetIO().Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    if (!pixels || width < 1 || height < 1)
        return false;
    const size_t rowPitch = static_cast<size_t>(width) * 4;
    const size_t bytes = rowPitch * height;
    rhi::TextureSubresourceUpload mip{
        pixels, bytes, 0, 0, 1, static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1, rowPitch, bytes};
    rhi::TextureUploadRequest upload;
    upload.texture.width = static_cast<uint32_t>(width);
    upload.texture.height = static_cast<uint32_t>(height);
    upload.texture.format = rhi::PixelFormat::RGBA8UNorm;
    upload.texture.usage = rhi::TextureUsageFlags::Sampled | rhi::TextureUsageFlags::TransferDestination;
    upload.sampler = MaterialSamplerDescription("bilinear", "clamp", 1, 1, m_rhi->GetCapabilities());
    upload.subresources = &mip;
    upload.subresourceCount = 1;
    auto resource = m_rhi->UploadTexture(upload);
    if (!resource)
        return false;
    m_fontTexture =
        std::make_shared<const rhi::TextureGpuView>("ui-font-atlas", ++m_textureRevision, std::move(resource));
    m_fontGroup = m_materials->CreateSampledGroup(*m_fontTexture);
    m_materialSamplers.clear();
    return true;
}

bool WebScreenUIRenderer::RefreshFontAtlas()
{
    if (!m_fontAtlasDirty)
        return true;
    ImGui::SetCurrentContext(m_context);
    if (!UploadFontAtlas())
        return false;

    ImGui::GetIO().Fonts->SetTexID(static_cast<ImTextureID>(kFontTextureId));
    m_fontAtlasDirty = false;
    return true;
}

void WebScreenUIRenderer::StageFrame(const EngineGlobalsUBO &frame, uint32_t width, uint32_t height)
{
    m_materials->StageFrame(frame, width, height);
}

std::string WebScreenUIRenderer::ResolveMaterialSampler(const MaterialBinding &binding, uint64_t textureId)
{
    std::string key = std::to_string(textureId);
    if (binding.materialGuid.empty())
        return key;
    const auto material = AssetRegistry::Instance().GetAsset<InxMaterial>(binding.materialGuid);
    if (!material || material->IsDeleted() || material->GetVersion() != binding.generation)
        throw std::runtime_error("UI material GUID is missing or its generation changed: " + binding.materialGuid);
    const MaterialTextureSampler *override = material->GetTextureSampler("albedo_map");
    if (!override || !override->HasOverrides())
        return key;
    key.push_back(':');
    for (const auto value : {static_cast<uint8_t>(override->minFilter), static_cast<uint8_t>(override->magFilter),
                             static_cast<uint8_t>(override->mipFilter), static_cast<uint8_t>(override->addressU),
                             static_cast<uint8_t>(override->addressV), static_cast<uint8_t>(override->addressW)})
        key.push_back(static_cast<char>('0' + value));
    if (m_materialSamplers.count(key))
        return key;
    const auto texture = m_textures.find(textureId);
    const std::string filterMode = textureId == kFontTextureId ? "bilinear" : texture->second.filterMode;
    const std::string wrapMode = textureId == kFontTextureId ? "clamp" : texture->second.wrapMode;
    const int anisoLevel = textureId == kFontTextureId ? 1 : texture->second.anisoLevel;
    const auto source = textureId == kFontTextureId ? m_fontTexture : texture->second.resource;
    const auto mipCount = textureId == kFontTextureId ? 1u : texture->second.mipLevels;
    const auto descriptor =
        MaterialSamplerDescription(filterMode, wrapMode, anisoLevel, mipCount, m_rhi->GetCapabilities(), *override);
    auto publication = rhi::WithTextureSampler(*m_rhi, source, descriptor);
    if (!publication)
        throw std::runtime_error("WebGPU rejected UI material texture sampler: " + binding.materialGuid);
    m_materialSamplers.emplace(key, std::move(publication));
    return key;
}

ImDrawList *WebScreenUIRenderer::DrawList(int list) const
{
    switch (list) {
    case 0:
        return m_camera;
    case 1:
        return m_overlay;
    case 2:
        return m_world;
    default:
        return nullptr;
    }
}

void WebScreenUIRenderer::BeginFrame(uint32_t width, uint32_t height)
{
    if (!m_context || !m_camera || !m_overlay || !m_world)
        return;
    ImGui::SetCurrentContext(m_context);
    if (!ImGui::GetIO().Fonts->IsBuilt()) {
        m_fontAtlasDirty = true;
        if (!RefreshFontAtlas())
            throw std::runtime_error("Web UI font atlas publication failed before geometry recording");
    }
    m_materialUsageDirty = true;
    ResetDrawList(*m_camera, width, height);
    ResetDrawList(*m_overlay, width, height);
    ResetDrawList(*m_world, width, height);
    m_world->PopClipRect();
    m_world->PushClipRect({-1.0e9f, -1.0e9f}, {1.0e9f, 1.0e9f});
    for (auto &boundaries : m_bindingBoundaries)
        boundaries.clear();
    for (auto &binding : m_currentBindings)
        binding = {};
    m_worldElements.clear();
    m_pendingWorldElement = {};
    m_worldElementOpen = false;
}

void WebScreenUIRenderer::PruneUnusedMaterials()
{
    if (!m_materialUsageDirty)
        return;
    m_materials->Prune(m_activeMaterials);
    m_activeMaterials.clear();
    m_materialUsageDirty = false;
}

void WebScreenUIRenderer::PushClipRect(int list, float minX, float minY, float maxX, float maxY)
{
    if (ImDrawList *drawList = DrawList(list))
        drawList->PushClipRect(ImVec2(minX, minY), ImVec2(maxX, maxY), true);
}

void WebScreenUIRenderer::PopClipRect(int list)
{
    if (ImDrawList *drawList = DrawList(list))
        drawList->PopClipRect();
}

void WebScreenUIRenderer::SetMaterialBinding(int list, const std::string &guid, uint64_t generation,
                                             const std::string &pipelineKey, const std::array<float, 4> &baseColor,
                                             bool alphaClipEnabled, float alphaClipThreshold)
{
    ImDrawList *draw = DrawList(list);
    if (!draw)
        throw std::invalid_argument("UI material binding has an invalid draw list");
    const bool defaultBinding = guid.empty() && generation == 0 && pipelineKey.empty();
    if (!defaultBinding && (guid.empty() || generation == 0 || pipelineKey.empty()))
        throw std::invalid_argument("UI material binding requires GUID, generation and diagnostic key");
    auto &current = m_currentBindings[static_cast<size_t>(list)];
    MaterialBinding next{guid, generation, pipelineKey, baseColor, alphaClipThreshold, alphaClipEnabled};
    if (current.materialGuid == next.materialGuid && current.generation == next.generation &&
        current.pipelineKey == next.pipelineKey && current.baseColor == next.baseColor &&
        current.alphaClipEnabled == next.alphaClipEnabled && current.alphaClipThreshold == next.alphaClipThreshold)
        return;
    m_materialUsageDirty = true;
    // ImDrawList otherwise merges consecutive commands with the same texture
    // and scissor, which would mix two material generations into one draw.
    draw->AddCallback(CommandBoundary, nullptr);
    // AddCallback has already appended the empty draw command that receives
    // the next geometry. Bind there, not at the command after that geometry.
    m_bindingBoundaries[static_cast<size_t>(list)].push_back({draw->CmdBuffer.Size - 1, next});
    current = std::move(next);
}

void WebScreenUIRenderer::BeginWorldElement(const std::array<float, 16> &localToWorld, float pivotX, float pivotY,
                                            uint32_t layer, bool alwaysOnTop, bool billboard, bool constantScreenSize,
                                            uint64_t ignoredOccluderId)
{
    if (m_worldElementOpen || !m_world)
        throw std::logic_error("World UI element begin requires an idle renderer");
    if (layer >= 32)
        throw std::invalid_argument("World UI layer is outside the camera mask");
    if (ignoredOccluderId != 0)
        throw std::runtime_error("Web world UI does not yet support ignored-occluder depth exclusion");
    m_world->AddCallback(CommandBoundary, nullptr);
    m_pendingWorldElement = {};
    m_pendingWorldElement.vertexStart = m_world->VtxBuffer.Size;
    // AddCallback always appends a fresh draw command after the callback.
    // That trailing command is where the element's geometry is recorded.
    // Starting at CmdBuffer.Size skipped it and made every populated world
    // element appear to have zero drawable commands.
    m_pendingWorldElement.commandStart = std::max(0, m_world->CmdBuffer.Size - 1);
    m_pendingWorldElement.localToWorld = glm::make_mat4(localToWorld.data());
    m_pendingWorldElement.pivotX = pivotX;
    m_pendingWorldElement.pivotY = pivotY;
    m_pendingWorldElement.layer = layer;
    m_pendingWorldElement.alwaysOnTop = alwaysOnTop;
    m_pendingWorldElement.billboard = billboard;
    m_pendingWorldElement.constantScreenSize = constantScreenSize;
    m_pendingWorldElement.ignoredOccluderId = ignoredOccluderId;
    m_worldElementOpen = true;
}

void WebScreenUIRenderer::EndWorldElement()
{
    if (!m_worldElementOpen || !m_world)
        throw std::logic_error("World UI element end has no matching begin");
    m_pendingWorldElement.vertexEnd = m_world->VtxBuffer.Size;
    m_pendingWorldElement.vertexDepths.resize(m_pendingWorldElement.vertexEnd - m_pendingWorldElement.vertexStart,
                                              0.0f);
    m_pendingWorldElement.commandEnd = m_world->CmdBuffer.Size;
    if (m_pendingWorldElement.vertexEnd > m_pendingWorldElement.vertexStart)
        m_worldElements.push_back(std::move(m_pendingWorldElement));
    m_world->AddCallback(CommandBoundary, nullptr);
    m_pendingWorldElement = {};
    m_worldElementOpen = false;
}

void WebScreenUIRenderer::AddFilledRect(int list, float minX, float minY, float maxX, float maxY, float r, float g,
                                        float b, float a, float rounding, float rotation, bool mirrorH, bool mirrorV)
{
    ImDrawList *draw = DrawList(list);
    if (!draw)
        return;
    const int firstVertex = draw->VtxBuffer.Size;
    draw->AddRectFilled({minX, minY}, {maxX, maxY}, ImGui::ColorConvertFloat4ToU32({r, g, b, a}), rounding);
    TransformVertices(*draw, firstVertex, minX, minY, maxX, maxY, rotation, mirrorH, mirrorV);
}

void WebScreenUIRenderer::AddImage(int list, uint64_t textureId, float minX, float minY, float maxX, float maxY,
                                   float uv0X, float uv0Y, float uv1X, float uv1Y, float r, float g, float b, float a,
                                   float rotation, bool mirrorH, bool mirrorV, float rounding)
{
    ImDrawList *draw = DrawList(list);
    if (!draw || m_textures.find(textureId) == m_textures.end())
        return;
    const int firstVertex = draw->VtxBuffer.Size;
    const ImU32 tint = ImGui::ColorConvertFloat4ToU32({r, g, b, a});
    if (rounding > 0.5f)
        draw->AddImageRounded(static_cast<ImTextureID>(textureId), {minX, minY}, {maxX, maxY}, {uv0X, uv0Y},
                              {uv1X, uv1Y}, tint, rounding);
    else
        draw->AddImage(static_cast<ImTextureID>(textureId), {minX, minY}, {maxX, maxY}, {uv0X, uv0Y}, {uv1X, uv1Y},
                       tint);
    TransformVertices(*draw, firstVertex, minX, minY, maxX, maxY, rotation, mirrorH, mirrorV);
}

void WebScreenUIRenderer::AddText(int list, float minX, float minY, float maxX, float maxY, const std::string &text,
                                  float r, float g, float b, float a, float alignX, float alignY, float fontSize,
                                  float wrapWidth, float rotation, bool mirrorH, bool mirrorV,
                                  const std::string &fontPath, float lineHeight, float letterSpacing, bool clip,
                                  const std::vector<std::string> &fallbackFontPaths)
{
    ImDrawList *draw = DrawList(list);
    if (!draw || text.empty())
        return;
    ImGui::SetCurrentContext(m_context);
    const textlayout::TextLayoutResult layout =
        textlayout::LayoutText({text, fontPath, textlayout::ResolveFontSize(fontSize), wrapWidth, lineHeight,
                                letterSpacing, fallbackFontPaths});
    // With the legacy atlas upload path used by this renderer, a font added by
    // LayoutText must be baked before we read glyph UVs into the draw list.
    // Waiting until Render() rebuilds the atlas leaves the already-recorded
    // vertices carrying UVs from the previous atlas layout, which produces
    // scrambled text as soon as the engine PingFang face is loaded.
    if (m_context && !ImGui::GetIO().Fonts->IsBuilt()) {
        m_fontAtlasDirty = true;
        if (!RefreshFontAtlas())
            return;
    }
    const int firstVertex = draw->VtxBuffer.Size;
    if (clip)
        draw->PushClipRect({minX, minY}, {maxX, maxY}, true);
    draw->PushTextureID(ImGui::GetIO().Fonts->TexRef);
    textlayout::RenderTextBox(draw, minX, minY, maxX, maxY, layout, ImGui::ColorConvertFloat4ToU32({r, g, b, a}),
                              alignX, alignY);
    draw->PopTextureID();
    if (clip)
        draw->PopClipRect();
    TransformVertices(*draw, firstVertex, minX, minY, maxX, maxY, rotation, mirrorH, mirrorV);
}

void WebScreenUIRenderer::AddTextGeometry(int list, float minX, float minY, float maxX, float maxY,
                                          textlayout::TextGeometry &geometry, float r, float g, float b, float a,
                                          float alignX, float alignY, float scale, float rotation, bool mirrorH,
                                          bool mirrorV, bool clip, float opacity)
{
    ImDrawList *draw = DrawList(list);
    if (!draw)
        return;
    ImGui::SetCurrentContext(m_context);
    const bool world = list == 2;
    if (world && !m_worldElementOpen)
        throw std::logic_error("World text requires an active world element");
    geometry.Prepare(scale);
    if (!ImGui::GetIO().Fonts->IsBuilt()) {
        m_fontAtlasDirty = true;
        if (!RefreshFontAtlas())
            throw std::runtime_error("Web UI font atlas publication failed during text preparation");
    }
    draw->PushTextureID(ImGui::GetIO().Fonts->TexRef);
    geometry.Render(*draw, minX, minY, maxX, maxY, {r, g, b, a}, alignX, alignY, scale, rotation, mirrorH, mirrorV,
                    false, clip, world ? &m_pendingWorldElement.vertexDepths : nullptr,
                    world ? m_pendingWorldElement.vertexStart : 0, opacity);
    draw->PopTextureID();
}

std::pair<float, float> WebScreenUIRenderer::MeasureText(const std::string &text, float fontSize, float wrapWidth,
                                                         const std::string &fontPath, float lineHeight,
                                                         float letterSpacing,
                                                         const std::vector<std::string> &fallbackFontPaths)
{
    ImGui::SetCurrentContext(m_context);
    const textlayout::TextLayoutResult layout =
        textlayout::LayoutText({text, fontPath, textlayout::ResolveFontSize(fontSize), wrapWidth, lineHeight,
                                letterSpacing, fallbackFontPaths});
    // RuntimeScreenUISubmission measures every text element before it records
    // any geometry.  Honour that preparation boundary by publishing the final
    // atlas immediately.  Otherwise a later AddText rebuild changes the
    // atlas white-pixel UV after filled rectangles have already copied the old
    // coordinate, making those rectangles permanently transparent in a cached
    // first-frame command list.
    if (m_context && !ImGui::GetIO().Fonts->IsBuilt()) {
        m_fontAtlasDirty = true;
        if (!RefreshFontAtlas())
            throw std::runtime_error("Web UI font atlas publication failed during text preparation");
    }
    return {layout.totalWidth, layout.totalHeight};
}

uint64_t WebScreenUIRenderer::UploadTexture(const TextureCpuData &source, uint64_t replaceTextureId,
                                            const std::string &filterMode, const std::string &wrapMode, int anisoLevel)
{
    if (source.dimension != TextureDimension::Texture2D || !source.IsValid())
        return 0;
    std::optional<TextureCpuData> decoded;
    if (TextureFormatIsBlockCompressed(source.format)) {
        decoded = DecodeBcTextureToRgba8(source);
        if (!decoded)
            return 0;
    }
    const TextureCpuData &texture = decoded ? *decoded : source;
    const auto sampler = MaterialSamplerDescription(
        filterMode, wrapMode, anisoLevel, static_cast<uint32_t>(texture.mipLevels.size()), m_rhi->GetCapabilities());
    TextureUploadBatch batch(texture, sampler);
    auto resource = m_rhi->UploadTexture(batch.GetRequest());
    if (!resource)
        return 0;
    const uint64_t id = replaceTextureId > kFontTextureId ? replaceTextureId : m_nextTextureId++;
    GPUTexture gpu;
    gpu.resource = std::make_shared<const rhi::TextureGpuView>("ui:" + std::to_string(id), ++m_textureRevision,
                                                               std::move(resource));
    gpu.filterMode = filterMode;
    gpu.wrapMode = wrapMode;
    gpu.anisoLevel = anisoLevel;
    gpu.mipLevels = batch.GetRequest().texture.mipLevels;
    gpu.srgb = TextureFormatIsSrgb(texture.format);

    gpu.group = m_materials->CreateSampledGroup(*gpu.resource);

    if (replaceTextureId > kFontTextureId)
        m_materialSamplers.clear();
    m_textures.insert_or_assign(id, std::move(gpu));
    return id;
}

void WebScreenUIRenderer::ReleaseTexture(uint64_t textureId)
{
    if (textureId <= kFontTextureId)
        return;
    if (m_textures.erase(textureId))
        ++m_textureRevision;
    m_materialSamplers.clear();
}

rhi::BufferHandle WebScreenUIRenderer::PrepareConstants(int list, uint64_t required)
{
    auto &buffer = m_drawConstants[list];
    if (buffer && required <= buffer->GetByteSize())
        return buffer->GetBuffer();
    rhi::BufferDesc desc;
    desc.byteSize = GrowCapacity(required);
    desc.usage = rhi::BufferUsageFlags::Uniform | rhi::BufferUsageFlags::TransferDestination;
    const auto replacement = m_rhi->CreateBuffer(desc);
    if (replacement.IsValid())
        buffer = std::make_unique<rhi::BufferResource>(*m_rhi, replacement, desc.byteSize);
    return replacement;
}

struct WebScreenUIRenderer::CommandLists
{
    struct Draw
    {
        ImVec4 clipRect{};
        uint32_t firstIndex = 0, indexCount = 0, baseVertex = 0, binding = 0;
        uint64_t textureId = 0;
    };

    struct WorldDrawSpan
    {
        glm::vec3 anchor;
        int commandStart, commandEnd;
        uint32_t layer;
        bool alwaysOnTop;
    };

    std::array<std::shared_ptr<const Geometry>, 3> geometry;
    std::array<std::vector<Draw>, 3> draws;
    std::array<std::vector<MaterialBinding>, 3> materials;
    std::vector<WorldDrawSpan> worldElements;
};

struct WebScreenUIRenderer::Snapshot final : CompletedUISnapshot
{
    struct Draw
    {
        glm::vec4 tint{1};
        float alphaClipThreshold = 0;
        bool alphaClipEnabled = false, srgb = false;
        WebUIMaterialCache::Material material;
        WebUIMaterialCache::Group texture;
    };

    Snapshot(std::shared_ptr<const RenderWorldFrame> world, Commands source)
        : CompletedUISnapshot(std::move(world)), commands(std::move(source))
    {
    }

    Commands commands;
    std::array<std::vector<Draw>, 3> draws;
    std::vector<std::shared_ptr<const rhi::TextureGpuView>> textures;
};

struct WebScreenUIRenderer::Geometry
{
    std::vector<std::byte> vertices, indices;
    std::unique_ptr<rhi::BufferResource> vertexBuffer, indexBuffer;
};

std::shared_ptr<const WebScreenUIRenderer::Geometry>
WebScreenUIRenderer::PublishGeometry(int list, const void *vertices, size_t vertexBytes,
                                     const ImDrawIdx *indices, size_t indexBytes)
{
    auto &published = m_publishedGeometry[list];
    published.erase(std::remove_if(published.begin(), published.end(), [](const auto &entry) { return entry.expired(); }),
                    published.end());
    // Compare only geometry bytes. Each publication still captures the current materials and textures.
    for (const auto &entry : published) {
        auto geometry = entry.lock();
        if (geometry && geometry->vertices.size() == vertexBytes && geometry->indices.size() == indexBytes &&
            std::memcmp(geometry->vertices.data(), vertices, vertexBytes) == 0 &&
            std::memcmp(geometry->indices.data(), indices, indexBytes) == 0)
            return geometry;
    }

    const auto upload = [&](const void *data, size_t bytes, rhi::BufferUsageFlags usage) {
        rhi::BufferDesc description;
        description.byteSize = bytes;
        description.usage = usage | rhi::BufferUsageFlags::TransferDestination;
        description.initialData = data;
        description.initialDataBytes = bytes;
        return std::make_unique<rhi::BufferResource>(*m_rhi, m_rhi->CreateBuffer(description), bytes);
    };
    auto geometry = std::make_shared<Geometry>();
    geometry->vertexBuffer = upload(vertices, vertexBytes, rhi::BufferUsageFlags::Vertex);
    geometry->indexBuffer = upload(indices, indexBytes, rhi::BufferUsageFlags::Index);
    if (!geometry->vertexBuffer->IsValid() || !geometry->indexBuffer->IsValid())
        return {};
    const auto *vertexData = static_cast<const std::byte *>(vertices);
    const auto *indexData = reinterpret_cast<const std::byte *>(indices);
    geometry->vertices.assign(vertexData, vertexData + vertexBytes);
    geometry->indices.assign(indexData, indexData + indexBytes);
    published.push_back(geometry);
    return geometry;
}

std::shared_ptr<const WebScreenUIRenderer::Geometry>
WebScreenUIRenderer::CaptureGeometry(int list, const ImDrawList &source)
{
    const ImDrawIdx *indices = source.IdxBuffer.Data;
    std::vector<ImDrawIdx> paddedIndices;
    size_t indexBytes = static_cast<size_t>(source.IdxBuffer.Size) * sizeof(ImDrawIdx);
    // WebGPU writes whole four-byte words, even with 16-bit indices.
    if (indexBytes % 4 != 0) {
        paddedIndices.assign(source.IdxBuffer.begin(), source.IdxBuffer.end());
        paddedIndices.push_back(0);
        indices = paddedIndices.data();
        indexBytes += sizeof(ImDrawIdx);
    }
    const auto vertexCount = static_cast<size_t>(source.VtxBuffer.Size);
    if (list != 2) {
        std::vector<GPUVertex> vertices(vertexCount);
        for (size_t index = 0; index < vertexCount; ++index) {
            const auto &vertex = source.VtxBuffer.Data[index];
            const auto color = ImGui::ColorConvertU32ToFloat4(vertex.col);
            vertices[index] = {{vertex.pos.x, vertex.pos.y}, {vertex.uv.x, vertex.uv.y},
                               {color.x, color.y, color.z, color.w}};
        }
        return PublishGeometry(list, vertices.data(), vertices.size() * sizeof(GPUVertex), indices, indexBytes);
    }

    std::vector<WorldVertex> vertices(vertexCount);
    for (const auto &span : m_worldElements) {
        const glm::vec3 anchor = glm::vec3(span.localToWorld[3]);
        const float policy = static_cast<float>((span.billboard ? 1 : 0) | (span.constantScreenSize ? 2 : 0));
        for (int index = span.vertexStart; index < span.vertexEnd; ++index) {
            const auto &vertex = source.VtxBuffer[index];
            const float x = (vertex.pos.x - span.pivotX) * 0.01f;
            const float y = (span.pivotY - vertex.pos.y) * 0.01f;
            const float z = span.vertexDepths[static_cast<size_t>(index - span.vertexStart)] * 0.01f;
            const glm::vec3 position = glm::vec3(span.localToWorld * glm::vec4(x, y, z, 1.0f));
            const auto color = ImGui::ColorConvertU32ToFloat4(vertex.col);
            vertices[static_cast<size_t>(index)] = {{position.x, position.y, position.z},
                                                   {vertex.uv.x, vertex.uv.y}, {color.x, color.y, color.z, color.w},
                                                   {vertex.pos.x, vertex.pos.y}, {anchor.x, anchor.y, anchor.z},
                                                   {x, y, z}, policy};
        }
    }
    return PublishGeometry(list, vertices.data(), vertices.size() * sizeof(WorldVertex), indices, indexBytes);
}

WebScreenUIRenderer::Commands WebScreenUIRenderer::RecordCommands()
{
    if (!RefreshFontAtlas() || m_worldElementOpen)
        return {};
    auto result = std::make_shared<CommandLists>();
    for (const auto &span : m_worldElements)
        result->worldElements.push_back({glm::vec3(span.localToWorld[3]), span.commandStart, span.commandEnd,
                                         span.layer, span.alwaysOnTop});
    for (int list = 0; list < 3; ++list) {
        const auto *source = DrawList(list);
        if (!source || source->VtxBuffer.empty() || source->IdxBuffer.empty())
            continue;
        result->geometry[list] = CaptureGeometry(list, *source);
        if (!result->geometry[list])
            return {};
        auto &draws = result->draws[list];
        draws.resize(source->CmdBuffer.Size);
        const auto &boundaries = m_bindingBoundaries[list];
        auto &materials = result->materials[list];
        materials.reserve(boundaries.size() + 1);
        materials.emplace_back();
        for (const auto &boundary : boundaries)
            materials.push_back(boundary.binding);
        uint32_t binding = 0;
        for (int index = 0; index < source->CmdBuffer.Size; ++index) {
            while (binding < boundaries.size() && boundaries[binding].commandStart <= index)
                ++binding;
            const auto &command = source->CmdBuffer[index];
            if (command.ElemCount && !command.UserCallback)
                draws[index] = {command.ClipRect, command.IdxOffset, command.ElemCount, command.VtxOffset, binding,
                                static_cast<uint64_t>(command.GetTexID())};
        }
    }
    return result;
}

CompletedUIFrame WebScreenUIRenderer::CaptureCommands(std::shared_ptr<const RenderWorldFrame> world)
{
    return CaptureCommands(std::move(world), RecordCommands());
}

CompletedUIFrame WebScreenUIRenderer::CaptureCommands(std::shared_ptr<const RenderWorldFrame> world, Commands source)
{
    if (!source)
        return {};
    auto snapshot = std::make_shared<Snapshot>(std::move(world), std::move(source));
    struct SampledTexture
    {
        WebUIMaterialCache::Group group;
        bool srgb = false;
    };
    std::unordered_map<std::string, SampledTexture> textures;
    for (int list = 0; list < 3; ++list) {
        const auto &draws = snapshot->commands->draws[list];
        auto &commands = snapshot->draws[list];
        commands.resize(draws.size());
        std::unordered_map<std::string, WebUIMaterialCache::Material> materials;
        for (size_t index = 0; index < draws.size(); ++index) {
            const auto &command = draws[index];
            if (!command.indexCount)
                continue;
            const auto &binding = snapshot->commands->materials[list][command.binding];
            const auto id = command.textureId;
            const auto found = m_textures.find(id);
            if (id != kFontTextureId && found == m_textures.end())
                continue;
            auto material = materials.find(binding.materialGuid);
            if (material == materials.end())
                material = materials.emplace(binding.materialGuid, m_materials->Capture(binding, list == 2)).first;
            if (!material->second)
                return {};
            if (!binding.materialGuid.empty())
                m_activeMaterials.insert(binding.materialGuid);
            const auto key = ResolveMaterialSampler(binding, id);
            auto sampled = textures.find(key);
            if (sampled == textures.end()) {
                const bool font = id == kFontTextureId;
                snapshot->textures.push_back(font ? m_fontTexture : found->second.resource);
                auto group = font ? m_fontGroup : found->second.group;
                if (const auto override = m_materialSamplers.find(key); override != m_materialSamplers.end()) {
                    snapshot->textures.push_back(override->second);
                    group = m_materials->CreateSampledGroup(*override->second);
                }
                sampled = textures.emplace(key, SampledTexture{std::move(group), !font && found->second.srgb}).first;
            }
            commands[index] = {glm::make_vec4(binding.baseColor.data()), binding.alphaClipThreshold,
                               binding.alphaClipEnabled, sampled->second.srgb, material->second, sampled->second.group};
        }
    }
    return snapshot;
}

bool WebScreenUIRenderer::Render(const CompletedUIFrame &ui, wgpu::RenderPassEncoder pass, int list,
                                 uint32_t width, uint32_t height,
                                  const MaterialPassPipelineDescriptor &target)
{
    if (!ui)
        return false;
    const auto &snapshot = static_cast<const Snapshot &>(*ui);
    const auto &geometry = snapshot.commands->geometry[list];
    if (!pass || !geometry || width == 0 || height == 0)
        return false;
    const auto &draws = snapshot.draws[list];
    constexpr uint64_t constantStride = 256;
    static_assert(sizeof(ScreenConstants) <= constantStride);
    const auto buffer = PrepareConstants(list, constantStride * draws.size());
    if (!buffer.IsValid())
        return false;
    WebGpuGraphicsCommandContext context;
    const auto commands = m_rhi->MakeGraphicsCommandEncoder(context, pass);
    commands.BindVertexBuffer(0, geometry->vertexBuffer->GetBuffer(), 0, geometry->vertices.size());
    commands.BindIndexBuffer(geometry->indexBuffer->GetBuffer(), kIndexFormat, 0, geometry->indices.size());
    for (size_t commandIndex = 0; commandIndex < draws.size(); ++commandIndex) {
        const auto &captured = draws[commandIndex];
        if (!captured.material || !captured.texture)
            continue;
        const auto &command = snapshot.commands->draws[list][commandIndex];
        const auto &clip = command.clipRect;
        const int left = std::max(0, static_cast<int>(std::floor(clip.x)));
        const int top = std::max(0, static_cast<int>(std::floor(clip.y)));
        const int right = std::min(static_cast<int>(width), static_cast<int>(std::ceil(clip.z)));
        const int bottom = std::min(static_cast<int>(height), static_cast<int>(std::ceil(clip.w)));
        if (right <= left || bottom <= top)
            continue;
        auto constants = MakeOrthoPushConstants(width, height);
        constants.encodeSample = list == 1 && captured.srgb ? 1.0f : 0.0f;
        constants.materialColor = {captured.tint.r, captured.tint.g, captured.tint.b, captured.tint.a};
        constants.alphaClipEnabled = captured.alphaClipEnabled ? 1.0f : 0.0f;
        constants.alphaClipThreshold = captured.alphaClipThreshold;
        const uint64_t offset = static_cast<uint64_t>(commandIndex) * constantStride;
        m_rhi->WriteBuffer(buffer, offset, &constants, sizeof(constants));
        const uint32_t dynamicOffset = static_cast<uint32_t>(offset);
        m_materials->Bind(commands, *captured.material, false, buffer, uint32_t(list), dynamicOffset, target,
                          captured.texture->handle);
        commands.SetScissor(static_cast<uint32_t>(left), static_cast<uint32_t>(top),
                            static_cast<uint32_t>(right - left), static_cast<uint32_t>(bottom - top));
        commands.DrawIndexed(command.indexCount, 1, command.firstIndex, static_cast<int32_t>(command.baseVertex), 0);
    }
    if (!m_reportedFirstDraw) {
        std::printf("INFERNUX_WEB_SCREEN_UI_READY vertices=%zu indices=%zu\n",
                    geometry->vertices.size() / sizeof(GPUVertex), geometry->indices.size() / sizeof(ImDrawIdx));
        m_reportedFirstDraw = true;
    }
    return true;
}

bool WebScreenUIRenderer::RenderWorld(const CompletedUIFrame &ui, wgpu::RenderPassEncoder pass,
                                     const RenderViewData &camera, uint32_t width,
                                     uint32_t height, const MaterialPassPipelineDescriptor &target, uint32_t layerMask)
{
    if (!ui)
        return false;
    const auto &snapshot = static_cast<const Snapshot &>(*ui);
    const auto &geometry = snapshot.commands->geometry[2];
    const auto &worldElements = snapshot.commands->worldElements;
    if (!pass || !geometry || worldElements.empty() || width == 0 || height == 0)
        return false;
    m_materials->StageCamera(camera);
    const auto &viewProjection = camera.viewProjection;
    const auto &view = camera.view;
    const auto &projection = camera.projection;
    const auto cullingMask = camera.cullingMask & layerMask;
    const glm::mat4 cameraToWorld = glm::inverse(view);
    const glm::vec3 cameraRight = glm::normalize(glm::vec3(cameraToWorld[0]));
    const glm::vec3 cameraUp = glm::normalize(glm::vec3(cameraToWorld[1]));
    struct Draw
    {
        int commandIndex;
        bool top = false;
        float distance = 0.0f;
    };
    std::vector<Draw> draws;
    for (const auto &span : worldElements) {
        if ((cullingMask & (1u << span.layer)) == 0)
            continue;
        const glm::vec4 viewAnchor = view * glm::vec4(span.anchor, 1.0f);
        for (int index = span.commandStart; index < span.commandEnd; ++index) {
            const auto &captured = snapshot.draws[2][index];
            if (captured.material && captured.texture)
                draws.push_back({index, span.alwaysOnTop, -viewAnchor.z});
        }
    }
    if (draws.empty()) {
        if (!m_reportedWorldCommandState) {
            std::printf("INFERNUX_WEB_WORLD_UI_COMMAND_STATE spans=%zu vertices=%zu indices=%zu draws=0 mask=%u\n",
                        worldElements.size(), geometry->vertices.size() / sizeof(WorldVertex),
                        geometry->indices.size() / sizeof(ImDrawIdx), cullingMask);
            m_reportedWorldCommandState = true;
        }
        return false;
    }
    std::stable_sort(draws.begin(), draws.end(), [](const Draw &a, const Draw &b) {
        if (a.top != b.top)
            return !a.top;
        return a.distance > b.distance;
    });
    constexpr uint64_t constantStride = 256;
    static_assert(sizeof(WorldConstants) <= constantStride);
    const auto buffer = PrepareConstants(2, constantStride * draws.size());
    if (!buffer.IsValid())
        return false;
    WebGpuGraphicsCommandContext context;
    const auto commands = m_rhi->MakeGraphicsCommandEncoder(context, pass);
    commands.BindVertexBuffer(0, geometry->vertexBuffer->GetBuffer(), 0, geometry->vertices.size());
    commands.BindIndexBuffer(geometry->indexBuffer->GetBuffer(), kIndexFormat, 0, geometry->indices.size());
    commands.SetScissor(0, 0, width, height);
    for (size_t index = 0; index < draws.size(); ++index) {
        const Draw &draw = draws[index];
        const auto &captured = snapshot.draws[2][draw.commandIndex];
        const auto &command = snapshot.commands->draws[2][draw.commandIndex];
        WorldConstants constants;
        constants.viewProjection = viewProjection;
        constants.materialColor = captured.tint;
        constants.alphaClipEnabled = captured.alphaClipEnabled ? 1.0f : 0.0f;
        constants.alphaClipThreshold = captured.alphaClipThreshold;
        constants.screenScale[0] = 2.0f / (std::max(std::abs(projection[1][1]), 1.0e-6f) * static_cast<float>(height));
        constants.screenScale[1] = 0.0f;
        constants.cameraRight = glm::vec4(cameraRight, 0.0f);
        constants.cameraUp = glm::vec4(cameraUp, 0.0f);
        const uint64_t offset = index * constantStride;
        m_rhi->WriteBuffer(buffer, offset, &constants, sizeof(constants));
        const uint32_t dynamicOffset = static_cast<uint32_t>(offset);
        m_materials->Bind(commands, *captured.material, draw.top, buffer, 2, dynamicOffset, target,
                          captured.texture->handle);
        commands.DrawIndexed(command.indexCount, 1, command.firstIndex, static_cast<int32_t>(command.baseVertex), 0);
    }
    if (!m_reportedFirstWorldDraw) {
        std::printf("INFERNUX_WEB_WORLD_UI_READY elements=%zu draws=%zu\n", worldElements.size(), draws.size());
        m_reportedFirstWorldDraw = true;
    }
    return true;
}

} // namespace infernux::web
