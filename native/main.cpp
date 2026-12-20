#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <webgpu/webgpu_cpp.h>

#include <function/renderer/rhi/RhiDescriptors.h>

#include <core/config/EngineConfig.h>
#include <core/math/ViewportRect.h>
#include <core/threading/FrameWorkOwner.h>
#include <core/threading/JobSystem.h>
#include <core/types/ColorSpace.h>
#include <function/audio/AudioEngine.h>
#include <platform/filesystem/InxPack.h>
#include <platform/input/InputManager.h>
#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
#include "WebTextureAssetLoad.h"
#include <function/resources/AssetRegistry/AssetRegistry.h>
#include <function/scene/Camera.h>
#include <function/scene/GameObject.h>
#include <function/scene/Scene.h>
#include <function/scene/SceneManager.h>
#include <function/scene/SceneRenderBridge.h>
#include <function/scene/physics/PhysicsWorld.h>
#endif

#include "InfernuxWebHostModule.h"
#include "WebGpuComputeQueue.h"
#include "WebGpuRhiDevice.h"
#include "WebKeyboard.h"
#include <function/renderer/GameScreenOutput.h>
#include <function/renderer/MaterialSamplerState.h>
#include <function/renderer/RenderGraphWork.h>
#include <function/renderer/RhiRenderGraph.h>
#include <function/renderer/SceneDepthResolver.h>
#include <function/renderer/RhiSceneRenderer.h>
#include <function/renderer/lighting/ForwardPlusLightGrid.h>
#include <function/renderer/TextureCompatibility.h>
#include <function/renderer/TextureUploadBuilder.h>
#include <function/renderer/gui/RhiScreenUIRenderer.h>
#include <function/renderer/particle/ParticleGpuDrawRegistry.h>
#include <function/renderer/particle/RhiParticleSystemManager.h>
#include <function/renderer/particle/RhiParticleViewExecutor.h>
#include <function/renderer/raytracing/RayTexturePageRenderer.h>
#include <function/renderer/raytracing/RayWorldGeometry.h>
#include <function/renderer/raytracing/RayWorldMaterials.h>
#include <function/renderer/rhi/RhiBackend.h>
#include <function/renderer/rhi/RhiBuffer.h>
#include <function/renderer/rhi/RhiComputeHost.h>
#include <function/renderer/rhi/RhiRenderTexture.h>
#include <function/renderer/shader/ShaderViewBindings.h>
#include <function/resources/ShaderAsset/FullscreenProgramAsset.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <unordered_map>

#include <emscripten.h>
#include <emscripten/html5.h>

extern "C" int InfernuxRegisterNumPyBuiltins(void);

// JavaScript bodies are not C++: clang-format splits strict equality tokens.
// clang-format off
EM_JS(double, InfernuxWebAcceptanceFixedDelta, (), {
    const clock = Module.infernuxAcceptanceClock;
    return clock && clock.enabled ? Number(clock.fixedDeltaSeconds) : 0.0;
});

EM_JS(double, InfernuxWebAcceptancePauseFrame, (), {
    const clock = Module.infernuxAcceptanceClock;
    return clock && clock.enabled ? Number(clock.pauseAfterFrame) : 0.0;
});

EM_JS(int, InfernuxWebForceFallbackAdapter, (), {
    return Module["infernuxForceFallbackAdapter"] ? 1 : 0;
});

EM_JS(void, InfernuxWebReleaseStartupGraphics, (), { delete Module["infernuxStartupGraphics"]; });

EM_JS(int, InfernuxWebHasVisibleCanvas, (), {
    const canvas = document.getElementById("canvas");
    if (document.hidden || !canvas) return 0;
    const bounds = canvas.getBoundingClientRect();
    return bounds.width > 0 && bounds.height > 0 && getComputedStyle(canvas).visibility !== "hidden" ? 1 : 0;
});

EM_JS(int, InfernuxWebFixedCanvasWidth, (), {
    const presentation = Module.infernuxPresentation;
    if (presentation.render_output.width > 0) return presentation.render_output.width;
    return presentation.mode === "windowed" ? presentation.width : 0;
});

EM_JS(int, InfernuxWebFixedCanvasHeight, (), {
    const presentation = Module.infernuxPresentation;
    return presentation.render_output.height || presentation.height;
});

// Use the Emscripten terminal error path so the host's onAbort handler ends
// loading, and startup cannot continue after a failed runtime contract.
EM_JS(void, InfernuxWebAbortStartup, (const char *reason), { abort(UTF8ToString(reason)); });

EM_JS(void, InfernuxWebStartRuntime, (), {
    const fail = error => abort(error instanceof Error ? error.message : String(error));
    const pacing = Module.infernuxPresentation.frame_pacing;
    const frameInterval = pacing.max_fps > 0 ? 1000 / pacing.max_fps : 0;
    let busy = true;
    let presentDue = false;
    let frameDue = false;
    const readers = [];
    const diagnostic = (probe, argument = 0) =>
        Module.ccall("InfernuxWebGetRuntimeDiagnostic", "number", ["number", "number"], [probe, argument]);
    // Python Input and script diagnostics belong to the same turn as simulation.
    // Read a whole snapshot between turns, even if the browser delivered it during a GPU wait.
    Module["infernuxReadRuntime"] = read => new Promise((resolve, reject) => {
        const snapshot = () => {
            try { resolve(read(diagnostic)); } catch (error) { reject(error); }
        };
        if (busy) readers.push(snapshot);
        else snapshot();
    });
    const release = () => {
        busy = false;
        for (const read of readers) read();
        readers.length = 0;
    };
    const displayOpportunity = () => {
        if (Module.infernuxRuntimeStopped) return;
        presentDue = true;
        if (!busy) run();
    };
    const frameOpportunity = () => {
        if (Module.infernuxRuntimeStopped) return;
        frameDue = true;
        if (!busy) run();
    };
    const wakeChannel = new MessageChannel();
    let wakePosted = false;
    let frameTimer = 0;
    wakeChannel.port1.onmessage = () => {
        wakePosted = false;
        if (Module.infernuxRuntimeStopped) return;
        if (frameTimer) {
            clearTimeout(frameTimer);
            frameTimer = 0;
        }
        frameOpportunity();
    };
    Module["infernuxWakeFrame"] = () => {
        if (Module.infernuxRuntimeStopped || busy || wakePosted) return;
        wakePosted = true;
        wakeChannel.port2.postMessage(0);
    };
    // A suspended native turn still owns the World. The display clock
    // coalesces delivery requests while the engine clock keeps its own cadence.
    const run = async () => {
        if (Module.infernuxRuntimeStopped) return;
        const presenting = presentDue;
        if (presenting) presentDue = false;
        else frameDue = false;
        const started = performance.now();
        busy = true;
        try {
            await Module.ccall("infernux_web_frame", null, ["number", "number"], [+presenting, +pacing.vsync],
                {async: true});
            release();
            if (Module.infernuxRuntimeStopped) return;
            if (presenting) {
                requestAnimationFrame(displayOpportunity);
            } else {
                if (frameTimer) clearTimeout(frameTimer);
                frameTimer = setTimeout(() => {
                    frameTimer = 0;
                    frameOpportunity();
                }, Math.max(0, frameInterval - (performance.now() - started)));
            }
            if (frameDue || presentDue) run();
        } catch (error) { fail(error); }
    };
    Promise.resolve()
        .then(() => Module.ccall("infernux_web_start", null, [], [], {async: true}))
        .then(() => { release(); requestAnimationFrame(displayOpportunity); frameOpportunity(); })
        .catch(fail);
});

EM_JS(void, InfernuxWebStopRuntime, (), {
    Module.infernuxRuntimeStopped = true;
    Module.infernuxCaptures?.pending.clear();
    for (const row of Module.infernuxCaptures?.records.values() || []) {
        if (["queued", "capturing"].includes(row.status)) row.status = "cancelled";
    }
});

EM_JS(void, InfernuxWebReportRuntimeFailure, (const char *reason), {
    Module.onAbort(UTF8ToString(reason));
});
// clang-format on

#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
PyMODINIT_FUNC PyInit__Infernux();
#endif

namespace
{

wgpu::Instance g_instance = wgpuCreateInstance(nullptr);
wgpu::Adapter g_adapter;
wgpu::Device g_device;
wgpu::Surface g_surface;
std::unique_ptr<infernux::web::WebGpuRhiDevice> g_rhi;
std::unique_ptr<infernux::rhi::Backend> g_backend;
std::shared_ptr<infernux::rhi::ComputeHostServices> g_computeServices;
std::unique_ptr<infernux::web::WebGpuComputeQueue> g_computeQueue;
std::unique_ptr<infernux::rhi::ComputeHost> g_computeHost;
infernux::FrameWorkOwner g_frameWork;
infernux::FrameWorkOwner::SourceId g_assetLoadSource = 0;
std::unique_ptr<infernux::raytracing::RayWorldGeometry> g_worldRayGeometry;
std::unique_ptr<infernux::raytracing::RayWorldMaterials> g_worldRayMaterials;
infernux::RhiSceneRenderer g_sceneRenderer;
infernux::particle::ParticleGpuDrawRegistry g_particleDrawRegistry;
infernux::particle::RhiParticleSystemManager g_particleRuntime;
class FullscreenHost final : public infernux::FullscreenRendererHost
{
  public:
    infernux::rhi::Device &GetRhiDevice() noexcept override
    {
        return *g_rhi;
    }
    uint32_t GetFrameCount() const noexcept override
    {
        return 1;
    }
    uint32_t GetCurrentFrame() const noexcept override
    {
        return 0;
    }
    std::shared_ptr<const infernux::FullscreenProgram> AcquireProgram(const std::string &name) override
    {
        return infernux::LoadFullscreenProgram(name, infernux::ShaderCodeTarget::Wgsl);
    }
};
std::shared_ptr<FullscreenHost> g_fullscreenHost;
std::shared_ptr<infernux::FullscreenPipelineCache> g_fullscreenPipelines;
infernux::SceneDepthResolveCache g_depthResolvePrograms;
infernux::FullscreenRenderer g_presentRenderer;
struct ScreenCopy
{
    std::shared_ptr<infernux::FullscreenPipeline> pipeline;
    infernux::FullscreenParameters parameters;
};
std::array<std::optional<ScreenCopy>, 2> g_screenCopies;

ScreenCopy &PrepareScreenCopy(bool displayEncoded, infernux::rhi::PixelFormat format)
{
    auto &copy = g_screenCopies[displayEncoded];
    if (!copy) {
        infernux::FullscreenPipelineKey key;
        key.shaderName = displayEncoded ? "infernux/internal/fullscreen_blit" : "infernux/internal/display_encode";
        key.program = g_fullscreenPipelines->AcquireProgram(key.shaderName);
        key.colorFormats[0] = format;
        key.useDynamicRendering = true;
        std::vector<std::pair<std::string, infernux::ShaderParameterValue>> parameters;
        if (!displayEncoded)
            parameters.emplace_back("target_is_srgb", infernux::rhi::IsSrgbFormat(format));
        copy.emplace(ScreenCopy{g_fullscreenPipelines->PreparePipeline(key),
                                infernux::FullscreenRenderer::PrepareParameters(*key.program, parameters)});
    }
    return *copy;
}
struct CameraGraph
{
    std::unique_ptr<infernux::RhiRenderGraph> graph;
    std::unique_ptr<infernux::particle::RhiParticleViewExecutor> particleView;
    std::shared_ptr<const infernux::RenderGraphDescription> source;
    std::shared_ptr<const infernux::RenderGraphDescription> description;
    std::shared_ptr<const infernux::raytracing::RayWorldGeometryPublication> rayPublication;
    std::shared_ptr<const infernux::ShaderTargetCode> rayMaterialCode;
    std::shared_ptr<const infernux::raytracing::RayWorldMaterialRequest> rayMaterialRequest;
    uint64_t outputRevision = 0;
    infernux::rhi::BufferHandle viewGlobals;
    uint64_t worldId = 0;
    uint64_t lastFrame = 0;
    bool requiresWorldRayGeometry = false;
};
struct CameraSubmission
{
    std::shared_ptr<void> workStorage;
    std::shared_ptr<const infernux::RenderViewPlan> plan;
    infernux::raytracing::RayWorldGeometryBinding worldRayGeometry;
    std::shared_ptr<const infernux::raytracing::RayWorldMaterialPublication> worldRayMaterials;
};
std::unordered_map<uint64_t, CameraGraph> g_cameraGraphs;
std::shared_ptr<const infernux::RenderWorldPublication> g_pendingWorldFrame;
std::string g_viewScheduleError;
struct StepScreenSubmission
{
    uint64_t world, epoch, frame;
    infernux::rhi::SubmissionTicket ticket{};
};
std::optional<StepScreenSubmission> g_stepScreen;

void FinishScreenStep(const StepScreenSubmission &sample)
{
    auto &manager = infernux::SceneManager::Instance();
    auto *world = manager.FindRuntimeWorld(sample.world);
    if (world && world->simulation.simulationEpoch == sample.epoch &&
        world->simulation.frameTime.frameCount == sample.frame) {
        const infernux::WorldExecutionScope scope(world);
        manager.FinishStepPresentation(true);
    }
}

std::unordered_map<uint64_t, uint64_t> g_mainCameraViews;
infernux::web::WebGraphServices g_graphServices;
struct WorldScreenTarget
{
    std::shared_ptr<infernux::rhi::RenderTexture> target;
    std::optional<bool> displayEncoded;
    uint64_t epoch = 0;
    infernux::GameScreenColorIssue colorIssue = infernux::GameScreenColorIssue::None;
};
std::unordered_map<uint64_t, WorldScreenTarget> g_screenTargets;

#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
struct WebSceneTextureEntry
{
    infernux::web::WebTextureAssetLoad load;
    std::shared_ptr<const infernux::rhi::TextureResource> image;
};
std::unordered_map<std::string, WebSceneTextureEntry> g_webSceneTextures;

infernux::RhiSceneTextureCallbacks MakeWebSceneTextureCallbacks()
{
    infernux::RhiSceneTextureCallbacks callbacks;
    callbacks.uploadTexture = [](const infernux::rhi::TextureUploadRequest &request) {
        return g_rhi->UploadTexture(request);
    };
    callbacks.resolveAsset = [](const std::string &guid, const infernux::MaterialTextureSampler &sampler) {
        using AssetStatus = infernux::RhiSceneTextureCallbacks::AssetStatus;
        using Result = infernux::web::WebTextureAssetLoad::Result;
        const std::string key =
            guid + '\x1e' + std::to_string(static_cast<uint32_t>(sampler.minFilter)) + ":" +
            std::to_string(static_cast<uint32_t>(sampler.magFilter)) + ":" +
            std::to_string(static_cast<uint32_t>(sampler.mipFilter)) + ":" +
            std::to_string(static_cast<uint32_t>(sampler.addressU)) + ":" +
            std::to_string(static_cast<uint32_t>(sampler.addressV)) + ":" +
            std::to_string(static_cast<uint32_t>(sampler.addressW));
        auto &entry = g_webSceneTextures[key];
        const auto status = entry.load.Poll(guid);
        if (status == Result::Ready) {
            auto data = entry.load.TakeData();
            std::optional<infernux::TextureCpuData> decoded;
            const auto *compatible =
                infernux::ResolveCompatibleTextureCpuData(data.texture, g_rhi->GetCapabilities(), decoded);
            if (compatible && !compatible->mipLevels.empty()) {
                const auto samplerDesc = infernux::MaterialSamplerDescription(
                    data.filterMode, data.wrapMode, data.anisoLevel,
                    static_cast<uint32_t>(compatible->mipLevels.size()), g_rhi->GetCapabilities(), sampler);
                infernux::TextureUploadBatch upload(*compatible, samplerDesc);
                entry.image = g_rhi->UploadTexture(upload.GetRequest());
            } else {
                entry.image.reset();
            }
        } else if (status == Result::Missing) {
            entry.image.reset();
            return infernux::RhiSceneTextureCallbacks::AssetLookup{AssetStatus::Missing, {}};
        }
        if (status == Result::Pending && !entry.image)
            return infernux::RhiSceneTextureCallbacks::AssetLookup{AssetStatus::Pending, {}};
        return infernux::RhiSceneTextureCallbacks::AssetLookup{AssetStatus::Ready, entry.image};
    };
    return callbacks;
}
#endif

template <typename IsRetired>
void ReleaseCameraViewsIf(IsRetired isRetired)
{
    for (auto entry = g_cameraGraphs.begin(); entry != g_cameraGraphs.end();) {
        auto &[camera, state] = *entry;
        if (!isRetired(state)) {
            ++entry;
            continue;
        }
        if (state.particleView)
            state.particleView->Clear();
        if (state.viewGlobals.IsValid())
            g_particleRuntime.ReleaseView(state.viewGlobals);
        g_sceneRenderer.ReleaseView(camera);
        entry = g_cameraGraphs.erase(entry);
    }
}

PyObject *g_renderPipelineOwner = nullptr;

void RetireWorldRenderState(uint64_t world)
{
    ReleaseCameraViewsIf([world](const CameraGraph &state) { return state.worldId == world; });
    infernux::SceneRenderBridge::Instance().RetireRuntimeWorld(world);
    if (g_pendingWorldFrame && g_pendingWorldFrame->world->WorldId() == world)
        g_pendingWorldFrame.reset();
    g_mainCameraViews.erase(world);
    g_screenTargets.erase(world);
    if (g_stepScreen && g_stepScreen->world == world)
        g_stepScreen.reset();
    if (g_renderPipelineOwner)
        pybind11::handle(g_renderPipelineOwner).attr("_retire_ui_world")(world);
}

std::unique_ptr<infernux::rhi::RenderTexture> g_screenComposition;
struct ScreenImage
{
    uint64_t sequence;
    bool gameRendered;
    bool runtimeReady;
};
std::optional<ScreenImage> g_pendingScreenImage;
infernux::rhi::SubmissionTicket g_firstGamePresentation;
infernux::rhi::SubmissionTicket g_startupGameRender;
std::weak_ptr<const infernux::RenderWorldFrame> g_sceneReplacementSource;
infernux::rhi::SubmissionTicket g_sceneReplacementRender;
bool g_startupGameEmpty = false;
bool g_firstGameReady = false;
bool g_screenFrameDue = true;
std::array<infernux::rhi::SubmissionTicket, infernux::EngineConfig::kFrameSlotCapacity> g_foregroundFrames;
infernux::RenderPipelineCallback *g_renderPipeline = nullptr;
uint32_t g_lastSampleCount = 1;
uint64_t g_lastSubmittedScreenFrame = 0;
infernux::RhiScreenUIRenderer g_screenUIRenderer;
bool g_particleRuntimeReady = false;
bool g_particleRenderingEnabledForDiagnostics = true;
bool g_webGpuValidationFailed = false;
uint32_t g_webGpuStorageBufferLimit = 8;
wgpu::TextureFormat g_surfaceFormat = wgpu::TextureFormat::Undefined;
PyObject *g_tick = nullptr;
PyObject *g_input = nullptr;
PyObject *g_activate = nullptr;
PyObject *g_runtimeDiagnostic = nullptr;
uint32_t g_width = 1;
uint32_t g_height = 1;
double g_cssWidth = 1.0;
double g_cssHeight = 1.0;
std::array<double, 32> g_gamepadTimestamps{};
std::unordered_map<int, std::pair<float, float>> g_pointerPositions;
double g_lastFrameTimeMilliseconds = 0.0;
float g_shaderTimeSeconds = 0.0f;
float g_pendingShaderDeltaSeconds = 0.0f;
uint64_t g_shaderFrameIndex = 0;
bool g_runtimeFrameFailed = false;
bool g_lastForegroundSubmitted = false;
bool g_viewportDirty = false;
bool g_splashActive = false;
infernux::RhiScreenUIRenderer::Commands g_splashCommands;
double g_safeAreaLeft = 0.0;
double g_safeAreaTop = 0.0;
double g_safeAreaRight = 0.0;
double g_safeAreaBottom = 0.0;
double g_keyboardInset = 0.0;
bool g_keyboardInsetKnown = false;
bool g_runtimeActivated = false;
std::deque<std::function<void()>> g_browserEvents;
double g_acceptanceFixedDeltaSeconds = 0.0;
uint64_t g_acceptancePauseAfterFrame = 0;
bool g_acceptancePaused = false;

bool PublishWorldRenderFrame(infernux::RuntimeWorld &world, bool pausedAuthor)
{
    const infernux::WorldExecutionScope scope(&world);
    if (world.scenes.active)
        for (auto *camera : world.scenes.active->GetActiveGameCameras(nullptr))
            g_sceneRenderer.ConfigureCamera(*camera);
    const auto capture = [pausedAuthor](auto &publication, const auto *previous) {
        std::optional<infernux::PhysicsPresentationPoseReadScope> preparedPoses;
        if (pausedAuthor)
            preparedPoses.emplace();
        return g_sceneRenderer.CaptureViews(publication, previous, *g_renderPipeline, *g_fullscreenPipelines);
    };
    auto &bridge = infernux::SceneRenderBridge::Instance();
    if (pausedAuthor)
        return bridge.PublishPausedAuthorPresentation(world, capture, 0, std::nullopt, *g_renderPipeline);
    return bridge.PublishRuntimeFrame(world, capture, 0, std::nullopt);
}

bool ConfigureAcceptanceClock()
{
    const double fixedDelta = InfernuxWebAcceptanceFixedDelta();
    const double pauseFrame = InfernuxWebAcceptancePauseFrame();
    if (fixedDelta == 0.0 && pauseFrame == 0.0)
        return true;
    if (!std::isfinite(fixedDelta) || fixedDelta <= 0.0 || fixedDelta > 0.25 || !std::isfinite(pauseFrame) ||
        pauseFrame < 1.0 || std::floor(pauseFrame) != pauseFrame ||
        pauseFrame > static_cast<double>(std::numeric_limits<uint64_t>::max())) {
        std::fprintf(stderr, "INFERNUX_WEB_ACCEPTANCE_CLOCK_INVALID fixed_delta=%g pause_frame=%g\n", fixedDelta,
                     pauseFrame);
        return false;
    }
    g_acceptanceFixedDeltaSeconds = fixedDelta;
    g_acceptancePauseAfterFrame = static_cast<uint64_t>(pauseFrame);
    std::printf("INFERNUX_WEB_ACCEPTANCE_CLOCK_READY fixed_delta=%g pause_frame=%llu\n", fixedDelta,
                static_cast<unsigned long long>(g_acceptancePauseAfterFrame));
    return true;
}

bool CanAdmitAcceptanceFrame(const infernux::RuntimeWorld &world)
{
    using Phase = infernux::RuntimeWorld::FramePhase;
    uint64_t scheduled = world.simulation.runtimeFrameCount + (world.frame.phase != Phase::Idle);
    for (const auto &admission : world.frame.pending)
        scheduled += admission.explicitFrames;
    return scheduled < g_acceptancePauseAfterFrame;
}

void SettleAcceptanceClock(infernux::SceneManager &sceneManager)
{
    if (!sceneManager.IsPlaying())
        return;
    const uint64_t frame = sceneManager.GetRuntimeFrameCount();
    if (frame > g_acceptancePauseAfterFrame) {
        std::fprintf(stderr, "INFERNUX_WEB_ACCEPTANCE_CLOCK_OVERRUN requested=%llu actual=%llu\n",
                     static_cast<unsigned long long>(g_acceptancePauseAfterFrame),
                     static_cast<unsigned long long>(frame));
        g_runtimeFrameFailed = true;
    } else if (frame == g_acceptancePauseAfterFrame) {
        sceneManager.Pause();
        g_acceptancePaused = true;
        std::printf("INFERNUX_WEB_ACCEPTANCE_PAUSED frame=%llu fixed_delta=%g\n",
                    static_cast<unsigned long long>(frame), g_acceptanceFixedDeltaSeconds);
    }
}

int BrowserButtonToUnityButton(unsigned short button)
{
    switch (button) {
    case 0:
        return 0;
    case 2:
        return 1;
    case 1:
        return 2;
    case 3:
        return 3;
    case 4:
        return 4;
    default:
        return -1;
    }
}

void PrintPythonError(const char *context)
{
    std::fprintf(stderr, "INFERNUX_WEB_PYTHON_ERROR context=%s\n", context);
    PyErr_Print();
}

bool VerifyPreloadedRuntime()
{
    static constexpr char pythonArchive[] = "/usr/local/lib/python313.zip";
    std::FILE *stream = std::fopen(pythonArchive, "rb");
    if (stream == nullptr) {
        std::fprintf(stderr, "INFERNUX_WEB_PYTHON_ARCHIVE_MISSING path=%s\n", pythonArchive);
        return false;
    }
    const int seekResult = std::fseek(stream, 0, SEEK_END);
    const long byteSize = seekResult == 0 ? std::ftell(stream) : -1;
    std::array<unsigned char, 4> signature{};
    const bool hasSignature = std::fseek(stream, 0, SEEK_SET) == 0 &&
                              std::fread(signature.data(), 1, signature.size(), stream) == signature.size();
    std::fclose(stream);
    const bool isZip =
        hasSignature && signature[0] == 'P' && signature[1] == 'K' && signature[2] == 3 && signature[3] == 4;
    if (byteSize <= 0 || !isZip) {
        std::fprintf(stderr, "INFERNUX_WEB_PYTHON_ARCHIVE_INVALID bytes=%ld zip=%d\n", byteSize, isZip ? 1 : 0);
        return false;
    }
    std::printf("INFERNUX_WEB_PYTHON_ARCHIVE_READY bytes=%ld\n", byteSize);
    return true;
}

void SetDictString(PyObject *dictionary, const char *key, const char *value)
{
    PyObject *item = PyUnicode_FromString(value != nullptr ? value : "");
    if (item != nullptr) {
        PyDict_SetItemString(dictionary, key, item);
        Py_DECREF(item);
    }
}

void SetDictNumber(PyObject *dictionary, const char *key, double value)
{
    PyObject *item = PyFloat_FromDouble(value);
    if (item != nullptr) {
        PyDict_SetItemString(dictionary, key, item);
        Py_DECREF(item);
    }
}

void SetDictInteger(PyObject *dictionary, const char *key, long value)
{
    PyObject *item = PyLong_FromLong(value);
    if (item != nullptr) {
        PyDict_SetItemString(dictionary, key, item);
        Py_DECREF(item);
    }
}

void SetDictBool(PyObject *dictionary, const char *key, bool value)
{
    PyObject *item = PyBool_FromLong(value ? 1 : 0);
    if (item != nullptr) {
        PyDict_SetItemString(dictionary, key, item);
        Py_DECREF(item);
    }
}

void DispatchInput(const char *kind, PyObject *payload)
{
    if (g_input == nullptr || payload == nullptr)
        return;
    PyObject *result = PyObject_CallFunction(g_input, "sO", kind, payload);
    if (result == nullptr)
        PrintPythonError("input");
    else
        Py_DECREF(result);
}

// A DOM callback may interrupt a JSPI wait with CPython's thread state detached.
// Capture browser data immediately and deliver it on the serialized host turn.
template <class WritePayload> void QueueInput(const char *kind, WritePayload write)
{
    g_browserEvents.emplace_back([kind, write = std::move(write)] {
        PyObject *payload = PyDict_New();
        write(payload);
        DispatchInput(kind, payload);
        Py_DECREF(payload);
    });
}

extern "C" EMSCRIPTEN_KEEPALIVE void InfernuxWebUserActivation()
{
    if (g_runtimeActivated || g_activate == nullptr)
        return;

    auto &audio = infernux::AudioEngine::Instance();
    const bool audioReady = audio.IsInitialized() || audio.Initialize();
    if (!audioReady) {
        std::fprintf(stderr, "INFERNUX_WEB_AUDIO_INITIALIZATION_FAILED\n");
        return;
    }

    g_runtimeActivated = true;
    g_browserEvents.emplace_back([] {
        PyObject *result = PyObject_CallOneArg(g_activate, Py_True);
        if (result == nullptr)
            PrintPythonError("activation");
        else
            Py_DECREF(result);
    });
    std::printf("INFERNUX_WEB_AUDIO_READY sample_rate=%d channels=%d\n",
                infernux::AudioEngine::Instance().GetSampleRate(), infernux::AudioEngine::Instance().GetChannelCount());
    std::printf("INFERNUX_WEB_AUDIO_ACTIVE_VOICES count=%zu\n",
                infernux::AudioEngine::Instance().GetActiveVoiceCount());
}

void ResizeCanvas()
{
    const auto oldWidth = g_width;
    const auto oldHeight = g_height;
    double cssWidth = 0.0;
    double cssHeight = 0.0;
    emscripten_get_element_css_size("#canvas", &cssWidth, &cssHeight);
    g_cssWidth = std::max(1.0, cssWidth);
    g_cssHeight = std::max(1.0, cssHeight);
    const int fixedWidth = InfernuxWebFixedCanvasWidth();
    const double scale = fixedWidth > 0 ? static_cast<double>(fixedWidth) / g_cssWidth
                                        : std::max(1.0, emscripten_get_device_pixel_ratio());
    g_width =
        fixedWidth > 0 ? static_cast<uint32_t>(fixedWidth) : std::max(1u, static_cast<uint32_t>(cssWidth * scale));
    g_height = fixedWidth > 0 ? static_cast<uint32_t>(InfernuxWebFixedCanvasHeight())
                              : std::max(1u, static_cast<uint32_t>(cssHeight * scale));
    if (oldWidth != g_width || oldHeight != g_height) {
        g_sceneRenderer.SetOutputSize(g_width, g_height);
        infernux::SceneManager::Instance().NotifyAuthorPresentationChanged();
    }
    emscripten_set_canvas_element_size("#canvas", g_width, g_height);

    if (g_surface && g_device) {
        wgpu::SurfaceConfiguration config;
        config.device = g_device;
        config.format = g_surfaceFormat;
        config.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopyDst;
        config.width = g_width;
        config.height = g_height;
        config.alphaMode = wgpu::CompositeAlphaMode::Opaque;
        config.presentMode = wgpu::PresentMode::Fifo;
        g_surface.Configure(&config);
    }

    PyObject *payload = PyDict_New();
    SetDictInteger(payload, "width", g_width);
    SetDictInteger(payload, "height", g_height);
    SetDictNumber(payload, "pixel_ratio", scale);
    SetDictNumber(payload, "safe_left", g_safeAreaLeft);
    SetDictNumber(payload, "safe_top", g_safeAreaTop);
    SetDictNumber(payload, "safe_right", g_safeAreaRight);
    SetDictNumber(payload, "safe_bottom", g_safeAreaBottom);
    SetDictBool(payload, "keyboard_inset_known", g_keyboardInsetKnown);
    SetDictNumber(payload, "keyboard_inset", g_keyboardInset);
    DispatchInput("viewport", payload);
    Py_XDECREF(payload);
    infernux::InputManager::Instance().ProcessScreenMetrics(
        static_cast<int>(g_cssWidth), static_cast<int>(g_cssHeight), static_cast<int>(g_width),
        static_cast<int>(g_height), static_cast<float>(scale), static_cast<int>(g_safeAreaLeft),
        static_cast<int>(g_safeAreaTop), std::max(0, static_cast<int>(g_cssWidth - g_safeAreaLeft - g_safeAreaRight)),
        std::max(0, static_cast<int>(g_cssHeight - g_safeAreaTop - g_safeAreaBottom)), g_keyboardInsetKnown,
        static_cast<int>(g_keyboardInset));
}

extern "C" EMSCRIPTEN_KEEPALIVE void InfernuxWebResizeCanvas()
{
    g_viewportDirty = true;
}

extern "C" EMSCRIPTEN_KEEPALIVE void InfernuxWebSetRenderDiagnostic(int feature, int enabled)
{
    switch (feature) {
    case 0:
        g_sceneRenderer.SetSkyEnabledForDiagnostics(enabled != 0);
        break;
    case 1:
        g_sceneRenderer.SetShadowsEnabledForDiagnostics(enabled != 0);
        break;
    case 2:
        g_particleRenderingEnabledForDiagnostics = (enabled != 0);
        break;
    default:
        std::fprintf(stderr, "INFERNUX_WEB_RENDER_DIAGNOSTIC_INVALID feature=%d\n", feature);
        break;
    }
}

extern "C" EMSCRIPTEN_KEEPALIVE void InfernuxWebViewportChanged(double safeLeft, double safeTop, double safeRight,
                                                                double safeBottom, int keyboardInsetKnown,
                                                                double keyboardInset)
{
    g_safeAreaLeft = std::max(0.0, safeLeft);
    g_safeAreaTop = std::max(0.0, safeTop);
    g_safeAreaRight = std::max(0.0, safeRight);
    g_safeAreaBottom = std::max(0.0, safeBottom);
    g_keyboardInsetKnown = keyboardInsetKnown != 0;
    g_keyboardInset = g_keyboardInsetKnown ? std::max(0.0, keyboardInset) : 0.0;
    g_viewportDirty = true;
}

extern "C" EMSCRIPTEN_KEEPALIVE void InfernuxWebPageLifecycle(int active)
{
    auto &input = infernux::InputManager::Instance();
    input.ProcessFocusEvent(active != 0);
    if (!active) {
        g_pointerPositions.clear();
        InfernuxWebEndTextInput();
        infernux::AudioEngine::Instance().PauseAll();
    } else if (g_runtimeActivated) {
        infernux::AudioEngine::Instance().ResumeAll();
    }
    QueueInput(active != 0 ? "page_show" : "page_hide", [active](PyObject *payload) {
        SetDictBool(payload, "active", active != 0);
    });
}

EM_BOOL OnResize(int, const EmscriptenUiEvent *, void *)
{
    g_viewportDirty = true;
    return EM_TRUE;
}

EM_BOOL OnFocus(int eventType, const EmscriptenFocusEvent *, void *)
{
    infernux::InputManager::Instance().ProcessFocusEvent(eventType == EMSCRIPTEN_EVENT_FOCUS);
    if (eventType != EMSCRIPTEN_EVENT_FOCUS) {
        g_pointerPositions.clear();
        InfernuxWebEndTextInput();
    }
    QueueInput(eventType == EMSCRIPTEN_EVENT_FOCUS ? "focus" : "blur", [eventType](PyObject *payload) {
        SetDictBool(payload, "focused", eventType == EMSCRIPTEN_EVENT_FOCUS);
    });
    return EM_FALSE;
}

EM_BOOL OnVisibility(int, const EmscriptenVisibilityChangeEvent *event, void *)
{
    if (event->hidden) {
        infernux::InputManager::Instance().ProcessFocusEvent(false);
        g_pointerPositions.clear();
        InfernuxWebEndTextInput();
        infernux::AudioEngine::Instance().PauseAll();
    } else if (g_runtimeActivated) {
        infernux::AudioEngine::Instance().ResumeAll();
    }
    QueueInput("visibility", [hidden = event->hidden, state = event->visibilityState](PyObject *payload) {
        SetDictBool(payload, "hidden", hidden != 0);
        SetDictInteger(payload, "state", state);
    });
    return EM_FALSE;
}

EM_BOOL OnKey(int eventType, const EmscriptenKeyboardEvent *event, void *)
{
    if (eventType == EMSCRIPTEN_EVENT_KEYDOWN && !event->repeat)
        InfernuxWebUserActivation();
    infernux::InputManager::Instance().ProcessKeyEvent(infernux::web::BrowserCodeToScancode(event->code),
                                                       eventType == EMSCRIPTEN_EVENT_KEYDOWN);
    QueueInput(eventType == EMSCRIPTEN_EVENT_KEYDOWN ? "key_down" : "key_up", [key = *event](PyObject *payload) {
        SetDictString(payload, "key", key.key);
        SetDictString(payload, "code", key.code);
        SetDictBool(payload, "repeat", key.repeat != 0);
        SetDictBool(payload, "ctrl", key.ctrlKey != 0);
        SetDictBool(payload, "shift", key.shiftKey != 0);
        SetDictBool(payload, "alt", key.altKey != 0);
        SetDictBool(payload, "meta", key.metaKey != 0);
    });
    return EM_TRUE;
}

extern "C" EMSCRIPTEN_KEEPALIVE int InfernuxWebGetKeyState(int scancode)
{
    return infernux::InputManager::Instance().GetKey(scancode) ? 1 : 0;
}

extern "C" EMSCRIPTEN_KEEPALIVE double InfernuxWebGetObjectPositionAxis(const char *name, int axis)
{
#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
    if (name == nullptr || axis < 0 || axis > 2)
        return std::numeric_limits<double>::quiet_NaN();

    auto readScene = [&](infernux::Scene *scene) -> double {
        if (scene == nullptr)
            return std::numeric_limits<double>::quiet_NaN();
        for (infernux::GameObject *object : scene->GetAllObjects()) {
            if (object == nullptr || object->GetName() != name)
                continue;
            const glm::vec3 position = object->GetTransform()->GetWorldPosition();
            return static_cast<double>(position[axis]);
        }
        return std::numeric_limits<double>::quiet_NaN();
    };

    auto &sceneManager = infernux::SceneManager::Instance();
    const double activeValue = readScene(sceneManager.GetActiveScene());
    if (!std::isnan(activeValue))
        return activeValue;
    return readScene(sceneManager.GetRuntimePersistentScene());
#else
    (void)name;
    (void)axis;
    return std::numeric_limits<double>::quiet_NaN();
#endif
}

extern "C" EMSCRIPTEN_KEEPALIVE double InfernuxWebGetRuntimeDiagnostic(int probe, int argument)
{
    if (probe == 15)
        return static_cast<double>(g_lastSampleCount);
    if (probe == 16)
        return static_cast<double>(g_lastSubmittedScreenFrame);
    if (g_runtimeDiagnostic == nullptr)
        return std::numeric_limits<double>::quiet_NaN();
    PyObject *result = PyObject_CallFunction(g_runtimeDiagnostic, "ii", probe, argument);
    if (result == nullptr) {
        PrintPythonError("runtime-diagnostic");
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double value = PyFloat_AsDouble(result);
    Py_DECREF(result);
    if (PyErr_Occurred()) {
        PrintPythonError("runtime-diagnostic-value");
        return std::numeric_limits<double>::quiet_NaN();
    }
    return value;
}

extern "C" EMSCRIPTEN_KEEPALIVE double InfernuxWebGetAcceptanceFrame()
{
#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
    return static_cast<double>(infernux::SceneManager::Instance().GetRuntimeFrameCount());
#else
    return 0.0;
#endif
}

extern "C" EMSCRIPTEN_KEEPALIVE int InfernuxWebGetAcceptancePaused()
{
    return g_acceptancePaused ? 1 : 0;
}

EM_BOOL OnWheel(int, const EmscriptenWheelEvent *event, void *)
{
    infernux::InputManager::Instance().ProcessScrollEvent(static_cast<float>(event->deltaX),
                                                          static_cast<float>(-event->deltaY));
    QueueInput("wheel", [dx = event->deltaX, dy = event->deltaY, mode = event->deltaMode](PyObject *payload) {
        SetDictNumber(payload, "delta_x", dx);
        SetDictNumber(payload, "delta_y", dy);
        SetDictInteger(payload, "delta_mode", mode);
    });
    return EM_TRUE;
}

extern "C" EMSCRIPTEN_KEEPALIVE void InfernuxWebPointerEvent(int eventKind, int pointerId, int pointerType,
                                                             double xPixels, double yPixels, double movementXPixels,
                                                             double movementYPixels, double pressure,
                                                             double contactWidthPixels, double contactHeightPixels,
                                                             int button, int buttons, int isPrimary)
{
    if (eventKind == 0)
        InfernuxWebUserActivation();
    auto &input = infernux::InputManager::Instance();
    const float normalizedX = static_cast<float>(xPixels / g_cssWidth);
    const float normalizedY = static_cast<float>(yPixels / g_cssHeight);
    const auto previous = g_pointerPositions.find(pointerId);
    const float deltaX = previous == g_pointerPositions.end() ? 0.0f : normalizedX - previous->second.first;
    const float deltaY = previous == g_pointerPositions.end() ? 0.0f : normalizedY - previous->second.second;
    const bool terminal = eventKind == 2 || eventKind == 3;

    if (pointerType == 0) {
        const double surfaceScaleX = static_cast<double>(g_width) / g_cssWidth;
        const double surfaceScaleY = static_cast<double>(g_height) / g_cssHeight;
        input.ProcessPointerMotionEvent(
            static_cast<float>(xPixels * surfaceScaleX), static_cast<float>(yPixels * surfaceScaleY),
            static_cast<float>(movementXPixels * surfaceScaleX), static_cast<float>(movementYPixels * surfaceScaleY));
        const int mappedButton = BrowserButtonToUnityButton(static_cast<unsigned short>(button));
        if (mappedButton >= 0 && (eventKind == 0 || terminal))
            input.ProcessPointerButtonEvent(mappedButton, eventKind == 0);
    } else {
        infernux::TouchPhase phase = infernux::TouchPhase::Moved;
        if (eventKind == 0)
            phase = infernux::TouchPhase::Began;
        else if (eventKind == 2)
            phase = infernux::TouchPhase::Ended;
        else if (eventKind == 3)
            phase = infernux::TouchPhase::Canceled;
        input.ProcessTouchEvent(static_cast<uint64_t>(pointerType), static_cast<uint64_t>(pointerId),
                                static_cast<uint64_t>(emscripten_get_now() * 1000000.0), 0, normalizedX, normalizedY,
                                deltaX, deltaY, static_cast<float>(std::clamp(pressure, 0.0, 1.0)), phase,
                                static_cast<float>(contactWidthPixels / g_cssWidth),
                                static_cast<float>(contactHeightPixels / g_cssHeight), isPrimary != 0);
        if (terminal) {
            const char *phaseName = eventKind == 3 ? "canceled" : "ended";
            std::printf("INFERNUX_WEB_TOUCH_END finger=%d phase=%s\n", pointerId, phaseName);
        }
    }

    if (terminal)
        g_pointerPositions.erase(pointerId);
    else
        g_pointerPositions[pointerId] = {normalizedX, normalizedY};

    static constexpr const char *eventNames[] = {"pointer_down", "pointer_move", "pointer_up", "pointer_cancel"};
    QueueInput(eventKind >= 0 && eventKind < 4 ? eventNames[eventKind] : "pointer_move", [=](PyObject *payload) {
        SetDictInteger(payload, "id", pointerId);
        SetDictInteger(payload, "pointer_type", pointerType);
        SetDictNumber(payload, "x", xPixels);
        SetDictNumber(payload, "y", yPixels);
        SetDictNumber(payload, "normalized_x", normalizedX);
        SetDictNumber(payload, "normalized_y", normalizedY);
        SetDictNumber(payload, "movement_x", movementXPixels);
        SetDictNumber(payload, "movement_y", movementYPixels);
        SetDictNumber(payload, "pressure", pressure);
        SetDictNumber(payload, "contact_width", contactWidthPixels);
        SetDictNumber(payload, "contact_height", contactHeightPixels);
        SetDictInteger(payload, "button", button);
        SetDictInteger(payload, "buttons", buttons);
        SetDictBool(payload, "primary", isPrimary != 0);
    });
}

void PollGamepads()
{
    if (emscripten_sample_gamepad_data() != EMSCRIPTEN_RESULT_SUCCESS)
        return;
    const int count = std::min(emscripten_get_num_gamepads(), static_cast<int>(g_gamepadTimestamps.size()));
    for (int index = 0; index < count; ++index) {
        EmscriptenGamepadEvent event{};
        if (emscripten_get_gamepad_status(index, &event) != EMSCRIPTEN_RESULT_SUCCESS || !event.connected)
            continue;
        if (event.timestamp == g_gamepadTimestamps[static_cast<size_t>(index)])
            continue;
        g_gamepadTimestamps[static_cast<size_t>(index)] = event.timestamp;

        PyObject *payload = PyDict_New();
        SetDictInteger(payload, "index", event.index);
        SetDictString(payload, "id", event.id);
        SetDictString(payload, "mapping", event.mapping);
        PyObject *axes = PyList_New(event.numAxes);
        for (int axis = 0; axis < event.numAxes; ++axis)
            PyList_SetItem(axes, axis, PyFloat_FromDouble(event.axis[axis]));
        PyObject *buttons = PyList_New(event.numButtons);
        for (int button = 0; button < event.numButtons; ++button) {
            PyObject *state = PyDict_New();
            SetDictNumber(state, "value", event.analogButton[button]);
            SetDictBool(state, "pressed", event.digitalButton[button] != 0);
            PyList_SetItem(buttons, button, state);
        }
        PyDict_SetItemString(payload, "axes", axes);
        PyDict_SetItemString(payload, "buttons", buttons);
        Py_DECREF(axes);
        Py_DECREF(buttons);
        DispatchInput("gamepad", payload);
        Py_DECREF(payload);
    }
}

infernux::rhi::PixelFormat ToRhiFormat(wgpu::TextureFormat format)
{
    switch (format) {
    case wgpu::TextureFormat::RGBA8Unorm:
        return infernux::rhi::PixelFormat::RGBA8UNorm;
    case wgpu::TextureFormat::RGBA8UnormSrgb:
        return infernux::rhi::PixelFormat::RGBA8Srgb;
    case wgpu::TextureFormat::BGRA8Unorm:
        return infernux::rhi::PixelFormat::BGRA8UNorm;
    case wgpu::TextureFormat::BGRA8UnormSrgb:
        return infernux::rhi::PixelFormat::BGRA8Srgb;
    default:
        return infernux::rhi::PixelFormat::Undefined;
    }
}

bool CreateRhiServices()
{
    if (ToRhiFormat(g_surfaceFormat) == infernux::rhi::PixelFormat::Undefined)
        return false;

    g_rhi = std::make_unique<infernux::web::WebGpuRhiDevice>(g_device, g_device.GetQueue(),
                                                             g_webGpuStorageBufferLimit);
    g_computeServices = std::make_shared<infernux::rhi::ComputeHostServices>();
    g_computeServices->alive = true;
    g_computeQueue = std::make_unique<infernux::web::WebGpuComputeQueue>(*g_rhi);
    g_computeHost = std::make_unique<infernux::rhi::ComputeHost>(*g_rhi, *g_computeQueue, g_computeServices);
    InfernuxWebSetComputeHost(g_computeHost.get());

    // The Web Player now boots the same rhi::Backend contract as the desktop
    // backend. Until the host moves its frame loop onto the neutral host, a
    // failure here is reported but does not stop the existing Web path.
    g_backend = infernux::rhi::CreateBackend();
    infernux::rhi::BackendInit backendInit;
    backendInit.nativeDevice = g_rhi.get();
    backendInit.nativeSurface = &g_surface;
    backendInit.presentationWidth = g_width;
    backendInit.presentationHeight = g_height;
    backendInit.presentationFormat = ToRhiFormat(g_surfaceFormat);
    backendInit.framesInFlight = 2;
    if (!g_backend || !g_backend->Initialize(backendInit))
        std::fprintf(stderr, "INFERNUX_WEB_BACKEND_UNAVAILABLE\n");
    InfernuxWebSetFrameWork(&g_frameWork);
    auto &sceneManager = infernux::SceneManager::Instance();
    sceneManager.EnsureAuthoringWorld();
    sceneManager.BindRuntimeFrameWork(g_frameWork);
    auto &physics = infernux::PhysicsWorld::Instance();
    physics.BindGpuServices(std::make_unique<infernux::rhi::ComputeHost>(*g_computeHost), &g_frameWork);
    physics.Initialize();
    std::printf("INFERNUX_WEB_PHYSICS_READY\n");
    return true;
}

extern "C" EMSCRIPTEN_KEEPALIVE void InfernuxWebTextInput(const char *text)
{
    infernux::InputManager::Instance().ProcessTextInputEvent(text != nullptr ? text : "");
    QueueInput("text_input", [value = std::string(text ? text : "")](PyObject *payload) {
        SetDictString(payload, "text", value.c_str());
    });
}

bool InitializePython()
{
    if (!VerifyPreloadedRuntime())
        return false;
#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
    if (!infernux::JobSystem::IsAvailable())
        infernux::JobSystem::InitializeInline();
#endif
    if (InfernuxRegisterNumPyBuiltins() != 0) {
        std::fprintf(stderr, "INFERNUX_WEB_NUMPY_REGISTRATION_FAILED\n");
        return false;
    }
    if (PyImport_AppendInittab("_InfernuxWebHost", &PyInit__InfernuxWebHost) == -1) {
        std::fprintf(stderr, "INFERNUX_WEB_HOST_MODULE_REGISTRATION_FAILED\n");
        return false;
    }
#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
    if (PyImport_AppendInittab("_Infernux", &PyInit__Infernux) == -1) {
        std::fprintf(stderr, "INFERNUX_WEB_NATIVE_MODULE_REGISTRATION_FAILED\n");
        return false;
    }
#endif
    Py_Initialize();
    if (!Py_IsInitialized())
        return false;
#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
    if (PyRun_SimpleString("import _Infernux\n"
                           "assert _Infernux.__runtime_profile__ == 'web-player'\n"
                           "print('INFERNUX_WEB_NATIVE_MODULE_READY profile=web-player')") != 0) {
        PrintPythonError("native-module");
        return false;
    }
#endif
    if (PyRun_SimpleString("exec(open('/infernux/bootstrap.py', encoding='utf-8').read(), globals())") != 0) {
        PrintPythonError("bootstrap");
        return false;
    }
    PyObject *mainModule = PyImport_AddModule("__main__");
#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
    PyObject *configurePhysics = PyObject_GetAttrString(mainModule, "infernux_web_configure_physics");
    if (configurePhysics == nullptr || !PyCallable_Check(configurePhysics)) {
        Py_XDECREF(configurePhysics);
        PrintPythonError("physics-configuration-contract");
        return false;
    }
    PyObject *physicsConfiguration = PyObject_CallNoArgs(configurePhysics);
    Py_DECREF(configurePhysics);
    if (physicsConfiguration == nullptr) {
        PrintPythonError("physics-configuration");
        return false;
    }
    const int physicsConfigured = PyObject_IsTrue(physicsConfiguration);
    Py_DECREF(physicsConfiguration);
    if (physicsConfigured != 1) {
        std::fprintf(stderr, "INFERNUX_WEB_PHYSICS_CONFIGURATION_FAILED\n");
        return false;
    }
#endif
    g_tick = PyObject_GetAttrString(mainModule, "infernux_web_tick");
    g_input = PyObject_GetAttrString(mainModule, "infernux_web_input");
    g_activate = PyObject_GetAttrString(mainModule, "infernux_web_activate");
    g_runtimeDiagnostic = PyObject_GetAttrString(mainModule, "infernux_web_runtime_diagnostic");
    return g_tick != nullptr && PyCallable_Check(g_tick) && g_input != nullptr && PyCallable_Check(g_input) &&
           g_activate != nullptr && PyCallable_Check(g_activate) && g_runtimeDiagnostic != nullptr &&
           PyCallable_Check(g_runtimeDiagnostic);
}

void SubmitRayTexturePages()
{
    if (!g_worldRayMaterials)
        return;
    const auto batch = g_worldRayMaterials->PreparePageBatch();
    if (!batch)
        return;
    try {
        const auto recordPages = [&](const infernux::rhi::CommandEncoder &rhiEncoder) {
            for (const auto &slice : batch->Slices()) {
                auto raster = slice.draw->Raster();
                raster.colors[0].load = slice.FirstStripe() ? infernux::rhi::AttachmentLoad::Clear
                                                            : infernux::rhi::AttachmentLoad::Load;
                bool recorded = false;
                rhiEncoder.RasterPass(
                    raster, "RayTexturePageStripe", [&](const infernux::rhi::GraphicsCommandEncoder &commands) {
                        commands.SetViewport(0.0f, 0.0f, static_cast<float>(raster.width),
                                             static_cast<float>(raster.height));
                        commands.SetScissor(0, static_cast<int32_t>(slice.y), raster.width, slice.rowCount);
                        recorded = slice.draw->Record(commands);
                    });
                if (!recorded)
                    throw std::runtime_error("Could not record a Web ray texture page stripe");
            }
            batch->MarkRecorded();
        };

        infernux::rhi::SubmissionTicket ticket;
        if (g_backend) {
            ticket = g_backend->SubmitGraphics(recordPages, batch, batch->Receipt());
        } else {
            infernux::web::WebGpuCommandEncoderContext recording;
            ticket = g_computeQueue->SubmitGraphics(
                [&] {
                    recordPages(g_rhi->MakeCommandEncoder(recording));
                    return recording.Finish();
                },
                batch, batch->Receipt());
        }
        if (ticket.IsValid() && g_worldRayMaterials->AcceptPageBatch(*batch))
            return;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "Web ray material texture submission failed: %s\n", error.what());
    }
    g_worldRayMaterials->FailPageBatch();
}

void ServiceFrameWork(bool frameSlotAvailable)
{
#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
    (void)g_frameWork.AdvanceLate([frameSlotAvailable] {
        if (!frameSlotAvailable)
            return infernux::FrameGpuAvailability::ForegroundDeferred;
        g_computeQueue->Collect();
        return g_computeQueue->GetPendingSubmissionCount() ? infernux::FrameGpuAvailability::BackgroundPending
                                                           : infernux::FrameGpuAvailability::Ready;
    });
#endif
}

std::shared_ptr<const infernux::rhi::RenderTextureGeneration> ScreenComposition()
{
    infernux::rhi::RenderTextureDesc desc;
    desc.width = g_width;
    desc.height = g_height;
    desc.colorFormat = ToRhiFormat(g_surfaceFormat);
    if (!g_screenComposition)
        g_screenComposition = std::make_unique<infernux::rhi::RenderTexture>(*g_rhi, "screen/composition", desc);
    else if (g_screenComposition->Reconfigure(desc))
        g_pendingScreenImage.reset();
    return g_screenComposition->Acquire();
}

void PresentScreen()
{
    if (!g_pendingScreenImage)
        return;
    const auto image = g_screenComposition->Acquire();
    if (image->width != g_width || image->height != g_height)
        return;

    wgpu::SurfaceTexture surface;
    g_surface.GetCurrentTexture(&surface);
    if (!surface.texture)
        return;
    const auto ticket = g_computeQueue->SubmitGraphics(
        [&] {
            wgpu::TexelCopyTextureInfo input;
            input.texture = g_rhi->GetNativeTexture(image->color->GetTexture());
            wgpu::TexelCopyTextureInfo output;
            output.texture = surface.texture;
            const wgpu::Extent3D size{image->width, image->height, 1};
            auto encoder = g_device.CreateCommandEncoder();
            encoder.CopyTextureToTexture(&input, &output, &size);
            return encoder.Finish();
        },
        image->color);
    const auto sample = *g_pendingScreenImage;
    g_pendingScreenImage.reset();
    if (sample.runtimeReady && !g_firstGamePresentation.IsValid())
        g_firstGamePresentation = ticket;
    InfernuxWebPublishCaptureFrame(sample.gameRendered, sample.sequence, g_rhi->GetDeviceId());
}

void Frame(bool synchronizeScreen)
{
    if (g_viewportDirty) {
        g_viewportDirty = false;
        ResizeCanvas();
    }
    const double frameTimeMilliseconds = emscripten_get_now();
    const double wallDeltaSeconds =
        g_lastFrameTimeMilliseconds > 0.0 ? (frameTimeMilliseconds - g_lastFrameTimeMilliseconds) / 1000.0 : 0.0;
    g_lastFrameTimeMilliseconds = frameTimeMilliseconds;
    const bool acceptanceClockEnabled = g_acceptancePauseAfterFrame > 0;
    const double deltaSeconds =
        acceptanceClockEnabled ? (g_acceptancePaused ? 0.0 : g_acceptanceFixedDeltaSeconds) : wallDeltaSeconds;
    const auto capacity = std::clamp(infernux::EngineConfig::Get().maxFramesInFlight, 1u,
                                     infernux::EngineConfig::kFrameSlotCapacity);
    auto &frameTicket = g_foregroundFrames[g_shaderFrameIndex % capacity];
    const bool hasFrameSlot = !frameTicket.IsValid() || g_computeQueue->IsComplete(frameTicket);
    const bool acceptLogic = !g_acceptancePaused && (!acceptanceClockEnabled || hasFrameSlot);
    if (!acceptanceClockEnabled || hasFrameSlot)
        g_pendingShaderDeltaSeconds += float(deltaSeconds);
#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
    auto &registry = infernux::AssetRegistry::Instance();
    if (registry.IsInitialized())
        registry.PollTextureReads();
    if (infernux::JobSystem::IsAvailable())
        infernux::JobSystem::Get().RunPendingJobs(64);
#endif
    PollGamepads();
    if (g_tick != nullptr && !g_runtimeFrameFailed && acceptLogic) {
        const bool gameReady = g_startupGameEmpty ||
            (g_startupGameRender.IsValid() && g_computeQueue->IsComplete(g_startupGameRender));
        PyObject *result = PyObject_CallFunction(g_tick, "di", deltaSeconds, int(gameReady));
        if (result == nullptr) {
            PrintPythonError("frame");
            g_runtimeFrameFailed = true;
        } else {
            if (result == Py_None) {
                Py_DECREF(result);
                InfernuxWebEndTextInput();
                infernux::AudioEngine::Instance().Shutdown();
                InfernuxWebStopRuntime();
                return;
            }
            const int splashActive = PyObject_IsTrue(result);
            if (splashActive < 0) {
                PrintPythonError("frame-result");
                g_runtimeFrameFailed = true;
            } else {
                g_splashActive = splashActive == 1;
                g_splashCommands = g_splashActive ? g_screenUIRenderer.RecordCommands()
                                                 : infernux::RhiScreenUIRenderer::Commands{};
            }
            Py_DECREF(result);
        }
    }
#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
    if (g_pendingWorldFrame) {
        // A view held for its ray resources already has a render consumer.
        // Advance its producers within the same allowance before simulation spends it.
        const auto gpuAvailability = [hasFrameSlot] {
            return hasFrameSlot ? infernux::FrameGpuAvailability::Ready
                                : infernux::FrameGpuAvailability::ForegroundDeferred;
        };
        if (g_worldRayGeometry)
            (void)g_frameWork.AdvanceDependency(g_worldRayGeometry->PreparationSource(), gpuAvailability);
        if (g_worldRayMaterials)
            (void)g_frameWork.AdvanceDependency(g_worldRayMaterials->PreparationSource(), gpuAvailability);
    }
    // Idle sources sleep after observation. The Python scene transaction
    // above may have enqueued new work since the previous opportunity.
    g_frameWork.Wake(g_assetLoadSource);
    g_frameWork.AdvanceEarly();
    if (!g_runtimeFrameFailed && acceptLogic) {
        auto &sceneManager = infernux::SceneManager::Instance();
        const float delta = static_cast<float>(deltaSeconds);
        if (sceneManager.GetPrimaryRuntimeWorld() &&
            (!acceptanceClockEnabled || CanAdmitAcceptanceFrame(sceneManager.CurrentWorld())))
            sceneManager.ServiceRuntimeFrames(g_frameWork, delta, acceptanceClockEnabled);
    }
#endif
    g_lastForegroundSubmitted = hasFrameSlot && [&] {
        const bool screenDue = !synchronizeScreen || g_screenFrameDue;
        g_screenFrameDue = false;
        auto &manager = infernux::SceneManager::Instance();
        auto &bridge = infernux::SceneRenderBridge::Instance();
        std::optional<StepScreenSubmission> step;
        const auto *primary = manager.GetPrimaryRuntimeWorld();
        std::shared_ptr<const infernux::RenderWorldPublication> worldFrame;
        if (primary && !g_webGpuValidationFailed) {
            worldFrame = bridge.AcquireLatestDisplayPublication(primary->id);
            if (!g_stepScreen && primary->simulation.stepFrameOpen && !primary->simulation.pausedStepPending) {
                auto completed = bridge.AcquireLatestRuntimePublication(primary->id);
                const auto &simulation = primary->simulation;
                if (completed && completed->world->SimulationEpoch() == simulation.simulationEpoch &&
                    completed->world->CompletedWorldFrame() == simulation.frameTime.frameCount) {
                    worldFrame = std::move(completed);
                    step = StepScreenSubmission{primary->id, simulation.simulationEpoch, simulation.frameTime.frameCount};
                }
            }
            if (!step && worldFrame && g_pendingWorldFrame &&
                g_pendingWorldFrame->world->WorldId() == worldFrame->world->WorldId() &&
                g_pendingWorldFrame->world->SimulationEpoch() == worldFrame->world->SimulationEpoch())
                worldFrame = g_pendingWorldFrame;
        }
        static const std::vector<infernux::RenderViewData> noViews;
        const auto &views = worldFrame ? worldFrame->world->Views() : noViews;
        const bool particleWork = primary && g_particleRuntimeReady && g_particleRuntime.HasPendingGpuWork();
        if (!screenDue && !step && !particleWork && std::none_of(views.begin(), views.end(), [](const auto &view) {
                return static_cast<bool>(view.outputGeneration);
            }))
            return false;

        const float shaderDelta = g_pendingShaderDeltaSeconds;
        g_pendingShaderDeltaSeconds = 0.0f;
        g_shaderTimeSeconds += shaderDelta;
        const auto shaderFrame =
            infernux::BuildEngineFrameGlobals(g_shaderTimeSeconds, shaderDelta, shaderDelta, g_shaderFrameIndex++);
        g_screenUIRenderer.StageFrame(shaderFrame, g_width, g_height);
        g_sceneRenderer.StageFrame(shaderFrame);

        infernux::web::WebGpuCommandEncoderContext recording;
        if (particleWork) {
            // Recording simulation also publishes which outputs are visible this frame.
            if (!g_particleRuntime.RecordSimulation(g_rhi->MakeCommandEncoder(recording)))
                throw std::runtime_error(g_particleRuntime.LastError());
        }

        struct CapturedCamera
        {
            std::shared_ptr<const infernux::RenderViewPlan> plan;
            CameraGraph *state;
            infernux::raytracing::RayWorldGeometryBinding worldRayGeometry;
            std::shared_ptr<const infernux::raytracing::RayWorldMaterialPublication> worldRayMaterials;
        };
        std::vector<CapturedCamera> captured;
        std::vector<infernux::RenderViewAccess> accesses;
        struct ScreenStack
        {
            infernux::rhi::SampleCount samples;
            infernux::GameScreenColorContract color;
            infernux::GameScreenColorIssue issue = infernux::GameScreenColorIssue::None;
        };
        std::unordered_map<uint64_t, ScreenStack> screenStacks;
        captured.reserve(views.size());
        accesses.reserve(views.size());
        bool selectedScreen = false;
        bool waitingForWorldRays = false;
        size_t requiredStepViews = 0;
        g_mainCameraViews.clear();
        for (const auto &cameraView : views) {
            const auto &plan = worldFrame->plans.at(cameraView.cameraId);
            if (plan->state != infernux::RenderViewPlanState::Submitted)
                continue;
            const auto output = cameraView.outputGeneration;
            if (cameraView.isMainCamera)
                g_mainCameraViews.insert_or_assign(plan->world->WorldId(), cameraView.cameraId);
            else if (!output)
                g_mainCameraViews.try_emplace(plan->world->WorldId(), cameraView.cameraId);
            if (!output && !screenDue && !step) {
                const auto existing = g_cameraGraphs.find(cameraView.cameraId);
                if (existing != g_cameraGraphs.end())
                    existing->second.lastFrame = g_shaderFrameIndex;
                continue;
            }
            if (!plan->graph)
                throw std::runtime_error("Render pipeline submitted a view without its graph");
            auto &state = g_cameraGraphs[plan->view->cameraId];
            state.worldId = plan->world->WorldId();
            state.lastFrame = g_shaderFrameIndex;
            if (!state.graph) {
                state.graph = std::make_unique<infernux::RhiRenderGraph>(
                    *g_rhi, g_fullscreenHost, g_depthResolvePrograms, g_computeHost.get(), g_fullscreenPipelines);
            }
            if (!state.particleView) {
                state.particleView = std::make_unique<infernux::particle::RhiParticleViewExecutor>(
                    *g_rhi, g_particleDrawRegistry, &g_particleRuntime);
            }
            const uint64_t playEpoch = cameraView.simulationEpoch;
            selectedScreen |= !cameraView.outputGeneration;
            if (step && !cameraView.outputGeneration)
                ++requiredStepViews;
            const auto outputRevision = output ? output->revision : 0;
            if (state.source != plan->graph || state.outputRevision != outputRevision) {
                const bool sameSourceTopology = state.source && state.description && state.outputRevision == outputRevision &&
                                                infernux::RenderGraphTopologyEquals(*state.source, *plan->graph);
                state.source = plan->graph;
                state.outputRevision = outputRevision;
                const auto colorFormat = output ? output->description.colorFormat : infernux::rhi::PixelFormat::RGBA16SFloat;
                const auto samples = output ? output->description.samples
                                            : static_cast<infernux::rhi::SampleCount>(std::max(1, plan->graph->msaaSamples));
                state.description = std::make_shared<infernux::RenderGraphDescription>(infernux::NormalizeRenderGraphForOutput(
                    *plan->graph, static_cast<bool>(output), samples, colorFormat,
                    [](const auto &name) { return g_fullscreenPipelines->AcquireProgram(name); }));
                if (!sameSourceTopology) {
                    const auto &buffers = state.description->buffers;
                    state.requiresWorldRayGeometry = std::any_of(buffers.begin(), buffers.end(), [](const auto &buffer) {
                        return buffer.frameBuffer == infernux::GraphFrameBuffer::WorldRayGeometry ||
                               buffer.frameBuffer == infernux::GraphFrameBuffer::WorldRayMeshes;
                    });
                    if (!state.requiresWorldRayGeometry)
                        state.rayPublication.reset();
                }
                auto rayMaterialCode = infernux::ResolveGraphRayLitProgram(*state.description);
                if (state.rayMaterialCode != rayMaterialCode) {
                    state.rayMaterialCode = std::move(rayMaterialCode);
                    state.rayMaterialRequest.reset();
                }
            }
            g_lastSampleCount = state.description->msaaSamples > 0 ? uint32_t(state.description->msaaSamples) : 1;
            infernux::rhi::RenderViewContext graphView;
            graphView.id = cameraView.cameraId;
            graphView.device = g_rhi->GetDeviceId();
            graphView.width = cameraView.pixelWidth;
            graphView.height = cameraView.pixelHeight;
            graphView.colorFormat = output ? output->description.colorFormat : infernux::rhi::PixelFormat::RGBA16SFloat;
            graphView.depthFormat = output ? output->description.depthFormat : infernux::rhi::PixelFormat::D32SFloat;
            graphView.samples = static_cast<infernux::rhi::SampleCount>(g_lastSampleCount);
            graphView.revision = outputRevision;
            auto destination = output;
            if (!destination) {
                const auto world = plan->world->WorldId();
                const auto [entry, first] = screenStacks.try_emplace(world, ScreenStack{graphView.samples, {}});
                auto &stack = entry->second;
                if (!first && stack.samples != graphView.samples)
                    throw std::invalid_argument("Cameras sharing one screen must use the same sample count");
                stack.color.Append(state.description->outputDisplayEncoded,
                                   infernux::PreservesCameraScreenColor(cameraView.rect, cameraView.clearFlags));
                auto &screen = g_screenTargets[world];
                infernux::rhi::RenderTextureDesc description;
                description.width = cameraView.outputWidth;
                description.height = cameraView.outputHeight;
                description.colorFormat = graphView.colorFormat;
                description.depthFormat = graphView.depthFormat;
                description.samples = graphView.samples;
                description.sampledDepth = true;
                if (!screen.target || screen.epoch != playEpoch) {
                    screen.target = std::make_shared<infernux::rhi::RenderTexture>(
                        *g_rhi, "screen/" + std::to_string(world), description);
                    screen.displayEncoded.reset();
                    screen.epoch = playEpoch;
                } else if (screen.target->Reconfigure(description)) {
                    screen.displayEncoded.reset();
                }
                destination = screen.target->Acquire();
            }
            std::unordered_map<std::string, infernux::RhiRenderGraph::Texture> textureAssets;
            bool texturesReady = true;
            for (const auto &texture : state.description->textures) {
                if (texture.role != infernux::GraphTextureRole::Asset)
                    continue;
                auto asset = g_sceneRenderer.ResolveGraphTextureAsset(texture.assetGuid);
                texturesReady &= static_cast<bool>(asset);
                textureAssets.emplace(texture.name, std::move(asset));
            }
            infernux::raytracing::RayWorldGeometryBinding rays;
            if (texturesReady && state.requiresWorldRayGeometry) {
                if (!g_worldRayGeometry)
                    g_worldRayGeometry = std::make_unique<infernux::raytracing::RayWorldGeometry>(
                        g_frameWork, *g_rhi, *g_computeQueue);
                rays = g_worldRayGeometry->Acquire(plan->world, state.rayPublication);
            }
            infernux::raytracing::RayWorldMaterialBinding materials;
            if (texturesReady && state.rayMaterialCode) {
                using namespace infernux::raytracing;
                if (!g_worldRayMaterials) {
                    constexpr uint64_t atlasByteBudget = 64ULL * 1024 * 1024;
                    g_worldRayMaterials = std::make_unique<RayWorldMaterials>(
                        g_frameWork, *g_rhi,
                        // WebSceneTextures owns the pending load and keeps its uploaded image resident.
                        [](const auto &material, const auto *parameters, auto name,
                           const std::shared_ptr<RaySourceTextureLease> &) {
                            return g_sceneRenderer.ResolveRayLitTexture(material, parameters, name);
                        },
                        [](RayTexturePageClass pageClass) {
                            auto image = g_rhi->UploadTexture(RayPlaceholderTextureUpload(pageClass));
                            if (!image)
                                throw std::runtime_error("Could not upload a Web ray material placeholder page");
                            const auto *id =
                                pageClass == RayTexturePageClass::Color ? "ray/empty-color" : "ray/empty-data";
                            return std::make_shared<const infernux::rhi::TextureGpuView>(id, 1, std::move(image));
                        },
                        atlasByteBudget);
                }
                const auto *database = infernux::AssetRegistry::Instance().GetAssetDatabase();
                materials = g_worldRayMaterials->Acquire(plan->world, state.rayMaterialCode,
                                                         database ? database->GetQueryGeneration() : 0,
                                                         state.rayMaterialRequest);
            }
            waitingForWorldRays |= rays.pending || materials.pending;
            if (!texturesReady) {
                infernux::RenderViewAccess access;
                access.viewId = graphView.id;
                access.screenOutputId = output ? 0 : cameraView.worldId;
                access.admitted = false;
                access.writes.push_back(destination->color.get());
                if (destination->multisampleColor)
                    access.writes.push_back(destination->multisampleColor.get());
                if (destination->depth)
                    access.writes.push_back(destination->depth.get());
                for (const auto &texture : state.description->textures) {
                    if (!texture.renderTextureGeneration ||
                        !std::any_of(state.description->passes.begin(), state.description->passes.end(),
                                     [&](const auto &pass) { return pass.WritesTexture(texture.name); }))
                        continue;
                    access.writes.push_back(
                        infernux::ResolveGraphTextureAttachment(*texture.renderTextureGeneration, texture.attachment));
                }
                accesses.push_back(std::move(access));
                captured.push_back({plan, &state, {}, {}});
                continue;
            }
            const bool sampleParticleDepth =
                g_particleRuntimeReady && g_particleRenderingEnabledForDiagnostics &&
                std::any_of(state.description->passes.begin(), state.description->passes.end(), [&](const auto &pass) {
                    const auto *command = pass.PrimaryCommand();
                    return command && command->type == infernux::GraphCommandType::DrawRenderers &&
                           g_particleRuntime.RequiresSceneDepth(cameraView.cullingMask, command->queueMin,
                                                                command->queueMax);
                });
            const bool rebuilt = state.graph->Apply(
                state.description, graphView,
                [&](const auto &texture) {
                    const auto found = textureAssets.find(texture.name);
                    return found == textureAssets.end() ? infernux::RhiRenderGraph::Texture{} : found->second;
                },
                infernux::ResolveGraphCameraClear(*state.description, cameraView.clearFlags,
                                                  inx::color::SrgbToLinear(cameraView.backgroundColor)),
                destination, cameraView.rect, sampleParticleDepth,
                g_sceneRenderer.CollectMaterialTextureReads(*plan, *state.description),
                g_particleRuntimeReady && g_particleRenderingEnabledForDiagnostics
                    ? state.particleView->PrepareGraphWork() : nullptr);
            if (rebuilt && state.viewGlobals.IsValid())
                g_particleRuntime.ReleaseView(state.viewGlobals);
            state.graph->UpdateParameters(plan->parameters);
            accesses.push_back(state.graph->GetResourceAccess());
            accesses.back().admitted &= g_sceneRenderer.Prepare(*plan, *state.graph);
            accesses.back().admitted &= g_screenUIRenderer.PrepareViewPipelines(*plan, *state.graph);
            if (g_particleRuntimeReady && g_particleRenderingEnabledForDiagnostics)
                accesses.back().admitted &=
                    state.particleView->PreparePipelines(*state.graph, cameraView, g_sceneRenderer.ViewLayout());
            accesses.back().admitted &= !rays.pending && (!state.rayMaterialCode || bool(materials.value));
            accesses.back().screenOutputId = output ? 0 : cameraView.worldId;
            captured.push_back({plan, &state, std::move(rays), std::move(materials.value)});
        }
        if (waitingForWorldRays || screenDue || step)
            g_pendingWorldFrame = waitingForWorldRays ? worldFrame : nullptr;
        using infernux::GameScreenColorIssue;
        for (auto &[world, stack] : screenStacks) {
            auto &screen = g_screenTargets.at(world);
            stack.issue = stack.color.Check(screen.displayEncoded);
            if (stack.issue != GameScreenColorIssue::None) {
                if (stack.issue != screen.colorIssue)
                    std::fprintf(stderr, "INFERNUX_WEB_SCREEN_COLOR_REJECTED %s\n",
                                 infernux::GameScreenColorMessage(stack.issue));
            }
            screen.colorIssue = stack.issue;
        }
        for (size_t index = 0; index < captured.size(); ++index) {
            const auto &plan = captured[index].plan;
            if (plan->view->outputGeneration)
                continue;
            const auto &stack = screenStacks.at(plan->world->WorldId());
            if (stack.issue == GameScreenColorIssue::None) {
                const auto &copy = PrepareScreenCopy(captured[index].state->description->outputDisplayEncoded,
                                                     ToRhiFormat(g_surfaceFormat));
                accesses[index].admitted &= copy.pipeline->TryPublish();
            } else {
                accesses[index].admitted = false;
            }
        }
        infernux::RenderViewSchedule schedule;
        try {
            schedule = infernux::RenderViewSchedule::Build(accesses);
            g_viewScheduleError.clear();
        } catch (const std::invalid_argument &error) {
            if (g_viewScheduleError != error.what()) {
                g_viewScheduleError = error.what();
                std::fprintf(stderr, "INFERNUX_WEB_VIEW_SCHEDULE_REJECTED %s\n", g_viewScheduleError.c_str());
            }
        }
        const bool scheduleRejected = !g_viewScheduleError.empty();
        if (step && (!selectedScreen || scheduleRejected ||
                     screenStacks.at(step->world).issue != GameScreenColorIssue::None))
            FinishScreenStep(*step);

        const auto composition = ScreenComposition();
        const auto compositionView = composition->color->GetView();
        const auto composite = [&](const infernux::rhi::CommandEncoder &rhiEncoder,
                                   const infernux::rhi::TextureResource &color,
                                   const infernux::FullscreenViewResources &resources, const glm::uvec4 &rect,
                                   bool displayEncoded, bool clear) {
            const auto &copy = *g_screenCopies[displayEncoded];
            infernux::rhi::RasterPassDescription raster{};
            raster.width = g_width;
            raster.height = g_height;
            raster.colorCount = 1;
            raster.colors[0].view = compositionView;
            raster.colors[0].load =
                clear ? infernux::rhi::AttachmentLoad::Clear : infernux::rhi::AttachmentLoad::Load;
            raster.colors[0].store = infernux::rhi::AttachmentStore::Store;
            infernux::FullscreenResourceInput input;
            input.view = color.GetView();
            input.format = color.GetFormat();
            input.sampler = color.GetSampler();
            rhiEncoder.RasterPass(
                raster, "ScreenComposite", [&](infernux::rhi::GraphicsCommandEncoder commands) {
                    commands.SetViewport(static_cast<float>(rect.x), static_cast<float>(rect.y),
                                         static_cast<float>(rect.z), static_cast<float>(rect.w));
                    commands.SetScissor(static_cast<int32_t>(rect.x), static_cast<int32_t>(rect.y), rect.z, rect.w);
                    g_presentRenderer.DrawProgram(commands, copy.pipeline->Entry(), &input, copy.parameters, nullptr,
                                                  resources);
                });
        };
        bool rendered = false;
        bool submitted = false;
        infernux::rhi::SubmissionTicket lastScreenSubmission;
        g_presentRenderer.ResetPool();
        for (auto *input : schedule.cyclicInputs)
            input->MarkResultCycle();
        for (const auto index : schedule.order) {
            const auto &capture = captured[index];
            const auto &plan = capture.plan;
            auto &state = *capture.state;
            const auto &cameraView = *plan->view;
            const auto output = cameraView.outputGeneration;
            g_lastSampleCount = state.description->msaaSamples > 0 ? uint32_t(state.description->msaaSamples) : 1;
            if (capture.worldRayMaterials)
                state.graph->UpdateRayHistory(*plan->world, capture.worldRayGeometry, capture.worldRayMaterials);
            g_sceneRenderer.BeginRecording(*plan, *state.graph);
            const auto resources = g_sceneRenderer.FullscreenView();
            state.viewGlobals = resources.globals.buffer;
            state.graph->PrepareWorkReads(g_sceneRenderer.CaptureGraphWorkViewBuffers(), capture.worldRayGeometry,
                                          capture.worldRayMaterials);
            infernux::rhi::RenderTextureInitializations initializations;
            state.graph->CollectRenderTextureInitializations(initializations);
            const auto record = [&] {
                const auto rhiEncoder = g_rhi->MakeCommandEncoder(recording);
                infernux::rhi::RecordRenderTextureInitializations(rhiEncoder, initializations);
                const auto particleFrame = g_particleRuntimeReady && g_particleRenderingEnabledForDiagnostics
                    ? state.particleView->GraphFrame(cameraView) : std::nullopt;
                const auto forwardPlus = g_sceneRenderer.ForwardPlusWork();
                state.graph->Record(
                    rhiEncoder, resources, capture.worldRayGeometry, capture.worldRayMaterials.get(),
                    [&](const infernux::rhi::GraphicsCommandEncoder &commands, const auto &command, const auto &raster,
                        const auto &target, const auto *particleDepth, const auto *sunShadowMask) {
                        using Type = infernux::GraphCommandType;
                        switch (command.type) {
                        case Type::DrawRenderers:
                            g_sceneRenderer.Record(commands, command, sunShadowMask);
                            if (g_particleRuntimeReady && g_particleRenderingEnabledForDiagnostics &&
                                !command.rendererSelection && !command.overrideMaterialValue)
                                (void)state.particleView->RecordDraw(
                                    commands, cameraView, g_sceneRenderer.ParticleView(sunShadowMask), target,
                                    command.queueMin, command.queueMax, g_sceneRenderer.HasPreviousViewSample(),
                                    particleDepth ? particleDepth->GetView() : infernux::rhi::TextureViewHandle{},
                                    particleDepth && infernux::rhi::IsDepthFormat(particleDepth->GetFormat()));
                            break;
                        case Type::DrawSkybox:
                            g_sceneRenderer.Record(commands, command, sunShadowMask);
                            break;
                        case Type::DrawShadowCasters:
                            g_sceneRenderer.Record(commands, command, sunShadowMask);
                            if (g_particleRuntimeReady && g_particleRenderingEnabledForDiagnostics)
                                (void)state.particleView->RecordDraw(
                                    commands, cameraView, g_sceneRenderer.ParticleView(sunShadowMask), target,
                                    command.queueMin, command.queueMax, true);
                            break;
                        case Type::DrawWorldUI:
                            (void)g_screenUIRenderer.RenderWorld(plan->worldUI, commands, cameraView, raster.width,
                                                                raster.height, target, command.worldUILayerMask);
                            break;
                        case Type::DrawScreenUI:
                            (void)g_screenUIRenderer.Render(plan->ui, commands, command.screenUIList, raster.width,
                                                            raster.height, target);
                            break;
                        default:
                            throw std::invalid_argument("Unexpected non-raster command in a render pass");
                        }
                    }, &forwardPlus, g_sceneRenderer.VisibilityWork(), particleFrame ? &*particleFrame : nullptr);
                if (!output) {
                    composite(rhiEncoder, *state.graph->Output(), resources,
                              infernux::RasterViewportRect(cameraView.rect, g_width, g_height),
                              state.description->outputDisplayEncoded, !rendered);
                    rendered = true;
                }
                return recording.Finish();
            };
            auto publication = state.graph->PreparePublication(g_graphServices.interests,
                                                               [] { return g_sceneRenderer.CaptureViewSample(); });
            auto storage = std::make_shared<CameraSubmission>(CameraSubmission{
                state.graph->RetainWorkStorage(), plan, capture.worldRayGeometry, capture.worldRayMaterials});
            const auto ticket = g_computeQueue->SubmitGraphics(record, std::move(storage));
            if (ticket.IsValid())
                infernux::rhi::AcceptRenderTextureInitializations(initializations);
            frameTicket = ticket;
            submitted = true;
            if (publication)
                publication->Accept(ticket, g_graphServices.events);
            if (!output) {
                lastScreenSubmission = ticket;
                g_screenTargets.at(plan->world->WorldId()).displayEncoded = state.description->outputDisplayEncoded;
            }
            state.graph->AcceptHistory();
            if (step && !output)
                --requiredStepViews;
            g_sceneRenderer.AcceptView();
            recording.Reset();
        }
        if (rendered)
            g_lastSubmittedScreenFrame = g_shaderFrameIndex;
        if (rendered && !g_startupGameRender.IsValid())
            g_startupGameRender = lastScreenSubmission;
        if (rendered && primary->simulation.scenePresentation == infernux::RuntimeWorld::ScenePresentation::AwaitPixels &&
            g_sceneReplacementSource.lock() != worldFrame->world) {
            g_sceneReplacementSource = worldFrame->world;
            g_sceneReplacementRender = lastScreenSubmission;
        }
        const bool intentionallyEmpty = worldFrame && !worldFrame->HasScreenViews();
        g_startupGameEmpty |= intentionallyEmpty;
        bool emptyScreen = screenDue && (g_splashActive || (!selectedScreen && !scheduleRejected));
        infernux::CompletedUIFrame splashUI;
        infernux::MaterialPassPipelineDescriptor splashTarget;
        if (emptyScreen && g_splashActive) {
            splashTarget.colorFormats = {ToRhiFormat(g_surfaceFormat)};
            splashUI = g_screenUIRenderer.CaptureCommands({}, g_splashCommands);
            emptyScreen = splashUI && (g_screenUIRenderer.PrepareScreenPipelines(splashUI, 0, splashTarget) &
                                       g_screenUIRenderer.PrepareScreenPipelines(splashUI, 1, splashTarget));
        }
        if (emptyScreen) {
            const auto rhiEncoder = g_rhi->MakeCommandEncoder(recording);
            infernux::rhi::RasterPassDescription raster{};
            raster.width = g_width;
            raster.height = g_height;
            raster.colorCount = 1;
            raster.colors[0].view = compositionView;
            raster.colors[0].load = infernux::rhi::AttachmentLoad::Clear;
            raster.colors[0].store = infernux::rhi::AttachmentStore::Store;
            raster.colors[0].clear = {0.0f, 0.0f, 0.0f, 1.0f};
            rhiEncoder.RasterPass(
                raster, "SplashScreen", [&](const infernux::rhi::GraphicsCommandEncoder &commands) {
                    if (splashUI) {
                        (void)g_screenUIRenderer.Render(splashUI, commands, 0, g_width, g_height, splashTarget);
                        (void)g_screenUIRenderer.Render(splashUI, commands, 1, g_width, g_height, splashTarget);
                    }
                });
        }
        ReleaseCameraViewsIf([](const CameraGraph &state) { return state.lastFrame + 1 < g_shaderFrameIndex; });
        g_screenUIRenderer.PruneUnusedMaterials();
        if (recording) {
            std::shared_ptr<void> storage = composition->color;
            if (splashUI)
                storage = std::make_shared<std::pair<decltype(composition->color), infernux::CompletedUIFrame>>(
                    composition->color, std::move(splashUI));
            frameTicket = g_computeQueue->SubmitGraphics([&] { return recording.Finish(); }, std::move(storage));
            submitted = true;
        }
        if (step && lastScreenSubmission.IsValid() && requiredStepViews == 0) {
            step->ticket = lastScreenSubmission;
            g_stepScreen = *step;
        }
        if (g_splashActive ? emptyScreen : (rendered || emptyScreen))
            g_pendingScreenImage = ScreenImage{g_shaderFrameIndex - 1, rendered && !g_splashActive,
                                               !g_splashActive && (rendered || intentionallyEmpty)};
        if (particleWork)
            g_particleRuntime.NotifySubmission(true);
        return submitted;
    }();
#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
    if (g_lastForegroundSubmitted)
        infernux::SceneManager::Instance().EmitRuntimeFrameBarrier(
            infernux::SceneManager::RuntimeFrameBarrier::RenderSubmitted);
    infernux::SceneManager::Instance().ContinueRuntimeFrames(g_frameWork, {}, false);
#endif
    ServiceFrameWork(hasFrameSlot);
#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
    if (hasFrameSlot)
        SubmitRayTexturePages();
    if (acceptanceClockEnabled && !g_acceptancePaused && !g_runtimeFrameFailed)
        SettleAcceptanceClock(infernux::SceneManager::Instance());
#endif
    infernux::InputManager::Instance().BeginFrame();
}

void StartSurface()
{
    if (!ConfigureAcceptanceClock()) {
        InfernuxWebAbortStartup("Invalid acceptance clock configuration");
        return;
    }
    wgpu::EmscriptenSurfaceSourceCanvasHTMLSelector canvasSource;
    canvasSource.selector = "#canvas";
    wgpu::SurfaceDescriptor surfaceDescriptor;
    surfaceDescriptor.nextInChain = &canvasSource;
    g_surface = g_instance.CreateSurface(&surfaceDescriptor);

    wgpu::SurfaceCapabilities capabilities;
    g_surface.GetCapabilities(g_adapter, &capabilities);
    if (capabilities.formatCount == 0) {
        std::fprintf(stderr, "INFERNUX_WEBGPU_NO_SURFACE_FORMAT\n");
        InfernuxWebAbortStartup("WebGPU surface has no supported format");
        return;
    }
    g_surfaceFormat = capabilities.formats[0];
    if (!CreateRhiServices()) {
        std::fprintf(stderr, "INFERNUX_WEBGPU_RHI_PIPELINE_FAILED %s\n",
                     g_rhi ? g_rhi->LastError().c_str() : "unsupported surface format");
        InfernuxWebAbortStartup("WebGPU render pipeline initialization failed");
        return;
    }
    PyObject *mainModule = PyImport_AddModule("__main__");
    auto createPipeline =
        pybind11::reinterpret_borrow<pybind11::object>(mainModule).attr("infernux_web_create_render_pipeline");
    auto pipeline = createPipeline();
    g_renderPipeline = pipeline.cast<infernux::RenderPipelineCallback *>();
    g_renderPipelineOwner = pipeline.release().ptr();
    g_fullscreenHost = std::make_shared<FullscreenHost>();
    g_fullscreenPipelines = std::make_shared<infernux::FullscreenPipelineCache>(g_fullscreenHost);
    g_presentRenderer.Initialize(g_fullscreenHost, g_fullscreenPipelines);
    if (!g_sceneRenderer.Initialize(*g_rhi, MakeWebSceneTextureCallbacks())) {
        std::fprintf(stderr, "INFERNUX_WEBGPU_SCENE_PIPELINE_FAILED\n");
        InfernuxWebAbortStartup("Scene rendering initialization failed");
        return;
    }
    g_sceneRenderer.SetOutputSize(g_width, g_height);
    InfernuxWebSetSceneRenderer(&g_sceneRenderer);
    g_graphServices.capture = [](uint64_t camera, const std::string &name) {
        if (camera == 0) {
            const auto entry = g_mainCameraViews.find(infernux::SceneManager::Instance().CurrentWorld().id);
            if (entry == g_mainCameraViews.end())
                throw std::invalid_argument("The active World has not prepared its main camera");
            camera = entry->second;
        }
        const auto found = g_cameraGraphs.find(camera);
        if (found == g_cameraGraphs.end())
            throw std::invalid_argument("The selected camera has not prepared a render graph");
        return found->second.graph->CaptureBuffer(name);
    };
    InfernuxWebSetGraphServices(&g_graphServices);
    g_screenUIRenderer.Initialize(*g_rhi, g_sceneRenderer);
    InfernuxWebSetScreenUIRenderer(&g_screenUIRenderer);
    if (!g_particleRuntime.Initialize(*g_rhi, g_particleDrawRegistry, &g_sceneRenderer)) {
        std::fprintf(stderr, "INFERNUX_WEBGPU_PARTICLE_RUNTIME_FAILED %s\n", g_particleRuntime.LastError().c_str());
        InfernuxWebAbortStartup("Particle runtime initialization failed");
        return;
    }
    g_particleRuntimeReady = true;
    InfernuxWebSetParticleRuntime(&g_particleRuntime);
    infernux::SceneManager::Instance().SetRuntimeFramePublicationCallbacks(
        [](auto &world) { return PublishWorldRenderFrame(world, false); }, RetireWorldRenderState,
        [](auto &world) { return PublishWorldRenderFrame(world, true); });
    infernux::SceneManager::Instance().SetRuntimeFramePresentationCallback([](auto &world) {
        if (world.simulation.scenePresentation == infernux::RuntimeWorld::ScenePresentation::Inactive ||
            &world != infernux::SceneManager::Instance().GetPrimaryRuntimeWorld())
            return true;
        const auto frame = infernux::SceneRenderBridge::Instance().AcquireLatestRuntimePublication(world.id);
        return frame && (!frame->HasScreenViews() ||
                         (g_sceneReplacementSource.lock() == frame->world && g_sceneReplacementRender.IsValid() &&
                          g_computeQueue->IsComplete(g_sceneReplacementRender)));
    });
    std::printf("INFERNUX_WEBGPU_FULLSCREEN_RHI_READY\n");
    ResizeCanvas();
    emscripten_set_resize_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, nullptr, false, OnResize);
    emscripten_set_focus_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, nullptr, true, OnFocus);
    emscripten_set_blur_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, nullptr, true, OnFocus);
    emscripten_set_visibilitychange_callback(nullptr, true, OnVisibility);
    emscripten_set_keydown_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, nullptr, true, OnKey);
    emscripten_set_keyup_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, nullptr, true, OnKey);
    emscripten_set_wheel_callback("#canvas", nullptr, true, OnWheel);
    PyObject *details = PyDict_New();
    SetDictString(details, "graphics_api", "webgpu");
    SetDictInteger(details, "width", g_width);
    SetDictInteger(details, "height", g_height);
    infernux::AudioEngine::Instance().Initialize();
    PyObject *ready = PyObject_GetAttrString(mainModule, "infernux_web_ready");
    if (ready == nullptr) {
        Py_DECREF(details);
        PrintPythonError("ready-contract");
        InfernuxWebAbortStartup("Player startup callback is unavailable");
        return;
    }
    PyObject *result = nullptr;
    try {
        result = PyObject_CallOneArg(ready, details);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "INFERNUX_WEB_READY_NATIVE_EXCEPTION %s\n", error.what());
        PyErr_SetString(PyExc_RuntimeError, error.what());
    } catch (...) {
        std::fprintf(stderr, "INFERNUX_WEB_READY_NATIVE_EXCEPTION unknown\n");
        PyErr_SetString(PyExc_RuntimeError, "unknown native exception during Web Player startup");
    }
    Py_DECREF(ready);
    if (result == nullptr) {
        Py_DECREF(details);
        PrintPythonError("ready");
        InfernuxWebAbortStartup("Player scene could not be loaded");
        return;
    }
    Py_DECREF(result);
    Py_DECREF(details);

#if defined(INFERNUX_WEB_ENGINE_RUNTIME)
    // The ready callback installs the cooked catalog and queues the first scene.
    // Admit its asset jobs through the same frame owner that pumps inline work.
    g_assetLoadSource = g_frameWork.AddSource(infernux::AssetRegistry::Instance().GetAssetLoadWorkSource(g_frameWork));
#endif
    std::printf("INFERNUX_WEBGPU_DEVICE_READY format=%d\n", static_cast<int>(g_surfaceFormat));
    g_lastFrameTimeMilliseconds = emscripten_get_now();
    infernux::InputManager::Instance().BeginFrame();
}

} // namespace

extern "C" EMSCRIPTEN_KEEPALIVE void infernux_web_start()
{
    try {
        StartSurface();
    } catch (const std::exception &error) {
        std::fprintf(stderr, "INFERNUX_WEB_STARTUP_FAILED %s\n", error.what());
        InfernuxWebAbortStartup(error.what());
    }
}

extern "C" EMSCRIPTEN_KEEPALIVE void infernux_web_frame(int present, int synchronizeScreen)
{
    try {
        if (present) {
            PresentScreen();
            g_screenFrameDue = true;
            return;
        }
        g_frameWork.BeginOpportunity();
        while (!g_browserEvents.empty()) {
            auto event = std::move(g_browserEvents.front());
            g_browserEvents.pop_front();
            event();
        }
        infernux::SceneManager::Instance().BindRuntimeFrameWork(g_frameWork);
        g_computeQueue->Collect();
        infernux::PhysicsWorld::Instance().PollStartupGpuPrograms();
        if (!g_firstGameReady && g_firstGamePresentation.IsValid() &&
            g_computeQueue->IsComplete(g_firstGamePresentation)) {
            g_firstGameReady = true;
            InfernuxWebReleaseStartupGraphics();
            std::printf("INFERNUX_WEB_FIRST_FRAME_READY\n");
        }
        if (g_stepScreen && g_computeQueue->IsComplete(g_stepScreen->ticket)) {
            FinishScreenStep(*g_stepScreen);
            g_stepScreen.reset();
        }
        Frame(synchronizeScreen != 0);
        g_frameWork.EndOpportunity();
    } catch (const std::exception &error) {
        g_frameWork.EndOpportunity();
        std::fprintf(stderr, "INFERNUX_WEB_FRAME_FAILED %s\n", error.what());
        InfernuxWebStopRuntime();
        InfernuxWebReportRuntimeFailure(error.what());
    }
}

int main()
{
    std::printf("INFERNUX_WEB_PLAYER_START\n");
    try {
        infernux::inxpack::Extract("/infernux-project.inxpkg", "/infernux/player");
        std::remove("/infernux-project.inxpkg");
    } catch (const std::exception &error) {
        std::fprintf(stderr, "INFERNUX_WEB_CONTENT_LOAD_FAILED %s\n", error.what());
        InfernuxWebAbortStartup("Game content could not be loaded");
        return 1;
    }
    if (!InitializePython()) {
        std::fprintf(stderr, "INFERNUX_WEB_PYTHON_INITIALIZATION_FAILED\n");
        InfernuxWebAbortStartup("Python runtime initialization failed");
        return 1;
    }
    wgpu::RequestAdapterOptions adapterOptions;
    adapterOptions.forceFallbackAdapter = InfernuxWebForceFallbackAdapter() != 0;
    std::printf("INFERNUX_WEBGPU_ADAPTER_REQUEST mode=%s\n",
                adapterOptions.forceFallbackAdapter ? "fallback" : "preferred");
    g_instance.RequestAdapter(
        &adapterOptions, wgpu::CallbackMode::AllowSpontaneous,
        [](wgpu::RequestAdapterStatus status, wgpu::Adapter adapter, wgpu::StringView message) {
            if (status != wgpu::RequestAdapterStatus::Success) {
                std::fprintf(stderr, "INFERNUX_WEBGPU_ADAPTER_FAILED %.*s\n", static_cast<int>(message.length),
                             message.data);
                InfernuxWebAbortStartup("No compatible WebGPU adapter is available");
                return;
            }
            g_adapter = std::move(adapter);
            wgpu::DeviceDescriptor descriptor;
            wgpu::Limits adapterLimits;
            wgpu::Limits requiredLimits;
            if (g_adapter.GetLimits(&adapterLimits)) {
                std::printf("INFERNUX_WEBGPU_ADAPTER_LIMITS bind_groups=%u storage_buffers=%u bindings=%u\n",
                            adapterLimits.maxBindGroups, adapterLimits.maxStorageBuffersPerShaderStage,
                            adapterLimits.maxBindingsPerBindGroup);
                requiredLimits.maxStorageBuffersPerShaderStage = adapterLimits.maxStorageBuffersPerShaderStage;
                requiredLimits.maxComputeWorkgroupStorageSize = adapterLimits.maxComputeWorkgroupStorageSize;
                requiredLimits.maxComputeInvocationsPerWorkgroup = adapterLimits.maxComputeInvocationsPerWorkgroup;
                requiredLimits.maxComputeWorkgroupSizeX = adapterLimits.maxComputeWorkgroupSizeX;
                requiredLimits.maxComputeWorkgroupSizeY = adapterLimits.maxComputeWorkgroupSizeY;
                requiredLimits.maxComputeWorkgroupSizeZ = adapterLimits.maxComputeWorkgroupSizeZ;
                requiredLimits.maxStorageBufferBindingSize = adapterLimits.maxStorageBufferBindingSize;
                requiredLimits.maxBufferSize = adapterLimits.maxBufferSize;
                requiredLimits.maxUniformBufferBindingSize = adapterLimits.maxUniformBufferBindingSize;
                requiredLimits.maxSampledTexturesPerShaderStage = adapterLimits.maxSampledTexturesPerShaderStage;
                requiredLimits.maxStorageTexturesPerShaderStage = adapterLimits.maxStorageTexturesPerShaderStage;
                requiredLimits.maxColorAttachmentBytesPerSample = adapterLimits.maxColorAttachmentBytesPerSample;
                descriptor.requiredLimits = &requiredLimits;
            }
            std::vector<wgpu::FeatureName> requiredFeatures;
            for (const wgpu::FeatureName candidate :
                 {wgpu::FeatureName::ShaderF16, wgpu::FeatureName::Subgroups,
                  wgpu::FeatureName::TimestampQuery, wgpu::FeatureName::Float32Filterable}) {
                if (g_adapter.HasFeature(candidate))
                    requiredFeatures.push_back(candidate);
            }
            if (!requiredFeatures.empty()) {
                descriptor.requiredFeatureCount = requiredFeatures.size();
                descriptor.requiredFeatures = requiredFeatures.data();
            }
            descriptor.SetUncapturedErrorCallback(
                [](const wgpu::Device &, wgpu::ErrorType type, wgpu::StringView errorMessage) {
                    g_webGpuValidationFailed = true;
                    std::fprintf(stderr, "INFERNUX_WEBGPU_UNCAPTURED_ERROR type=%d message=%.*s\n",
                                 static_cast<int>(type), static_cast<int>(errorMessage.length), errorMessage.data);
                });
            descriptor.SetDeviceLostCallback(
                wgpu::CallbackMode::AllowSpontaneous,
                [](const wgpu::Device &, wgpu::DeviceLostReason reason, wgpu::StringView lostMessage) {
                    if (g_computeQueue)
                        g_computeQueue->NotifyDeviceLost();
                    std::fprintf(stderr, "INFERNUX_WEBGPU_DEVICE_LOST reason=%d message=%.*s\n",
                                 static_cast<int>(reason), static_cast<int>(lostMessage.length), lostMessage.data);
                });
            g_adapter.RequestDevice(
                &descriptor, wgpu::CallbackMode::AllowSpontaneous,
                [](wgpu::RequestDeviceStatus status, wgpu::Device device, wgpu::StringView message) {
                    if (status != wgpu::RequestDeviceStatus::Success) {
                        std::fprintf(stderr, "INFERNUX_WEBGPU_DEVICE_FAILED %.*s\n", static_cast<int>(message.length),
                                     message.data);
                        InfernuxWebAbortStartup("WebGPU device initialization failed");
                        return;
                    }
                    g_device = std::move(device);
                    wgpu::Limits limits;
                    if (g_device.GetLimits(&limits))
                        g_webGpuStorageBufferLimit = limits.maxStorageBuffersPerShaderStage;
                    std::printf("INFERNUX_WEBGPU_STORAGE_LIMIT negotiated=%u\n", g_webGpuStorageBufferLimit);
                    InfernuxWebStartRuntime();
                });
        });
    return 0;
}
