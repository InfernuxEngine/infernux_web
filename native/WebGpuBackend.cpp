/// WebGPU backend entry point.
///
/// The browser creates the wgpu device/queue; this module adapts them to the
/// same rhi::Backend contract the Vulkan backend implements. No Vulkan type or
/// engine backend switch is involved: the Web Player calls rhi::CreateBackend()
/// and the engine only sees rhi::Backend.

#include <function/renderer/host/NeutralRenderHost.h>
#include <function/renderer/rhi/RhiBackend.h>
#include <function/renderer/rhi/RhiComputeHost.h>

#include "WebGpuComputeQueue.h"
#include "WebGpuPresentation.h"
#include "WebGpuRhiDevice.h"

#include <webgpu/webgpu_cpp.h>

#include <memory>
#include <utility>

namespace infernux
{
namespace
{

class WebGpuBackend final : public rhi::Backend
{
  public:
    WebGpuBackend() = default;
    ~WebGpuBackend() override = default;

    [[nodiscard]] bool Initialize(const rhi::BackendInit &init) override
    {
        // The Web Player creates the RHI device because it owns JavaScript
        // device acquisition and canvas configuration. The backend adopts that
        // device instead of wrapping wgpu a second time.
        auto *rhi = static_cast<web::WebGpuRhiDevice *>(init.nativeDevice);
        if (!rhi)
            return false;

        m_rhi = rhi;
        m_device = rhi->NativeDevice();
        m_queue = rhi->NativeQueue();
        m_surface = static_cast<wgpu::Surface *>(init.nativeSurface);
        m_width = init.presentationWidth;
        m_height = init.presentationHeight;
        m_format = init.presentationFormat;
        m_computeServices = std::make_shared<rhi::ComputeHostServices>();
        m_computeServices->alive = true;
        m_computeServices->collect = [this] { m_computeQueue->Collect(); };
        m_computeQueue = std::make_unique<web::WebGpuComputeQueue>(*m_rhi);
        return true;
    }

    [[nodiscard]] bool RecreateSurface(void *) override
    {
        // Browser canvas/surface ownership stays in the JavaScript platform
        // layer; the RHI device does not own a swapchain here.
        return m_rhi != nullptr;
    }

    void ReleaseSurface() override {}

    [[nodiscard]] bool InitializeCompute(const rhi::ComputeBackendInit &) override
    {
        return m_rhi != nullptr;
    }

    [[nodiscard]] rhi::Device &GetDevice() override
    {
        return *m_rhi;
    }

    [[nodiscard]] std::unique_ptr<rhi::RenderHost> CreateRenderHost(int /*framesInFlight*/) override
    {
        auto host = std::make_unique<NeutralRenderHost>(*this, [] {});
        if (!host->Initialize())
            return nullptr;
        return host;
    }

    [[nodiscard]] std::unique_ptr<rhi::Presentation> CreatePresentation() override
    {
        if (!m_rhi || !m_surface)
            return nullptr;
        return std::make_unique<web::WebGpuPresentation>(*m_rhi, m_device, m_queue, *m_surface, m_width, m_height,
                                                         m_format);
    }

    [[nodiscard]] bool IsInitialized() const noexcept override
    {
        return m_rhi != nullptr;
    }
    [[nodiscard]] GpuResidencySnapshot GetGpuResidencySnapshot() const override
    {
        return {};
    }
    [[nodiscard]] std::unique_ptr<rhi::ComputeHost> AcquireComputeHost() override
    {
        if (!m_rhi || !m_computeQueue)
            return nullptr;
        ++m_computeLeases;
        return std::make_unique<rhi::ComputeHost>(*m_rhi, *m_computeQueue, m_computeServices);
    }
    [[nodiscard]] size_t GetComputeHostLeaseCount() const noexcept override
    {
        return m_computeLeases;
    }
    void CollectComputeResources() override
    {
        if (m_computeQueue)
            m_computeQueue->Collect();
    }
    void CollectFrameComputeCompletions() override
    {
        if (m_computeQueue)
            m_computeQueue->Collect();
    }
    [[nodiscard]] size_t GetPendingComputeSubmissionCount() const noexcept override
    {
        return m_computeQueue ? m_computeQueue->GetPendingSubmissionCount() : 0;
    }
    [[nodiscard]] rhi::GpuQueuePressure GetFramePressure() const override
    {
        return {};
    }
    [[nodiscard]] bool IsSubmissionCompleted(rhi::SubmissionTicket ticket) const noexcept override
    {
        if (!m_computeQueue)
            return false;
        return const_cast<web::WebGpuComputeQueue *>(m_computeQueue.get())->IsComplete(ticket);
    }
    void BeginShutdown() noexcept override
    {
        if (m_computeServices)
            m_computeServices->alive = false;
    }

    void WaitIdle() override
    {
        // WebGPU cannot block the browser event loop. Frame completion is
        // observed through submission tickets; a host that needs a GPU wait
        // uses WaitFor on the queue rather than a synchronous device idle.
    }

    [[nodiscard]] rhi::SubmissionTicket SubmitGraphics(const rhi::Backend::GraphicsRecorder &record,
                                                       std::shared_ptr<void> retained = {},
                                                       std::shared_ptr<rhi::WorkCompletionReceipt> receipt = {}) override
    {
        if (!record || !m_rhi || !m_computeQueue)
            return {};

        auto recording = std::make_shared<web::WebGpuCommandEncoderContext>();
        const auto encoder = m_rhi->MakeCommandEncoder(*recording);
        record(encoder);
        return m_computeQueue->SubmitGraphics([recording] { return recording->Finish(); }, std::move(retained),
                                              std::move(receipt));
    }

    [[nodiscard]] bool WaitSubmission(rhi::SubmissionTicket ticket, uint64_t timeoutNanoseconds) override
    {
        return m_computeQueue && m_computeQueue->WaitFor(ticket, timeoutNanoseconds);
    }

    void ReleasePresentation() override {}

  private:
    web::WebGpuRhiDevice *m_rhi = nullptr;
    wgpu::Device m_device;
    wgpu::Queue m_queue;
    wgpu::Surface *m_surface = nullptr;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    rhi::PixelFormat m_format = rhi::PixelFormat::Undefined;
    std::unique_ptr<web::WebGpuComputeQueue> m_computeQueue;
    std::shared_ptr<rhi::ComputeHostServices> m_computeServices;
    size_t m_computeLeases = 0;
};

} // namespace

namespace rhi
{

std::unique_ptr<Backend> CreateBackend()
{
    return std::make_unique<WebGpuBackend>();
}

} // namespace rhi
} // namespace infernux
