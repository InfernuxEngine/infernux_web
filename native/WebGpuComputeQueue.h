#pragma once

#include "WebGpuRhiDevice.h"
#include <function/renderer/rhi/RhiComputeQueue.h>

#include <deque>

namespace infernux::web
{

/// The ordered WebGPU timeline for frame and bounded compute submissions.
/// Completion callbacks publish facts; the engine thread retires owners in Collect.
class WebGpuComputeQueue final : public rhi::ComputeQueue
{
  public:
    explicit WebGpuComputeQueue(WebGpuRhiDevice &device, uint32_t slots = 3);
    ~WebGpuComputeQueue() override;

    [[nodiscard]] rhi::SubmissionTicket Submit(const Recorder &record,
                                               rhi::ComputeSubmissionResources resources = {}) override;
    [[nodiscard]] std::optional<rhi::SubmissionTicket> TrySubmit(const Recorder &record,
                                                                 const rhi::ComputeSubmissionResources &resources = {},
                                                                 const Admission &admit = {}) override;
    /// Optional owner-thread receipt for graphics work whose publication can fail independently.
    [[nodiscard]] rhi::SubmissionTicket SubmitGraphics(const std::function<wgpu::CommandBuffer()> &record,
                                                       std::shared_ptr<void> retained = {},
                                                       std::shared_ptr<rhi::WorkCompletionReceipt> receipt = {});
    void NotifyDeviceLost() noexcept;
    void Wait(rhi::SubmissionTicket ticket) override;
    [[nodiscard]] bool WaitFor(rhi::SubmissionTicket ticket, uint64_t timeoutNanoseconds) override;
    [[nodiscard]] bool IsComplete(rhi::SubmissionTicket ticket) override;
    void Collect() override;
    bool SetProfilingEnabled(bool enabled) override;
    [[nodiscard]] rhi::GpuTimestampFrame GetProfile() const override;
    [[nodiscard]] uint64_t GetPendingSubmissionCount() const noexcept override;
    [[nodiscard]] uint64_t GetRetainedUploadBytes() const noexcept override;
    [[nodiscard]] rhi::SubmissionTicket GetCapacityPredecessor() const noexcept override;

  private:
    struct Completion;
    [[nodiscard]] rhi::SubmissionTicket Record(const Recorder &record, rhi::ComputeSubmissionResources resources);
    rhi::SubmissionTicket Enqueue(const std::shared_ptr<Completion> &completion, wgpu::CommandBuffer commands);
    void RequireTicket(rhi::SubmissionTicket ticket) const;
    void CollectCompleted();
    void FailPending() noexcept;

    WebGpuRhiDevice &m_device;
    uint32_t m_capacity;
    rhi::SubmissionSerial m_submitted = 0;
    rhi::SubmissionSerial m_completed = 0;
    uint32_t m_pendingCompute = 0;
    std::deque<std::shared_ptr<Completion>> m_pending;
    bool m_deviceLost = false;
    std::string m_failure;
};

} // namespace infernux::web
