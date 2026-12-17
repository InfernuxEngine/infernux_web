#include "WebGpuComputeQueue.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <emscripten.h>
#include <limits>
#include <stdexcept>

namespace infernux::web
{
namespace
{
// clang-format off
EM_ASYNC_JS(void, WaitForQueueEvent, (double timeoutMs), {
    const waiters = Module.infernuxQueueWaiters ??= new Set();
    await new Promise(resolve => {
        let timer = 0;
        const done = () => {
            if (timer) clearTimeout(timer);
            waiters.delete(done);
            resolve();
        };
        waiters.add(done);
        if (timeoutMs >= 0) {
            timer = setTimeout(done, timeoutMs);
        }
    });
});

EM_JS(void, SignalQueueEvent, (), {
    const waiters = Module.infernuxQueueWaiters;
    if (waiters && waiters.size > 0) {
        const snapshot = Array.from(waiters);
        waiters.clear();
        for (const resolve of snapshot) resolve();
    }
    Module.infernuxWakeFrame?.();
});
// clang-format on

class RecordingContext final : public rhi::ComputeRecordingContext
{
  public:
    RecordingContext(WebGpuRhiDevice &device, rhi::SubmissionSerial submitted)
        : m_device(device), m_submitted(submitted)
    {
        (void)m_device.MakeCommandEncoder(m_recording);
    }
    ~RecordingContext() override
    {
        EndCompute();
    }
    rhi::ComputeCommandEncoder Compute() override
    {
        static const rhi::ComputeCommandEncoder::DispatchTable dispatch = {
            [](void *raw, rhi::ComputePipelineHandle pipeline) { From(raw).Encoder().BindPipeline(pipeline); },
            [](void *raw, rhi::ComputePipelineHandle pipeline, uint32_t set, rhi::BindGroupHandle group) {
                From(raw).Encoder().BindGroup(pipeline, set, group);
            },
            [](void *raw, rhi::ComputePipelineHandle pipeline, uint32_t bytes, const void *data) {
                From(raw).Encoder().PushConstants(pipeline, bytes, data);
            },
            [](void *raw, uint32_t x, uint32_t y, uint32_t z) { From(raw).Encoder().Dispatch(x, y, z); },
            [](void *raw, rhi::BufferHandle arguments, uint64_t offset) {
                From(raw).Encoder().DispatchIndirect(arguments, offset);
            },
            [](void *raw, rhi::ComputePipelineHandle pipeline, rhi::BindGroupHandle group) {
                return From(raw).Encoder().CanRecord(pipeline, group);
            },
        };
        return {this, &dispatch};
    }
    rhi::TransferCommandEncoder Transfer() override
    {
        EndCompute();
        if (!m_transfer.encoder)
            m_transferEncoder = m_device.MakeTransferCommandEncoder(m_transfer, m_recording.NativeEncoder());
        return m_transferEncoder;
    }
    void Require(rhi::SubmissionTicket producer) override
    {
        if (!producer.IsValid())
            return;
        if (producer.device != m_device.GetDeviceId() ||
            (producer.queue != rhi::QueueRole::Compute && producer.queue != rhi::QueueRole::Graphics) ||
            producer.serial > m_submitted)
            throw std::invalid_argument("WebGPU compute requires an accepted same-device producer");
        // The browser exposes one ordered queue for graphics/compute/copies.
        // Every producer has already been submitted; no host wait is required.
    }
    void PipelineBarrier(rhi::PipelineStage, rhi::Access, rhi::PipelineStage, rhi::Access) override
    {
        // WebGPU tracks a separate usage scope for each dispatch. Transfer()
        // closes the pass before any copy, clear, or upload is recorded.
    }
    wgpu::CommandBuffer Finish()
    {
        EndCompute();
        return m_recording.Finish();
    }
    uint64_t UploadStagingBytes() const noexcept
    {
        return m_transfer.uploadStagingBytes;
    }
    uint64_t UploadAllocations() const noexcept
    {
        return m_transfer.uploadAllocations;
    }

  private:
    static RecordingContext &From(void *raw)
    {
        return *static_cast<RecordingContext *>(raw);
    }
    const rhi::ComputeCommandEncoder &Encoder()
    {
        if (!m_compute.pass)
            m_computeEncoder = m_device.MakeComputeCommandEncoder(
                m_compute, m_recording, m_recording.NativeEncoder().BeginComputePass());
        return m_computeEncoder;
    }
    void EndCompute()
    {
        if (m_compute.pass) {
            m_compute.pass.End();
            m_compute = {};
        }
    }
    WebGpuRhiDevice &m_device;
    rhi::SubmissionSerial m_submitted;
    WebGpuCommandEncoderContext m_recording;
    WebGpuComputeCommandContext m_compute;
    rhi::ComputeCommandEncoder m_computeEncoder;
    WebGpuTransferCommandContext m_transfer;
    rhi::TransferCommandEncoder m_transferEncoder;
};
} // namespace

struct WebGpuComputeQueue::Completion
{
    rhi::SubmissionTicket ticket;
    rhi::ComputeSubmissionResources resources;
    std::shared_ptr<rhi::WorkCompletionReceipt> graphicsReceipt;
    wgpu::QueueWorkDoneStatus status = wgpu::QueueWorkDoneStatus::Error;
    bool commandsDone = false;
    bool validationDone = false;
    std::string error;
    uint64_t uploadStagingBytes = 0;

    // Command completion alone cannot publish a successful value after validation failed.
    struct ValidationScope
    {
        wgpu::Device device;
        std::shared_ptr<Completion> completion;

        ValidationScope(wgpu::Device owner, std::shared_ptr<Completion> packet)
            : device(std::move(owner)), completion(std::move(packet))
        {
            device.PushErrorScope(wgpu::ErrorFilter::Validation);
        }
        ~ValidationScope()
        {
            device.PopErrorScope(
                wgpu::CallbackMode::AllowSpontaneous,
                [value = completion](wgpu::PopErrorScopeStatus status, wgpu::ErrorType type, wgpu::StringView message) {
                    if (status != wgpu::PopErrorScopeStatus::Success)
                        value->error = "WebGPU submission validation could not complete";
                    else if (type != wgpu::ErrorType::NoError)
                        value->error.assign(message.data, message.length);
                    value->validationDone = true;
                    if (value->Ready())
                        SignalQueueEvent();
                });
        }
    };

    bool Ready() const noexcept
    {
        return commandsDone && validationDone;
    }
};

WebGpuComputeQueue::WebGpuComputeQueue(WebGpuRhiDevice &device, uint32_t slots) : m_device(device), m_capacity(slots)
{
    if (!slots)
        throw std::invalid_argument("WebGPU compute requires a nonempty submission pool");
}

WebGpuComputeQueue::~WebGpuComputeQueue()
{
    // Callbacks retain accepted resources independently of the queue wrapper.
    // Normal engine shutdown drains first; a lost device may complete with error.
    for (const auto &pending : m_pending)
        while (!pending->Ready() && !m_deviceLost)
            WaitForQueueEvent(1.0);
    if (m_deviceLost)
        FailPending();
    else
        CollectCompleted();
}

void WebGpuComputeQueue::NotifyDeviceLost() noexcept
{
    m_deviceLost = true;
    SignalQueueEvent();
}

rhi::SubmissionTicket WebGpuComputeQueue::Submit(const Recorder &record, rhi::ComputeSubmissionResources resources)
{
    Collect();
    if (const auto blocker = GetCapacityPredecessor(); blocker.IsValid())
        Wait(blocker);
    return Record(record, std::move(resources));
}

std::optional<rhi::SubmissionTicket> WebGpuComputeQueue::TrySubmit(const Recorder &record,
                                                                   const rhi::ComputeSubmissionResources &resources,
                                                                   const Admission &admit)
{
    Collect();
    if (m_pendingCompute == m_capacity || (admit && !admit()))
        return std::nullopt;
    return Record(record, resources);
}

rhi::SubmissionTicket WebGpuComputeQueue::Record(const Recorder &record, rhi::ComputeSubmissionResources resources)
{
    const auto begin = std::chrono::steady_clock::now();
    auto completion = std::make_shared<Completion>();
    completion->ticket = {m_device.GetDeviceId(), rhi::QueueRole::Compute, m_submitted + 1};
    completion->resources = std::move(resources);
    Completion::ValidationScope validation(m_device.NativeDevice(), completion);
    m_device.ClearError();
    RecordingContext context(m_device, m_submitted);
    if (!record(context))
        throw std::runtime_error("WebGPU compute recording failed");
    const auto commands = context.Finish();
    if (!m_device.LastError().empty())
        throw std::runtime_error(m_device.LastError());
    completion->uploadStagingBytes = context.UploadStagingBytes();
    const auto ticket = Enqueue(completion, commands);
    ++m_pendingCompute;
    for (uint64_t index = 0; index < context.UploadAllocations(); ++index) {
        RecordStagingAllocation();
        RecordHostMap();
    }
    RecordSubmission(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
    return ticket;
}

rhi::SubmissionTicket WebGpuComputeQueue::SubmitGraphics(const std::function<wgpu::CommandBuffer()> &record,
                                                        std::shared_ptr<void> retained,
                                                        std::shared_ptr<rhi::WorkCompletionReceipt> receipt)
{
    if (m_deviceLost || !m_failure.empty())
        Collect();
    auto completion = std::make_shared<Completion>();
    completion->ticket = {m_device.GetDeviceId(), rhi::QueueRole::Graphics, m_submitted + 1};
    completion->resources.retained = std::move(retained);
    completion->graphicsReceipt = std::move(receipt);
    Completion::ValidationScope validation(m_device.NativeDevice(), completion);
    const auto ticket = Enqueue(completion, record());
    if (completion->graphicsReceipt)
        completion->graphicsReceipt->submission = ticket;
    return ticket;
}

rhi::SubmissionTicket WebGpuComputeQueue::Enqueue(const std::shared_ptr<Completion> &completion,
                                                wgpu::CommandBuffer commands)
{
    m_pending.push_back(completion);
    m_device.NativeQueue().Submit(1, &commands);
    m_submitted = completion->ticket.serial;
    m_device.NativeQueue().OnSubmittedWorkDone(wgpu::CallbackMode::AllowSpontaneous,
                                               [completion](wgpu::QueueWorkDoneStatus status, wgpu::StringView) {
                                                   completion->status = status;
                                                   completion->commandsDone = true;
                                                   if (completion->Ready())
                                                       SignalQueueEvent();
                                               });
    return completion->ticket;
}

void WebGpuComputeQueue::RequireTicket(rhi::SubmissionTicket ticket) const
{
    if (ticket.device != m_device.GetDeviceId() || !ticket.IsValid() || ticket.serial > m_submitted ||
        (ticket.queue != rhi::QueueRole::Compute && ticket.queue != rhi::QueueRole::Graphics))
        throw std::invalid_argument("Completion does not belong to this WebGPU queue");
}

void WebGpuComputeQueue::Wait(rhi::SubmissionTicket ticket)
{
    (void)WaitFor(ticket, std::numeric_limits<uint64_t>::max());
}

bool WebGpuComputeQueue::WaitFor(rhi::SubmissionTicket ticket, uint64_t timeoutNanoseconds)
{
    RequireTicket(ticket);
    Collect();
    if (ticket.serial <= m_completed)
        return true;
    if (timeoutNanoseconds == 0)
        return false;
    const auto begin = std::chrono::steady_clock::now();
    while (ticket.serial > m_completed) {
        const auto elapsed = std::chrono::steady_clock::now() - begin;
        double waitMilliseconds = -1.0;
        if (timeoutNanoseconds != std::numeric_limits<uint64_t>::max()) {
            const auto elapsedNs =
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
            if (elapsedNs >= timeoutNanoseconds) {
                RecordWait(std::chrono::duration<double, std::milli>(elapsed).count());
                return false;
            }
            waitMilliseconds = static_cast<double>(timeoutNanoseconds - elapsedNs) * 1.0e-6;
        }
        // JSPI yields the suspended caller to browser completion events without
        // incurring setTimeout nesting clamps when queue callbacks fire.
        WaitForQueueEvent(waitMilliseconds);
        Collect();
    }
    RecordWait(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
    return true;
}

bool WebGpuComputeQueue::IsComplete(rhi::SubmissionTicket ticket)
{
    RequireTicket(ticket);
    Collect();
    return ticket.serial <= m_completed;
}

void WebGpuComputeQueue::Collect()
{
    if (m_deviceLost) {
        FailPending();
        throw std::runtime_error("WebGPU device lost");
    }
    CollectCompleted();
    if (!m_failure.empty())
        throw std::runtime_error(m_failure);
}

void WebGpuComputeQueue::CollectCompleted()
{
    while (!m_pending.empty() && m_pending.front()->Ready()) {
        const auto &completion = m_pending.front();
        const bool success = completion->error.empty() && completion->status == wgpu::QueueWorkDoneStatus::Success;
        if (completion->graphicsReceipt)
            completion->graphicsReceipt->Resolve(success);
        if (completion->resources.receipt)
            completion->resources.receipt->Resolve(success);
        if (!success) {
            const auto *message = completion->error.empty() ? "WebGPU submission failed" : completion->error.c_str();
            if (completion->graphicsReceipt)
                std::fprintf(stderr, "WebGPU graphics work failed: %s\n", message);
            else if (m_failure.empty())
                m_failure = message;
        }
        if (completion->ticket.queue == rhi::QueueRole::Compute)
            --m_pendingCompute;
        m_completed = completion->ticket.serial;
        // Publish the completion before releasing owners with older tickets.
        m_pending.pop_front();
    }
}

void WebGpuComputeQueue::FailPending() noexcept
{
    for (const auto &completion : m_pending) {
        if (completion->graphicsReceipt)
            completion->graphicsReceipt->Resolve(false);
        if (completion->resources.receipt)
            completion->resources.receipt->Resolve(false);
        // Browser callbacks can outlive the queue's retirement of the work.
        completion->resources = {};
    }
    m_pending.clear();
    m_pendingCompute = 0;
}

bool WebGpuComputeQueue::SetProfilingEnabled(bool enabled)
{
    // Timestamp-query must be negotiated with the device. Do not report host
    // submit/wait time as device execution time on the baseline adapter.
    return !enabled;
}

rhi::GpuTimestampFrame WebGpuComputeQueue::GetProfile() const
{
    return {};
}

uint64_t WebGpuComputeQueue::GetPendingSubmissionCount() const noexcept
{
    return m_pendingCompute;
}

rhi::SubmissionTicket WebGpuComputeQueue::GetCapacityPredecessor() const noexcept
{
    if (m_pendingCompute < m_capacity)
        return {};
    return (*std::find_if(m_pending.begin(), m_pending.end(), [](const auto &value) {
        return value->ticket.queue == rhi::QueueRole::Compute;
    }))->ticket;
}

uint64_t WebGpuComputeQueue::GetRetainedUploadBytes() const noexcept
{
    uint64_t bytes = 0;
    for (const auto &completion : m_pending)
        bytes += completion->uploadStagingBytes;
    return bytes;
}

} // namespace infernux::web
