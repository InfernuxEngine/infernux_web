#pragma once

#include <function/renderer/rhi/RhiPresentation.h>

#include <webgpu/webgpu_cpp.h>

namespace infernux::web
{

class WebGpuRhiDevice;

/// WebGPU canvas presentation.
///
/// The browser owns the canvas surface and its size; this adapter copies a
/// composed RenderTexture into the surface texture on the WebGPU queue. It
/// implements the same rhi::Presentation contract as the Vulkan backend.
class WebGpuPresentation final : public rhi::Presentation
{
  public:
    WebGpuPresentation(WebGpuRhiDevice &rhi, wgpu::Device &device, wgpu::Queue &queue, wgpu::Surface &surface,
                       uint32_t width, uint32_t height, rhi::PixelFormat format);

    [[nodiscard]] rhi::PresentationInfo GetInfo() const override;
    [[nodiscard]] bool Resize(uint32_t width, uint32_t height) override;
    [[nodiscard]] bool Present(const std::shared_ptr<rhi::RenderTexture> &source) override;
    void Suspend() override;

  private:
    WebGpuRhiDevice &m_rhi;
    wgpu::Device &m_device;
    wgpu::Queue &m_queue;
    wgpu::Surface &m_surface;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    rhi::PixelFormat m_format = rhi::PixelFormat::Undefined;
};

} // namespace infernux::web
