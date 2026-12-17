#include "WebGpuPresentation.h"

#include <function/renderer/rhi/RhiRenderTexture.h>

#include "WebGpuRhiDevice.h"

namespace infernux::web
{

WebGpuPresentation::WebGpuPresentation(WebGpuRhiDevice &rhi, wgpu::Device &device, wgpu::Queue &queue,
                                       wgpu::Surface &surface, uint32_t width, uint32_t height,
                                       rhi::PixelFormat format)
    : m_rhi(rhi), m_device(device), m_queue(queue), m_surface(surface), m_width(width), m_height(height),
      m_format(format)
{
}

rhi::PresentationInfo WebGpuPresentation::GetInfo() const
{
    return {m_width, m_height, m_format, m_width > 0 && m_height > 0};
}

bool WebGpuPresentation::Resize(uint32_t width, uint32_t height)
{
    if (width == 0 || height == 0)
        return false;
    m_width = width;
    m_height = height;
    return true;
}

bool WebGpuPresentation::Present(const std::shared_ptr<rhi::RenderTexture> &source)
{
    if (!source || m_width == 0 || m_height == 0)
        return false;
    const auto generation = source->Acquire();
    if (!generation || !generation->color)
        return false;

    wgpu::SurfaceTexture surfaceTexture;
    m_surface.GetCurrentTexture(&surfaceTexture);
    if (!surfaceTexture.texture)
        return false;

    wgpu::TexelCopyTextureInfo input;
    input.texture = m_rhi.GetNativeTexture(generation->color->GetTexture());
    wgpu::TexelCopyTextureInfo output;
    output.texture = surfaceTexture.texture;
    const wgpu::Extent3D size{m_width, m_height, 1};
    auto encoder = m_device.CreateCommandEncoder();
    encoder.CopyTextureToTexture(&input, &output, &size);
    const auto commands = encoder.Finish();
    m_queue.Submit(1, &commands);
    return true;
}

void WebGpuPresentation::Suspend()
{
    // The browser owns surface reconfiguration; the next Present acquires a
    // fresh surface texture after the canvas resize.
}

} // namespace infernux::web
