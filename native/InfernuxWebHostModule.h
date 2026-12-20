#pragma once

#include <Python.h>

#include <function/renderer/GraphEvents.h>
#include <cstdint>
#include <functional>
#include <string>

namespace infernux::rhi
{
class ComputeHost;
}
namespace infernux
{
class FrameWorkOwner;
class RhiSceneRenderer;
class RhiScreenUIRenderer;
} // namespace infernux
namespace infernux::particle
{
class RhiParticleSystemManager;
}

namespace infernux::web
{
struct WebGraphServices
{
    GraphEventInterests interests;
    GraphEventQueue events;
    std::function<std::shared_ptr<GraphBufferCapture>(uint64_t, const std::string &)> capture;
};
} // namespace infernux::web

PyMODINIT_FUNC PyInit__InfernuxWebHost();

void InfernuxWebSetParticleRuntime(infernux::particle::RhiParticleSystemManager *runtime) noexcept;
void InfernuxWebSetScreenUIRenderer(infernux::RhiScreenUIRenderer *renderer) noexcept;
void InfernuxWebSetSceneRenderer(infernux::RhiSceneRenderer *renderer) noexcept;
void InfernuxWebSetGraphServices(infernux::web::WebGraphServices *services) noexcept;
void InfernuxWebSetComputeHost(infernux::rhi::ComputeHost *host) noexcept;
void InfernuxWebSetFrameWork(infernux::FrameWorkOwner *owner) noexcept;
void InfernuxWebEndTextInput() noexcept;
void InfernuxWebPublishCaptureFrame(bool gameRendered, uint64_t frame, uint64_t device);
