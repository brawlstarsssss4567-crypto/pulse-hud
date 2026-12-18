// Unreal Engine integration boundary example.
// The engine module must call this from its render thread and provide RHI resources.
#pragma once
#include <cstdint>

namespace PulseUnrealGraphics {
    struct FrameResources {
        std::uint32_t abiVersion = 1;
        std::uint64_t frameId = 0;
        std::uint64_t timestampNs = 0;
        void* colorRhiResource = nullptr;
        void* depthRhiResource = nullptr;
        void* motionVectorRhiResource = nullptr;
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        bool hasDepth = false;
        bool hasMotionVectors = false;
        bool hasHistory = false;
    };

    enum class SubmitStatus { AcceptedForBackendValidation, RequiresRendererIntegration, InvalidDescriptor, MissingInputs };

    inline SubmitStatus Validate(const FrameResources& frame, bool rendererAttached) {
        if (!rendererAttached) return SubmitStatus::RequiresRendererIntegration;
        if (frame.abiVersion != 1 || frame.frameId == 0 || frame.timestampNs == 0 ||
            frame.colorRhiResource == nullptr || frame.width == 0 || frame.height == 0 ||
            frame.width > 8192 || frame.height > 8192) return SubmitStatus::InvalidDescriptor;
        if (frame.hasMotionVectors && (!frame.hasDepth || frame.motionVectorRhiResource == nullptr))
            return SubmitStatus::MissingInputs;
        return SubmitStatus::AcceptedForBackendValidation;
    }
}
