// Example contract adapter for a Unity SRP/URP/HDRP render feature.
// Project-specific render-graph code must populate GPU handles and synchronization.
using System;

namespace Pulse.Graphics
{
    public sealed class PulseFrameDescriptor
    {
        public uint AbiVersion = 1;
        public ulong FrameId;
        public ulong TimestampNs;
        public IntPtr ColorHandle;
        public IntPtr DepthHandle;
        public IntPtr MotionVectorHandle;
        public int Width;
        public int Height;
        public bool HasDepth;
        public bool HasMotionVectors;
        public bool HasHistory;
    }

    public interface IPulseGraphicsBackend
    {
        bool IsRendererAttached { get; }
        string ValidateAndDispatch(PulseFrameDescriptor frame);
    }

    public static class PulseGraphicsUnityAdapter
    {
        public static string Submit(IPulseGraphicsBackend backend, PulseFrameDescriptor frame)
        {
            if (backend == null || !backend.IsRendererAttached) return "REQUIRES_RENDERER_INTEGRATION";
            if (frame == null || frame.AbiVersion != 1 || frame.FrameId == 0 || frame.TimestampNs == 0 ||
                frame.ColorHandle == IntPtr.Zero || frame.Width <= 0 || frame.Height <= 0 ||
                frame.Width > 8192 || frame.Height > 8192) return "INVALID_FRAME_DESCRIPTOR";
            if (frame.HasMotionVectors && (!frame.HasDepth || frame.MotionVectorHandle == IntPtr.Zero))
                return "MISSING_RENDER_INPUTS";
            return backend.ValidateAndDispatch(frame);
        }
    }
}
