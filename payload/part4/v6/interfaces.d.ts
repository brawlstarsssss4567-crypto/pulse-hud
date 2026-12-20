/** PULSE DLSS V6 app/renderer bridge contracts. No DOM or Android API assumptions. */

export type PulseV6Track =
  | "spatial_sr"
  | "temporal_sr"
  | "rtx_denoise"
  | "frame_generation";

export type PulseV6Backend = "vulkan" | "nnapi" | "xnnpack" | "cpu";
export type PulseV6Availability =
  | "real"
  | "estimated"
  | "experimental"
  | "fallback"
  | "unavailable";

export interface PulseV6CapabilitySnapshot {
  contractVersion: "pulse.v6.capabilities/1";
  deviceClass: string; // Non-identifying class only; never IMEI/serial.
  androidApiLevel: number;
  providers: PulseV6Backend[];
  vulkanCompute: boolean;
  vulkanRayQuery: boolean;
  maxInputPixels: number;
  availableMemoryBytes: number;
  thermalState: "normal" | "moderate" | "severe" | "critical";
  availability: PulseV6Availability;
  capturedAtUnixMs: number;
}

export interface PulseV6MotionDescriptor {
  direction: "previous_to_current" | "current_to_future";
  coordinateSpace: "uv" | "pixels";
  units: "normalized" | "pixels_per_frame";
  width: number;
  height: number;
  hasConfidence: boolean;
}

export interface PulseV6FrameDescriptor {
  contractVersion: "pulse.v6.frame/1";
  sequenceId: string;
  frameIndex: number;
  timestampUnixMs: number;
  width: number;
  height: number;
  pixelFormat: "rgba8" | "rgba16f" | "rgb10a2";
  colorSpace: "srgb" | "linear_srgb" | "display_p3" | "linear_display_p3";
  transferFunction: "srgb" | "linear" | "pq" | "hlg";
  cameraCut: boolean;
  hasDepth: boolean;
  depthUnits?: "meters" | "normalized_view";
  hasViewNormals: boolean;
  hasAlbedo: boolean;
  hasNoisyRadiance: boolean;
  hasFutureFrame: boolean;
  hasHistory: boolean;
  forwardMotion?: PulseV6MotionDescriptor;
  backwardMotion?: PulseV6MotionDescriptor;
  estimatedInputBytes: number;
}

export interface PulseV6ModelManifest {
  schemaVersion: "pulse.v6.model-manifest/1.0";
  modelId: string;
  version: string;
  track: PulseV6Track;
  abiVersion: string;
  format: "onnx";
  sha256: string;
  sizeBytes: number;
  minimumAndroidApi: number;
  supportedBackends: PulseV6Backend[];
  signed: boolean;
  signatureVerifiedByTrustedLoader: boolean;
  supportsSpatialFallback?: boolean;
}

export interface PulseV6ExecutionRequest {
  requestId: string;
  track: PulseV6Track;
  frame: PulseV6FrameDescriptor;
  preferredBackends: PulseV6Backend[];
  maxWorkingSetBytes: number;
  allowCpu: boolean;
  allowDegraded: boolean;
}

export interface PulseV6ExecutionPlan {
  requestId: string;
  track: PulseV6Track;
  selectedBackend: PulseV6Backend;
  fallbackChain: PulseV6Backend[];
  mode: "full" | "reduced_quality";
  temporalHistoryEnabled: boolean;
  frameGenerationEnabled: boolean;
  rayQueryEnabled: boolean;
  estimatedPeakMemoryBytes: number;
  reason: string;
  availability: PulseV6Availability;
}

export interface PulseV6Metric<T> {
  value: T | null;
  unit: string;
  availability: PulseV6Availability;
  source: string;
  capturedAtUnixMs: number;
  reason?: string;
}

export interface PulseV6RuntimeBridge {
  getCapabilities(): Promise<PulseV6CapabilitySnapshot>;
  inspectModel(modelId: string): Promise<PulseV6ModelManifest | null>;
  createExecutionPlan(request: PulseV6ExecutionRequest): Promise<PulseV6ExecutionPlan>;
  releaseExecutionPlan(requestId: string): Promise<void>;
}
