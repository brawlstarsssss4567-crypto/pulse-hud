(function (global) {
  'use strict';
  const ABI_VERSION = 1;
  const MAX_DIMENSION = 8192;
  const FORMATS = new Set(['rgba8', 'rgba16f', 'rg16f', 'r16f']);

  function validPlane(plane, expectedWidth, expectedHeight) {
    return Boolean(plane && Number.isInteger(plane.handle) && plane.handle > 0
      && Number.isInteger(plane.width) && plane.width > 0 && plane.width <= MAX_DIMENSION
      && Number.isInteger(plane.height) && plane.height > 0 && plane.height <= MAX_DIMENSION
      && FORMATS.has(plane.format)
      && (expectedWidth == null || plane.width === expectedWidth)
      && (expectedHeight == null || plane.height === expectedHeight));
  }

  function validateFramePacket(packet) {
    const errors = [];
    if (!packet || typeof packet !== 'object') return { valid: false, errors: ['packet-required'] };
    if (packet.abiVersion !== ABI_VERSION) errors.push('abi-version-mismatch');
    if (!Number.isSafeInteger(packet.frameId) || packet.frameId <= 0) errors.push('frame-id-required');
    if (!Number.isFinite(packet.timestampNs) || packet.timestampNs <= 0) errors.push('timestamp-required');
    const color = packet.color;
    if (!validPlane(color)) errors.push('invalid-color-plane');
    if (validPlane(color)) {
      if (packet.depth && !validPlane(packet.depth, color.width, color.height)) errors.push('invalid-depth-plane');
      if (packet.motionVectors && !validPlane(packet.motionVectors, color.width, color.height)) errors.push('invalid-motion-plane');
      if (packet.motionVectors && !packet.depth) errors.push('motion-requires-depth');
    }
    return { valid: errors.length === 0, errors };
  }

  function resolveFeature(feature, capability, inputs) {
    const caps = capability || {};
    const data = inputs || {};
    if (!caps.rendererIntegrated) return 'REQUIRES_RENDERER_INTEGRATION';
    if (!caps.computeBackend || !data.color) return 'UNAVAILABLE';
    if (feature === 'spatial_sr') return 'EXPERIMENTAL';
    if (feature === 'temporal_sr' || feature === 'frame_generation') {
      return data.depth && data.motionVectors && data.history ? 'EXPERIMENTAL' : 'MISSING_RENDER_INPUTS';
    }
    if (feature === 'denoising' || feature === 'screen_space_ao' || feature === 'screen_space_reflections') {
      return data.depth ? 'EXPERIMENTAL' : 'MISSING_RENDER_INPUTS';
    }
    if (feature === 'hardware_ray_tracing') return caps.vulkan && caps.rayQuery ? 'EXPERIMENTAL' : 'UNAVAILABLE';
    return 'UNAVAILABLE';
  }

  global.PulseGraphicsSDK = Object.freeze({ ABI_VERSION, MAX_DIMENSION, validateFramePacket, resolveFeature });
})(typeof window !== 'undefined' ? window : globalThis);
