(function (global) {
  'use strict';
  const ABI_VERSION = 1;
  const MAX_DIMENSION = 8192;
  const FORMATS = new Set(['rgba8', 'rgba16f', 'rg16f', 'r16f']);

  function validPlane(plane, expectedWidth, expectedHeight, expectedFormat) {
    return Boolean(plane && Number.isInteger(plane.handle) && plane.handle > 0
      && Number.isInteger(plane.width) && plane.width > 0 && plane.width <= MAX_DIMENSION
      && Number.isInteger(plane.height) && plane.height > 0 && plane.height <= MAX_DIMENSION
      && FORMATS.has(plane.format)
      && (!expectedFormat || plane.format === expectedFormat)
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
    const validColor = validPlane(color) && (color.format === 'rgba8' || color.format === 'rgba16f');
    if (!validColor) errors.push('invalid-color-plane');
    if (validColor) {
      const width = color.width;
      const height = color.height;
      if (packet.depth && !validPlane(packet.depth, width, height, 'r16f')) errors.push('invalid-depth-plane');
      if (packet.normals && !validPlane(packet.normals, width, height, 'rgba16f')) errors.push('invalid-normal-plane');
      if (packet.motionVectors && !validPlane(packet.motionVectors, width, height, 'rg16f')) errors.push('invalid-motion-plane');
      if (packet.reverseMotionVectors && !validPlane(packet.reverseMotionVectors, width, height, 'rg16f')) errors.push('invalid-reverse-motion-plane');
      if (packet.motionVectors && !packet.depth) errors.push('motion-requires-depth');
      if (packet.reverseMotionVectors && (!packet.depth || !packet.motionVectors
        || !packet.hasPreviousFrame || !packet.hasNextFrame)) errors.push('bidirectional-motion-requires-frame-pair');
    }
    return { valid: errors.length === 0, errors };
  }

  function resolveFeature(feature, capability, inputs) {
    const caps = capability || {};
    const data = inputs || {};
    if (!caps.rendererIntegrated) return 'REQUIRES_RENDERER_INTEGRATION';
    if (!caps.computeBackend || !data.color) return 'UNAVAILABLE';
    if (feature === 'spatial_sr') return caps.spatialModelLoaded === true ? 'EXPERIMENTAL' : 'MODEL_NOT_LOADED';
    if (feature === 'temporal_sr') {
      return data.depth && data.motionVectors && data.history && data.previousFrame
        ? 'EXPERIMENTAL' : 'MISSING_RENDER_INPUTS';
    }
    if (feature === 'frame_generation') {
      return data.depth && data.motionVectors && data.reverseMotionVectors && data.history
        && data.previousFrame && data.nextFrame && caps.framePacing
        ? 'EXPERIMENTAL' : 'MISSING_RENDER_INPUTS';
    }
    if (feature === 'denoising') {
      if (caps.rtxDenoiserModelLoaded !== true) return 'MODEL_NOT_LOADED';
      return data.linearHdrColor && data.depth && data.normals && data.diffuseAlbedo
        ? 'EXPERIMENTAL' : 'MISSING_RENDER_INPUTS';
    }
    if (feature === 'screen_space_ao') {
      return data.depth && data.normals ? 'EXPERIMENTAL' : 'MISSING_RENDER_INPUTS';
    }
    if (feature === 'screen_space_reflections' || feature === 'screen_space_gi'
      || feature === 'screen_space_contact_shadows') {
      return data.depth && data.normals ? 'EXPERIMENTAL' : 'MISSING_RENDER_INPUTS';
    }
    if (feature === 'hardware_ray_tracing') {
      if (!caps.vulkan || !caps.vulkan12OrNewer || !caps.rayQuery
        || !caps.accelerationStructures || !caps.bufferDeviceAddress
        || !caps.accelerationStructureBuild) return 'UNAVAILABLE';
      return data.depth && data.normals ? 'EXPERIMENTAL' : 'MISSING_RENDER_INPUTS';
    }
    return 'UNAVAILABLE';
  }

  global.PulseGraphicsSDK = Object.freeze({ ABI_VERSION, MAX_DIMENSION, validateFramePacket, resolveFeature });
})(typeof window !== 'undefined' ? window : globalThis);
