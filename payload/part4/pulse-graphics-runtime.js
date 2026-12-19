(function (global) {
  'use strict';
  const ABI_VERSION = 1;
  const MAX_DIMENSION = 8192;
  const MAX_MODEL_BYTES = 512 * 1024 * 1024;
  const PRECISIONS = new Set(['int8', 'fp16', 'fp32']);
  const BACKENDS = ['nnapi', 'xnnpack', 'cpu'];
  const THERMAL_BLOCK = new Set(['severe', 'critical']);

  function safePositiveInt(value, max) {
    return Number.isSafeInteger(value) && value > 0 && value <= max;
  }

  function validateModelManifest(model) {
    const errors = [];
    if (!model || typeof model !== 'object') return { valid: false, errors: ['model-required'] };
    if (model.abiVersion !== ABI_VERSION) errors.push('abi-version-mismatch');
    if (typeof model.modelId !== 'string' || !/^[a-z0-9][a-z0-9._-]{1,63}$/i.test(model.modelId))
      errors.push('invalid-model-id');
    if (typeof model.version !== 'string' || !/^\d+\.\d+\.\d+$/.test(model.version))
      errors.push('invalid-model-version');
    if (!safePositiveInt(model.modelBytes, MAX_MODEL_BYTES)) errors.push('invalid-model-size');
    if (!safePositiveInt(model.maxTensorBytes, MAX_MODEL_BYTES)) errors.push('invalid-tensor-size');
    if (!safePositiveInt(model.inputWidth, MAX_DIMENSION) || !safePositiveInt(model.inputHeight, MAX_DIMENSION))
      errors.push('invalid-input-extent');
    if (!Number.isInteger(model.inputChannels) || model.inputChannels < 1 || model.inputChannels > 4)
      errors.push('invalid-input-channels');
    if (!PRECISIONS.has(model.precision)) errors.push('unsupported-precision');
    if (typeof model.sha256 !== 'string' || !/^[a-f0-9]{64}$/i.test(model.sha256))
      errors.push('invalid-model-digest');
    if (model.signatureVerified !== true) errors.push('model-signature-not-verified');
    return { valid: errors.length === 0, errors };
  }

  function selectInferenceBackend(capabilities, model, policy) {
    const manifest = validateModelManifest(model);
    if (!manifest.valid) return { status: 'INVALID_MODEL', backend: 'none', errors: manifest.errors };
    const caps = capabilities || {};
    const options = policy || {};
    const thermal = String(options.thermal || 'unknown').toLowerCase();
    if (THERMAL_BLOCK.has(thermal)) return { status: 'THERMAL_BLOCKED', backend: 'none', errors: [] };
    if (caps.runtimeConnected !== true || caps.signatureVerifierAvailable !== true)
      return { status: 'RUNTIME_UNAVAILABLE', backend: 'none', errors: [] };

    const preference = Array.isArray(options.preference) ? options.preference : BACKENDS;
    const allowed = new Set(BACKENDS);
    for (const backend of preference) {
      if (!allowed.has(backend)) continue;
      const provider = caps.providers && caps.providers[backend];
      if (!provider || provider.available !== true || !Number.isSafeInteger(provider.maxAllocationBytes))
        continue;
      if (model.modelBytes > provider.maxAllocationBytes || model.maxTensorBytes > provider.maxAllocationBytes)
        continue;
      if (model.precision === 'fp16' && provider.fp16 !== true) continue;
      if (model.precision === 'int8' && provider.int8 !== true) continue;
      if (model.precision === 'fp32' && provider.fp32 !== true) continue;
      return { status: 'EXPERIMENTAL_READY', backend, errors: [] };
    }
    return { status: 'NO_COMPATIBLE_BACKEND', backend: 'none', errors: [] };
  }

  function reserveBudget(state, bytes) {
    if (!state || !Number.isSafeInteger(bytes) || bytes <= 0) return { ok: false, reason: 'invalid-request' };
    const budget = state.budgetBytes;
    const reserve = state.safetyReserveBytes || 0;
    const used = state.usedBytes || 0;
    if (!Number.isSafeInteger(budget) || !Number.isSafeInteger(reserve) || !Number.isSafeInteger(used)
      || budget < 0 || reserve < 0 || used < 0 || reserve > budget || used > budget)
      return { ok: false, reason: 'invalid-budget-state' };
    if (bytes > budget - reserve - used) return { ok: false, reason: 'budget-exceeded' };
    return { ok: true, usedBytes: used + bytes, remainingBytes: budget - reserve - used - bytes };
  }

  global.PulseGraphicsRuntime = Object.freeze({
    ABI_VERSION, MAX_MODEL_BYTES, validateModelManifest, selectInferenceBackend, reserveBudget
  });
})(typeof window !== 'undefined' ? window : globalThis);
