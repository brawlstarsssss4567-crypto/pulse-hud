import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = relative => readFile(path.join(root, relative), 'utf8');

test('ONNX Runtime Android dependency and native signed-model runner are wired', async () => {
  const native = await read('native/android/PulseGraphicsInferenceRuntime.java');
  const capabilities = await read('native/android/PulseGraphicsAndroidCapabilities.java');
  assert.ok(native.includes('OrtEnvironment.getAvailableProviders'));
  assert.ok(native.includes('options.addNnapi()'));
  assert.ok(native.includes('options.addXnnpack'));
  assert.ok(native.indexOf('tryOpen(env, model, "XNNPACK")')
    < native.indexOf('tryOpen(env, model, "NNAPI")'),
    'float spatial model should try XNNPACK before NNAPI, then CPU');
  assert.ok(native.includes('spatialModelLoaded'));
  assert.ok(native.includes('rtxDenoiserModelLoaded'));
  assert.ok(native.includes('SHA256withECDSA'));
  assert.ok(native.includes('SHA-256'));
  assert.ok(native.includes('trainingSampleUnit'));
  assert.ok(native.includes('datasetAuditSha256'));
  assert.ok(native.includes('benchmarkInferenceAbi'));
  assert.ok(native.includes('benchmarkTileSize'));
  assert.ok(native.includes('benchmarkPulsePsnrDb'));
  assert.ok(native.includes('m.optDouble("benchmarkPulsePsnrDb",-1.0) < 35.0'));
  assert.ok(native.includes('PINNED_MODEL_PUBLIC_KEY_SHA256'));
  assert.ok(native.includes('MODEL_PUBLIC_KEY_PIN_MISMATCH'));
  assert.ok(native.includes('runX2Tile'));
  assert.ok(native.includes('runX2TileInto'));
  assert.ok(native.includes('inputBuffer = ByteBuffer.allocateDirect'));
  assert.ok(native.includes('enforceMemoryBudget(context, expected)'));
  assert.ok(capabilities.includes('PulseGraphicsInferenceRuntime.readCapabilities'));
  assert.ok(capabilities.includes('lowRamDevice'));
  assert.ok(capabilities.includes('memoryClassMb'));
  assert.ok(capabilities.includes('supports64BitAbi'));
});

test('Native signed-model lifecycle is reachable from Graphics Lab', async () => {
  const apply = await read('../payload/part4/apply-part4.mjs');
  const native = await read('native/android/PulseGraphicsInferenceRuntime.java');
  const lab = await read('www/js/graphics/pulse-graphics-lab.js');
  assert.ok(apply.includes('loadGraphicsModel(PluginCall call)'));
  assert.ok(apply.includes('unloadGraphicsModel(PluginCall call)'));
  assert.ok(apply.includes('loadModel: () => native.loadGraphicsModel()'));
  assert.ok(native.includes('public static synchronized JSObject loadModel'));
  assert.ok(native.includes('public static synchronized JSObject unloadModel'));
  assert.ok(native.includes('getLoadedModel()'));
  const signer = await read('../payload/part4/training/sign_model.py');
  assert.ok(native.includes('ROOT+"keys/pulse-reconstruction-public.der"'));
  assert.ok(signer.includes('keys/"pulse-reconstruction-public.der"'),
    'Android loader and model signer must use the same DER public-key asset path');
  assert.ok(lab.includes('function renderModelState()'));
  assert.ok(lab.includes('function loadModel()'));
  assert.ok(lab.includes('function unloadModel()'));
  assert.ok(lab.includes('pulseGraphicsModelLoad'));
});

test('PULSE native inference refuses model loads under severe thermal or low-memory conditions', async () => {
  const native = await read('native/android/PulseGraphicsInferenceRuntime.java');
  const lab = await read('www/js/graphics/pulse-graphics-lab.js');
  assert.ok(native.includes('getCurrentThermalStatus()'));
  assert.ok(native.includes('THERMAL_STATUS_SEVERE'));
  assert.ok(native.includes('THERMAL_GUARD_BLOCKED'));
  assert.ok(native.includes('memory.lowMemory'));
  assert.ok(native.includes('memory.availMem < requiredBytes'));
  assert.ok(native.includes('INFERENCE_SAFETY_RESERVE_BYTES = 128L * 1024L * 1024L'));
  assert.ok(native.includes('MEMORY_BUDGET_EXCEEDED'));
  assert.ok(lab.includes("modelState.state === 'THERMAL_GUARD_BLOCKED'"));
  assert.ok(lab.includes("modelState.state === 'MEMORY_BUDGET_EXCEEDED'"));
  assert.ok(lab.includes("modelState.state === 'MEMORY_INFO_UNAVAILABLE'"));
  assert.ok(native.includes('THERMAL_STATUS_UNAVAILABLE'));
  assert.ok(lab.includes("modelState.state === 'THERMAL_STATUS_UNAVAILABLE'"));
});

test('PULSE reconstruction training, ONNX export and signing pipeline is present', async () => {
  const training = await read('../payload/part4/training/train_pulse_sr.py');
  const exporter = await read('../payload/part4/training/export_model.py');
  const signer = await read('../payload/part4/training/sign_model.py');
  const model = await read('../payload/part4/training/model.py');
  assert.ok(training.includes('dataset-provenance'));
  assert.ok(training.includes('validation_psnr_db'));
  assert.ok(exporter.includes('torch.onnx.export'));
  assert.ok(exporter.includes('onnx.checker.check_model'));
  assert.ok(exporter.includes('InferenceSession'));
  assert.ok(signer.includes('SECP256R1'));
  assert.ok(signer.includes('SHA256'));
  assert.ok(model.includes('PULSEReconstructionNet'));
});

test('Graphics Lab is wired into the existing Astra UI without replacing the app shell', async () => {
  const html = await read('www/index.html');
  const controls = await read('www/js/native-controls.js');
  assert.ok(html.includes('js/graphics/pulse-graphics-sdk.js'));
  assert.ok(html.includes('js/graphics/pulse-graphics-runtime.js'));
  assert.ok(html.includes('js/graphics/pulse-graphics-lab.js'));
  assert.ok(html.includes('pulseGamingSession'), 'the Part 3 anchor must remain');
  assert.ok(controls.includes('window.PulseGraphicsNative'));
  assert.ok(controls.includes('getGraphicsNative'), 'resolve the native plugin at call time');
  assert.ok(controls.includes("graphicsCall('getGraphicsCapabilities')"));
  assert.ok(controls.includes("graphicsCall('setGraphicsMode', options)"));
  assert.ok(!controls.includes('native.getGraphicsCapabilities'), 'avoid captured-null plugin dereferences');
});

test('Graphics SDK validates input descriptors and rejects incomplete temporal inputs', async () => {
  const sdkSource = await read('www/js/graphics/pulse-graphics-sdk.js');
  assert.ok(sdkSource.includes('validateFramePacket'));
  assert.ok(sdkSource.includes('reverseMotionVectors'));
  assert.ok(sdkSource.includes('depth'));
  assert.ok(sdkSource.includes('ABI_VERSION'));
  assert.ok(sdkSource.includes('MAX_DIMENSION'));
});

test('Graphics Lab never claims settings activate an external game renderer', async () => {
  const lab = await read('www/js/graphics/pulse-graphics-lab.js');
  const sdkSource = await read('www/js/graphics/pulse-graphics-sdk.js');
  const nativeEngine = await read('native/android/PulseGraphicsEngine.java');
  assert.ok(lab.includes('rendererIntegrated'));
  assert.ok(sdkSource.includes('REQUIRES_RENDERER_INTEGRATION'));
  assert.ok(nativeEngine.includes('rendererIntegrated'));
  assert.ok(nativeEngine.includes('STATUS_REQUIRES_RENDERER'));
  assert.ok(!lab.includes('FPS +'), 'do not invent frame-rate gains');
  assert.ok(lab.includes('Renderer не подключён'));
});

test('Graphics shaders expose their required renderer inputs', async () => {
  const base = 'graphics-sdk/v1/shaders/';
  const temporal = await read(base + 'temporal_reconstruct.comp');
  const frameGen = await read(base + 'frame_interpolate.comp');
  const denoise = await read(base + 'denoise.comp');
  const upscale = await read(base + 'spatial_upscale.comp');
  const reflections = await read(base + 'screen_space_reflections.comp');
  const sharpen = await read(base + 'contrast_adaptive_sharpen.comp');
  const ao = await read(base + 'screen_space_ao.comp');
  const gi = await read(base + 'screen_space_indirect.comp');
  const shadows = await read(base + 'screen_space_contact_shadows.comp');
  const lightingComposite = await read(base + 'screen_space_lighting_composite.comp');
  const rayQuery = await read(base + 'hardware_ray_query.comp');
  assert.ok(temporal.includes('motionVectors') && temporal.includes('historyLinearDepth'));
  assert.ok(temporal.includes('sumSquares') && temporal.includes('sigma'), 'temporal clipping must use local variance');
  assert.ok(temporal.includes('resourcesMatch') && temporal.includes('imageSize(outputColor)'), 'temporal inputs must match dispatch extents');
  assert.ok(temporal.includes('depthConfidence') && temporal.includes('motionConfidence'), 'history weight must react to disocclusion and motion');
  assert.ok(temporal.includes('vec4 current = texture(currentColor, uv)'));
  assert.ok(temporal.includes('texelFetch(currentLinearDepth, pixel, 0)')
    && temporal.includes('texelFetch(historyLinearDepth, previousPixel, 0)'),
    'temporal depth rejection must use point samples so silhouettes do not blend depth layers');
  assert.ok(!temporal.includes('texture(currentLinearDepth') && !temporal.includes('texture(historyLinearDepth'),
    'temporal reconstruction must not bilinearly filter depth');
  assert.ok(!temporal.includes('texelFetch(currentColor,pixel,0)'), 'temporal pass must support output sizes larger than the input');
  assert.ok(frameGen.includes('motion0') && frameGen.includes('motion1'));
  assert.ok(frameGen.includes('flowConsistencyLimitPixels') && frameGen.includes('forwardErrorPixels'));
  assert.ok(frameGen.includes('iteration < 3') && frameGen.includes('depthConsistent'),
    'frame interpolation must inverse-warp and reject inconsistent flow/depth');
  assert.ok(frameGen.includes('texelFetch(depth0, depthPixel0, 0)')
    && frameGen.includes('texelFetch(depth1, depthPixel1, 0)')
    && !frameGen.includes('texture(depth0') && !frameGen.includes('texture(depth1'),
    'frame interpolation must point-sample endpoint depth at disocclusion edges');
  assert.ok(denoise.includes('linearDepth'));
  assert.ok(denoise.includes('imageSize(cleanColor)') && denoise.includes('resourcesMatch'),
    'denoising must validate input/output extents before texel fetches');
  assert.ok(denoise.includes('finite4(sampleColor)') && denoise.includes('finite1(depth)'),
    'denoising must reject non-finite color and depth samples');
  assert.ok(upscale.includes('catmullRom'));
  assert.ok(upscale.includes('resourcesMatch') && upscale.includes('Never leave the destination texel undefined'),
    'spatial reconstruction must write a safe fallback when host extents disagree');
  assert.ok(reflections.includes('linearDepth') && reflections.includes('viewNormal'));
  assert.ok(reflections.includes('texelFetch(linearDepth, samplePixel, 0)')
    && !reflections.includes('texture(linearDepth,'), 'SSR depth taps must preserve surface boundaries');
  assert.ok(reflections.includes('texelFetch(viewNormal, samplePixel, 0)')
    && reflections.includes('dot(candidateNormalRaw / candidateNormalLength, -rayDirection)')
    && reflections.includes('facingConfidence'),
    'SSR must reject back-facing hit surfaces and fade grazing-angle confidence');
  assert.ok(sharpen.includes('contrast-adaptive'));
  assert.ok(sharpen.includes('imageSize(sharpenedColor)') && sharpen.includes('resourcesMatch'),
    'sharpening must validate input/output extents');
  assert.ok(sharpen.includes('finite4(sampleColor)') && sharpen.includes('finite1(params.amount)'),
    'sharpening must reject non-finite samples and settings');
  assert.ok(ao.includes('inverseProjection') && ao.includes('viewNormal'));
  assert.ok(ao.includes('texelFetch(linearDepth,samplePixel,0)')
    && !ao.includes('texture(linearDepth,'), 'AO depth taps must preserve surface boundaries');
  assert.ok(gi.includes('sceneColor') && gi.includes('inverseProjection'));
  assert.ok(gi.includes('texelFetch(linearDepth,samplePixel,0)')
    && gi.includes('texelFetch(viewNormal,samplePixel,0)')
    && !gi.includes('texture(linearDepth,'),
    'indirect-light depth and normal taps must stay on the same nearest surface sample');
  assert.ok(shadows.includes('lightDirectionMaxDistance') && shadows.includes('linearDepth'));
  assert.ok(shadows.includes('texelFetch(linearDepth,samplePixel,0)')
    && !shadows.includes('texture(linearDepth,'), 'contact-shadow depth taps must preserve surface boundaries');
  assert.ok(lightingComposite.includes('indirectLight') && lightingComposite.includes('aoTexture'));
  assert.ok(lightingComposite.includes('imageSize(litColor)') && lightingComposite.includes('resourcesMatch'),
    'lighting composite must validate every input extent before texelFetch');
  assert.ok(lightingComposite.includes('finite4(fallbackColor)') && lightingComposite.includes('finite3(result)'),
    'lighting composite must fail safely on non-finite HDR inputs');
  assert.ok(rayQuery.includes('textureSize(viewNormal,0)') && rayQuery.includes('rayQueryInitializeEXT'));
  assert.ok(rayQuery.includes('1.0 - (1.0 - visibility) * intensity'),
    'ray-query intensity must only attenuate occluded pixels; fully lit pixels stay at 1.0');
  const cpp = await read('graphics-sdk/v1/include/pulse_graphics.h');
  const javaEngine = await read('native/android/PulseGraphicsEngine.java');
  assert.ok(cpp.includes('bufferDeviceAddress') && cpp.includes('accelerationStructureBuild'));
  assert.ok(javaEngine.includes('vulkan12OrNewer') && javaEngine.includes('bufferDeviceAddress')
    && javaEngine.includes('accelerationStructureBuild'));
});

test('runtime SDK accepts a valid frame packet and rejects invalid planes', async () => {
  await import('../www/js/graphics/pulse-graphics-sdk.js');
  const sdk = globalThis.PulseGraphicsSDK;
  assert.ok(sdk, 'SDK IIFE should expose the versioned API');
  const frame = {
    abiVersion: sdk.ABI_VERSION,
    frameId: 7,
    timestampNs: 123456789,
    color: { handle: 1, width: 1280, height: 720, format: 'rgba16f' },
    depth: { handle: 2, width: 1280, height: 720, format: 'r16f' },
    normals: { handle: 3, width: 1280, height: 720, format: 'rgba16f' },
    motionVectors: { handle: 4, width: 1280, height: 720, format: 'rg16f' },
    reverseMotionVectors: { handle: 5, width: 1280, height: 720, format: 'rg16f' },
    hasPreviousFrame: true,
    hasNextFrame: true
  };
  assert.deepEqual(sdk.validateFramePacket(frame), { valid: true, errors: [] });
  const badSize = { ...frame, depth: { ...frame.depth, width: 640 } };
  assert.ok(sdk.validateFramePacket(badSize).errors.includes('invalid-depth-plane'));
  const badFormat = { ...frame, motionVectors: { ...frame.motionVectors, format: 'rgba8' } };
  assert.ok(sdk.validateFramePacket(badFormat).errors.includes('invalid-motion-plane'));
  const missingPair = { ...frame, hasNextFrame: false };
  assert.ok(sdk.validateFramePacket(missingPair).errors.includes('bidirectional-motion-requires-frame-pair'));
  const oversized = { ...frame, color: { ...frame.color, width: 9000 } };
  assert.ok(sdk.validateFramePacket(oversized).errors.includes('invalid-color-plane'));
});

test('runtime feature gating requires reverse motion, pacing, normals and acceleration structures', async () => {
  await import('../www/js/graphics/pulse-graphics-sdk.js');
  const sdk = globalThis.PulseGraphicsSDK;
  const caps = {
    rendererIntegrated: false, computeBackend: true, vulkan: true, vulkan12OrNewer: true,
    rayQuery: true, accelerationStructures: true, bufferDeviceAddress: true,
    accelerationStructureBuild: true, framePacing: true
  };
  const full = {
    color: true, depth: true, normals: true, motionVectors: true,
    reverseMotionVectors: true, history: true, previousFrame: true, nextFrame: true
  };
  assert.equal(sdk.resolveFeature('frame_generation', caps, full), 'REQUIRES_RENDERER_INTEGRATION');
  caps.rendererIntegrated = true;
  assert.equal(sdk.resolveFeature('spatial_sr', caps, full), 'MODEL_NOT_LOADED');
  caps.spatialModelLoaded = true;
  assert.equal(sdk.resolveFeature('spatial_sr', caps, full), 'EXPERIMENTAL');
  assert.equal(sdk.resolveFeature('denoising', caps, full), 'MODEL_NOT_LOADED');
  caps.rtxDenoiserModelLoaded = true;
  assert.equal(sdk.resolveFeature('denoising', caps, full), 'MISSING_RENDER_INPUTS');
  const denoiseInputs = { ...full, linearHdrColor: true, diffuseAlbedo: true };
  assert.equal(sdk.resolveFeature('denoising', caps, denoiseInputs), 'EXPERIMENTAL');
  assert.equal(sdk.resolveFeature('frame_generation', caps, full), 'EXPERIMENTAL');
  assert.equal(sdk.resolveFeature('frame_generation', caps, { ...full, reverseMotionVectors: false }), 'MISSING_RENDER_INPUTS');
  caps.framePacing = false;
  assert.equal(sdk.resolveFeature('frame_generation', caps, full), 'MISSING_RENDER_INPUTS');
  caps.framePacing = true;
  assert.equal(sdk.resolveFeature('screen_space_reflections', caps, { ...full, normals: false }), 'MISSING_RENDER_INPUTS');
  assert.equal(sdk.resolveFeature('screen_space_ao', caps, { ...full, normals: false }), 'MISSING_RENDER_INPUTS');
  assert.equal(sdk.resolveFeature('screen_space_ao', caps, full), 'EXPERIMENTAL');
  assert.equal(sdk.resolveFeature('screen_space_gi', caps, full), 'EXPERIMENTAL');
  assert.equal(sdk.resolveFeature('screen_space_contact_shadows', caps, { ...full, depth: false }), 'MISSING_RENDER_INPUTS');
  assert.equal(sdk.resolveFeature('hardware_ray_tracing', caps, { ...full, depth: false }), 'MISSING_RENDER_INPUTS');
  assert.equal(sdk.resolveFeature('hardware_ray_tracing', caps, { ...full, normals: false }), 'MISSING_RENDER_INPUTS');
  assert.equal(sdk.resolveFeature('hardware_ray_tracing', caps, full), 'EXPERIMENTAL');
  caps.accelerationStructures = false;
  assert.equal(sdk.resolveFeature('hardware_ray_tracing', caps, full), 'UNAVAILABLE');
  caps.accelerationStructures = true;
  caps.bufferDeviceAddress = false;
  assert.equal(sdk.resolveFeature('hardware_ray_tracing', caps, full), 'UNAVAILABLE');
  caps.bufferDeviceAddress = true;
  caps.accelerationStructureBuild = false;
  assert.equal(sdk.resolveFeature('hardware_ray_tracing', caps, full), 'UNAVAILABLE');
  caps.accelerationStructureBuild = true;
  caps.vulkan12OrNewer = false;
  assert.equal(sdk.resolveFeature('hardware_ray_tracing', caps, full), 'UNAVAILABLE');
});


test('PULSE neural runtime validates signed model manifests and applies safe backend fallbacks', async () => {
  await import('../www/js/graphics/pulse-graphics-runtime.js');
  const runtime = globalThis.PulseGraphicsRuntime;
  assert.ok(runtime);
  const model = {
    abiVersion: runtime.ABI_VERSION, modelId: 'pulse.reconstruction.mobile',
    version: '1.0.0', modelBytes: 32 * 1024 * 1024, maxTensorBytes: 16 * 1024 * 1024,
    inputWidth: 1280, inputHeight: 720, inputChannels: 4, precision: 'fp16',
    sha256: 'a'.repeat(64), signatureVerified: true
  };
  assert.deepEqual(runtime.validateModelManifest(model), { valid: true, errors: [] });
  const caps = { runtimeConnected: true, signatureVerifierAvailable: true, providers: {
    nnapi: { available: true, fp16: true, maxAllocationBytes: 64 * 1024 * 1024 },
    xnnpack: { available: true, fp16: true, maxAllocationBytes: 64 * 1024 * 1024 },
    cpu: { available: true, fp16: true, maxAllocationBytes: 64 * 1024 * 1024 }
  } };
  assert.equal(runtime.selectInferenceBackend(caps, model, {}).backend, 'nnapi');
  assert.equal(runtime.selectInferenceBackend(caps, model, { thermal: 'critical' }).status, 'THERMAL_BLOCKED');
  assert.equal(runtime.selectInferenceBackend(caps, { ...model, signatureVerified: false }, {}).status, 'INVALID_MODEL');
  const noNnapi = { ...caps, providers: { ...caps.providers, nnapi: { ...caps.providers.nnapi, available: false } } };
  assert.equal(runtime.selectInferenceBackend(noNnapi, model, { preference: ['nnapi'] }).status, 'NO_COMPATIBLE_BACKEND');
});

test('PULSE GPU resource budget preserves an OEM safety reserve', async () => {
  await import('../www/js/graphics/pulse-graphics-runtime.js');
  const runtime = globalThis.PulseGraphicsRuntime;
  const state = { budgetBytes: 1024, safetyReserveBytes: 128, usedBytes: 0 };
  const accepted = runtime.reserveBudget(state, 512);
  assert.equal(accepted.ok, true);
  assert.equal(accepted.usedBytes, 512);
  assert.equal(runtime.reserveBudget({ ...state, usedBytes: accepted.usedBytes }, 400).reason, 'budget-exceeded');
});

test('Part 4 apply script installs the second-stage runtime SDK', async () => {
  const apply = await read('../payload/part4/apply-part4.mjs');
  assert.ok(apply.includes("pulse-graphics-runtime.js"));
  const capabilities = await read('native/android/PulseGraphicsAndroidCapabilities.java');
  assert.ok(capabilities.includes('inferenceRuntimeConnected'));
  assert.ok(capabilities.includes('ONNX_RUNTIME_CONNECTED'));
  assert.ok(capabilities.includes('REQUIRES_NATIVE_VULKAN_RENDERER_PROBE'));
});


test('Part 4 installs an independent signed RTX Neural Android runtime and bridge', async () => {
  const apply = await read('../payload/part4/apply-part4.mjs');
  const runtime = await read('../payload/part4/PulseRtxDenoiserRuntime.java');
  const contract = await read('../payload/part4/PulseRtxDenoiserContract.java');
  const lab = await read('../payload/part4/pulse-graphics-lab.js');
  assert.ok(apply.includes("'PulseRtxDenoiserRuntime.java'"));
  assert.ok(apply.includes("'PulseModelMemoryBudget.java'"));
  assert.ok(apply.includes("'PulseRtxDenoiserContract.java', 'PulseRtxDenoiserRuntime.java'"));
  assert.ok(apply.includes('getRtxDenoiserModelState'));
  assert.ok(apply.includes('loadRtxDenoiserModel'));
  assert.ok(apply.includes('unloadRtxDenoiserModel'));
  assert.ok(runtime.includes('SHA256withECDSA'));
  assert.ok(runtime.includes('PINNED_RTX_MODEL_PUBLIC_KEY_SHA256'));
  assert.ok(runtime.includes('runDenoiseTileInto'));
  assert.ok(runtime.includes('PulseRtxDenoiserContract.isValidManifest'));
  assert.ok(/put\("productionEligible",\s*false\)/.test(runtime));
  assert.ok(/manifest\.optInt\("schemaVersion",\s*-1\)\s*!=\s*1/.test(runtime));
  assert.ok(runtime.includes('"ECDSA_P256_SHA256".equals(manifest.optString("signingAlgorithm", ""))'));
  assert.ok(runtime.includes('catch (Exception | LinkageError error)'));
  assert.ok(contract.includes('RESEARCH_QUALITY_PASS'));
  assert.ok(contract.includes('trainingTiles >= 1_000_000L'));
  assert.ok(contract.includes('independentTestScenes >= 100'));
  assert.ok(lab.includes('pulseGraphicsRtxDenoiser'));
});
