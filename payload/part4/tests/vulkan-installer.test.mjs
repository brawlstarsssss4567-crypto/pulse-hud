import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, writeFile, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const repositoryRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const payloadRoot = path.join(repositoryRoot, 'payload', 'part4');

test('Part 4 installer wires the native Vulkan probe and CMake Gradle target', async () => {
  const root = await mkdtemp(path.join(tmpdir(), 'pulse-vulkan-installer-'));
  try {
    await mkdir(path.join(root, 'native/android'), { recursive: true });
    await mkdir(path.join(root, 'scripts'), { recursive: true });
    await mkdir(path.join(root, 'www/js'), { recursive: true });
    await mkdir(path.join(root, 'android/app'), { recursive: true });

    await writeFile(
      path.join(root, 'native/android/PulseTelemetryPlugin.java'),
      'package ru.pulse.hud;\n    @PluginMethod public void requestUsageAccess(PluginCall call) {\n    }\n',
      'utf8'
    );
    await writeFile(
      path.join(root, 'scripts/install-native.mjs'),
      "const nativeSources = ['PulseProfileEngine.java', 'PulseAdpfController.java', 'PulseGamingEngine.java', 'PulseUsageEventState.java'];\n",
      'utf8'
    );
    await writeFile(
      path.join(root, 'www/js/native-controls.js'),
      'let gamingModeDirty = false;\n',
      'utf8'
    );
    await writeFile(path.join(root, 'www/index.html'), '<html><body></body></html>\n', 'utf8');
    await writeFile(
      path.join(root, 'android/app/build.gradle'),
      "plugins { id 'com.android.application' }\nandroid {\n    defaultConfig {\n        minSdkVersion 22\n    }\n}\ndependencies {\n}\n",
      'utf8'
    );

    const apply = spawnSync(
      process.execPath,
      [path.join(payloadRoot, 'apply-part4.mjs'), root],
      { cwd: repositoryRoot, encoding: 'utf8' }
    );
    assert.equal(apply.status, 0, apply.stderr || apply.stdout);

    const installerPath = path.join(root, 'scripts/install-native.mjs');
    const installerSyntax = spawnSync(process.execPath, ['--check', installerPath], {
      cwd: root,
      encoding: 'utf8'
    });
    assert.equal(installerSyntax.status, 0, installerSyntax.stderr || installerSyntax.stdout);

    const install = spawnSync(process.execPath, [installerPath], {
      cwd: root,
      encoding: 'utf8'
    });
    assert.equal(install.status, 0, install.stderr || install.stdout);

    const gradle = await readFile(path.join(root, 'android/app/build.gradle'), 'utf8');
    assert.match(gradle, /externalNativeBuild\s*\{/);
    assert.match(gradle, /src\/main\/cpp\/CMakeLists\.txt/);
    assert.match(gradle, /ndkVersion\s+["']27\.2\.12479018["']/);
    assert.match(gradle, /com\.microsoft\.onnxruntime:onnxruntime-android:1\.18\.0/);

    const cpp = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_vulkan_probe.cpp'), 'utf8');
    assert.match(cpp, /VK_QUEUE_COMPUTE_BIT/);
    assert.match(cpp, /vkCreateInstance/);
    assert.match(cpp, /pulseRunVectorAddComputeSmokeTest/);
    assert.doesNotMatch(cpp, /struct ComputeFunctions/);
    const cpuReferenceHeader = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_compute_reference.h'), 'utf8');
    assert.match(cpuReferenceHeader, /pulseValidateVectorAddReferenceOutput/);
    const cpuReferenceSource = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_compute_reference.cpp'), 'utf8');
    assert.match(cpuReferenceSource, /pulseInitializeVectorAddReferenceBuffer/);
    const computeHeader = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_vulkan_compute.h'), 'utf8');
    assert.match(computeHeader, /struct PulseComputeExecutionResult/);
    assert.match(computeHeader, /pulseRunVectorAddComputeSmokeTest/);
    const computeSource = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_vulkan_compute.cpp'), 'utf8');
    assert.match(computeSource, /functions\.cmdDispatch/);
    assert.match(computeSource, /pulseInitializeVectorAddReferenceBuffer/);
    assert.match(computeSource, /pulseValidateVectorAddReferenceOutput/);
    assert.match(computeSource, /cpuValidationStart/);
    const probeAdapter = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_vulkan_probe.cpp'), 'utf8');
    assert.match(probeAdapter, /pulseRunVectorAddComputeSmokeTest/);
    const probeForImageGate = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_vulkan_probe.cpp'), 'utf8');
    assert.match(probeForImageGate, /vkGetPhysicalDeviceFormatProperties/);
    assert.match(probeForImageGate, /VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT/);
    assert.match(probeForImageGate, /VK_FORMAT_FEATURE_TRANSFER_SRC_BIT/);
    assert.match(probeForImageGate, /VK_FORMAT_FEATURE_TRANSFER_DST_BIT/);
    assert.match(probeForImageGate, /pulseRunImageTransformComputeSmokeTest/);
    const runtimeReport = await readFile(path.join(root, 'native/android/PulseGraphicsRuntimeCapabilityReport.java'), 'utf8');
    assert.match(runtimeReport, /vulkan\.put\("imageCompute", imageCompute\)/);
    assert.match(runtimeReport, /"pixelsValidated"/);
    assert.match(runtimeReport, /"inputImageAllocationBytes"/);
    assert.match(runtimeReport, /"gpuTimestampDurationNs"/);
    assert.match(runtimeReport, /"gpuTimestampStatus"/);
    const imageComputeHeader = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_vulkan_image_compute.h'), 'utf8');
    assert.match(imageComputeHeader, /struct PulseImageComputeResult/);
    assert.match(imageComputeHeader, /pulseRunImageTransformComputeSmokeTest/);
    const imageComputeSource = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_vulkan_image_compute.cpp'), 'utf8');
    assert.match(imageComputeSource, /VK_IMAGE_USAGE_STORAGE_BIT/);
    assert.match(imageComputeSource, /cmdDispatch\(commandBuffer, 2, 2, 1\)/);
    assert.match(imageComputeSource, /pulseValidateImageTransformReference/);
    assert.match(imageComputeSource, /vkCreateQueryPool/);
    assert.match(imageComputeSource, /vkCmdWriteTimestamp/);
    assert.match(imageComputeSource, /vkGetQueryPoolResults/);
    assert.match(imageComputeSource, /gpuTimestampStatus/);
    assert.match(imageComputeSource, /VK_QUERY_RESULT_64_BIT/);
    assert.match(imageComputeSource, /timestampMask/);
    const imageShader = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_image_transform.comp'), 'utf8');
    assert.match(imageShader, /local_size_x = 8, local_size_y = 8/);
    assert.match(imageShader, /rgba8/);
    assert.match(imageShader, /imageStore\(outputImage/);
    const imageReferenceHeader = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_image_reference.h'), 'utf8');
    assert.match(imageReferenceHeader, /pulseValidateImageTransformReference/);
    const imageReferenceSource = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_image_reference.cpp'), 'utf8');
    assert.match(imageReferenceSource, /pulseInitializeImageTransformReference/);
    const shader = await readFile(path.join(root, 'android/app/src/main/cpp/pulse_vector_add.comp'), 'utf8');
    assert.match(shader, /local_size_x = 64/);
    assert.match(shader, /pulseData\.values\[pulseParams\.offsetOutput \+ index\]/);
    const embedScript = await readFile(path.join(root, 'android/app/src/main/cpp/embed_spirv.cmake'), 'utf8');
    assert.match(embedScript, /SPIRV_MAGIC/);
    const cmake = await readFile(path.join(root, 'android/app/src/main/cpp/CMakeLists.txt'), 'utf8');
    assert.match(cmake, /glslc/);
    assert.match(cmake, /pulse_vector_add\.comp/);
    const javaProbe = await readFile(path.join(root, 'native/android/PulseGraphicsVulkanProbe.java'), 'utf8');
    assert.match(javaProbe, /System\.loadLibrary\("pulse_vulkan_probe"\)/);
    assert.match(javaProbe, /private static JSONObject cachedResult/);
    assert.match(javaProbe, /public static synchronized JSONObject read\(\)/);
    assert.match(javaProbe, /fallback\.put\("computeShader", compute\)/);
    assert.match(javaProbe, /"hostSubmitToFenceDurationNs"/);
    assert.match(javaProbe, /"cpuReferenceValidationDurationNs"/);
    assert.match(javaProbe, /fallback\.put\("imageComputeFormat", imageFormat\)/);
    assert.match(javaProbe, /fallback\.put\("imageCompute", imageCompute\)/);
    assert.match(javaProbe, /"gpuTimestampDurationNs"/);
    assert.match(javaProbe, /"VK_FORMAT_R8G8B8A8_UNORM"/);
    const plugin = await readFile(path.join(root, 'native/android/PulseTelemetryPlugin.java'), 'utf8');
    assert.match(plugin, /PulseGraphicsCapabilityProbe/);
    assert.match(plugin, /Thread probe = new Thread/);
    const controls = await readFile(path.join(root, 'www/js/native-controls.js'), 'utf8');
    assert.match(controls, /getGraphicsCapabilityReport/);
    const jsSyntax = spawnSync(process.execPath, ['--check', path.join(root, 'www/js/native-controls.js')], {
      cwd: root,
      encoding: 'utf8'
    });
    assert.equal(jsSyntax.status, 0, jsSyntax.stderr || jsSyntax.stdout);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
