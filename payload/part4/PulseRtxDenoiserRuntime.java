package ru.pulse.hud;

import android.app.ActivityManager;
import android.content.Context;
import android.os.Build;
import android.os.PowerManager;
import android.util.Base64;
import ai.onnxruntime.*;
import com.getcapacitor.JSObject;
import org.json.JSONObject;
import java.io.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.security.*;
import java.security.spec.X509EncodedKeySpec;
import java.util.Collections;
import java.util.EnumSet;
import java.util.Locale;

/**
 * Independent, signed ONNX runtime for PULSE RTX Neural Denoiser.
 * This is a research inference component; it is not a GPU ray-tracing backend
 * and is never represented as production-ready or as a third-party game hook.
 */
public final class PulseRtxDenoiserRuntime {
    private static final String ROOT = "pulse-models/rtx-neural/";
    private static final String MODEL = ROOT + "model.onnx";
    private static final String MANIFEST = ROOT + "manifest.json";
    private static final String SIGNATURE = ROOT + "manifest.sig";
    private static final String PUBLIC_KEY = ROOT + "keys/pulse-rtx-neural-public.der";
    // Replaced only by an Android build using the repository's owner-pinned Actions variable.
    private static final String PINNED_RTX_MODEL_PUBLIC_KEY_SHA256 = "__PULSE_RTX_MODEL_PUBLIC_KEY_SHA256__";
    private static final long MAX_MODEL_BYTES = 128L * 1024L * 1024L;
    private static final long MEMORY_MULTIPLIER = 3L;
    private static final long SAFETY_RESERVE_BYTES = 96L * 1024L * 1024L;
    private static final int MAX_MANIFEST_BYTES = 65536;
    private static final int TILE = PulseRtxDenoiserContract.TILE_SIZE;
    private static final int INPUT_COUNT = 10 * TILE * TILE;
    private static final int OUTPUT_COUNT = 3 * TILE * TILE;
    private static LoadedModel activeModel;
    private static String activeState = "NOT_LOADED";

    private PulseRtxDenoiserRuntime() { }

    public static synchronized JSObject getModelState(Context context) {
        JSObject result = new JSObject();
        boolean present = hasPackageAssets(context);
        result.put("loaded", activeModel != null);
        result.put("state", activeState);
        result.put("provider", activeModel == null ? "none" : activeModel.getProviderName());
        result.put("packagePresent", present);
        result.put("packageState", present ? "SIGNED_RTX_PACKAGE_PRESENT_UNVERIFIED" : "RTX_MODEL_WEIGHTS_NOT_BUNDLED");
        result.put("inputAbi", PulseRtxDenoiserContract.INPUT_ABI);
        result.put("productionEligible", false);
        return result;
    }

    public static synchronized LoadedModel getLoadedModel() {
        return activeModel;
    }

    public static synchronized JSObject loadModel(Context context) {
        JSObject result;
        if (activeModel != null) return getModelState(context);
        try {
            activeModel = loadVerifiedModel(context.getApplicationContext());
            activeState = "LOADED_RESEARCH_MODEL";
            result = getModelState(context);
        } catch (Exception | LinkageError error) {
            activeState = classify(error);
            result = getModelState(context);
            result.put("reason", error.getMessage() == null ? error.getClass().getSimpleName() : error.getMessage());
        }
        return result;
    }

    public static synchronized JSObject unloadModel(Context context) {
        if (activeModel != null) {
            activeModel.close();
            activeModel = null;
        }
        activeState = "NOT_LOADED";
        JSObject result = getModelState(context);
        result.put("unloaded", true);
        return result;
    }

    private static String classify(Throwable error) {
        String reason = error.getMessage() == null ? "" : error.getMessage();
        if ("THERMAL_GUARD_BLOCKED".equals(reason)) return "THERMAL_GUARD_BLOCKED";
        if ("MEMORY_BUDGET_EXCEEDED".equals(reason)) return "MEMORY_BUDGET_EXCEEDED";
        if ("MEMORY_INFO_UNAVAILABLE".equals(reason)) return "MEMORY_INFO_UNAVAILABLE";
        if ("THERMAL_STATUS_UNAVAILABLE".equals(reason)) return "THERMAL_STATUS_UNAVAILABLE";
        if (error instanceof FileNotFoundException) return "MODEL_PACKAGE_MISSING";
        if (error instanceof SecurityException) return "MODEL_PACKAGE_REJECTED";
        if ("NO_COMPATIBLE_INFERENCE_PROVIDER".equals(reason)) return "NO_COMPATIBLE_INFERENCE_PROVIDER";
        return "MODEL_LOAD_FAILED";
    }

    private static boolean hasPackageAssets(Context context) {
        if (context == null) return false;
        try (InputStream a = context.getAssets().open(MODEL);
             InputStream b = context.getAssets().open(MANIFEST);
             InputStream c = context.getAssets().open(SIGNATURE);
             InputStream d = context.getAssets().open(PUBLIC_KEY)) {
            return true;
        } catch (Exception ignored) {
            return false;
        }
    }

    private static LoadedModel loadVerifiedModel(Context context) throws Exception {
        enforceThermalGuard(context);
        File model = verifyAndStage(context);
        OrtEnvironment environment = OrtEnvironment.getEnvironment();
        EnumSet<OrtProvider> providers = OrtEnvironment.getAvailableProviders();

        // Prefer XNNPACK for this FP32 convolutional model, then NNAPI, then CPU.
        if (providers.contains(OrtProvider.XNNPACK)) {
            LoadedModel loaded = tryOpen(environment, model, "XNNPACK", context);
            if (loaded != null) return loaded;
        }
        if (providers.contains(OrtProvider.NNAPI)) {
            LoadedModel loaded = tryOpen(environment, model, "NNAPI", context);
            if (loaded != null) return loaded;
        }
        if (providers.contains(OrtProvider.CPU)) {
            LoadedModel loaded = tryOpen(environment, model, "CPU", context);
            if (loaded != null) return loaded;
        }
        throw new IllegalStateException("NO_COMPATIBLE_INFERENCE_PROVIDER");
    }

    private static void enforceThermalGuard(Context context) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return;
        PowerManager power = (PowerManager) context.getSystemService(Context.POWER_SERVICE);
        if (power == null) throw new IllegalStateException("THERMAL_STATUS_UNAVAILABLE");
        if (power.getCurrentThermalStatus() >= PowerManager.THERMAL_STATUS_SEVERE) {
            throw new IllegalStateException("THERMAL_GUARD_BLOCKED");
        }
    }

    private static void enforceMemoryBudget(Context context, long modelBytes) {
        if (modelBytes <= 0L || modelBytes > (Long.MAX_VALUE - SAFETY_RESERVE_BYTES) / MEMORY_MULTIPLIER) {
            throw new IllegalStateException("MEMORY_BUDGET_EXCEEDED");
        }
        long required = modelBytes * MEMORY_MULTIPLIER + SAFETY_RESERVE_BYTES;
        ActivityManager manager = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
        if (manager == null) throw new IllegalStateException("MEMORY_INFO_UNAVAILABLE");
        ActivityManager.MemoryInfo memory = new ActivityManager.MemoryInfo();
        manager.getMemoryInfo(memory);
        if (memory.lowMemory || memory.availMem < required) {
            throw new IllegalStateException("MEMORY_BUDGET_EXCEEDED");
        }
        boolean largeHeap = (context.getApplicationInfo().flags
            & android.content.pm.ApplicationInfo.FLAG_LARGE_HEAP) != 0;
        if (!PulseModelMemoryBudget.permits(
                required, manager.getMemoryClass(), manager.getLargeMemoryClass(), largeHeap)) {
            throw new IllegalStateException("MEMORY_BUDGET_EXCEEDED");
        }
    }

    private static File verifyAndStage(Context context) throws Exception {
        byte[] manifestBytes;
        byte[] signatureBytes;
        byte[] keyBytes;
        try (InputStream in = context.getAssets().open(MANIFEST)) {
            manifestBytes = readLimited(in, MAX_MANIFEST_BYTES);
        }
        try (InputStream in = context.getAssets().open(SIGNATURE)) {
            signatureBytes = Base64.decode(
                new String(readLimited(in, 8192), StandardCharsets.US_ASCII).trim(),
                Base64.DEFAULT
            );
        }
        try (InputStream in = context.getAssets().open(PUBLIC_KEY)) {
            keyBytes = readLimited(in, 16384);
        }

        String keyFingerprint = toHex(MessageDigest.getInstance("SHA-256").digest(keyBytes));
        if (!PINNED_RTX_MODEL_PUBLIC_KEY_SHA256.matches("[a-fA-F0-9]{64}")
            || !PINNED_RTX_MODEL_PUBLIC_KEY_SHA256.equalsIgnoreCase(keyFingerprint)) {
            throw new SecurityException("RTX_MODEL_PUBLIC_KEY_PIN_MISMATCH");
        }

        PublicKey publicKey = KeyFactory.getInstance("EC").generatePublic(new X509EncodedKeySpec(keyBytes));
        Signature verifier = Signature.getInstance("SHA256withECDSA");
        verifier.initVerify(publicKey);
        verifier.update(manifestBytes);
        if (!verifier.verify(signatureBytes)) {
            throw new SecurityException("RTX model manifest signature is invalid.");
        }

        JSONObject manifest = new JSONObject(new String(manifestBytes, StandardCharsets.UTF_8));
        if (manifest.optInt("schemaVersion", -1) != 1
            || !"ECDSA_P256_SHA256".equals(manifest.optString("signingAlgorithm", ""))) {
            throw new SecurityException("RTX manifest schema or signing algorithm is unsupported.");
        }
        if (!keyFingerprint.equalsIgnoreCase(manifest.optString("signingPublicKeySha256", ""))) {
            throw new SecurityException("RTX manifest signing-key fingerprint mismatch.");
        }
        boolean valid = PulseRtxDenoiserContract.isValidManifest(
            manifest.optString("modelId", ""),
            manifest.optString("version", ""),
            manifest.optString("fileName", ""),
            manifest.optString("inputAbi", ""),
            manifest.optString("inputName", ""),
            manifest.optString("outputName", ""),
            manifest.optInt("inputChannels", -1),
            manifest.optInt("tileWidth", -1),
            manifest.optInt("tileHeight", -1),
            manifest.optInt("outputChannels", -1),
            manifest.optString("precision", ""),
            manifest.optString("status", ""),
            manifest.optString("qualityGate", ""),
            manifest.optBoolean("packageEligible", false),
            manifest.optBoolean("productionEligible", true),
            manifest.optLong("trainingTilesUsed", 0L),
            manifest.optInt("trainingEpochs", 0),
            manifest.optInt("independentTestScenes", 0),
            manifest.optString("sha256", ""),
            manifest.optString("datasetAuditSha256", ""),
            manifest.optString("testManifestSha256", ""),
            manifest.optString("signingPublicKeySha256", ""),
            manifest.optLong("modelBytes", -1L),
            manifest.optDouble("onnxRuntimeParityMaxAbsError", Double.NaN),
            manifest.optDouble("psnrGainOverNoisyDb", Double.NaN),
            manifest.optDouble("meanSsimGain", Double.NaN)
        );
        if (!valid) throw new SecurityException("RTX manifest failed the signed research-package ABI/evidence gate.");

        long expectedBytes = manifest.optLong("modelBytes", -1L);
        enforceMemoryBudget(context, expectedBytes);
        File directory = new File(context.getNoBackupFilesDir(), "pulse-models/rtx-neural");
        if (!directory.exists() && !directory.mkdirs()) throw new IOException("Cannot create RTX model directory.");
        File temporary = new File(directory, "model.onnx.part");
        File target = new File(directory, "model.onnx");
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        long count = 0L;
        try (InputStream in = context.getAssets().open(MODEL);
             FileOutputStream out = new FileOutputStream(temporary, false)) {
            byte[] buffer = new byte[65536];
            int read;
            while ((read = in.read(buffer)) != -1) {
                count += read;
                if (count > MAX_MODEL_BYTES) throw new SecurityException("RTX model exceeds size limit.");
                digest.update(buffer, 0, read);
                out.write(buffer, 0, read);
            }
            out.getFD().sync();
        } catch (Exception error) {
            temporary.delete();
            throw error;
        }
        String actualHash = toHex(digest.digest());
        if (count != expectedBytes || !actualHash.equalsIgnoreCase(manifest.optString("sha256", ""))) {
            temporary.delete();
            throw new SecurityException("RTX model byte size or SHA-256 mismatch.");
        }
        if (target.exists() && !target.delete()) {
            temporary.delete();
            throw new IOException("Cannot replace staged RTX model.");
        }
        if (!temporary.renameTo(target)) {
            temporary.delete();
            throw new IOException("Cannot stage verified RTX model.");
        }
        return target;
    }

    private static LoadedModel tryOpen(
        OrtEnvironment environment, File model, String provider, Context context
    ) {
        OrtSession.SessionOptions options = null;
        OrtSession session = null;
        try {
            options = new OrtSession.SessionOptions();
            if ("NNAPI".equals(provider)) options.addNnapi();
            else if ("XNNPACK".equals(provider)) {
                options.addXnnpack(Collections.singletonMap("intra_op_num_threads", "2"));
            }
            session = environment.createSession(model.getAbsolutePath(), options);
            if (!session.getInputNames().contains(PulseRtxDenoiserContract.INPUT_NAME)
                || !session.getOutputNames().contains(PulseRtxDenoiserContract.OUTPUT_NAME)) {
                session.close();
                options.close();
                return null;
            }
            return new LoadedModel(session, options, provider, context.getApplicationContext());
        } catch (Exception | LinkageError error) {
            if (session != null) try { session.close(); } catch (Exception ignored) { }
            if (options != null) try { options.close(); } catch (Exception ignored) { }
            return null;
        }
    }

    private static byte[] readLimited(InputStream in, int maxBytes) throws Exception {
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        byte[] buffer = new byte[4096];
        int total = 0;
        int read;
        while ((read = in.read(buffer)) != -1) {
            total += read;
            if (total > maxBytes) throw new SecurityException("RTX model metadata exceeds size limit.");
            output.write(buffer, 0, read);
        }
        return output.toByteArray();
    }

    private static String toHex(byte[] bytes) {
        StringBuilder output = new StringBuilder(bytes.length * 2);
        for (byte value : bytes) output.append(String.format(Locale.US, "%02x", value & 255));
        return output.toString();
    }

    public static final class LoadedModel implements AutoCloseable {
        private final OrtSession session;
        private final OrtSession.SessionOptions options;
        private final String provider;
        private final Context context;
        private final FloatBuffer inputBuffer = ByteBuffer.allocateDirect(INPUT_COUNT * Float.BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer();
        private boolean closed;

        private LoadedModel(OrtSession session, OrtSession.SessionOptions options, String provider, Context context) {
            this.session = session;
            this.options = options;
            this.provider = provider;
            this.context = context;
        }

        public String getProviderName() { return provider; }

        /** Inference ABI: one normalized NCHW 10x64x64 tile to one RGB 3x64x64 tile. */
        public synchronized void runDenoiseTileInto(float[] guides, float[] cleanRgb) throws Exception {
            if (closed) throw new IllegalStateException("RTX denoiser session is closed.");
            enforceThermalGuard(context);
            if (!PulseRtxDenoiserContract.isValidInput(guides)) {
                throw new IllegalArgumentException("Expected finite normalized PULSE RTX 10x64x64 NCHW guides.");
            }
            if (cleanRgb == null || cleanRgb.length != OUTPUT_COUNT) {
                throw new IllegalArgumentException("Expected caller-owned 3x64x64 RGB output.");
            }
            inputBuffer.clear();
            inputBuffer.put(guides);
            inputBuffer.flip();
            try (OnnxTensor tensor = OnnxTensor.createTensor(
                    OrtEnvironment.getEnvironment(), inputBuffer, new long[]{1, 10, TILE, TILE});
                 OrtSession.Result result = session.run(Collections.singletonMap(
                    PulseRtxDenoiserContract.INPUT_NAME, tensor))) {
                OnnxValue value = result.get(PulseRtxDenoiserContract.OUTPUT_NAME).orElse(null);
                if (!(value instanceof OnnxTensor)) throw new IllegalStateException("RTX output is not an ONNX tensor.");
                OnnxTensor output = (OnnxTensor) value;
                if (!(output.getInfo() instanceof TensorInfo)) throw new IllegalStateException("RTX output tensor metadata is invalid.");
                long[] shape = ((TensorInfo) output.getInfo()).getShape();
                if (shape.length != 4 || shape[0] != 1 || shape[1] != 3 || shape[2] != TILE || shape[3] != TILE) {
                    throw new IllegalStateException("RTX model output must be [1,3,64,64].");
                }
                FloatBuffer resultBuffer = output.getFloatBuffer();
                if (resultBuffer == null || resultBuffer.remaining() != OUTPUT_COUNT) {
                    throw new IllegalStateException("RTX model output buffer has an unexpected length.");
                }
                resultBuffer.get(cleanRgb);
                if (!PulseRtxDenoiserContract.isValidOutput(cleanRgb)) {
                    throw new IllegalStateException("RTX model produced non-finite radiance values.");
                }
                for (int i = 0; i < cleanRgb.length; i++) cleanRgb[i] = Math.max(0f, Math.min(1f, cleanRgb[i]));
            }
        }

        @Override public synchronized void close() {
            if (closed) return;
            closed = true;
            try { session.close(); } catch (Exception ignored) { }
            try { options.close(); } catch (Exception ignored) { }
        }
    }
}
