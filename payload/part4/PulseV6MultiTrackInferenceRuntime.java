package ru.pulse.hud;

import android.app.ActivityManager;
import android.content.Context;
import android.os.Build;
import android.os.PowerManager;
import android.util.Base64;
import ai.onnxruntime.*;
import org.json.JSONArray;
import org.json.JSONObject;
import com.getcapacitor.JSObject;
import java.io.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.security.*;
import java.security.spec.X509EncodedKeySpec;
import java.util.*;

/**
 * Signed, capability-gated ONNX sessions for PULSE V6 Temporal, Neural RTX and Motion.
 *
 * The V6 Spatial x2 session remains owned by PulseGraphicsInferenceRuntime.
 * This manager refuses experimental/unsigned exports. Each optional track is
 * loaded independently; a failure disables that track and never fabricates output.
 */
public final class PulseV6MultiTrackInferenceRuntime implements AutoCloseable {
    private static final String ROOT = "pulse-models/v6/";
    private static final String PUBLIC_KEY = "pulse-models/keys/pulse-reconstruction-public.der";
    // Replaced by the internal Android package build from an owner-pinned secret.
    private static final String PINNED_PUBLIC_KEY_SHA256 = "__PULSE_MODEL_PUBLIC_KEY_SHA256__";
    private static final long MAX_MODEL_BYTES = 512L * 1024L * 1024L;
    private static final long MEMORY_RESERVE_BYTES = 160L * 1024L * 1024L;
    private static final long MODEL_MEMORY_MULTIPLIER = 2L;
    private static final int MAX_MANIFEST_BYTES = 65536;

    private static volatile PulseV6MultiTrackInferenceRuntime shared;

    private static final class TrackSpec {
        final PulseV6TrackContract.Track track;
        final String modelFile;
        final String manifestFile;
        final String signatureFile;
        TrackSpec(PulseV6TrackContract.Track track, String stem) {
            this.track = track;
            this.modelFile = ROOT + stem + ".onnx";
            this.manifestFile = ROOT + stem + ".manifest.json";
            this.signatureFile = ROOT + stem + ".manifest.sig";
        }
    }

    private static final TrackSpec[] SPECS = new TrackSpec[]{
        new TrackSpec(PulseV6TrackContract.Track.TEMPORAL_SR, "pulse_v6_temporal_sr"),
        new TrackSpec(PulseV6TrackContract.Track.RTX_DENOISE, "pulse_v6_rtx_denoise"),
        new TrackSpec(PulseV6TrackContract.Track.FRAME_GENERATION, "pulse_v6_frame_generation")
    };

    private static final class LoadedTrack implements AutoCloseable {
        final OrtSession session;
        final OrtSession.SessionOptions options;
        final String provider;
        final String modelSha256;
        final long modelBytes;
        LoadedTrack(OrtSession session, OrtSession.SessionOptions options, String provider, String sha, long bytes) {
            this.session = session;
            this.options = options;
            this.provider = provider;
            this.modelSha256 = sha;
            this.modelBytes = bytes;
        }
        @Override public void close() {
            try { session.close(); } catch (Exception ignored) { }
            try { options.close(); } catch (Exception ignored) { }
        }
    }

    private final EnumMap<PulseV6TrackContract.Track, LoadedTrack> loaded =
        new EnumMap<>(PulseV6TrackContract.Track.class);
    private final EnumMap<PulseV6TrackContract.Track, String> states =
        new EnumMap<>(PulseV6TrackContract.Track.class);
    private boolean closed;

    public PulseV6MultiTrackInferenceRuntime() {
        for (PulseV6TrackContract.Track track : PulseV6TrackContract.Track.values()) {
            states.put(track, "NOT_LOADED");
        }
    }

    public static synchronized PulseV6MultiTrackInferenceRuntime getShared() {
        if (shared == null || shared.closed) shared = new PulseV6MultiTrackInferenceRuntime();
        return shared;
    }

    /** Must be called off the UI thread after app initialization. */
    public synchronized JSObject loadSignedTracks(Context context) {
        JSObject result = new JSObject();
        if (closed) {
            try {
                result.put("loaded", false);
                result.put("state", "RUNTIME_CLOSED");
            } catch (Exception ignored) { }
            return result;
        }
        for (TrackSpec spec : SPECS) {
            if (loaded.containsKey(spec.track)) continue;
            try {
                LoadedTrack track = loadOne(context.getApplicationContext(), spec);
                loaded.put(spec.track, track);
                states.put(spec.track, "LOADED");
            } catch (Exception | LinkageError error) {
                String reason = error.getMessage() == null
                    ? error.getClass().getSimpleName() : error.getMessage();
                states.put(spec.track, reason);
            }
        }
        JSONArray ready = new JSONArray();
        JSONObject trackStates = new JSONObject();
        for (PulseV6TrackContract.Track track : PulseV6TrackContract.Track.values()) {
            if (loaded.containsKey(track)) ready.put(track.id);
            try { trackStates.put(track.id, states.get(track)); } catch (Exception ignored) { }
        }
        try {
            result.put("loadedTracks", ready);
            result.put("trackStates", trackStates);
            result.put("loaded", !loaded.isEmpty());
            result.put("state", loaded.isEmpty() ? "NO_PRODUCTION_TRACKS_LOADED" : "PARTIAL_OR_FULL_LOAD");
        } catch (Exception ignored) { }
        return result;
    }

    public synchronized JSObject readState() {
        JSObject result = new JSObject();
        JSONObject trackStates = new JSONObject();
        for (PulseV6TrackContract.Track track : PulseV6TrackContract.Track.values()) {
            try { trackStates.put(track.id, states.get(track)); } catch (Exception ignored) { }
        }
        try {
            result.put("loadedTracks", loaded.size());
            result.put("trackStates", trackStates);
            result.put("closed", closed);
        } catch (Exception ignored) { }
        return result;
    }

    private LoadedTrack loadOne(Context context, TrackSpec spec) throws Exception {
        enforceThermalGuard(context);
        VerifiedAsset verified = verifyAndStage(context, spec);
        OrtEnvironment environment = OrtEnvironment.getEnvironment();
        EnumSet<OrtProvider> available = OrtEnvironment.getAvailableProviders();
        if (available.contains(OrtProvider.NNAPI)) {
            LoadedTrack session = tryOpen(environment, verified.file, spec, "NNAPI", verified.sha256, verified.bytes);
            if (session != null) return session;
        }
        if (available.contains(OrtProvider.XNNPACK)) {
            LoadedTrack session = tryOpen(environment, verified.file, spec, "XNNPACK", verified.sha256, verified.bytes);
            if (session != null) return session;
        }
        if (available.contains(OrtProvider.CPU)) {
            LoadedTrack session = tryOpen(environment, verified.file, spec, "CPU", verified.sha256, verified.bytes);
            if (session != null) return session;
        }
        throw new IllegalStateException("NO_COMPATIBLE_PROVIDER_FOR_" + spec.track.id.toUpperCase(Locale.US));
    }

    private static final class VerifiedAsset {
        final File file;
        final String sha256;
        final long bytes;
        VerifiedAsset(File file, String sha256, long bytes) {
            this.file = file;
            this.sha256 = sha256;
            this.bytes = bytes;
        }
    }

    private VerifiedAsset verifyAndStage(Context context, TrackSpec spec) throws Exception {
        byte[] manifestBytes;
        byte[] signatureBytes;
        byte[] keyBytes;
        try (InputStream input = context.getAssets().open(spec.manifestFile)) {
            manifestBytes = readLimited(input, MAX_MANIFEST_BYTES);
        }
        try (InputStream input = context.getAssets().open(spec.signatureFile)) {
            String encoded = new String(readLimited(input, 8192), StandardCharsets.US_ASCII).trim();
            signatureBytes = Base64.decode(encoded, Base64.DEFAULT);
        }
        try (InputStream input = context.getAssets().open(PUBLIC_KEY)) {
            keyBytes = readLimited(input, 16384);
        }

        String keyHash = toHex(MessageDigest.getInstance("SHA-256").digest(keyBytes));
        if (!PINNED_PUBLIC_KEY_SHA256.matches("[a-fA-F0-9]{64}")
            || !PINNED_PUBLIC_KEY_SHA256.equalsIgnoreCase(keyHash)) {
            throw new SecurityException("MODEL_PUBLIC_KEY_PIN_MISMATCH");
        }
        PublicKey publicKey = KeyFactory.getInstance("EC").generatePublic(new X509EncodedKeySpec(keyBytes));
        Signature verifier = Signature.getInstance("SHA256withECDSA");
        verifier.initVerify(publicKey);
        verifier.update(manifestBytes);
        if (!verifier.verify(signatureBytes)) {
            throw new SecurityException("PULSE V6 track manifest signature invalid.");
        }

        JSONObject manifest = new JSONObject(new String(manifestBytes, StandardCharsets.UTF_8));
        validateManifest(spec, manifest);
        String modelSha = manifest.getString("onnx_sha256").toLowerCase(Locale.US);
        String fileName = manifest.getString("onnx_file");
        if (!new File(fileName).getName().equals(fileName) || !fileName.matches("[a-zA-Z0-9_.-]+")) {
            throw new SecurityException("Invalid V6 track model file name.");
        }
        long expectedBytes = manifest.optLong("onnx_bytes", -1L);
        if (expectedBytes <= 0L || expectedBytes > MAX_MODEL_BYTES) {
            throw new SecurityException("V6 track manifest is missing a valid ONNX byte count.");
        }
        enforceMemoryBudget(context, expectedBytes);

        File directory = new File(context.getNoBackupFilesDir(), "pulse-models/v6");
        if (!directory.exists() && !directory.mkdirs()) throw new IOException("Cannot create V6 model directory.");
        File temporary = new File(directory, fileName + ".part");
        File target = new File(directory, fileName);
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        long count = 0L;
        try (InputStream input = context.getAssets().open(spec.modelFile);
             FileOutputStream output = new FileOutputStream(temporary, false)) {
            byte[] buffer = new byte[65536];
            int read;
            while ((read = input.read(buffer)) != -1) {
                count += read;
                if (count > MAX_MODEL_BYTES) throw new SecurityException("V6 model exceeds size limit.");
                digest.update(buffer, 0, read);
                output.write(buffer, 0, read);
            }
            output.getFD().sync();
        } catch (Exception error) {
            temporary.delete();
            throw error;
        }
        if (count != expectedBytes || !toHex(digest.digest()).equals(modelSha)) {
            temporary.delete();
            throw new SecurityException("V6 model file size or SHA-256 mismatch.");
        }
        if (target.exists() && !target.delete()) {
            temporary.delete();
            throw new IOException("Cannot replace existing V6 model.");
        }
        if (!temporary.renameTo(target)) {
            temporary.delete();
            throw new IOException("Cannot stage signed V6 model.");
        }
        return new VerifiedAsset(target, modelSha, expectedBytes);
    }

    private static void validateManifest(TrackSpec spec, JSONObject manifest) throws Exception {
        if (manifest.optInt("schema_version", -1) != 1
            || !spec.track.id.equals(manifest.optString("track", ""))
            || !spec.track.modelId.equals(manifest.optString("model_id", ""))
            || !"PRODUCTION_SIGNED".equals(manifest.optString("deployment_status", ""))
            || !"PASS".equals(manifest.optString("quality_gate_status", ""))
) {
            throw new SecurityException("V6 track is not signed for production or quality-gated.");
        }
        JSONObject quality = manifest.optJSONObject("quality_gate");
        JSONObject training = manifest.optJSONObject("training");
        JSONObject benchmark = manifest.optJSONObject("benchmark");
        JSONObject split = manifest.optJSONObject("source_split");
        JSONObject device = manifest.optJSONObject("device_validation");
        if (quality == null || !"PASS".equals(quality.optString("status", ""))
            || training == null
            || benchmark == null || !benchmark.optBoolean("independent", false)
            || !"test".equals(benchmark.optString("split", ""))
            || split == null || !split.optBoolean("verified", false)
            || !split.optString("fingerprint_sha256", "").matches("[a-fA-F0-9]{64}")
            || device == null || !"PASS".equals(device.optString("status", ""))) {
            throw new SecurityException("V6 track manifest is missing independent benchmark/source-split/device proof.");
        }

        JSONObject inputAbi = manifest.optJSONObject("input_abi");
        JSONObject outputAbi = manifest.optJSONObject("output_abi");
        if (inputAbi == null || outputAbi == null) throw new SecurityException("V6 input/output ABI missing.");
        JSONArray inputNamesJson = inputAbi.optJSONArray("names");
        JSONArray outputNamesJson = outputAbi.optJSONArray("names");
        JSONObject shapes = inputAbi.optJSONObject("shapes");
        JSONArray outputShapeJson = outputAbi.optJSONArray("shape");
        if (inputNamesJson == null || outputNamesJson == null || shapes == null || outputShapeJson == null) {
            throw new SecurityException("V6 tensor shape contract is incomplete.");
        }
        List<String> inputNames = new ArrayList<>();
        Map<String, long[]> inputShapes = new HashMap<>();
        for (int i = 0; i < inputNamesJson.length(); i++) {
            String name = inputNamesJson.getString(i);
            inputNames.add(name);
            JSONArray shape = shapes.optJSONArray(name);
            if (shape == null) throw new SecurityException("V6 input tensor shape missing: " + name);
            inputShapes.put(name, toLongArray(shape));
        }
        List<String> outputNames = new ArrayList<>();
        for (int i = 0; i < outputNamesJson.length(); i++) outputNames.add(outputNamesJson.getString(i));
        if (!PulseV6TrackContract.isProductionManifestReady(
            spec.track,
            manifest.optString("track", ""),
            manifest.optString("model_id", ""),
            manifest.optString("deployment_status", ""),
            quality.optString("status", ""),
            benchmark.optBoolean("independent", false),
            benchmark.optString("split", ""),
            split.optBoolean("verified", false),
            split.optString("fingerprint_sha256", ""),
            training.optInt("epochs", 0),
            training.optLong("samples", 0L),
            training.optLong("source_groups", 0L),
            benchmark.optLong("test_samples", 0L),
            benchmark.optLong("test_source_groups", 0L),
            benchmark.optDouble("psnr_db", Double.NaN),
            benchmark.optDouble("gain_db", Double.NaN),
            benchmark.optDouble("ssim_gain", Double.NaN),
            device.optBoolean("android_device_validated", false),
            device.optBoolean("native_renderer_integrated", false),
            device.optString("provider", ""),
            device.optDouble("p95_latency_ms", Double.NaN),
            inputNames,
            inputShapes,
            outputNames,
            toLongArray(outputShapeJson)
        )) {
            throw new SecurityException("V6 track manifest does not match the fixed Android tensor ABI.");
        }
        if (!manifest.optString("onnx_sha256", "").matches("[a-fA-F0-9]{64}")) {
            throw new SecurityException("V6 ONNX digest is invalid.");
        }
        String expectedFile = spec.modelFile.substring(ROOT.length());
        if (!expectedFile.equals(manifest.optString("onnx_file", ""))) {
            throw new SecurityException("V6 ONNX filename does not match the track package.");
        }
        JSONObject parity = manifest.optJSONObject("parity");
        if (parity == null || !parity.optBoolean("passed", false)
            || !Double.isFinite(parity.optDouble("max_abs_error", Double.NaN))
            || parity.optDouble("max_abs_error", Double.POSITIVE_INFINITY) > parity.optDouble("tolerance", 0.0)) {
            throw new SecurityException("V6 ONNX CPU parity is missing or failed.");
        }
    }

    private static long[] toLongArray(JSONArray value) throws Exception {
        long[] out = new long[value.length()];
        for (int i = 0; i < value.length(); i++) {
            Object item = value.get(i);
            if (!(item instanceof Number)) throw new SecurityException("Tensor shape must contain integers.");
            out[i] = ((Number) item).longValue();
            if (out[i] <= 0L) throw new SecurityException("Tensor dimensions must be positive.");
        }
        return out;
    }

    private static LoadedTrack tryOpen(
        OrtEnvironment environment, File model, TrackSpec spec, String provider, String sha256, long modelBytes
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
            Set<String> expectedInputs = new HashSet<>(PulseV6TrackContract.inputNames(spec.track));
            Set<String> expectedOutputs = Collections.singleton(PulseV6TrackContract.outputName(spec.track));
            if (!session.getInputNames().equals(expectedInputs)
                || !session.getOutputNames().equals(expectedOutputs)) {
                session.close();
                session = null;
                options.close();
                options = null;
                return null;
            }
            return new LoadedTrack(session, options, provider, sha256, modelBytes);
        } catch (Exception | LinkageError error) {
            if (session != null) try { session.close(); } catch (Exception ignored) { }
            if (options != null) try { options.close(); } catch (Exception ignored) { }
            return null;
        }
    }

    public synchronized float[] runTemporal(
        float[] current, float[] previous, float[] backwardFlow,
        float[] confidence, float[] sceneGuides
    ) throws Exception {
        Map<String, float[]> inputs = new LinkedHashMap<>();
        inputs.put("current_lr_rgb", current);
        inputs.put("previous_lr_rgb", previous);
        inputs.put("backward_flow_xy", backwardFlow);
        inputs.put("motion_confidence", confidence);
        inputs.put("scene_guides_depth_normals_albedo", sceneGuides);
        return run(PulseV6TrackContract.Track.TEMPORAL_SR, inputs);
    }

    public synchronized float[] runNeuralRtx(float[] noisyRadianceDepthNormalsAlbedo) throws Exception {
        return run(
            PulseV6TrackContract.Track.RTX_DENOISE,
            Collections.singletonMap("noisy_radiance_depth_normals_albedo", noisyRadianceDepthNormalsAlbedo)
        );
    }

    public synchronized float[] runMotion(float[] frame0, float[] frame2) throws Exception {
        Map<String, float[]> inputs = new LinkedHashMap<>();
        inputs.put("frame0_rgb", frame0);
        inputs.put("frame2_rgb", frame2);
        return run(PulseV6TrackContract.Track.FRAME_GENERATION, inputs);
    }

    private float[] run(PulseV6TrackContract.Track track, Map<String, float[]> values) throws Exception {
        if (closed) throw new IllegalStateException("PULSE V6 runtime is closed.");
        LoadedTrack loadedTrack = loaded.get(track);
        if (loadedTrack == null) throw new IllegalStateException("PULSE V6 track is not loaded: " + track.id);

        List<OnnxTensor> tensors = new ArrayList<>();
        Map<String, OnnxTensor> feeds = new LinkedHashMap<>();
        try {
            for (String name : PulseV6TrackContract.inputNames(track)) {
                float[] data = values.get(name);
                long[] shape = PulseV6TrackContract.inputShape(track, name);
                int expectedCount = elementCount(shape);
                if (data == null || data.length != expectedCount) {
                    throw new IllegalArgumentException("Invalid " + track.id + " tensor: " + name);
                }
                for (float element : data) {
                    if (Float.isNaN(element) || Float.isInfinite(element)) {
                        throw new IllegalArgumentException("Non-finite " + track.id + " tensor: " + name);
                    }
                }
                ByteBuffer bytes = ByteBuffer.allocateDirect(data.length * Float.BYTES).order(ByteOrder.nativeOrder());
                FloatBuffer buffer = bytes.asFloatBuffer();
                buffer.put(data);
                buffer.flip();
                OnnxTensor tensor = OnnxTensor.createTensor(OrtEnvironment.getEnvironment(), buffer, shape);
                tensors.add(tensor);
                feeds.put(name, tensor);
            }
            try (OrtSession.Result result = loadedTrack.session.run(feeds)) {
                OnnxValue value = result.get(PulseV6TrackContract.outputName(track)).orElse(null);
                if (!(value instanceof OnnxTensor)) throw new IllegalStateException("Invalid V6 ONNX output tensor.");
                OnnxTensor tensor = (OnnxTensor) value;
                if (!(tensor.getInfo() instanceof TensorInfo)) throw new IllegalStateException("Invalid V6 output metadata.");
                long[] actualShape = ((TensorInfo) tensor.getInfo()).getShape();
                if (!Arrays.equals(PulseV6TrackContract.outputShape(track), actualShape)) {
                    throw new IllegalStateException("V6 output tensor shape does not match Android ABI.");
                }
                FloatBuffer outputBuffer = tensor.getFloatBuffer();
                int outputCount = elementCount(actualShape);
                if (outputBuffer == null || outputBuffer.remaining() != outputCount) {
                    throw new IllegalStateException("Unexpected V6 ONNX output type or length.");
                }
                float[] output = new float[outputCount];
                outputBuffer.get(output);
                for (float element : output) {
                    if (Float.isNaN(element) || Float.isInfinite(element)) {
                        throw new IllegalStateException("V6 ONNX output contains NaN or infinity.");
                    }
                }
                return output;
            }
        } finally {
            for (OnnxTensor tensor : tensors) {
                try { tensor.close(); } catch (Exception ignored) { }
            }
        }
    }

    private static int elementCount(long[] shape) {
        long count = 1L;
        for (long dimension : shape) {
            if (dimension <= 0L || count > Integer.MAX_VALUE / dimension) {
                throw new IllegalArgumentException("V6 tensor shape exceeds supported allocation.");
            }
            count *= dimension;
        }
        return (int) count;
    }

    private static void enforceThermalGuard(Context context) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return;
        PowerManager power = (PowerManager) context.getSystemService(Context.POWER_SERVICE);
        if (power == null) throw new IllegalStateException("THERMAL_STATUS_UNAVAILABLE");
        if (power.getCurrentThermalStatus() >= PowerManager.THERMAL_STATUS_SEVERE) {
            throw new IllegalStateException("THERMAL_GUARD_BLOCKED");
        }
    }

    private void enforceMemoryBudget(Context context, long modelBytes) {
        long aggregateBytes = modelBytes;
        for (LoadedTrack track : loaded.values()) {
            if (track.modelBytes <= 0L || aggregateBytes > Long.MAX_VALUE - track.modelBytes) {
                throw new IllegalStateException("MEMORY_BUDGET_EXCEEDED");
            }
            aggregateBytes += track.modelBytes;
        }
        if (modelBytes <= 0L
            || aggregateBytes > (Long.MAX_VALUE - MEMORY_RESERVE_BYTES) / MODEL_MEMORY_MULTIPLIER) {
            throw new IllegalStateException("MEMORY_BUDGET_EXCEEDED");
        }
        long required = aggregateBytes * MODEL_MEMORY_MULTIPLIER + MEMORY_RESERVE_BYTES;
        ActivityManager manager = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
        if (manager == null) throw new IllegalStateException("MEMORY_INFO_UNAVAILABLE");
        ActivityManager.MemoryInfo memory = new ActivityManager.MemoryInfo();
        manager.getMemoryInfo(memory);
        if (memory.lowMemory || memory.availMem < required) {
            throw new IllegalStateException("MEMORY_BUDGET_EXCEEDED");
        }
    }

    private static byte[] readLimited(InputStream input, int limit) throws Exception {
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        byte[] buffer = new byte[4096];
        int count = 0, read;
        while ((read = input.read(buffer)) != -1) {
            count += read;
            if (count > limit) throw new SecurityException("V6 manifest metadata exceeds size limit.");
            output.write(buffer, 0, read);
        }
        return output.toByteArray();
    }

    private static String toHex(byte[] bytes) {
        StringBuilder value = new StringBuilder(bytes.length * 2);
        for (byte item : bytes) value.append(String.format(Locale.US, "%02x", item & 255));
        return value.toString();
    }

    public synchronized void unloadAll() {
        for (LoadedTrack track : loaded.values()) track.close();
        loaded.clear();
        for (PulseV6TrackContract.Track track : PulseV6TrackContract.Track.values()) {
            states.put(track, "NOT_LOADED");
        }
    }

    @Override public synchronized void close() {
        if (closed) return;
        unloadAll();
        closed = true;
        for (PulseV6TrackContract.Track track : PulseV6TrackContract.Track.values()) {
            states.put(track, "RUNTIME_CLOSED");
        }
    }
}
