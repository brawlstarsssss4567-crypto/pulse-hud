package ru.pulse.hud;

import android.content.Context;
import android.app.ActivityManager;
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
import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;

/** ONNX Runtime Android provider probe and signed PULSE x2 model runner. */
public final class PulseGraphicsInferenceRuntime {
    private static final String ROOT="pulse-models/";
    private static final String MODEL=ROOT+"model.onnx";
    private static final String MANIFEST=ROOT+"manifest.json";
    private static final String SIGNATURE=ROOT+"manifest.sig";
    private static final String PUBLIC_KEY=ROOT+"keys/pulse-reconstruction-public.der";
    private static final String MODEL_ID="pulse.reconstruction.mobile";
    // Replaced by the internal Android build from the repository's owner-pinned Actions variable.
    private static final String PINNED_MODEL_PUBLIC_KEY_SHA256="__PULSE_MODEL_PUBLIC_KEY_SHA256__";
    private static final long MAX_MODEL_BYTES=512L*1024L*1024L;
    private static final int LOW=64, HIGH=128, MAX_METADATA=65536;
    private static LoadedModel activeModel;
    private static String activeModelState = "NOT_LOADED";
    private PulseGraphicsInferenceRuntime() {}

    /** Loads the signed packaged model once; callers should invoke this away from the UI thread. */
    public static synchronized JSObject loadModel(Context context) {
        JSObject result = new JSObject();
        if (activeModel != null) {
            result.put("loaded", true);
            result.put("state", "LOADED");
            result.put("provider", activeModel.getProviderName());
            return result;
        }
        try {
            activeModel = loadVerifiedModel(context.getApplicationContext());
            activeModelState = "LOADED";
            result.put("loaded", true);
            result.put("state", activeModelState);
            result.put("provider", activeModel.getProviderName());
        } catch (Exception error) {
            String reason = error.getMessage() == null ? "" : error.getMessage();
            if ("THERMAL_GUARD_BLOCKED".equals(reason)) {
                activeModelState = "THERMAL_GUARD_BLOCKED";
            } else if ("MEMORY_BUDGET_EXCEEDED".equals(reason)) {
                activeModelState = "MEMORY_BUDGET_EXCEEDED";
            } else if ("MEMORY_INFO_UNAVAILABLE".equals(reason)) {
                activeModelState = "MEMORY_INFO_UNAVAILABLE";
            } else if ("THERMAL_STATUS_UNAVAILABLE".equals(reason)) {
                activeModelState = "THERMAL_STATUS_UNAVAILABLE";
            } else if (error instanceof java.io.FileNotFoundException) {
                activeModelState = "MODEL_PACKAGE_MISSING";
            } else if (error instanceof SecurityException) {
                activeModelState = "MODEL_PACKAGE_REJECTED";
            } else {
                activeModelState = "MODEL_LOAD_FAILED";
            }
            result.put("loaded", false);
            result.put("state", activeModelState);
            result.put("reason", reason.isEmpty() ? error.getClass().getSimpleName() : reason);
        }
        return result;
    }

    public static synchronized JSObject getModelState() {
        JSObject result = new JSObject();
        result.put("loaded", activeModel != null);
        result.put("state", activeModelState);
        result.put("provider", activeModel == null ? "none" : activeModel.getProviderName());
        return result;
    }

    public static synchronized JSObject unloadModel() {
        if (activeModel != null) {
            activeModel.close();
            activeModel = null;
        }
        activeModelState = "NOT_LOADED";
        JSObject result = new JSObject();
        result.put("unloaded", true);
        result.put("state", activeModelState);
        return result;
    }

    /** Access point for a renderer in the same process; never expose per-frame tensors to JavaScript. */
    public static synchronized LoadedModel getLoadedModel() {
        return activeModel;
    }

    public static JSObject readCapabilities(Context context) {
        JSObject out=new JSObject();
        try {
            OrtEnvironment env=OrtEnvironment.getEnvironment();
            EnumSet<OrtProvider> providers=OrtEnvironment.getAvailableProviders();
            boolean nnapi=providers.contains(OrtProvider.NNAPI);
            boolean xnn=providers.contains(OrtProvider.XNNPACK);
            boolean cpu=providers.contains(OrtProvider.CPU);
            out.put("onnxRuntimeAvailable",true);
            out.put("onnxRuntimeVersion",env.getVersion());
            out.put("nnapiProviderAvailable",nnapi);
            out.put("xnnpackProviderAvailable",xnn);
            out.put("cpuProviderAvailable",cpu);
            out.put("nnapiMeaning","ANDROID_UNIFIED_ACCELERATOR_DELEGATE_NOT_NPU_GUARANTEE");
            out.put("inferenceProviderOrder",nnapi?(xnn?"NNAPI_THEN_XNNPACK_THEN_CPU":"NNAPI_THEN_CPU"):(xnn?"XNNPACK_THEN_CPU":"CPU_ONLY"));
            out.put("modelPackage",hasAssets(context)?"SIGNED_PACKAGE_PRESENT_VERIFICATION_ON_LOAD":"MODEL_WEIGHTS_NOT_BUNDLED");
            out.put("signatureVerifierAvailable",true);
            out.put("inferenceRuntimeStatus","RUNTIME_CONNECTED");
        } catch(Exception | LinkageError error) {
            out.put("onnxRuntimeAvailable",false);
            out.put("onnxRuntimeVersion","unavailable");
            out.put("nnapiProviderAvailable",false);
            out.put("xnnpackProviderAvailable",false);
            out.put("cpuProviderAvailable",false);
            out.put("inferenceProviderOrder","NONE");
            out.put("modelPackage","MODEL_WEIGHTS_NOT_BUNDLED");
            out.put("signatureVerifierAvailable",false);
            out.put("inferenceRuntimeStatus","ONNX_RUNTIME_LOAD_FAILED");
            out.put("inferenceRuntimeError",error.getClass().getSimpleName());
        }
        return out;
    }

    private static boolean hasAssets(Context context) {
        try(InputStream a=context.getAssets().open(MODEL);
            InputStream b=context.getAssets().open(MANIFEST);
            InputStream c=context.getAssets().open(SIGNATURE);
            InputStream d=context.getAssets().open(PUBLIC_KEY)) { return true; }
        catch(Exception ignored) { return false; }
    }

    private static final long MODEL_MEMORY_MULTIPLIER = 2L;
    private static final long INFERENCE_SAFETY_RESERVE_BYTES = 128L * 1024L * 1024L;

    public static LoadedModel loadVerifiedModel(Context context) throws Exception {
        enforceThermalGuard(context);
        File model = verifyAndStage(context);
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        EnumSet<OrtProvider> providers = OrtEnvironment.getAvailableProviders();
        if (providers.contains(OrtProvider.NNAPI)) {
            LoadedModel loaded = tryOpen(env, model, "NNAPI");
            if (loaded != null) return loaded;
        }
        if (providers.contains(OrtProvider.XNNPACK)) {
            LoadedModel loaded = tryOpen(env, model, "XNNPACK");
            if (loaded != null) return loaded;
        }
        if (providers.contains(OrtProvider.CPU)) {
            LoadedModel loaded = tryOpen(env, model, "CPU");
            if (loaded != null) return loaded;
        }
        throw new IllegalStateException("NO_COMPATIBLE_INFERENCE_PROVIDER");
    }

    private static void enforceThermalGuard(Context context) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return;
        PowerManager power = (PowerManager) context.getSystemService(Context.POWER_SERVICE);
        if (power == null) throw new IllegalStateException("THERMAL_STATUS_UNAVAILABLE");
        int thermalStatus = power.getCurrentThermalStatus();
        if (thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE) {
            throw new IllegalStateException("THERMAL_GUARD_BLOCKED");
        }
    }

    private static void enforceMemoryBudget(Context context, long modelBytes) {
        if (modelBytes <= 0L
            || modelBytes > (Long.MAX_VALUE - INFERENCE_SAFETY_RESERVE_BYTES) / MODEL_MEMORY_MULTIPLIER) {
            throw new IllegalStateException("MEMORY_BUDGET_EXCEEDED");
        }
        long requiredBytes = modelBytes * MODEL_MEMORY_MULTIPLIER + INFERENCE_SAFETY_RESERVE_BYTES;
        ActivityManager manager = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
        if (manager == null) {
            throw new IllegalStateException("MEMORY_INFO_UNAVAILABLE");
        }
        ActivityManager.MemoryInfo memory = new ActivityManager.MemoryInfo();
        manager.getMemoryInfo(memory);
        if (memory.lowMemory || memory.availMem < requiredBytes) {
            throw new IllegalStateException("MEMORY_BUDGET_EXCEEDED");
        }
    }

    private static LoadedModel tryOpen(OrtEnvironment env,File model,String provider) {
        OrtSession.SessionOptions options=null;
        OrtSession session=null;
        try {
            options=new OrtSession.SessionOptions();
            if("NNAPI".equals(provider)) options.addNnapi();
            else if("XNNPACK".equals(provider))
                options.addXnnpack(Collections.singletonMap("intra_op_num_threads","2"));
            // CPU is the ONNX Runtime default fallback provider.
            session=env.createSession(model.getAbsolutePath(),options);
            if(!session.getInputNames().contains("lr_rgb") || !session.getOutputNames().contains("sr_rgb")) {
                session.close();
                session=null;
                options.close();
                options=null;
                return null;
            }
            return new LoadedModel(session,options,provider);
        } catch(Exception | LinkageError error) {
            if(session!=null) try { session.close(); } catch(Exception ignored) {}
            if(options!=null) try { options.close(); } catch(Exception ignored) {}
            return null;
        }
    }

    private static Map<String, Long> readLicenseCounts(JSONObject manifest, String field) {
        JSONObject counts = manifest.optJSONObject(field);
        if (counts == null) return Collections.emptyMap();
        Map<String, Long> result = new HashMap<>();
        Iterator<String> keys = counts.keys();
        while (keys.hasNext()) {
            String license = keys.next();
            Object value = counts.opt(license);
            if (!(value instanceof Number)) return Collections.emptyMap();
            result.put(license, ((Number) value).longValue());
        }
        return result;
    }

    private static boolean hasSupportedTrainingManifest(JSONObject manifest) {
        int architectureVersion = manifest.optInt("modelArchitectureVersion", -1);
        if (architectureVersion == 6) {
            return PulseModelManifestContract.isValidV6TrainingContract(
                manifest.optString("trainingSampleUnit", ""),
                manifest.optBoolean("trainingSourceSplitVerified", false),
                manifest.optString("datasetAuditSha256", ""),
                manifest.optLong("trainingImagesUsed", 0L),
                manifest.optLong("validationImagesUsed", 0L),
                manifest.optLong("trainingEpochs", 0L),
                readLicenseCounts(manifest, "trainingDataLicenseAudit"),
                readLicenseCounts(manifest, "validationDataLicenseAudit")
            );
        }
        return PulseModelManifestContract.isValidTrainingContract(
            manifest.optString("trainingSampleUnit", ""),
            manifest.optBoolean("trainingSourceSplitVerified", false),
            manifest.optString("trainingCorpusFingerprint", ""),
            manifest.optLong("trainingIndexedTilesUsed", 0L),
            manifest.optLong("trainingOriginalSourceGroupsUsed", 0L),
            readLicenseCounts(manifest, "trainingDataLicenseAudit"),
            readLicenseCounts(manifest, "validationDataLicenseAudit")
        );
    }

    private static boolean hasSupportedMobileQualityGate(JSONObject manifest) {
        int version = manifest.optInt("modelArchitectureVersion", -1);
        if (version == 6) {
            return PulseModelManifestContract.isValidV6MobileQualityGate(
                manifest.optLong("trainingImagesUsed", 0L),
                manifest.optLong("validationImagesUsed", 0L),
                manifest.optLong("trainingEpochs", 0L),
                manifest.optLong("benchmarkImages", 0L),
                manifest.optDouble("benchmarkPulsePsnrDb", Double.NaN),
                manifest.optDouble("benchmarkGainDb", Double.NaN),
                manifest.optDouble("benchmarkSsimGain", Double.NaN),
                manifest.optDouble("benchmarkLpipsDelta", Double.NaN),
                manifest.optDouble("benchmarkV5PsnrDeltaDb", Double.NaN),
                manifest.optDouble("benchmarkV5SsimDelta", Double.NaN),
                manifest.optDouble("benchmarkV5LpipsDelta", Double.NaN)
            );
        }
        return manifest.optLong("trainingImagesUsed", 0L) >= 1_000_000L
            && manifest.optLong("trainingEpochs", 0L) >= 20L
            && manifest.optLong("benchmarkImages", 0L) >= 100L
            && Double.isFinite(manifest.optDouble("benchmarkPulsePsnrDb", Double.NaN))
            && manifest.optDouble("benchmarkPulsePsnrDb", -1.0) >= 35.0
            && Double.isFinite(manifest.optDouble("benchmarkGainDb", Double.NaN))
            && manifest.optDouble("benchmarkGainDb", -1.0) >= 0.05
            && Double.isFinite(manifest.optDouble("benchmarkSsimGain", Double.NaN))
            && manifest.optDouble("benchmarkSsimGain", -1.0) >= 0.0;
    }

    private static File verifyAndStage(Context context) throws Exception {
        byte[] manifestBytes;
        byte[] signatureBytes;
        byte[] keyBytes;
        try(InputStream in=context.getAssets().open(MANIFEST)) { manifestBytes=readLimited(in,MAX_METADATA); }
        try(InputStream in=context.getAssets().open(SIGNATURE)) {
            String b64=new String(readLimited(in,8192),StandardCharsets.US_ASCII).trim();
            signatureBytes=Base64.decode(b64,Base64.DEFAULT);
        }
        try(InputStream in=context.getAssets().open(PUBLIC_KEY)) { keyBytes=readLimited(in,16384); }

        String actualPublicKeySha256=toHex(MessageDigest.getInstance("SHA-256").digest(keyBytes));
        if(!PINNED_MODEL_PUBLIC_KEY_SHA256.matches("[a-fA-F0-9]{64}")
            || !PINNED_MODEL_PUBLIC_KEY_SHA256.equalsIgnoreCase(actualPublicKeySha256))
            throw new SecurityException("MODEL_PUBLIC_KEY_PIN_MISMATCH");
        PublicKey key=KeyFactory.getInstance("EC").generatePublic(new X509EncodedKeySpec(keyBytes));
        Signature verifier=Signature.getInstance("SHA256withECDSA");
        verifier.initVerify(key); verifier.update(manifestBytes);
        if(!verifier.verify(signatureBytes)) throw new SecurityException("PULSE model manifest signature is invalid.");

        JSONObject m=new JSONObject(new String(manifestBytes,StandardCharsets.UTF_8));
        if(m.optInt("abiVersion",-1)!=1 || !MODEL_ID.equals(m.optString("modelId",""))
            || !m.optString("version","").matches("[0-9]+\\.[0-9]+\\.[0-9]+")
            || !"model.onnx".equals(m.optString("fileName",""))
            || m.optInt("inputWidth",-1)!=LOW || m.optInt("inputHeight",-1)!=LOW
            || m.optInt("inputChannels",-1)!=3 || m.optInt("outputWidth",-1)!=HIGH
            || m.optInt("outputHeight",-1)!=HIGH || !"fp32".equals(m.optString("precision",""))
            || !m.optString("sha256","").matches("[a-fA-F0-9]{64}")
            || !"PASS".equals(m.optString("qualityGate",""))
            || !PulseModelManifestContract.isSupportedArchitecture(
                m.optString("modelArchitecture",""), m.optInt("modelArchitectureVersion",-1))
            || !hasSupportedTrainingManifest(m)
            || !"PULSE_ANDROID_X2_TILE_64X64".equals(m.optString("benchmarkInferenceAbi",""))
            || m.optInt("benchmarkTileSize",-1)!=64
            || !m.optString("datasetAuditSha256","").matches("[a-fA-F0-9]{64}")
            || !hasSupportedMobileQualityGate(m))
            throw new SecurityException("PULSE model manifest does not match the mobile x2 ABI or independent quality gate.");
        long expected=m.optLong("modelBytes",-1L);
        if(expected<=0 || expected>MAX_MODEL_BYTES) throw new SecurityException("PULSE model size is invalid.");
        // Check the signed model's declared memory requirement before copying it into app storage.
        enforceMemoryBudget(context, expected);

        File directory=new File(context.getNoBackupFilesDir(),"pulse-models");
        if(!directory.exists() && !directory.mkdirs()) throw new IOException("Cannot create PULSE model directory.");
        File temporary=new File(directory,"model.onnx.part");
        File target=new File(directory,"model.onnx");
        MessageDigest digest=MessageDigest.getInstance("SHA-256");
        long count=0;
        try(InputStream in=context.getAssets().open(MODEL); FileOutputStream out=new FileOutputStream(temporary,false)) {
            byte[] buffer=new byte[65536]; int n;
            while((n=in.read(buffer))!=-1) {
                count+=n;
                if(count>MAX_MODEL_BYTES) throw new SecurityException("PULSE model exceeds size limit.");
                digest.update(buffer,0,n); out.write(buffer,0,n);
            }
            out.getFD().sync();
        } catch(Exception error) { temporary.delete(); throw error; }
        if(count!=expected || !toHex(digest.digest()).equals(m.getString("sha256").toLowerCase(java.util.Locale.US))) {
            temporary.delete(); throw new SecurityException("PULSE model size or SHA-256 digest mismatch.");
        }
        if(target.exists() && !target.delete()) { temporary.delete(); throw new IOException("Cannot replace staged model."); }
        if(!temporary.renameTo(target)) { temporary.delete(); throw new IOException("Cannot stage verified model."); }
        return target;
    }

    private static byte[] readLimited(InputStream in,int max) throws Exception {
        ByteArrayOutputStream out=new ByteArrayOutputStream();
        byte[] buffer=new byte[4096]; int count=0,n;
        while((n=in.read(buffer))!=-1) {
            count+=n; if(count>max) throw new SecurityException("PULSE model metadata too large.");
            out.write(buffer,0,n);
        }
        return out.toByteArray();
    }
    private static String toHex(byte[] bytes) {
        StringBuilder out=new StringBuilder(bytes.length*2);
        for(byte b:bytes) out.append(String.format(java.util.Locale.US,"%02x",b&255));
        return out.toString();
    }

    public static final class LoadedModel implements AutoCloseable {
        private final OrtSession session;
        private final OrtSession.SessionOptions options;
        private final String provider;
        // A direct input buffer is reused because all inference calls are serialized on this instance.
        private final FloatBuffer inputBuffer = ByteBuffer.allocateDirect(3 * LOW * LOW * Float.BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer();
        private boolean closed;
        private LoadedModel(OrtSession s,OrtSession.SessionOptions o,String p) { session=s; options=o; provider=p; }
        public String getProviderName() { return provider; }

        /** Convenience API. Use runX2TileInto with caller-owned output in allocation-sensitive render loops. */
        public synchronized float[] runX2Tile(float[] input) throws Exception {
            float[] output = new float[3 * HIGH * HIGH];
            runX2TileInto(input, output);
            return output;
        }

        /** Normalized NCHW RGB 64x64 to caller-owned NCHW RGB 128x128 output. */
        public synchronized void runX2TileInto(float[] input, float[] pixels) throws Exception {
            if(closed) throw new IllegalStateException("PULSE inference session is closed.");
            int inputCount=3*LOW*LOW;
            int outputCount=3*HIGH*HIGH;
            if(input==null || input.length!=inputCount) throw new IllegalArgumentException("Expected 3x64x64 RGB input.");
            if(pixels==null || pixels.length!=outputCount)
                throw new IllegalArgumentException("Expected caller-owned 3x128x128 RGB output.");
            for(float v:input) if(Float.isNaN(v)||Float.isInfinite(v)||v<0f||v>1f)
                throw new IllegalArgumentException("Model input must be finite RGB values in [0,1].");

            inputBuffer.clear();
            inputBuffer.put(input);
            inputBuffer.flip();
            try(OnnxTensor tensor=OnnxTensor.createTensor(OrtEnvironment.getEnvironment(),inputBuffer,new long[]{1,3,LOW,LOW});
                OrtSession.Result result=session.run(Collections.singletonMap("lr_rgb",tensor))) {
                OnnxValue value=result.get("sr_rgb").orElse(null);
                if(!(value instanceof OnnxTensor)) throw new IllegalStateException("PULSE model output is not a tensor.");
                OnnxTensor output=(OnnxTensor)value;
                if(!(output.getInfo() instanceof TensorInfo)) throw new IllegalStateException("Invalid output metadata.");
                long[] shape=((TensorInfo)output.getInfo()).getShape();
                if(shape.length!=4||shape[0]!=1||shape[1]!=3||shape[2]!=HIGH||shape[3]!=HIGH)
                    throw new IllegalStateException("PULSE model output must be [1,3,128,128].");
                FloatBuffer resultBuffer=output.getFloatBuffer();
                if(resultBuffer==null||resultBuffer.remaining()!=outputCount)
                    throw new IllegalStateException("Unexpected PULSE output type.");
                resultBuffer.get(pixels);
                for(int i=0;i<pixels.length;i++) {
                    if(Float.isNaN(pixels[i])||Float.isInfinite(pixels[i]))
                        throw new IllegalStateException("Non-finite model output.");
                    pixels[i]=Math.max(0f,Math.min(1f,pixels[i]));
                }
            }
        }
        @Override public synchronized void close() {
            if(closed) return; closed=true;
            try { session.close(); } catch(Exception ignored) {}
            try { options.close(); } catch(Exception ignored) {}
        }
    }
}
