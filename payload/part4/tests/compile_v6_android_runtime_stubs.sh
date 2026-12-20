#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "\${BASH_SOURCE[0]}")/../../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
SRC="$TMP/src"
OUT="$TMP/classes"
mkdir -p "$OUT" \
  "$SRC/android/app" \
  "$SRC/android/content" \
  "$SRC/android/content/res" \
  "$SRC/android/os" \
  "$SRC/android/util" \
  "$SRC/com/getcapacitor" \
  "$SRC/org/json" \
  "$SRC/ai/onnxruntime"

cat > "$SRC/android/app/ActivityManager.java" <<'JAVA'
package android.app;
public class ActivityManager {
  public static class MemoryInfo { public boolean lowMemory = false; public long availMem = Long.MAX_VALUE; }
  public void getMemoryInfo(MemoryInfo info) {}
}
JAVA

cat > "$SRC/android/content/res/AssetManager.java" <<'JAVA'
package android.content.res;
import java.io.*;
public class AssetManager { public InputStream open(String name) throws IOException { return new ByteArrayInputStream(new byte[0]); } }
JAVA

cat > "$SRC/android/content/Context.java" <<'JAVA'
package android.content;
import android.content.res.AssetManager;
import java.io.File;
public class Context {
  public static final String POWER_SERVICE = "power";
  public static final String ACTIVITY_SERVICE = "activity";
  public Context getApplicationContext() { return this; }
  public AssetManager getAssets() { return new AssetManager(); }
  public Object getSystemService(String name) { return null; }
  public File getNoBackupFilesDir() { return new File(System.getProperty("java.io.tmpdir")); }
}
JAVA

cat > "$SRC/android/os/Build.java" <<'JAVA'
package android.os;
public final class Build {
  public static final class VERSION { public static int SDK_INT = 35; }
  public static final class VERSION_CODES { public static final int Q = 29; }
}
JAVA

cat > "$SRC/android/os/PowerManager.java" <<'JAVA'
package android.os;
public class PowerManager {
  public static final int THERMAL_STATUS_SEVERE = 4;
  public int getCurrentThermalStatus() { return 0; }
}
JAVA

cat > "$SRC/android/util/Base64.java" <<'JAVA'
package android.util;
public final class Base64 {
  public static final int DEFAULT = 0;
  public static byte[] decode(String value, int flags) { return java.util.Base64.getDecoder().decode(value); }
}
JAVA

cat > "$SRC/org/json/JSONArray.java" <<'JAVA'
package org.json;
import java.util.*;
public class JSONArray {
  private final List<Object> values = new ArrayList<>();
  public JSONArray() {}
  public JSONArray put(Object value) { values.add(value); return this; }
  public int length() { return values.size(); }
  public String getString(int index) { return String.valueOf(values.get(index)); }
  public Object get(int index) { return values.get(index); }
}
JAVA

cat > "$SRC/org/json/JSONObject.java" <<'JAVA'
package org.json;
import java.util.*;
public class JSONObject {
  private final Map<String,Object> values = new HashMap<>();
  public JSONObject() {}
  public JSONObject(String raw) {}
  public JSONObject put(String key, Object value) { values.put(key,value); return this; }
  public int optInt(String key, int fallback) { Object v=values.get(key); return v instanceof Number?((Number)v).intValue():fallback; }
  public long optLong(String key, long fallback) { Object v=values.get(key); return v instanceof Number?((Number)v).longValue():fallback; }
  public double optDouble(String key, double fallback) { Object v=values.get(key); return v instanceof Number?((Number)v).doubleValue():fallback; }
  public boolean optBoolean(String key, boolean fallback) { Object v=values.get(key); return v instanceof Boolean?(Boolean)v:fallback; }
  public String optString(String key, String fallback) { Object v=values.get(key); return v==null?fallback:String.valueOf(v); }
  public JSONObject optJSONObject(String key) { Object v=values.get(key); return v instanceof JSONObject?(JSONObject)v:null; }
  public JSONArray optJSONArray(String key) { Object v=values.get(key); return v instanceof JSONArray?(JSONArray)v:null; }
  public String getString(String key) { return String.valueOf(values.get(key)); }
}
JAVA

cat > "$SRC/com/getcapacitor/JSObject.java" <<'JAVA'
package com.getcapacitor;
import org.json.JSONObject;
public class JSObject extends JSONObject {
  @Override public JSObject put(String key, Object value) { super.put(key,value); return this; }
}
JAVA

cat > "$SRC/ai/onnxruntime/OrtProvider.java" <<'JAVA'
package ai.onnxruntime;
public enum OrtProvider { NNAPI, XNNPACK, CPU }
JAVA

cat > "$SRC/ai/onnxruntime/TensorInfo.java" <<'JAVA'
package ai.onnxruntime;
public class TensorInfo {
  public long[] getShape() { return new long[]{1,3,128,128}; }
}
JAVA

cat > "$SRC/ai/onnxruntime/OnnxValue.java" <<'JAVA'
package ai.onnxruntime;
public class OnnxValue { public Object getInfo() { return new TensorInfo(); } }
JAVA

cat > "$SRC/ai/onnxruntime/OnnxTensor.java" <<'JAVA'
package ai.onnxruntime;
import java.nio.*;
public class OnnxTensor extends OnnxValue implements AutoCloseable {
  public static OnnxTensor createTensor(OrtEnvironment env, FloatBuffer buffer, long[] shape) { return new OnnxTensor(); }
  public FloatBuffer getFloatBuffer() { return FloatBuffer.allocate(3*128*128); }
  @Override public void close() {}
}
JAVA

cat > "$SRC/ai/onnxruntime/OrtSession.java" <<'JAVA'
package ai.onnxruntime;
import java.util.*;
public class OrtSession implements AutoCloseable {
  public static class SessionOptions implements AutoCloseable {
    public void addNnapi() {}
    public void addXnnpack(Map<String,String> options) {}
    @Override public void close() {}
  }
  public static class Result implements AutoCloseable {
    public Optional<OnnxValue> get(String name) { return Optional.of(new OnnxTensor()); }
    @Override public void close() {}
  }
  public Set<String> getInputNames() { return new HashSet<>(); }
  public Set<String> getOutputNames() { return new HashSet<>(); }
  public Result run(Map<String,OnnxTensor> feeds) { return new Result(); }
  @Override public void close() {}
}
JAVA

cat > "$SRC/ai/onnxruntime/OrtEnvironment.java" <<'JAVA'
package ai.onnxruntime;
import java.util.*;
public class OrtEnvironment {
  public static OrtEnvironment getEnvironment() { return new OrtEnvironment(); }
  public static EnumSet<OrtProvider> getAvailableProviders() { return EnumSet.of(OrtProvider.CPU); }
  public OrtSession createSession(String file, OrtSession.SessionOptions options) { return new OrtSession(); }
}
JAVA

javac -source 11 -target 11 -d "$OUT" \
  $(find "$SRC" -name '*.java' -print) \
  "$ROOT/payload/part4/PulseV6TrackContract.java" \
  "$ROOT/payload/part4/PulseV6MultiTrackInferenceRuntime.java" \
  "$ROOT/payload/part4/PulseV6TrackContractTest.java"

java -cp "$OUT" ru.pulse.hud.PulseV6TrackContractTest
echo "PulseV6MultiTrackInferenceRuntime stub compilation: PASS"
