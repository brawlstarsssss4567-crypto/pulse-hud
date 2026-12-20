#!/usr/bin/env bash
set -euo pipefail

: "${ANDROID_HOME:?ANDROID_HOME must point to the Android SDK}"

ANDROID_JAR="$ANDROID_HOME/platforms/android-34/android.jar"
if [[ ! -s "$ANDROID_JAR" ]]; then
  echo "Android API 34 android.jar is missing: $ANDROID_JAR" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/stubs/com/getcapacitor" "$TMP/stubs/ru/pulse/hud" "$TMP/classes"

cat > "$TMP/stubs/com/getcapacitor/JSObject.java" <<'JAVA'
package com.getcapacitor;

import org.json.JSONException;
import org.json.JSONObject;

/** Minimal compile-time facade matching Capacitor's JSON-backed JSObject behavior. */
public class JSObject extends JSONObject {
    private JSObject putUnchecked(String name, Object value) {
        try {
            super.put(name, value);
        } catch (JSONException error) {
            throw new IllegalStateException(error);
        }
        return this;
    }

    @Override
    public JSObject put(String name, Object value) {
        return putUnchecked(name, value);
    }

    @Override
    public JSObject put(String name, boolean value) {
        return putUnchecked(name, value);
    }

    @Override
    public JSObject put(String name, int value) {
        return putUnchecked(name, value);
    }

    @Override
    public JSObject put(String name, long value) {
        return putUnchecked(name, value);
    }

    @Override
    public JSObject put(String name, double value) {
        return putUnchecked(name, value);
    }
}
JAVA

cat > "$TMP/stubs/ru/pulse/hud/PulseGraphicsInferenceRuntime.java" <<'JAVA'
package ru.pulse.hud;

import android.content.Context;
import com.getcapacitor.JSObject;

/** Compile-only boundary stub; ONNX provider probing is covered by the Android app integration. */
public final class PulseGraphicsInferenceRuntime {
    private PulseGraphicsInferenceRuntime() { }
    public static JSObject readCapabilities(Context context) {
        return new JSObject();
    }
}
JAVA

javac -source 8 -target 8 -Xlint:-options \
  -classpath "$ANDROID_JAR" \
  -d "$TMP/classes" \
  "$TMP/stubs/com/getcapacitor/JSObject.java" \
  "$TMP/stubs/ru/pulse/hud/PulseGraphicsInferenceRuntime.java" \
  "$ROOT/payload/part4/PulseGraphicsAndroidCapabilities.java" \
  "$ROOT/payload/part4/PulseGraphicsVulkanProbe.java" \
  "$ROOT/payload/part4/PulseGraphicsRuntimeCapabilityReport.java"

echo "PULSE Android capability bridge Java compile passed against Android API 34."
