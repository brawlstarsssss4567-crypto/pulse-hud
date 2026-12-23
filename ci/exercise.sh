#!/usr/bin/env bash
set -eu
mkdir -p proof
report() {
    adb logcat -d -b crash >proof/crash.txt || true
    adb logcat -d -t 3000 | grep -E 'AndroidRuntime|ru.pulse|EGL_emulation|Fatal signal|lowmemorykiller|ANR in' | tail -180 >proof/runtime.txt || true
    tail -40 proof/crash.txt
}
trap report EXIT
cat "$HOME/.android/avd/test.ini"
adb shell getprop ro.build.version.sdk
sleep 5
adb shell am start -W -n "${PULSE_PACKAGE:-ru.pulse.hud.native20}/ru.pulse.MainActivity"
timeout 400 python -u ci/verify-hud.py
