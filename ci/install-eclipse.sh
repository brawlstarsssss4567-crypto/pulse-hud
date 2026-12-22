#!/usr/bin/env bash
# The emulator can report sys.boot_completed before the package manager
# accepts an installation. Wait for services and stage a local APK.
set -eu
adb wait-for-device
for attempt in $(seq 1 30); do
    if adb shell pm path android | grep -q '^package:'; then break; fi
    sleep 2
done
for attempt in 1 2 3; do
    if adb install --no-streaming -r apk/app-debug.apk; then exit 0; fi
    sleep 5
    adb wait-for-device
done
adb shell df -h /data
exit 1
