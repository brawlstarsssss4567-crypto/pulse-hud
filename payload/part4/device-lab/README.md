# PULSE Android Device Lab

Read-only ADB preflight collector for physical Android validation of PULSE Parts 1–4.

## Requirements
- Android SDK Platform-Tools installed; adb is on PATH.
- Python 3.10 or newer.
- USB debugging enabled and this computer authorized.
- One connected Android device.

## Run
From the repository root:

    python3 payload/part4/device-lab/pulse_device_lab.py --output pulse-device-report.json

On Windows PowerShell, use python if that is the installed command.

Optional app diagnostics (use the actual installed application ID):

    python3 payload/part4/device-lab/pulse_device_lab.py --package ru.pulse.hud --output pulse-device-report.json

The package ID shown is an example, not a confirmed application ID. Optional diagnostics read process memory and the overlay/Usage Access AppOps states. If multiple devices are connected, select one with --serial SERIAL; the serial is never written to the report.

## Collected data
- Manufacturer/model, Android release/API and supported CPU ABIs.
- PackageManager-declared Vulkan version/level and OpenGL ES AEP declaration.
- System memory totals/availability, battery state/temperature and thermal-service diagnostics.
- Optional PULSE process memory and overlay/Usage Access AppOps state.

No ADB serial, IMEI, account data, location, installed-app inventory, screenshots or user files are collected. Review the JSON before sharing it.

## Limitations
This is a preflight snapshot, not a graphics benchmark. Android feature declarations do not prove Vulkan device creation, required extensions, compute pipelines, acceleration-structure build or a working PULSE render graph. Those require the native Vulkan reference renderer and runtime probes. The collector does not install apps, change permissions, start overlays, alter GPU clocks or run a stress test.
