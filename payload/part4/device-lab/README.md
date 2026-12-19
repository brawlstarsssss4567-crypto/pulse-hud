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

## Windows 11 / NVIDIA workstation preflight

For a development PC such as the PULSE test laptop (RTX 3050 Laptop GPU, 4 GB VRAM), run this read-only host diagnostic from the repository root in PowerShell:

    py payload/part4/device-lab/pulse_workstation_preflight.py --output pulse-workstation-report.json

If the `py` launcher is unavailable, use `python`. The report checks:
- NVIDIA driver visibility and GPU-reported memory via `nvidia-smi`.
- PyTorch installation, CUDA build, CUDA availability, GPU name, VRAM and compute capability (when PyTorch is installed).
- Vulkan loader/tool visibility via `vulkaninfo --summary`.
- ADB availability and the count of connected/authorized devices, without recording device serials.
- Free disk space on the current working volume.

This script does not install or update drivers/packages, change system settings, run a stress test, or scan personal files. Review the JSON before sharing it. Missing optional tools are reported as unavailable rather than treated as fatal.

For the 4 GB VRAM laptop, begin with a small training pilot (batch size 1–2, 128px patches, AMP only after CUDA is confirmed) and monitor GPU memory/temperature. Do not start the 146-shard full corpus download on the 512 GB SSD: the documented corpus alone is approximately 158 GB before cache and working-space overhead. Keep the raw dataset and checkpoints outside Git.
