#!/usr/bin/env python3
"""Read-only PULSE workstation preflight for Windows/Linux development hosts.

Collects GPU/CUDA/PyTorch/Vulkan/ADB availability and free disk space.
Does not install packages, change drivers, alter device settings, or record
GPU UUIDs, ADB serials, usernames, paths, or personal files.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def run_command(args: list[str], timeout: int = 12) -> dict[str, Any]:
    executable = shutil.which(args[0])
    if not executable:
        return {"available": False, "reason": f"{args[0]} not found on PATH"}
    try:
        completed = subprocess.run(
            [executable, *args[1:]], capture_output=True, text=True,
            timeout=timeout, check=False,
        )
        output = (completed.stdout or completed.stderr).strip()
        return {
            "available": completed.returncode == 0,
            "return_code": completed.returncode,
            "output": output[:6000],
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "reason": type(exc).__name__}


def inspect_torch() -> dict[str, Any]:
    try:
        import torch  # type: ignore
    except Exception as exc:
        return {"installed": False, "reason": type(exc).__name__}

    result: dict[str, Any] = {
        "installed": True,
        "version": str(torch.__version__),
        "cuda_build": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if result["cuda_available"]:
        try:
            index = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(index)
            result.update({
                "device_name": str(props.name),
                "vram_total_bytes": int(props.total_memory),
                "compute_capability": f"{props.major}.{props.minor}",
            })
        except Exception as exc:
            result["device_query_error"] = type(exc).__name__
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="pulse-workstation-report.json")
    args = parser.parse_args()

    try:
        disk = shutil.disk_usage(Path.cwd())
        disk_info = {"free_bytes": disk.free, "total_bytes": disk.total}
    except OSError as exc:
        disk_info = {"error": type(exc).__name__}

    nvidia = run_command([
        "nvidia-smi", "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader",
    ])
    vulkan = run_command(["vulkaninfo", "--summary"], timeout=20)
    adb_version = run_command(["adb", "version"])
    adb_devices = run_command(["adb", "devices"])

    report = {
        "schema": "pulse-workstation-preflight/v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "os": platform.system(),
            "os_release": platform.release(),
            "python": platform.python_version(),
            "architecture": platform.machine(),
        },
        "disk": disk_info,
        "nvidia_smi": nvidia,
        "pytorch": inspect_torch(),
        "vulkaninfo": vulkan,
        "adb": {
            "version": adb_version,
            "devices_command_available": adb_devices.get("available", False),
            "connected_device_count": (
                sum(1 for line in adb_devices.get("output", "").splitlines()[1:]
                    if line.strip().endswith("\tdevice"))
                if adb_devices.get("available") else None
            ),
        },
        "privacy": {
            "adb_serials_recorded": False,
            "gpu_uuids_recorded": False,
            "user_paths_recorded": False,
            "files_scanned": False,
        },
        "notes": [
            "nvidia-smi confirms driver visibility, not CUDA PyTorch compatibility.",
            "PyTorch CUDA availability is checked independently when PyTorch is installed.",
            "Vulkan summary is a host preflight, not proof of Android Vulkan support.",
            "4 GB VRAM requires conservative batch sizes and mixed precision for model experiments.",
        ],
    }

    output_path = Path(args.output)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nReport written to: {output_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
