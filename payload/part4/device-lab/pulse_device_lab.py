#!/usr/bin/env python3
"""Read-only, privacy-conscious Android preflight collector for PULSE."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPORT_SCHEMA = "pulse-device-lab/v1"
PACKAGE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)+$")


def parse_android_features(output: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in output.splitlines():
        line = raw.strip()
        if line.startswith("feature:"):
            name, sep, value = line[len("feature:"):].partition("=")
            if name:
                result[name] = value if sep else "declared"
    return result


def decode_vulkan_version(value: str | None) -> dict[str, int] | None:
    try:
        packed = int(value, 0) if value is not None else -1
    except (TypeError, ValueError):
        return None
    if packed < 0:
        return None
    return {"major": (packed >> 22) & 0x7F, "minor": (packed >> 12) & 0x3FF, "patch": packed & 0xFFF}


def parse_meminfo_kb(output: str) -> dict[str, int]:
    wanted = {"MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree"}
    found: dict[str, int] = {}
    for line in output.splitlines():
        match = re.match(r"^([A-Za-z_]+):\s+(\d+)\s+kB\b", line.strip())
        if match and match.group(1) in wanted:
            found[match.group(1)] = int(match.group(2))
    return found


def parse_battery(output: str) -> dict[str, int | float | str]:
    found: dict[str, int | float | str] = {}
    for line in output.splitlines():
        key, sep, value = line.strip().partition(":")
        if not sep:
            continue
        key, value = key.strip(), value.strip()
        if key == "temperature":
            try:
                found["temperature_c"] = round(int(value) / 10.0, 1)
            except ValueError:
                pass
        elif key in {"status", "health", "level", "plugged"}:
            try:
                found[key] = int(value)
            except ValueError:
                found[key] = value
    return found


def run(command: list[str], timeout: int = 20) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)


def choose_device(adb: str, requested: str | None) -> str:
    result = run([adb, "devices"], 15)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "adb devices failed")
    online = []
    for line in result.stdout.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 2 and fields[1] == "device":
            online.append(fields[0])
    if requested:
        if requested not in online:
            raise RuntimeError("Requested ADB device is not connected and authorized.")
        return requested
    if len(online) == 0:
        raise RuntimeError("No authorized Android device. Enable USB debugging and accept the RSA prompt.")
    if len(online) > 1:
        raise RuntimeError("Multiple Android devices found; select one with --serial.")
    return online[0]


def shell(adb: str, serial: str, *args: str, timeout: int = 20) -> dict[str, object]:
    try:
        result = run([adb, "-s", serial, "shell", *args], timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "command timed out"}
    output = (result.stdout or "").strip()
    if result.returncode:
        return {"ok": False, "error": (result.stderr or output or "command failed").strip()[:2000]}
    return {"ok": True, "output": output[:16000]}


def collect_report(adb: str, serial: str, package: str | None = None) -> dict[str, object]:
    commands = {
        "manufacturer": shell(adb, serial, "getprop", "ro.product.manufacturer"),
        "model": shell(adb, serial, "getprop", "ro.product.model"),
        "android_release": shell(adb, serial, "getprop", "ro.build.version.release"),
        "android_api": shell(adb, serial, "getprop", "ro.build.version.sdk"),
        "supported_abis": shell(adb, serial, "getprop", "ro.product.cpu.abilist"),
        "features": shell(adb, serial, "pm", "list", "features"),
        "meminfo": shell(adb, serial, "cat", "/proc/meminfo"),
        "battery": shell(adb, serial, "dumpsys", "battery"),
        "thermal": shell(adb, serial, "dumpsys", "thermalservice", timeout=30),
    }

    def value(key: str) -> str:
        item = commands[key]
        return str(item.get("output", "")) if item.get("ok") else ""

    features = parse_android_features(value("features"))
    try:
        api = int(value("android_api"))
    except ValueError:
        api = None
    app = None
    if package:
        app = {
            "package": package,
            "memory": shell(adb, serial, "dumpsys", "meminfo", package, timeout=30),
            "overlay_appop": shell(adb, serial, "cmd", "appops", "get", package, "SYSTEM_ALERT_WINDOW"),
            "usage_access_appop": shell(adb, serial, "cmd", "appops", "get", package, "GET_USAGE_STATS"),
        }
    return {
        "schema": REPORT_SCHEMA,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "privacy": "ADB serial, IMEI, account data, location, installed-app inventory and user files are not recorded.",
        "device": {
            "manufacturer": value("manufacturer") or None,
            "model": value("model") or None,
            "android_release": value("android_release") or None,
            "android_api_level": api,
            "supported_abis": value("supported_abis") or None,
        },
        "graphics_declarations": {
            "vulkan_feature_declared": "android.hardware.vulkan.version" in features,
            "vulkan_version_raw": features.get("android.hardware.vulkan.version"),
            "vulkan_version": decode_vulkan_version(features.get("android.hardware.vulkan.version")),
            "vulkan_level": features.get("android.hardware.vulkan.level"),
            "opengles_aep_declared": "android.hardware.opengles.aep" in features,
            "feature_names": sorted(features),
            "runtime_vulkan_probe": "NOT_PERFORMED_REQUIRES_NATIVE_VULKAN_RENDERER",
        },
        "memory_kb": parse_meminfo_kb(value("meminfo")),
        "battery": parse_battery(value("battery")),
        "thermal_service": commands["thermal"],
        "command_status": {k: {"ok": bool(v.get("ok")), "error": v.get("error")} for k, v in commands.items()},
        "app_diagnostics": app,
        "limitations": [
            "PackageManager Vulkan declarations do not prove that device creation, extensions, compute pipelines or ray queries work.",
            "Thermal and battery data are diagnostic snapshots; OEM firmware is authoritative.",
            "GPU memory is not inferred from system RAM.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default="adb", help="ADB executable")
    parser.add_argument("--serial", help="Select one ADB device; serial is not written to the report")
    parser.add_argument("--package", help="Optional installed PULSE application ID for process/AppOps diagnostics")
    parser.add_argument("--output", type=Path, help="Write JSON to a file instead of stdout")
    args = parser.parse_args()
    if args.package and not PACKAGE_RE.fullmatch(args.package):
        parser.error("--package must be a dotted Android application ID")
    adb = shutil.which(args.adb) if Path(args.adb).name == args.adb else args.adb
    if not adb or (Path(args.adb).name == args.adb and not shutil.which(args.adb)):
        parser.error("ADB not found; install Android SDK Platform-Tools and add adb to PATH.")
    try:
        serial = choose_device(adb, args.serial)
        report = collect_report(adb, serial, args.package)
    except (RuntimeError, OSError) as exc:
        print(f"PULSE Device Lab: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"PULSE Device Lab report written to {args.output}")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
