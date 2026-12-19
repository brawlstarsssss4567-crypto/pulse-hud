#!/usr/bin/env python3
"""Pin the owner-trusted PULSE x2 model public-key fingerprint into Android source."""
from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

PLACEHOLDER = 'PINNED_MODEL_PUBLIC_KEY_SHA256="__PULSE_MODEL_PUBLIC_KEY_SHA256__"'


def pin_fingerprint(source_path: Path, fingerprint: str) -> None:
    value = fingerprint.strip().lower()
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Fingerprint must be exactly 64 hexadecimal characters.")
    if not source_path.is_file():
        raise FileNotFoundError(f"Android model runtime source not found: {source_path}")

    source = source_path.read_text(encoding="utf-8")
    if source.count(PLACEHOLDER) != 1:
        raise ValueError("Expected exactly one Android model public-key pin placeholder.")
    updated = source.replace(
        PLACEHOLDER,
        f'PINNED_MODEL_PUBLIC_KEY_SHA256="{value}"',
    )
    if PLACEHOLDER in updated or value not in updated:
        raise RuntimeError("Failed to apply Android model public-key fingerprint.")

    source_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=source_path.name + ".",
        suffix=".tmp",
        dir=source_path.parent,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, source_path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage: pin_model_key.py PulseGraphicsInferenceRuntime.java <public-key-sha256>"
        )
    pin_fingerprint(Path(sys.argv[1]), sys.argv[2])
    print("Owner-trusted model public-key fingerprint pinned in Android loader.")


if __name__ == "__main__":
    main()
