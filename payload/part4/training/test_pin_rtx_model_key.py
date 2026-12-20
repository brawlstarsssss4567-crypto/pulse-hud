from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("pin_rtx_model_key.py")
SPEC = importlib.util.spec_from_file_location("pin_rtx_model_key", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PinRTXModelKeyTests(unittest.TestCase):
    def test_pins_exact_fingerprint_once(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "PulseRtxDenoiserRuntime.java"
            source.write_text(
                'private static final String PINNED_RTX_MODEL_PUBLIC_KEY_SHA256 = "__PULSE_RTX_MODEL_PUBLIC_KEY_SHA256__";\n',
                encoding="utf-8",
            )
            MODULE.pin_fingerprint(source, "A" * 64)
            text = source.read_text(encoding="utf-8")
            self.assertIn('PINNED_RTX_MODEL_PUBLIC_KEY_SHA256 = "' + "a" * 64 + '"', text)
            self.assertNotIn("__PULSE_RTX_MODEL_PUBLIC_KEY_SHA256__", text)

    def test_rejects_malformed_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "PulseRtxDenoiserRuntime.java"
            source.write_text(MODULE.PLACEHOLDER, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "64 hexadecimal"):
                MODULE.pin_fingerprint(source, "not-a-hash")


if __name__ == "__main__":
    unittest.main()
