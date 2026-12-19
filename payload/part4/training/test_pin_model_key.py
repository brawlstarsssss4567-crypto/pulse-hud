from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pin_model_key import PLACEHOLDER, pin_fingerprint


class PinModelKeyTests(unittest.TestCase):
    def test_pins_valid_fingerprint_exactly_once(self):
        fingerprint = "a" * 64
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "PulseGraphicsInferenceRuntime.java"
            source.write_text(
                "class Runtime { private static final String " + PLACEHOLDER + "; }\n",
                encoding="utf-8",
            )
            pin_fingerprint(source, fingerprint)
            result = source.read_text(encoding="utf-8")
            self.assertIn(f'PINNED_MODEL_PUBLIC_KEY_SHA256="{fingerprint}"', result)
            self.assertNotIn("__PULSE_MODEL_PUBLIC_KEY_SHA256__", result)

    def test_rejects_bad_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "Runtime.java"
            source.write_text("class Runtime {}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "64 hexadecimal"):
                pin_fingerprint(source, "abc")

    def test_rejects_missing_or_duplicate_placeholder(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "Runtime.java"
            source.write_text("class Runtime {}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                pin_fingerprint(source, "b" * 64)
            source.write_text(PLACEHOLDER + "\n" + PLACEHOLDER, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                pin_fingerprint(source, "b" * 64)

    def test_does_not_modify_source_when_fingerprint_is_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "Runtime.java"
            original = PLACEHOLDER + "\n"
            source.write_text(original, encoding="utf-8")
            with self.assertRaises(ValueError):
                pin_fingerprint(source, "not-a-fingerprint")
            self.assertEqual(source.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
