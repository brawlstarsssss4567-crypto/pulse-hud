import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).with_name("pulse_workstation_preflight.py")
SPEC = importlib.util.spec_from_file_location("pulse_workstation_preflight", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class WorkstationPreflightTests(unittest.TestCase):
    def test_missing_command_is_reported_without_exception(self):
        with mock.patch.object(MODULE.shutil, "which", return_value=None):
            result = MODULE.run_command(["nvidia-smi"])
        self.assertFalse(result["available"])
        self.assertIn("not found", result["reason"])

    def test_command_output_is_bounded(self):
        completed = mock.Mock(returncode=0, stdout="x" * 9000, stderr="")
        with mock.patch.object(MODULE.shutil, "which", return_value="/usr/bin/fake"):
            with mock.patch.object(MODULE.subprocess, "run", return_value=completed):
                result = MODULE.run_command(["fake"])
        self.assertTrue(result["available"])
        self.assertEqual(len(result["output"]), 6000)

    def test_torch_absence_is_nonfatal(self):
        with mock.patch.dict("sys.modules", {"torch": None}):
            result = MODULE.inspect_torch()
        self.assertFalse(result["installed"])
        self.assertEqual(result["reason"], "ModuleNotFoundError")

    def test_report_does_not_expose_adb_serial(self):
        with mock.patch.object(MODULE, "run_command", side_effect=[
            {"available": False}, {"available": False},
            {"available": True, "output": "Android Debug Bridge version 1.0"},
            {"available": True, "output": "List of devices attached\nSECRET_SERIAL\tdevice"},
        ]):
            with mock.patch.object(MODULE, "inspect_torch", return_value={"installed": False}):
                with mock.patch.object(MODULE.shutil, "disk_usage", return_value=mock.Mock(free=100, total=200)):
                    with tempfile.TemporaryDirectory() as tmp:
                        old = Path.cwd()
                        try:
                            import os
                            os.chdir(tmp)
                            with mock.patch.object(MODULE.sys, "argv", ["probe", "--output", "report.json"]):
                                self.assertEqual(MODULE.main(), 0)
                            report = Path("report.json").read_text(encoding="utf-8")
                        finally:
                            os.chdir(old)
        self.assertNotIn("SECRET_SERIAL", report)
        self.assertIn('"connected_device_count": 1', report)
        self.assertIn('"adb_serials_recorded": false', report)


if __name__ == "__main__":
    unittest.main()
