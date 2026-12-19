import unittest

from pulse_device_lab import (
    PACKAGE_RE, decode_vulkan_version, parse_android_features,
    parse_battery, parse_meminfo_kb,
)


class DeviceLabParserTests(unittest.TestCase):
    def test_feature_parser(self):
        features = parse_android_features(
            "feature:android.hardware.vulkan.version=4198400\n"
            "feature:android.hardware.vulkan.level=1\n"
            "feature:android.hardware.opengles.aep\n"
            "not-a-feature\n"
        )
        self.assertEqual(features["android.hardware.vulkan.version"], "4198400")
        self.assertEqual(features["android.hardware.vulkan.level"], "1")
        self.assertEqual(features["android.hardware.opengles.aep"], "declared")

    def test_vulkan_version(self):
        self.assertEqual(decode_vulkan_version("4198400"), {"major": 1, "minor": 0, "patch": 0})
        self.assertIsNone(decode_vulkan_version(None))
        self.assertIsNone(decode_vulkan_version("unknown"))

    def test_memory_parser(self):
        self.assertEqual(
            parse_meminfo_kb("MemTotal: 7890123 kB\nMemAvailable: 2345678 kB\nCached: 123 kB\nSwapFree: 99 kB\n"),
            {"MemTotal": 7890123, "MemAvailable": 2345678, "SwapFree": 99},
        )

    def test_battery_temperature(self):
        parsed = parse_battery("status: 2\nlevel: 84\ntemperature: 327\n")
        self.assertEqual(parsed["temperature_c"], 32.7)
        self.assertEqual(parsed["level"], 84)

    def test_package_id_validation(self):
        self.assertTrue(PACKAGE_RE.fullmatch("ru.pulse.hud"))
        self.assertFalse(PACKAGE_RE.fullmatch("ru.pulse; rm"))
        self.assertFalse(PACKAGE_RE.fullmatch("pulse"))


if __name__ == "__main__":
    unittest.main()
