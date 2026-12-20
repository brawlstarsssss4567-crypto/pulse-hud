package ru.pulse.hud;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

public final class PulseModelManifestContractTest {
    private static void check(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }

    private static Map<String, Long> licenses(String name, long count) {
        Map<String, Long> values = new HashMap<>();
        values.put(name, count);
        return values;
    }

    public static void main(String[] args) {
        check(PulseModelManifestContract.isSupportedArchitecture(
            PulseModelManifestContract.V4_ARCHITECTURE, 4), "v4 architecture identity");
        check(PulseModelManifestContract.isSupportedArchitecture(
            PulseModelManifestContract.V5_ARCHITECTURE, 5), "v5 architecture identity");
        check(!PulseModelManifestContract.isSupportedArchitecture(
            PulseModelManifestContract.V5_ARCHITECTURE, 4), "reject v5 name with v4 version");
        check(PulseModelManifestContract.isSupportedArchitecture(
            PulseModelManifestContract.V6_ARCHITECTURE, 6), "v6 architecture identity");
        check(!PulseModelManifestContract.isSupportedArchitecture(
            PulseModelManifestContract.V6_ARCHITECTURE, 5), "reject v6 name with v5 version");
        check(!PulseModelManifestContract.isSupportedArchitecture(
            "unknown-model", 5), "reject unknown architecture");

        check(PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.LUCID_TILE,
            false, "", 0L, 0L, Collections.emptyMap(), Collections.emptyMap()
        ), "preserve established LUCID tile contract");

        Map<String, Long> training = licenses("CC0-1.0", 1_200_000L);
        Map<String, Long> validation = licenses("CC-BY-4.0", 120L);
        check(PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.SOURCE_IMAGE_RANDOM_PATCH,
            true, "a".repeat(64), 1_200_000L, 1_100_000L, training, validation
        ), "accept fully audited SQLite source-image training");

        check(!PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.SOURCE_IMAGE_RANDOM_PATCH,
            false, "a".repeat(64), 1_200_000L, 1_100_000L, training, validation
        ), "reject missing source split verification");
        check(!PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.SOURCE_IMAGE_RANDOM_PATCH,
            true, "not-a-sha", 1_200_000L, 1_100_000L, training, validation
        ), "reject non-fingerprint corpus identity");
        check(!PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.SOURCE_IMAGE_RANDOM_PATCH,
            true, "a".repeat(64), 999_999L, 1_100_000L, training, validation
        ), "reject insufficient indexed tiles");
        check(!PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.SOURCE_IMAGE_RANDOM_PATCH,
            true, "a".repeat(64), 1_200_000L, 999_999L, training, validation
        ), "reject insufficient independent source groups");
        check(!PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.SOURCE_IMAGE_RANDOM_PATCH,
            true, "a".repeat(64), 1_200_000L, 1_100_000L,
            licenses("UNAPPROVED", 1_200_000L), validation
        ), "reject unapproved training licence");
        check(!PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.SOURCE_IMAGE_RANDOM_PATCH,
            true, "a".repeat(64), 1_200_000L, 1_100_000L,
            training, Collections.emptyMap()
        ), "reject missing validation rights");
        check(!PulseModelManifestContract.isValidTrainingContract(
            "UNKNOWN_SAMPLE_UNIT", true, "a".repeat(64), 1_200_000L, 1_100_000L,
            training, validation
        ), "reject unknown sample unit");

        Map<String, Long> v6TrainingLicenses = licenses("CC0-1.0", 6_782L);
        Map<String, Long> v6ValidationLicenses = licenses("CC0-1.0", 512L);
        check(PulseModelManifestContract.isValidV6TrainingContract(
            PulseModelManifestContract.V6_SOURCE_PHOTO, true, "c".repeat(64),
            6_782L, 512L, 20L, v6TrainingLicenses, v6ValidationLicenses
        ), "accept audited V6 source-photo training");
        check(!PulseModelManifestContract.isValidV6TrainingContract(
            PulseModelManifestContract.V6_SOURCE_PHOTO, false, "c".repeat(64),
            6_782L, 512L, 20L, v6TrainingLicenses, v6ValidationLicenses
        ), "reject V6 without source isolation");
        check(!PulseModelManifestContract.isValidV6TrainingContract(
            PulseModelManifestContract.V6_SOURCE_PHOTO, true, "bad-fingerprint",
            6_782L, 512L, 20L, v6TrainingLicenses, v6ValidationLicenses
        ), "reject V6 invalid data fingerprint");
        check(!PulseModelManifestContract.isValidV6TrainingContract(
            PulseModelManifestContract.V6_SOURCE_PHOTO, true, "c".repeat(64),
            6_782L, 511L, 20L, v6TrainingLicenses, v6ValidationLicenses
        ), "reject V6 short holdout");
        check(!PulseModelManifestContract.isValidV6TrainingContract(
            PulseModelManifestContract.V6_SOURCE_PHOTO, true, "c".repeat(64),
            6_782L, 512L, 19L, v6TrainingLicenses, v6ValidationLicenses
        ), "reject V6 insufficient training epochs");
        check(!PulseModelManifestContract.isValidV6TrainingContract(
            "LUCID_TILE", true, "c".repeat(64),
            6_782L, 512L, 20L, v6TrainingLicenses, v6ValidationLicenses
        ), "reject wrong V6 source unit");
        check(!PulseModelManifestContract.isValidV6TrainingContract(
            PulseModelManifestContract.V6_SOURCE_PHOTO, true, "c".repeat(64),
            6_782L, 512L, 20L, licenses("UNAPPROVED", 6_782L), v6ValidationLicenses
        ), "reject unapproved V6 licence");

        check(PulseModelManifestContract.isValidV6MobileQualityGate(
            6_782L, 512L, 20L, 512L, 35.2, 0.08, 0.001, -0.002, 0.08, 0.001, -0.002
        ), "accept V6 production quality evidence");
        check(!PulseModelManifestContract.isValidV6MobileQualityGate(
            6_782L, 511L, 20L, 512L, 35.2, 0.08, 0.001, -0.002, 0.08, 0.001, -0.002
        ), "reject short V6 validation split");
        check(!PulseModelManifestContract.isValidV6MobileQualityGate(
            6_782L, 512L, 19L, 512L, 35.2, 0.08, 0.001, -0.002, 0.08, 0.001, -0.002
        ), "reject short V6 training");
        check(!PulseModelManifestContract.isValidV6MobileQualityGate(
            6_782L, 512L, 20L, 511L, 35.2, 0.08, 0.001, -0.002, 0.08, 0.001, -0.002
        ), "reject short V6 independent benchmark");
        check(!PulseModelManifestContract.isValidV6MobileQualityGate(
            6_782L, 512L, 20L, 512L, 34.99, 0.08, 0.001, -0.002, 0.08, 0.001, -0.002
        ), "reject V6 below production PSNR floor");
        check(!PulseModelManifestContract.isValidV6MobileQualityGate(
            6_782L, 512L, 20L, 512L, 35.2, 0.049, 0.001, -0.002, 0.08, 0.001, -0.002
        ), "reject V6 below minimum PSNR gain");
        check(!PulseModelManifestContract.isValidV6MobileQualityGate(
            6_782L, 512L, 20L, 512L, 35.2, 0.08, -0.001, -0.002, 0.08, 0.001, -0.002
        ), "reject V6 SSIM regression");
        check(!PulseModelManifestContract.isValidV6MobileQualityGate(
            6_782L, 512L, 20L, 512L, 35.2, 0.08, 0.001, 0.001, 0.08, 0.001, -0.002
        ), "reject V6 LPIPS regression");
        check(!PulseModelManifestContract.isValidV6MobileQualityGate(
            6_782L, 512L, 20L, 512L, Double.NaN, 0.08, 0.001, -0.002, 0.08, 0.001, -0.002
        ), "reject non-finite V6 metrics");

        check(!PulseModelManifestContract.isValidV6MobileQualityGate(
            6_782L, 512L, 20L, 512L, 35.2, 0.08, 0.001, -0.002, 0.049, 0.001, -0.002
        ), "reject insufficient improvement over V5");
        check(!PulseModelManifestContract.isValidV6MobileQualityGate(
            6_782L, 512L, 20L, 512L, 35.2, 0.08, 0.001, -0.002, 0.08, -0.001, -0.002
        ), "reject V5 SSIM regression");
        check(!PulseModelManifestContract.isValidV6MobileQualityGate(
            6_782L, 512L, 20L, 512L, 35.2, 0.08, 0.001, -0.002, 0.08, 0.001, 0.001
        ), "reject V5 LPIPS regression");
        System.out.println("PulseModelManifestContractTest: PASS");
    }
}
