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
        check(PulseModelManifestContract.isSupportedArchitecture(
            PulseModelManifestContract.V6_ARCHITECTURE, 6), "v6 architecture identity");
        check(!PulseModelManifestContract.isSupportedArchitecture(
            PulseModelManifestContract.V6_ARCHITECTURE, 5), "reject v6 name with v5 version");
        check(!PulseModelManifestContract.isSupportedArchitecture(
            PulseModelManifestContract.V5_ARCHITECTURE, 4), "reject v5 name with v4 version");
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

        Map<String, Long> v6Validation = licenses("CC0-1.0", 120L);
        check(PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.LUCID_SOURCE_PHOTO,
            true, "d".repeat(64), 1_200_000L, 1_100_000L, training, v6Validation
        ), "accept audited V6 source-photo training");

        check(!PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.LUCID_SOURCE_PHOTO,
            false, "d".repeat(64), 1_200_000L, 1_100_000L, training, validation
        ), "reject V6 without source split proof");
        check(!PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.LUCID_SOURCE_PHOTO,
            true, "d".repeat(64), 1_200_000L, 999_999L, training, v6Validation
        ), "reject V6 with fewer than one million source photos");

        check(!PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.LUCID_SOURCE_PHOTO,
            true, "d".repeat(64), 1_200_000L, 1_100_000L,
            licenses("CC-BY-4.0", 1_200_000L), validation
        ), "reject non-CC0 V6 training corpus");

        check(!PulseModelManifestContract.isValidTrainingContract(
            PulseModelManifestContract.LUCID_SOURCE_PHOTO,
            true, "d".repeat(64), 1_200_000L, 1_100_000L,
            training, licenses("CC-BY-4.0", 120L)
        ), "reject non-CC0 V6 validation corpus");

        System.out.println("PulseModelManifestContractTest: PASS");
    }
}
