package ru.pulse.hud;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

public final class PulseV6TrackContractTest {
    private static void check(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }

    private static Map<String, long[]> shapes(PulseV6TrackContract.Track track) {
        Map<String, long[]> values = new HashMap<>();
        for (String name : PulseV6TrackContract.inputNames(track)) {
            values.put(name, PulseV6TrackContract.inputShape(track, name));
        }
        return values;
    }

    private static boolean ready(
        PulseV6TrackContract.Track track,
        String deployment,
        String quality,
        boolean independent,
        String split,
        boolean sourceVerified,
        int epochs,
        long trainSamples,
        long trainSourceGroups,
        long testSamples,
        long testSourceGroups,
        double psnr,
        double gain,
        double ssimGain,
        boolean androidValidated,
        boolean rendererIntegrated,
        String provider,
        double p95Latency,
        java.util.List<String> names,
        Map<String, long[]> inputShapes,
        java.util.List<String> outputs,
        long[] outputShape
    ) {
        return PulseV6TrackContract.isProductionManifestReady(
            track,
            track.id,
            track.modelId,
            deployment,
            quality,
            independent,
            split,
            sourceVerified,
            "a".repeat(64),
            epochs,
            trainSamples,
            trainSourceGroups,
            testSamples,
            testSourceGroups,
            psnr,
            gain,
            ssimGain,
            androidValidated,
            rendererIntegrated,
            provider,
            p95Latency,
            names,
            inputShapes,
            outputs,
            outputShape
        );
    }

    private static boolean baselineReady(PulseV6TrackContract.Track track) {
        return ready(
            track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
            40, 120_000L, track.minimumTrainingSourceGroups,
            512L, 100L, 35.0, 0.10, 0.01,
            true, true, "NNAPI", 20.0,
            PulseV6TrackContract.inputNames(track), shapes(track),
            Arrays.asList(PulseV6TrackContract.outputName(track)),
            PulseV6TrackContract.outputShape(track)
        );
    }

    public static void main(String[] args) {
        for (PulseV6TrackContract.Track track : PulseV6TrackContract.Track.values()) {
            check(baselineReady(track), "valid release manifest " + track.id);

            check(!ready(
                track, "EXPERIMENTAL_UNSIGNED", "PASS", true, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, 0.01, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject unsigned manifest " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "FAIL", true, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, 0.01, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject failed quality gate " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", false, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, 0.01, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject non-independent benchmark " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "validation", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, 0.01, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject validation split as final benchmark " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", false,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, 0.01, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject unverified source split " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
                19, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, 0.01, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject insufficient training epochs " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
                40, 99_999L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, 0.01, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject insufficient training samples " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups - 1, 512L, 100L,
                35.0, 0.10, 0.01, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject insufficient source groups " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 99L, 100L,
                35.0, 0.10, 0.01, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject insufficient test samples " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 99L,
                35.0, 0.10, 0.01, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject insufficient independent test sources " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, -0.01, 0.01, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject regression against track baseline " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, -0.001, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject SSIM regression " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, 0.01, false, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject missing Android device validation " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, 0.01, true, false, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject missing renderer integration " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, 0.01, true, true, "UNKNOWN", 20.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject unsupported device provider " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, 0.01, true, true, "NNAPI", 40.0,
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject excessive Android latency " + track.id);

            Map<String, long[]> badShapes = shapes(track);
            String firstInput = PulseV6TrackContract.inputNames(track).get(0);
            badShapes.put(firstInput, new long[]{1, 3, 32, 32});
            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true,
                40, 120_000L, track.minimumTrainingSourceGroups, 512L, 100L,
                35.0, 0.10, 0.01, true, true, "NNAPI", 20.0,
                PulseV6TrackContract.inputNames(track), badShapes,
                Arrays.asList(PulseV6TrackContract.outputName(track)), PulseV6TrackContract.outputShape(track)
            ), "reject wrong input shape " + track.id);
        }

        check(Arrays.equals(
            PulseV6TrackContract.inputShape(
                PulseV6TrackContract.Track.RTX_DENOISE,
                "noisy_radiance_depth_normals_albedo"
            ),
            new long[]{1,10,64,64}
        ), "RTX 10-channel ABI");
        check(Arrays.equals(
            PulseV6TrackContract.inputShape(
                PulseV6TrackContract.Track.TEMPORAL_SR,
                "scene_guides_depth_normals_albedo"
            ),
            new long[]{1,7,64,64}
        ), "Temporal 7-guide ABI");

        System.out.println("PulseV6TrackContractTest: PASS");
    }
}
