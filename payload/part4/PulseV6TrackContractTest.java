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
        String fingerprint,
        java.util.List<String> names,
        Map<String, long[]> inputShapes,
        java.util.List<String> outputs,
        long[] outputShape
    ) {
        return PulseV6TrackContract.isProductionManifestReady(
            track, track.id, track.modelId, deployment, quality,
            independent, split, sourceVerified, fingerprint,
            names, inputShapes, outputs, outputShape
        );
    }

    public static void main(String[] args) {
        for (PulseV6TrackContract.Track track : PulseV6TrackContract.Track.values()) {
            check(ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true, "a".repeat(64),
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)),
                PulseV6TrackContract.outputShape(track)
            ), "valid release manifest " + track.id);

            check(!ready(
                track, "EXPERIMENTAL_UNSIGNED", "PASS", true, "test", true, "a".repeat(64),
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)),
                PulseV6TrackContract.outputShape(track)
            ), "reject unsigned manifest " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "FAIL", true, "test", true, "a".repeat(64),
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)),
                PulseV6TrackContract.outputShape(track)
            ), "reject failed quality gate " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", false, "test", true, "a".repeat(64),
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)),
                PulseV6TrackContract.outputShape(track)
            ), "reject non-independent benchmark " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "validation", true, "a".repeat(64),
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)),
                PulseV6TrackContract.outputShape(track)
            ), "reject validation split as final benchmark " + track.id);

            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", false, "a".repeat(64),
                PulseV6TrackContract.inputNames(track), shapes(track),
                Arrays.asList(PulseV6TrackContract.outputName(track)),
                PulseV6TrackContract.outputShape(track)
            ), "reject unverified source split " + track.id);

            Map<String, long[]> badShapes = shapes(track);
            String firstInput = PulseV6TrackContract.inputNames(track).get(0);
            badShapes.put(firstInput, new long[]{1, 3, 32, 32});
            check(!ready(
                track, "PRODUCTION_SIGNED", "PASS", true, "test", true, "a".repeat(64),
                PulseV6TrackContract.inputNames(track), badShapes,
                Arrays.asList(PulseV6TrackContract.outputName(track)),
                PulseV6TrackContract.outputShape(track)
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
