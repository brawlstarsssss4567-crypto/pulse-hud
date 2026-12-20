package ru.pulse.hud;

import java.util.Map;

/** Strict, dependency-light contract for signed PULSE model manifests. */
public final class PulseModelManifestContract {
    public static final String V4_ARCHITECTURE = "PULSEReconstructionNet-x2";
    public static final String V5_ARCHITECTURE = "PULSEAstraSpatialReconstructionNet-x2";
    public static final String V6_ARCHITECTURE = "PULSEV6SpatialNet-x2";
    public static final String LUCID_TILE = "LUCID_TILE";
    public static final String SOURCE_IMAGE_RANDOM_PATCH = "SOURCE_IMAGE_RANDOM_PATCH";
    public static final String V6_SOURCE_PHOTO = "SOURCE_PHOTO";

    private PulseModelManifestContract() { }

    public static boolean isSupportedArchitecture(String architecture, int version) {
        return (V4_ARCHITECTURE.equals(architecture) && version == 4)
            || (V5_ARCHITECTURE.equals(architecture) && version == 5)
            || (V6_ARCHITECTURE.equals(architecture) && version == 6);
    }

    public static boolean isValidTrainingContract(
        String sampleUnit,
        boolean sourceSplitVerified,
        String corpusFingerprint,
        long indexedTiles,
        long originalSourceGroups,
        Map<String, Long> trainingLicenseCounts,
        Map<String, Long> validationLicenseCounts
    ) {
        // Preserve the established LUCID tile contract.
        if (LUCID_TILE.equals(sampleUnit)) return true;

        // Random source-image patches are accepted only from a fully audited,
        // immutable, split-exclusive SQLite corpus with rights for both splits.
        if (!SOURCE_IMAGE_RANDOM_PATCH.equals(sampleUnit)
            || !sourceSplitVerified
            || corpusFingerprint == null
            || !corpusFingerprint.matches("[a-fA-F0-9]{64}")
            || indexedTiles < 1_000_000L
            || originalSourceGroups < 1_000_000L) {
            return false;
        }
        return hasApprovedLicenses(trainingLicenseCounts)
            && hasApprovedLicenses(validationLicenseCounts);
    }

    /** V6 uses a source-photo split rather than the legacy million-tile SQLite corpus. */
    public static boolean isValidV6TrainingContract(
        String sampleUnit,
        boolean sourceSplitVerified,
        String datasetAuditFingerprint,
        long trainingSourcePhotos,
        long validationSourcePhotos,
        long trainingEpochs,
        Map<String, Long> trainingLicenseCounts,
        Map<String, Long> validationLicenseCounts
    ) {
        if (!V6_SOURCE_PHOTO.equals(sampleUnit)
            || !sourceSplitVerified
            || datasetAuditFingerprint == null
            || !datasetAuditFingerprint.matches("[a-fA-F0-9]{64}")
            || trainingSourcePhotos < 1_000L
            || validationSourcePhotos < 512L
            || trainingEpochs < 20L) {
            return false;
        }
        return hasApprovedLicenses(trainingLicenseCounts)
            && hasApprovedLicenses(validationLicenseCounts);
    }

    /** V6 production mobile quality gate; all values must come from the same independent paired benchmark. */
    public static boolean isValidV6MobileQualityGate(
        long trainingSourcePhotos,
        long validationSourcePhotos,
        long trainingEpochs,
        long independentBenchmarkScenes,
        double psnrDb,
        double psnrGainDb,
        double ssimGain,
        double lpipsDelta,
        double psnrDeltaVsV5,
        double ssimDeltaVsV5,
        double lpipsDeltaVsV5
    ) {
        return trainingSourcePhotos >= 1_000L
            && validationSourcePhotos >= 512L
            && trainingEpochs >= 20L
            && independentBenchmarkScenes >= 512L
            && Double.isFinite(psnrDb) && psnrDb >= 35.0
            && Double.isFinite(psnrGainDb) && psnrGainDb >= 0.05
            && Double.isFinite(ssimGain) && ssimGain >= 0.0
            && Double.isFinite(lpipsDelta) && lpipsDelta <= 0.0
            && Double.isFinite(psnrDeltaVsV5) && psnrDeltaVsV5 >= 0.05
            && Double.isFinite(ssimDeltaVsV5) && ssimDeltaVsV5 >= 0.0
            && Double.isFinite(lpipsDeltaVsV5) && lpipsDeltaVsV5 <= 0.0;
    }

    private static boolean hasApprovedLicenses(Map<String, Long> counts) {
        if (counts == null || counts.isEmpty()) return false;
        for (Map.Entry<String, Long> entry : counts.entrySet()) {
            String license = entry.getKey();
            Long count = entry.getValue();
            if (!isApprovedLicense(license) || count == null || count <= 0L) return false;
        }
        return true;
    }

    private static boolean isApprovedLicense(String license) {
        return "CC0-1.0".equals(license)
            || "CC-BY-4.0".equals(license)
            || "CC-BY-SA-4.0".equals(license)
            || "PUBLIC-DOMAIN".equals(license)
            || "OWNED".equals(license);
    }
}
