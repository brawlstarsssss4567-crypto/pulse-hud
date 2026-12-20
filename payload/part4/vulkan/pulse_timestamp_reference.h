#pragma once

#include <cstdint>

/** Result of converting a Vulkan timestamp counter interval to nanoseconds. */
enum class PulseTimestampConversionStatus {
    measured,
    below_resolution,
    invalid
};

struct PulseTimestampConversion {
    PulseTimestampConversionStatus status = PulseTimestampConversionStatus::invalid;
    uint64_t elapsedTicks = 0;
    double durationNs = 0.0;
};

/**
 * Convert a modulo timestamp-counter interval using the queue family's valid
 * bit count and the physical device's timestampPeriod (nanoseconds per tick).
 * This function has no Vulkan runtime dependency and can be tested on a host.
 */
PulseTimestampConversion pulseConvertTimestampTicks(
    uint64_t start,
    uint64_t end,
    uint32_t validBits,
    double timestampPeriodNs
);
