#include "pulse_timestamp_reference.h"

#include <cmath>
#include <limits>

PulseTimestampConversion pulseConvertTimestampTicks(
    uint64_t start,
    uint64_t end,
    uint32_t validBits,
    double timestampPeriodNs
) {
    PulseTimestampConversion result;
    if (validBits == 0 || validBits > 64
        || !std::isfinite(timestampPeriodNs) || timestampPeriodNs <= 0.0) {
        return result;
    }

    const uint64_t mask = validBits == 64
        ? std::numeric_limits<uint64_t>::max()
        : ((uint64_t{1} << validBits) - 1u);
    result.elapsedTicks = (end - start) & mask;
    if (result.elapsedTicks == 0) {
        result.status = PulseTimestampConversionStatus::below_resolution;
        return result;
    }

    const long double durationNs =
        static_cast<long double>(result.elapsedTicks)
        * static_cast<long double>(timestampPeriodNs);
    if (!std::isfinite(durationNs)
        || durationNs > static_cast<long double>(std::numeric_limits<double>::max())) {
        result.status = PulseTimestampConversionStatus::invalid;
        result.elapsedTicks = 0;
        return result;
    }

    result.durationNs = static_cast<double>(durationNs);
    if (!std::isfinite(result.durationNs) || result.durationNs <= 0.0) {
        result.status = PulseTimestampConversionStatus::invalid;
        result.elapsedTicks = 0;
        result.durationNs = 0.0;
        return result;
    }

    result.status = PulseTimestampConversionStatus::measured;
    return result;
}
