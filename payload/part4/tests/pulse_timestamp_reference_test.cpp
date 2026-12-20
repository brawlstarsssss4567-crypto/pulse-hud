#include "pulse_timestamp_reference.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>

int main() {
    {
        const auto result = pulseConvertTimestampTicks(10, 110, 32, 0.5);
        assert(result.status == PulseTimestampConversionStatus::measured);
        assert(result.elapsedTicks == 100);
        assert(std::fabs(result.durationNs - 50.0) < 1e-12);
    }
    {
        // An 8-bit query counter wraps from 250 to 5: eleven ticks elapsed.
        const auto result = pulseConvertTimestampTicks(250, 5, 8, 2.0);
        assert(result.status == PulseTimestampConversionStatus::measured);
        assert(result.elapsedTicks == 11);
        assert(std::fabs(result.durationNs - 22.0) < 1e-12);
    }
    {
        // A 64-bit counter wrap is handled without an undefined 64-bit shift.
        const auto result = pulseConvertTimestampTicks(
            std::numeric_limits<uint64_t>::max() - 2, 2, 64, 1.25);
        assert(result.status == PulseTimestampConversionStatus::measured);
        assert(result.elapsedTicks == 5);
        assert(std::fabs(result.durationNs - 6.25) < 1e-12);
    }
    {
        const auto result = pulseConvertTimestampTicks(77, 77, 32, 1.0);
        assert(result.status == PulseTimestampConversionStatus::below_resolution);
        assert(result.elapsedTicks == 0);
        assert(result.durationNs == 0.0);
    }
    {
        assert(pulseConvertTimestampTicks(0, 1, 0, 1.0).status
            == PulseTimestampConversionStatus::invalid);
        assert(pulseConvertTimestampTicks(0, 1, 65, 1.0).status
            == PulseTimestampConversionStatus::invalid);
        assert(pulseConvertTimestampTicks(0, 1, 64, 0.0).status
            == PulseTimestampConversionStatus::invalid);
        assert(pulseConvertTimestampTicks(0, 1, 64, -1.0).status
            == PulseTimestampConversionStatus::invalid);
        assert(pulseConvertTimestampTicks(
            0, 1, 64, std::numeric_limits<double>::infinity()).status
            == PulseTimestampConversionStatus::invalid);
        assert(pulseConvertTimestampTicks(
            0, 1, 64, std::numeric_limits<double>::quiet_NaN()).status
            == PulseTimestampConversionStatus::invalid);
    }
    {
        const auto result = pulseConvertTimestampTicks(
            0, std::numeric_limits<uint64_t>::max(), 64,
            std::numeric_limits<double>::max());
        assert(result.status == PulseTimestampConversionStatus::invalid);
    }

    return 0;
}
