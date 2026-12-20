#pragma once

#include <cstddef>
#include <cstdint>

constexpr uint32_t PULSE_VECTOR_ADD_ELEMENT_COUNT = 256;
constexpr size_t PULSE_VECTOR_ADD_BUFFER_WORD_COUNT =
    static_cast<size_t>(PULSE_VECTOR_ADD_ELEMENT_COUNT) * 3u;

/**
 * Initialize A, B and O regions in one contiguous uint32_t storage buffer.
 * Layout: [A:256][B:256][O:256].
 */
bool pulseInitializeVectorAddReferenceBuffer(
    uint32_t* values,
    size_t wordCount
);

/** CPU oracle for one element of the deterministic vector-add workload. */
uint32_t pulseVectorAddReferenceValue(uint32_t a, uint32_t b, uint32_t index);

/**
 * Compare all output words in a contiguous [A][B][O] buffer against the
 * CPU oracle. Optional mismatch outputs identify the first failing element.
 */
bool pulseValidateVectorAddReferenceOutput(
    const uint32_t* values,
    size_t wordCount,
    uint32_t* mismatchIndex,
    uint32_t* expectedValue,
    uint32_t* actualValue
);
