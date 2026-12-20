#include "pulse_compute_reference.h"

bool pulseInitializeVectorAddReferenceBuffer(uint32_t* values, size_t wordCount) {
    if (values == nullptr || wordCount < PULSE_VECTOR_ADD_BUFFER_WORD_COUNT) {
        return false;
    }

    for (uint32_t index = 0; index < PULSE_VECTOR_ADD_ELEMENT_COUNT; ++index) {
        values[index] = index + 7u;
        values[PULSE_VECTOR_ADD_ELEMENT_COUNT + index] = (index * 3u) + 11u;
        values[(PULSE_VECTOR_ADD_ELEMENT_COUNT * 2u) + index] = 0u;
    }
    return true;
}

uint32_t pulseVectorAddReferenceValue(uint32_t a, uint32_t b, uint32_t index) {
    return (a * 3u) + (b * 5u) + index;
}

bool pulseValidateVectorAddReferenceOutput(
    const uint32_t* values,
    size_t wordCount,
    uint32_t* mismatchIndex,
    uint32_t* expectedValue,
    uint32_t* actualValue
) {
    if (values == nullptr || wordCount < PULSE_VECTOR_ADD_BUFFER_WORD_COUNT) {
        return false;
    }

    for (uint32_t index = 0; index < PULSE_VECTOR_ADD_ELEMENT_COUNT; ++index) {
        const uint32_t a = values[index];
        const uint32_t b = values[PULSE_VECTOR_ADD_ELEMENT_COUNT + index];
        const uint32_t expected = pulseVectorAddReferenceValue(a, b, index);
        const uint32_t actual = values[(PULSE_VECTOR_ADD_ELEMENT_COUNT * 2u) + index];
        if (actual != expected) {
            if (mismatchIndex != nullptr) *mismatchIndex = index;
            if (expectedValue != nullptr) *expectedValue = expected;
            if (actualValue != nullptr) *actualValue = actual;
            return false;
        }
    }
    return true;
}
