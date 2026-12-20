#include "pulse_compute_reference.h"

#include <cassert>
#include <cstdint>
#include <vector>

int main() {
    std::vector<uint32_t> values(PULSE_VECTOR_ADD_BUFFER_WORD_COUNT, 0u);
    assert(pulseInitializeVectorAddReferenceBuffer(values.data(), values.size()));
    assert(values[0] == 7u);
    assert(values[255] == 262u);
    assert(values[256] == 11u);
    assert(values[511] == 776u);
    assert(values[512] == 0u);

    for (uint32_t index = 0; index < PULSE_VECTOR_ADD_ELEMENT_COUNT; ++index) {
        const uint32_t a = values[index];
        const uint32_t b = values[PULSE_VECTOR_ADD_ELEMENT_COUNT + index];
        values[(PULSE_VECTOR_ADD_ELEMENT_COUNT * 2u) + index] =
            pulseVectorAddReferenceValue(a, b, index);
    }

    uint32_t mismatchIndex = UINT32_MAX;
    uint32_t expected = 0u;
    uint32_t actual = 0u;
    assert(pulseValidateVectorAddReferenceOutput(
        values.data(), values.size(), &mismatchIndex, &expected, &actual));
    assert(mismatchIndex == UINT32_MAX);

    const uint32_t failingIndex = 127u;
    values[(PULSE_VECTOR_ADD_ELEMENT_COUNT * 2u) + failingIndex] ^= 0x1u;
    assert(!pulseValidateVectorAddReferenceOutput(
        values.data(), values.size(), &mismatchIndex, &expected, &actual));
    assert(mismatchIndex == failingIndex);
    assert(actual != expected);

    assert(!pulseInitializeVectorAddReferenceBuffer(values.data(), 16u));
    assert(!pulseValidateVectorAddReferenceOutput(
        values.data(), 16u, &mismatchIndex, &expected, &actual));
    assert(!pulseInitializeVectorAddReferenceBuffer(nullptr, values.size()));
    assert(!pulseValidateVectorAddReferenceOutput(
        nullptr, values.size(), &mismatchIndex, &expected, &actual));
    return 0;
}
