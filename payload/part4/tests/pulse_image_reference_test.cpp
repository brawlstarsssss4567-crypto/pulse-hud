#include "pulse_image_reference.h"

#include <cassert>
#include <cstdint>
#include <vector>

int main() {
    constexpr size_t rowBytes = PULSE_IMAGE_REFERENCE_TIGHT_ROW_BYTES;
    constexpr size_t imageBytes = PULSE_IMAGE_REFERENCE_TIGHT_BUFFER_BYTES;
    std::vector<uint8_t> input(imageBytes, 0u);
    std::vector<uint8_t> output(imageBytes, 0u);

    assert(pulseInitializeImageTransformReference(
        input.data(), input.size(),
        PULSE_IMAGE_REFERENCE_WIDTH, PULSE_IMAGE_REFERENCE_HEIGHT, rowBytes));

    for (uint32_t y = 0; y < PULSE_IMAGE_REFERENCE_HEIGHT; ++y) {
        for (uint32_t x = 0; x < PULSE_IMAGE_REFERENCE_WIDTH; ++x) {
            const size_t offset = (static_cast<size_t>(y) * rowBytes) + (x * 4u);
            pulseImageTransformReferencePixel(&input[offset], &output[offset]);
        }
    }

    uint32_t mismatchX = UINT32_MAX;
    uint32_t mismatchY = UINT32_MAX;
    uint32_t mismatchChannel = UINT32_MAX;
    assert(pulseValidateImageTransformReference(
        input.data(), input.size(), rowBytes,
        output.data(), output.size(), rowBytes,
        PULSE_IMAGE_REFERENCE_WIDTH, PULSE_IMAGE_REFERENCE_HEIGHT,
        &mismatchX, &mismatchY, &mismatchChannel));
    assert(mismatchX == UINT32_MAX);

    const uint32_t failingX = 7u;
    const uint32_t failingY = 9u;
    const uint32_t failingChannel = 2u;
    const size_t failingOffset =
        (static_cast<size_t>(failingY) * rowBytes) + (failingX * 4u) + failingChannel;
    output[failingOffset] ^= 0x01u;
    assert(!pulseValidateImageTransformReference(
        input.data(), input.size(), rowBytes,
        output.data(), output.size(), rowBytes,
        PULSE_IMAGE_REFERENCE_WIDTH, PULSE_IMAGE_REFERENCE_HEIGHT,
        &mismatchX, &mismatchY, &mismatchChannel));
    assert(mismatchX == failingX);
    assert(mismatchY == failingY);
    assert(mismatchChannel == failingChannel);

    constexpr size_t paddedRowBytes = rowBytes + 8u;
    std::vector<uint8_t> paddedInput(paddedRowBytes * PULSE_IMAGE_REFERENCE_HEIGHT, 0xcd);
    std::vector<uint8_t> paddedOutput(paddedRowBytes * PULSE_IMAGE_REFERENCE_HEIGHT, 0xcd);
    assert(pulseInitializeImageTransformReference(
        paddedInput.data(), paddedInput.size(),
        PULSE_IMAGE_REFERENCE_WIDTH, PULSE_IMAGE_REFERENCE_HEIGHT, paddedRowBytes));

    for (uint32_t y = 0; y < PULSE_IMAGE_REFERENCE_HEIGHT; ++y) {
        for (uint32_t x = 0; x < PULSE_IMAGE_REFERENCE_WIDTH; ++x) {
            const size_t offset = (static_cast<size_t>(y) * paddedRowBytes) + (x * 4u);
            pulseImageTransformReferencePixel(&paddedInput[offset], &paddedOutput[offset]);
        }
        for (size_t byte = rowBytes; byte < paddedRowBytes; ++byte) {
            assert(paddedInput[(static_cast<size_t>(y) * paddedRowBytes) + byte] == 0xcd);
            assert(paddedOutput[(static_cast<size_t>(y) * paddedRowBytes) + byte] == 0xcd);
        }
    }

    assert(pulseValidateImageTransformReference(
        paddedInput.data(), paddedInput.size(), paddedRowBytes,
        paddedOutput.data(), paddedOutput.size(), paddedRowBytes,
        PULSE_IMAGE_REFERENCE_WIDTH, PULSE_IMAGE_REFERENCE_HEIGHT,
        &mismatchX, &mismatchY, &mismatchChannel));

    assert(!pulseInitializeImageTransformReference(
        nullptr, imageBytes, PULSE_IMAGE_REFERENCE_WIDTH,
        PULSE_IMAGE_REFERENCE_HEIGHT, rowBytes));
    assert(!pulseInitializeImageTransformReference(
        input.data(), imageBytes, PULSE_IMAGE_REFERENCE_WIDTH,
        PULSE_IMAGE_REFERENCE_HEIGHT, rowBytes - 1u));
    assert(!pulseValidateImageTransformReference(
        input.data(), imageBytes, rowBytes,
        output.data(), imageBytes, rowBytes,
        0u, PULSE_IMAGE_REFERENCE_HEIGHT,
        nullptr, nullptr, nullptr));
    return 0;
}
