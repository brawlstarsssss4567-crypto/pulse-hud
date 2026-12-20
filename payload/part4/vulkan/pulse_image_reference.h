#pragma once

#include <cstddef>
#include <cstdint>

constexpr uint32_t PULSE_IMAGE_REFERENCE_WIDTH = 16;
constexpr uint32_t PULSE_IMAGE_REFERENCE_HEIGHT = 16;
constexpr uint32_t PULSE_IMAGE_REFERENCE_CHANNELS = 4;
constexpr size_t PULSE_IMAGE_REFERENCE_TIGHT_ROW_BYTES =
    static_cast<size_t>(PULSE_IMAGE_REFERENCE_WIDTH) * PULSE_IMAGE_REFERENCE_CHANNELS;
constexpr size_t PULSE_IMAGE_REFERENCE_TIGHT_BUFFER_BYTES =
    PULSE_IMAGE_REFERENCE_TIGHT_ROW_BYTES * PULSE_IMAGE_REFERENCE_HEIGHT;

/** Initialize a deterministic RGBA8 image, respecting caller row stride. */
bool pulseInitializeImageTransformReference(
    uint8_t* pixels,
    size_t bufferBytes,
    uint32_t width,
    uint32_t height,
    size_t rowStrideBytes
);

/** CPU oracle: invert RGB channels, preserve alpha exactly. */
void pulseImageTransformReferencePixel(const uint8_t* inputRgba, uint8_t* outputRgba);

/** Validate every pixel in a readback buffer, with independent row strides. */
bool pulseValidateImageTransformReference(
    const uint8_t* inputPixels,
    size_t inputBufferBytes,
    size_t inputRowStrideBytes,
    const uint8_t* outputPixels,
    size_t outputBufferBytes,
    size_t outputRowStrideBytes,
    uint32_t width,
    uint32_t height,
    uint32_t* mismatchX,
    uint32_t* mismatchY,
    uint32_t* mismatchChannel
);
