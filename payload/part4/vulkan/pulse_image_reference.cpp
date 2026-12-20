#include "pulse_image_reference.h"

#include <cstring>

namespace {

bool validImageBuffer(
    size_t bufferBytes,
    uint32_t width,
    uint32_t height,
    size_t rowStrideBytes
) {
    if (width == 0 || height == 0) return false;
    if (static_cast<size_t>(width)
        > (static_cast<size_t>(-1) / PULSE_IMAGE_REFERENCE_CHANNELS)) {
        return false;
    }
    const size_t minimumRowBytes =
        static_cast<size_t>(width) * PULSE_IMAGE_REFERENCE_CHANNELS;
    if (rowStrideBytes < minimumRowBytes) return false;
    if (height > 0 && rowStrideBytes > (static_cast<size_t>(-1) / height)) {
        return false;
    }
    return bufferBytes >= rowStrideBytes * height;
}

}  // namespace

bool pulseInitializeImageTransformReference(
    uint8_t* pixels,
    size_t bufferBytes,
    uint32_t width,
    uint32_t height,
    size_t rowStrideBytes
) {
    if (pixels == nullptr || !validImageBuffer(
        bufferBytes, width, height, rowStrideBytes)) {
        return false;
    }

    for (uint32_t y = 0; y < height; ++y) {
        uint8_t* row = pixels + (static_cast<size_t>(y) * rowStrideBytes);
        for (uint32_t x = 0; x < width; ++x) {
            uint8_t* pixel = row + (static_cast<size_t>(x) * 4u);
            pixel[0] = static_cast<uint8_t>((x * 13u + y * 7u) & 0xffu);
            pixel[1] = static_cast<uint8_t>((x * 3u + y * 17u + 29u) & 0xffu);
            pixel[2] = static_cast<uint8_t>((x * 19u + y * 5u + 71u) & 0xffu);
            pixel[3] = 255u;
        }
    }
    return true;
}

void pulseImageTransformReferencePixel(const uint8_t* inputRgba, uint8_t* outputRgba) {
    if (inputRgba == nullptr || outputRgba == nullptr) return;
    outputRgba[0] = static_cast<uint8_t>(255u - inputRgba[0]);
    outputRgba[1] = static_cast<uint8_t>(255u - inputRgba[1]);
    outputRgba[2] = static_cast<uint8_t>(255u - inputRgba[2]);
    outputRgba[3] = inputRgba[3];
}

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
) {
    if (inputPixels == nullptr || outputPixels == nullptr
        || !validImageBuffer(inputBufferBytes, width, height, inputRowStrideBytes)
        || !validImageBuffer(outputBufferBytes, width, height, outputRowStrideBytes)) {
        return false;
    }

    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* inputRow =
            inputPixels + (static_cast<size_t>(y) * inputRowStrideBytes);
        const uint8_t* outputRow =
            outputPixels + (static_cast<size_t>(y) * outputRowStrideBytes);
        for (uint32_t x = 0; x < width; ++x) {
            const uint8_t* inputPixel = inputRow + (static_cast<size_t>(x) * 4u);
            const uint8_t* outputPixel = outputRow + (static_cast<size_t>(x) * 4u);
            uint8_t expected[4] = {0, 0, 0, 0};
            pulseImageTransformReferencePixel(inputPixel, expected);
            for (uint32_t channel = 0; channel < 4; ++channel) {
                if (outputPixel[channel] != expected[channel]) {
                    if (mismatchX != nullptr) *mismatchX = x;
                    if (mismatchY != nullptr) *mismatchY = y;
                    if (mismatchChannel != nullptr) *mismatchChannel = channel;
                    return false;
                }
            }
        }
    }
    return true;
}
