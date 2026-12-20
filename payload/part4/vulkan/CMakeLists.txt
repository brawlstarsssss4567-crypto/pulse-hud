cmake_minimum_required(VERSION 3.22.1)
project(pulse_vulkan_probe LANGUAGES CXX)

add_library(pulse_vulkan_probe SHARED pulse_vulkan_probe.cpp pulse_vulkan_compute.cpp pulse_vulkan_image_compute.cpp pulse_compute_reference.cpp pulse_image_reference.cpp)
target_compile_features(pulse_vulkan_probe PRIVATE cxx_std_17)
target_compile_options(pulse_vulkan_probe PRIVATE -Wall -Wextra -Werror)
target_compile_definitions(pulse_vulkan_probe PRIVATE VK_NO_PROTOTYPES=1)

# The Android NDK ships glslc in shader-tools/. Compile GLSL to SPIR-V at
# build time and embed the validated module into the shared library. This
# avoids an APK asset lookup or a runtime shader compiler dependency.
set(PULSE_NDK_ROOT "${CMAKE_ANDROID_NDK}")
if(NOT PULSE_NDK_ROOT AND DEFINED ENV{ANDROID_NDK_HOME})
    set(PULSE_NDK_ROOT "$ENV{ANDROID_NDK_HOME}")
endif()
set(PULSE_SHADER_TOOL_HINTS)
if(PULSE_NDK_ROOT)
    file(GLOB PULSE_SHADER_TOOL_HINTS "${PULSE_NDK_ROOT}/shader-tools/*")
endif()
find_program(PULSE_GLSLC NAMES glslc glslc.exe HINTS ${PULSE_SHADER_TOOL_HINTS})
if(NOT PULSE_GLSLC)
    message(FATAL_ERROR "PULSE Vulkan compute requires the NDK shader-tools glslc compiler")
endif()

set(PULSE_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/pulse_vector_add.comp")
set(PULSE_SHADER_BINARY "${CMAKE_CURRENT_BINARY_DIR}/shaders/pulse_vector_add.comp.spv")
set(PULSE_SHADER_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/pulse_vector_add_spv.h")

add_custom_command(
    OUTPUT "${PULSE_SHADER_BINARY}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${PULSE_GLSLC}" --target-env=vulkan1.0 -O
            "${PULSE_SHADER_SOURCE}" -o "${PULSE_SHADER_BINARY}"
    DEPENDS "${PULSE_SHADER_SOURCE}"
    COMMENT "Compiling PULSE vector-add compute shader to SPIR-V"
    VERBATIM
)
add_custom_command(
    OUTPUT "${PULSE_SHADER_HEADER}"
    COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_SPV=${PULSE_SHADER_BINARY}"
            "-DOUTPUT_HEADER=${PULSE_SHADER_HEADER}"
            "-DSYMBOL_PREFIX=PulseVectorAdd"
            "-DSHADER_ID=PULSE_VECTOR_ADD_COMPUTE_SHADER_V1"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_spirv.cmake"
    DEPENDS "${PULSE_SHADER_BINARY}" "${CMAKE_CURRENT_SOURCE_DIR}/embed_spirv.cmake"
    COMMENT "Validating and embedding PULSE SPIR-V module"
    VERBATIM
)
add_custom_target(pulse_vulkan_shader DEPENDS "${PULSE_SHADER_HEADER}")

set(PULSE_IMAGE_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/pulse_image_transform.comp")
set(PULSE_IMAGE_SHADER_BINARY "${CMAKE_CURRENT_BINARY_DIR}/shaders/pulse_image_transform.comp.spv")
set(PULSE_IMAGE_SHADER_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/pulse_image_transform_spv.h")

add_custom_command(
    OUTPUT "${PULSE_IMAGE_SHADER_BINARY}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${PULSE_GLSLC}" --target-env=vulkan1.0 -O
            "${PULSE_IMAGE_SHADER_SOURCE}" -o "${PULSE_IMAGE_SHADER_BINARY}"
    DEPENDS "${PULSE_IMAGE_SHADER_SOURCE}"
    COMMENT "Compiling PULSE RGBA8 image transform shader to SPIR-V"
    VERBATIM
)
add_custom_command(
    OUTPUT "${PULSE_IMAGE_SHADER_HEADER}"
    COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_SPV=${PULSE_IMAGE_SHADER_BINARY}"
            "-DOUTPUT_HEADER=${PULSE_IMAGE_SHADER_HEADER}"
            "-DSYMBOL_PREFIX=PulseImageTransform"
            "-DSHADER_ID=PULSE_IMAGE_TRANSFORM_COMPUTE_SHADER_V1"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_spirv.cmake"
    DEPENDS "${PULSE_IMAGE_SHADER_BINARY}" "${CMAKE_CURRENT_SOURCE_DIR}/embed_spirv.cmake"
    COMMENT "Validating and embedding PULSE image-transform SPIR-V module"
    VERBATIM
)
add_custom_target(pulse_vulkan_image_shader DEPENDS "${PULSE_IMAGE_SHADER_HEADER}")
add_dependencies(pulse_vulkan_probe pulse_vulkan_shader pulse_vulkan_image_shader)
target_include_directories(pulse_vulkan_probe PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")

find_library(android-log log)
find_library(android-dl dl)
target_link_libraries(pulse_vulkan_probe PRIVATE ${android-log} ${android-dl})
