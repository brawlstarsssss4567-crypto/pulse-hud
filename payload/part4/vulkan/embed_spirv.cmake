if(NOT DEFINED INPUT_SPV OR NOT DEFINED OUTPUT_HEADER)
    message(FATAL_ERROR "INPUT_SPV and OUTPUT_HEADER are required")
endif()

file(READ "${INPUT_SPV}" SPIRV_HEX HEX)
string(LENGTH "${SPIRV_HEX}" SPIRV_HEX_LENGTH)
if(SPIRV_HEX_LENGTH LESS 40)
    message(FATAL_ERROR "Generated SPIR-V module is empty or truncated")
endif()
math(EXPR SPIRV_REMAINDER "${SPIRV_HEX_LENGTH} % 8")
if(NOT SPIRV_REMAINDER EQUAL 0)
    message(FATAL_ERROR "SPIR-V byte length is not divisible by four")
endif()
string(SUBSTRING "${SPIRV_HEX}" 0 8 SPIRV_MAGIC)
if(NOT SPIRV_MAGIC STREQUAL "03022307")
    message(FATAL_ERROR "Generated file does not have the SPIR-V magic number")
endif()

math(EXPR SPIRV_WORD_COUNT "${SPIRV_HEX_LENGTH} / 8")
math(EXPR SPIRV_LAST_WORD "${SPIRV_WORD_COUNT} - 1")
get_filename_component(OUTPUT_DIR "${OUTPUT_HEADER}" DIRECTORY)
file(MAKE_DIRECTORY "${OUTPUT_DIR}")
file(WRITE "${OUTPUT_HEADER}"
    "#pragma once\n#include <cstddef>\n#include <cstdint>\n"
    "static constexpr uint32_t kPulseVectorAddSpv[] = {\n")

foreach(WORD_INDEX RANGE 0 ${SPIRV_LAST_WORD})
    math(EXPR BYTE_OFFSET "${WORD_INDEX} * 8")
    string(SUBSTRING "${SPIRV_HEX}" ${BYTE_OFFSET} 2 BYTE0)
    math(EXPR BYTE1_OFFSET "${BYTE_OFFSET} + 2")
    math(EXPR BYTE2_OFFSET "${BYTE_OFFSET} + 4")
    math(EXPR BYTE3_OFFSET "${BYTE_OFFSET} + 6")
    string(SUBSTRING "${SPIRV_HEX}" ${BYTE1_OFFSET} 2 BYTE1)
    string(SUBSTRING "${SPIRV_HEX}" ${BYTE2_OFFSET} 2 BYTE2)
    string(SUBSTRING "${SPIRV_HEX}" ${BYTE3_OFFSET} 2 BYTE3)
    file(APPEND "${OUTPUT_HEADER}" "    0x${BYTE3}${BYTE2}${BYTE1}${BYTE0}u,\n")
endforeach()

file(APPEND "${OUTPUT_HEADER}"
    "};\nstatic constexpr size_t kPulseVectorAddSpvByteSize = sizeof(kPulseVectorAddSpv);\n"
    "static constexpr const char kPulseVectorAddShaderId[] = \"PULSE_VECTOR_ADD_COMPUTE_SHADER_V1\";\n")
