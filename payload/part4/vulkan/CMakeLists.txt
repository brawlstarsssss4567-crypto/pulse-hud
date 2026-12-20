cmake_minimum_required(VERSION 3.22.1)
project(pulse_vulkan_probe LANGUAGES CXX)

add_library(pulse_vulkan_probe SHARED pulse_vulkan_probe.cpp)
target_compile_features(pulse_vulkan_probe PRIVATE cxx_std_17)
target_compile_options(pulse_vulkan_probe PRIVATE -Wall -Wextra -Werror)
target_compile_definitions(pulse_vulkan_probe PRIVATE VK_NO_PROTOTYPES=1)

find_library(android-log log)
find_library(android-dl dl)
target_link_libraries(pulse_vulkan_probe PRIVATE ${android-log} ${android-dl})
