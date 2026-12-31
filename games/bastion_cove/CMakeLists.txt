cmake_minimum_required(VERSION 3.20)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
project(bastion_cove LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED GEAI_ENGINE_INCLUDE)
    set(GEAI_ENGINE_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../../engine/include")
endif()

file(GLOB bastion_cove_SYSTEMS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/systems/*.cpp")
add_library(bastion_cove SHARED bastion_cove_module.cpp ${bastion_cove_SYSTEMS})
set_target_properties(bastion_cove PROPERTIES PREFIX "")
target_include_directories(bastion_cove PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${GEAI_ENGINE_INCLUDE}")

if(MSVC)
    target_compile_options(bastion_cove PRIVATE /W4 /WX /permissive- /fp:precise)
    target_compile_definitions(bastion_cove PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(bastion_cove PRIVATE -Wall -Wextra -Werror -Wpedantic -fno-fast-math -ffp-contract=off)
endif()
