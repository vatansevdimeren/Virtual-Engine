cmake_minimum_required(VERSION 3.20)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
project(aegis_bastion LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED GEAI_ENGINE_INCLUDE)
    set(GEAI_ENGINE_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../../engine/include")
endif()

add_library(aegis_bastion SHARED aegis_bastion_module.cpp)
set_target_properties(aegis_bastion PROPERTIES PREFIX "")
target_include_directories(aegis_bastion PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${GEAI_ENGINE_INCLUDE}")

if(MSVC)
    target_compile_options(aegis_bastion PRIVATE /W4 /WX /permissive- /fp:precise)
    target_compile_definitions(aegis_bastion PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(aegis_bastion PRIVATE -Wall -Wextra -Werror -Wpedantic -fno-fast-math -ffp-contract=off)
endif()
