cmake_minimum_required(VERSION 3.20)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
project(solaris_citadel LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED GEAI_ENGINE_INCLUDE)
    set(GEAI_ENGINE_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../../engine/include")
endif()

file(GLOB solaris_citadel_SYSTEMS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/systems/*.cpp")
add_library(solaris_citadel SHARED solaris_citadel_module.cpp ${solaris_citadel_SYSTEMS})
set_target_properties(solaris_citadel PROPERTIES PREFIX "")
target_include_directories(solaris_citadel PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${GEAI_ENGINE_INCLUDE}")

if(MSVC)
    target_compile_options(solaris_citadel PRIVATE /W4 /WX /permissive- /fp:precise)
    target_compile_definitions(solaris_citadel PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(solaris_citadel PRIVATE -Wall -Wextra -Werror -Wpedantic -fno-fast-math -ffp-contract=off)
endif()
