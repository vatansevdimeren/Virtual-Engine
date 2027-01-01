cmake_minimum_required(VERSION 3.21)

project(GameEngineForAI
    VERSION 11.0.0
    DESCRIPTION "Bare-Metal C++20 AI-First Deterministic Game Engine"
    LANGUAGES C CXX
)

# ============================================================================
# Global Options & Standards
# ============================================================================

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# All top-level targets (including geai.dll) carry the static C++ runtime (/MT or /MTd) so binaries
# start on any PC with consistent CRT linkage regardless of GEAI_BUILD_TESTS. A parent project decides for itself.
if(PROJECT_IS_TOP_LEVEL AND NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

option(GEAI_ENABLE_AVX2 "Enable AVX2/FMA SIMD code generation" OFF)
option(GEAI_ENABLE_ASAN "Enable AddressSanitizer (Debug builds)" OFF)
# Off by default when a parent project pulls the engine in with add_subdirectory().
option(GEAI_BUILD_TESTS "Build CTest unit and determinism test suite" ${PROJECT_IS_TOP_LEVEL})
option(GEAI_BUILD_CLI "Build headless geai_cli driver" ${PROJECT_IS_TOP_LEVEL})
option(GEAI_BUILD_STUDIO "Build geai_studio (AI game director and play window)" ${PROJECT_IS_TOP_LEVEL})
option(GEAI_BUILD_SHARED "Build the C API as a shared library (Python ctypes, C#, ...)" ${PROJECT_IS_TOP_LEVEL})

# ============================================================================
# Compiler Flags (Strict Warnings + Deterministic Floating Point)
#
# Linked PRIVATE everywhere so that projects using geai_core do not inherit /WX or -Werror.
# ============================================================================

add_library(geai_build_options INTERFACE)
target_compile_features(geai_build_options INTERFACE cxx_std_20)

if(MSVC)
    target_compile_options(geai_build_options INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /WX /permissive- /Zc:__cplusplus /EHsc /utf-8>
        $<$<COMPILE_LANGUAGE:C>:/W4 /WX>
        /fp:precise
        /wd4324 # structure was padded due to alignment specifier (expected with alignas(64))
    )
    target_compile_definitions(geai_build_options INTERFACE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
    if(GEAI_ENABLE_AVX2)
        target_compile_options(geai_build_options INTERFACE /arch:AVX2)
    endif()
else()
    target_compile_options(geai_build_options INTERFACE
        -Wall
        -Wextra
        -Werror
        -Wpedantic
        -fno-fast-math
        # GCC and Clang may otherwise fuse a*b+c into FMA (e.g. with -mfma), which rounds
        # differently and breaks bit-exact AVX2/scalar equality.
        -ffp-contract=off
    )
    if(GEAI_ENABLE_AVX2)
        target_compile_options(geai_build_options INTERFACE -mavx2 -mfma)
    endif()
endif()

# Sanitizers must cover the whole program, so consumers do inherit these.
add_library(geai_sanitizers INTERFACE)
if(GEAI_ENABLE_ASAN)
    if(MSVC)
        # /RTC1 is incompatible with /fsanitize=address (MSVC D8016).
        foreach(flag_var CMAKE_CXX_FLAGS_DEBUG CMAKE_C_FLAGS_DEBUG)
            string(REGEX REPLACE "(^| )/RTC[1csu]+( |$)" " " ${flag_var} "${${flag_var}}")
            string(STRIP "${${flag_var}}" ${flag_var})
        endforeach()
        target_compile_options(geai_sanitizers INTERFACE /fsanitize=address)
    else()
        target_compile_options(geai_sanitizers INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(geai_sanitizers INTERFACE -fsanitize=address,undefined)
    endif()
endif()

# ============================================================================
# Core Static Library: geai_core
# ============================================================================

# Portable, no OS dependencies beyond virtual memory. New modules in these folders are picked up
# automatically.
set(GEAI_CORE_SOURCES)
foreach(module memory jobs ecs physics observer audio ipc json game)
    file(GLOB module_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/${module}/*.cpp")
    list(APPEND GEAI_CORE_SOURCES ${module_sources})
endforeach()

add_library(geai_core STATIC ${GEAI_CORE_SOURCES})
target_include_directories(geai_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/engine/include")
target_compile_features(geai_core PUBLIC cxx_std_20)
target_link_libraries(geai_core PUBLIC geai_sanitizers PRIVATE geai_build_options)
if(NOT WIN32)
    find_package(Threads REQUIRED)
    target_link_libraries(geai_core PUBLIC Threads::Threads)
endif()

# ============================================================================
# Windows Layer: geai_platform (window, gamepad, speakers; compiles to stubs elsewhere)
# ============================================================================

file(GLOB GEAI_PLATFORM_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/platform/*.cpp")
add_library(geai_platform STATIC ${GEAI_PLATFORM_SOURCES})
target_link_libraries(geai_platform PUBLIC geai_core PRIVATE geai_build_options)
if(WIN32)
    target_link_libraries(geai_platform PRIVATE user32 gdi32 ole32 avrt windowscodecs)
endif()

# ============================================================================
# Built-in AI: geai_ai (LLM client over WinHTTP, game director)
# ============================================================================

file(GLOB GEAI_AI_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/ai/*.cpp")
add_library(geai_ai STATIC ${GEAI_AI_SOURCES})
target_link_libraries(geai_ai PUBLIC geai_core PRIVATE geai_build_options)
if(WIN32)
    target_link_libraries(geai_ai PRIVATE winhttp)
endif()

# ============================================================================
# Shared C API: geai_capi (geai.dll / libgeai.so), exports only engine_api.h
# ============================================================================

if(GEAI_BUILD_SHARED)
    add_library(geai_capi SHARED ${GEAI_CORE_SOURCES})
    target_include_directories(geai_capi PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/engine/include")
    target_compile_definitions(geai_capi PUBLIC GEAI_SHARED PRIVATE GEAI_BUILDING_SHARED)
    target_link_libraries(geai_capi PUBLIC geai_sanitizers PRIVATE geai_build_options)
    if(NOT WIN32)
        target_link_libraries(geai_capi PRIVATE Threads::Threads)
    endif()
    set_target_properties(geai_capi PROPERTIES
        OUTPUT_NAME geai
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    if(MSVC)
        # Release uses static CRT (/MT) for self-contained geai.dll distribution;
        # Debug uses shared CRT (/MDd) so test_c_api's _CrtSetAllocHook and leak checks observe geai.dll.
        set_target_properties(geai_capi PROPERTIES
            MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:DebugDLL>"
        )
    endif()
endif()

# ============================================================================
# Headless CLI Driver: geai_cli
# ============================================================================

if(GEAI_BUILD_CLI AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/main_cli.cpp")
    add_executable(geai_cli "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/main_cli.cpp")
    target_link_libraries(geai_cli PRIVATE geai_core geai_build_options)
    if(MSVC)
        target_sources(geai_cli PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/geai_cli.manifest")
    endif()
endif()

# ============================================================================
# v2 Module Host & Multi-Agent Conflict Checker: geai_module
# ============================================================================

add_library(geai_module STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/module/module_host.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/module/conflict_checker.cpp"
)
target_link_libraries(geai_module PUBLIC geai_core PRIVATE geai_build_options)
if(NOT WIN32)
    target_link_libraries(geai_module PUBLIC ${CMAKE_DL_LIBS})
endif()

# ============================================================================
# v2 DirectX 11 GPU Renderer: geai_gpu (2D/2.5D lights, 3D mesh, HLSL, PNG)
# ============================================================================

add_library(geai_gpu STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/render/dx11_renderer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/render/dx11_renderer_2d.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/render/dx11_renderer_3d.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/render/dx11_renderer_resources.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/render/mesh_builders.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/render/font_atlas.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/render/keyframe_strip.cpp"
)
target_link_libraries(geai_gpu PUBLIC geai_core PRIVATE geai_build_options)
if(WIN32)
    target_link_libraries(geai_gpu PRIVATE d3d11 d3dcompiler dxgi gdi32 ole32 windowscodecs)
endif()

# Shared ABI v4.11 host bridge sources (reused by geai_agent and runtime ABI tests)
set(GEAI_HOST_BRIDGE_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/host_bridge.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/host_bridge_assets.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/host_bridge_physics.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/host_bridge_audio_io.cpp"
)

# ============================================================================
# v2 CLI-First Agent Command Processor: geai_agent
# ============================================================================

if(GEAI_BUILD_CLI AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/main_agent.cpp")
    add_executable(geai_agent
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/main_agent.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/agent_common.cpp"
        ${GEAI_HOST_BRIDGE_SOURCES}
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/context_window.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/cmd_runtime.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/cmd_runtime_window.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/cmd_runtime_tools.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/cmd_assets.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/cmd_assets_gen.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/cmd_assets_cook.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/cmd_qa.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/cmd_level3d.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/cmd_vfx.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/cmd_material.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/cmd_postfx.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/cmd_daemon.cpp"
    )
    target_include_directories(geai_agent PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src")
    target_link_libraries(geai_agent PRIVATE geai_core geai_platform geai_module geai_gpu geai_build_options)
    if(WIN32)
        target_link_libraries(geai_agent PRIVATE user32 gdi32 ws2_32)
    endif()
    if(MSVC)
        target_sources(geai_agent PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/geai_cli.manifest")
    endif()
endif()

# ============================================================================
# v2 Showcase Hot-Reloadable Gameplay DLL: neon_crypt
# ============================================================================

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/games/neon_crypt/neon_crypt_module.cpp")
    add_library(neon_crypt SHARED "${CMAKE_CURRENT_SOURCE_DIR}/games/neon_crypt/neon_crypt_module.cpp")
    target_include_directories(neon_crypt PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/include")
    target_link_libraries(neon_crypt PRIVATE geai_build_options geai_sanitizers)
    set_target_properties(neon_crypt PROPERTIES PREFIX "")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/games/cyber_arena/cyber_arena_module.cpp")
    add_library(cyber_arena SHARED "${CMAKE_CURRENT_SOURCE_DIR}/games/cyber_arena/cyber_arena_module.cpp")
    target_include_directories(cyber_arena PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/include")
    target_link_libraries(cyber_arena PRIVATE geai_build_options geai_sanitizers)
    set_target_properties(cyber_arena PROPERTIES PREFIX "")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/games/vfx_showcase/vfx_showcase_module.cpp")
    add_library(vfx_showcase SHARED "${CMAKE_CURRENT_SOURCE_DIR}/games/vfx_showcase/vfx_showcase_module.cpp")
    target_include_directories(vfx_showcase PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/include")
    target_link_libraries(vfx_showcase PRIVATE geai_build_options geai_sanitizers)
    set_target_properties(vfx_showcase PROPERTIES PREFIX "")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/games/apex_horizon/apex_horizon_module.cpp")
    add_library(apex_horizon SHARED "${CMAKE_CURRENT_SOURCE_DIR}/games/apex_horizon/apex_horizon_module.cpp")
    target_include_directories(apex_horizon PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/include")
    target_link_libraries(apex_horizon PRIVATE geai_build_options geai_sanitizers)
    set_target_properties(apex_horizon PROPERTIES PREFIX "")
endif()

# ============================================================================
# Studio: geai_studio (interview, build, play, live changes)
# ============================================================================

file(GLOB GEAI_STUDIO_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/studio/*.cpp")
add_library(geai_studio_lib STATIC ${GEAI_STUDIO_SOURCES})
target_link_libraries(geai_studio_lib PUBLIC geai_ai geai_platform PRIVATE geai_build_options)

if(GEAI_BUILD_STUDIO)
    add_executable(geai_studio "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/main_studio.cpp")
    target_link_libraries(geai_studio PRIVATE geai_studio_lib geai_build_options)
    if(MSVC)
        target_sources(geai_studio PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/geai_cli.manifest")
    endif()
endif()

# ============================================================================
# CTest Suite
# ============================================================================

if(GEAI_BUILD_TESTS)
    include(CTest)
    enable_testing()

    function(geai_add_test target_name source_rel_path)
        set(full_path "${CMAKE_CURRENT_SOURCE_DIR}/${source_rel_path}")
        if(EXISTS "${full_path}")
            add_executable(${target_name} "${full_path}")
            target_link_libraries(${target_name} PRIVATE geai_core geai_build_options)
            # Further arguments are parts of the test that can run at the same time.
            set(names ${target_name})
            if(ARGN)
                list(TRANSFORM ARGN PREPEND "${target_name}_" OUTPUT_VARIABLE names)
                foreach(part IN LISTS ARGN)
                    add_test(NAME ${target_name}_${part} COMMAND ${target_name} ${part})
                endforeach()
            else()
                add_test(NAME ${target_name} COMMAND ${target_name})
            endif()
            set_tests_properties(${names} PROPERTIES
                FAIL_REGULAR_EXPRESSION "Detected memory leaks")
        endif()
    endfunction()

    geai_add_test(test_memory   "tests/test_memory.cpp")
    geai_add_test(test_jobs     "tests/test_jobs.cpp")
    geai_add_test(test_ecs      "tests/test_ecs.cpp")
    geai_add_test(test_physics  "tests/test_physics.cpp")
    geai_add_test(test_observer "tests/test_observer.cpp")
    geai_add_test(test_json     "tests/test_json.cpp")
    geai_add_test(test_audio    "tests/test_audio.cpp")
    geai_add_test(test_blueprint "tests/test_blueprint.cpp")
    geai_add_test(test_game     "tests/test_game.cpp")
    geai_add_test(test_features "tests/test_features.cpp")
    geai_add_test(test_abilities "tests/test_abilities.cpp")
    geai_add_test(test_playtest "tests/test_playtest.cpp" findings kinds games)
    target_compile_definitions(test_playtest PRIVATE GEAI_GAMES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/games")
    geai_add_test(test_llm      "tests/test_llm.cpp")
    target_link_libraries(test_llm PRIVATE geai_ai)
    if(WIN32)
        target_link_libraries(test_llm PRIVATE ws2_32)
    endif()
    geai_add_test(test_director "tests/test_director.cpp")
    target_link_libraries(test_director PRIVATE geai_ai)
    geai_add_test(test_editor   "tests/test_editor.cpp")
    target_link_libraries(test_editor PRIVATE geai_studio_lib)
    target_compile_definitions(test_editor PRIVATE GEAI_GAMES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/games")
    geai_add_test(test_studio   "tests/test_studio.cpp")
    target_link_libraries(test_studio PRIVATE geai_studio_lib)
    target_compile_definitions(test_studio PRIVATE GEAI_GAMES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/games")
    geai_add_test(test_window   "tests/test_window.cpp")
    target_link_libraries(test_window PRIVATE geai_platform)
    geai_add_test(test_platform "tests/test_platform.cpp")
    target_link_libraries(test_platform PRIVATE geai_platform)
    geai_add_test(test_module_v2 "tests/test_module_v2.cpp")
    target_link_libraries(test_module_v2 PRIVATE geai_module)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mod_a.cpp" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mod_b.cpp")
        add_library(test_mod_a SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mod_a.cpp")
        target_include_directories(test_mod_a PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/include")
        target_link_libraries(test_mod_a PRIVATE geai_build_options geai_sanitizers)
        set_target_properties(test_mod_a PROPERTIES PREFIX "")

        add_library(test_mod_b SHARED "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mod_b.cpp")
        target_include_directories(test_mod_b PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/include")
        target_link_libraries(test_mod_b PRIVATE geai_build_options geai_sanitizers)
        set_target_properties(test_mod_b PROPERTIES PREFIX "")

        add_dependencies(test_module_v2 test_mod_a test_mod_b)
        target_compile_definitions(test_module_v2 PRIVATE
            GEAI_TEST_MOD_A_PATH="$<TARGET_FILE:test_mod_a>"
            GEAI_TEST_MOD_B_PATH="$<TARGET_FILE:test_mod_b>"
        )
    endif()
    if(WIN32)
        geai_add_test(test_gpu_renderer "tests/test_gpu_renderer.cpp")
        target_link_libraries(test_gpu_renderer PRIVATE geai_gpu)

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_v62_glb_vfs.cpp")
            add_executable(test_v62_glb_vfs
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_v62_glb_vfs.cpp"
                ${GEAI_HOST_BRIDGE_SOURCES}
                "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/agent_common.cpp")
            target_include_directories(test_v62_glb_vfs PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src")
            target_link_libraries(test_v62_glb_vfs PRIVATE geai_core geai_gpu geai_platform geai_module ws2_32 geai_build_options)
            add_test(NAME test_v62_glb_vfs COMMAND test_v62_glb_vfs)
            set_tests_properties(test_v62_glb_vfs PROPERTIES FAIL_REGULAR_EXPRESSION "Detected memory leaks")
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_v70_runtime_abi.cpp")
            add_executable(test_v70_runtime_abi
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_v70_runtime_abi.cpp"
                ${GEAI_HOST_BRIDGE_SOURCES}
                "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/agent_common.cpp")
            target_include_directories(test_v70_runtime_abi PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src")
            target_link_libraries(test_v70_runtime_abi PRIVATE geai_core geai_gpu geai_platform geai_module ws2_32 geai_build_options)
            add_test(NAME test_v70_runtime_abi COMMAND test_v70_runtime_abi)
            set_tests_properties(test_v70_runtime_abi PROPERTIES FAIL_REGULAR_EXPRESSION "Detected memory leaks")
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_v81_runtime.cpp")
            add_executable(test_v81_runtime
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_v81_runtime.cpp"
                ${GEAI_HOST_BRIDGE_SOURCES}
                "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/agent_common.cpp")
            target_include_directories(test_v81_runtime PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src")
            target_link_libraries(test_v81_runtime PRIVATE geai_core geai_gpu geai_platform geai_module ws2_32 geai_build_options)
            add_test(NAME test_v81_runtime COMMAND test_v81_runtime)
            set_tests_properties(test_v81_runtime PROPERTIES FAIL_REGULAR_EXPRESSION "Detected memory leaks")
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abi_v52.cpp")
            add_executable(test_abi_v52
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abi_v52.cpp"
                ${GEAI_HOST_BRIDGE_SOURCES}
                "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/agent_common.cpp")
            target_include_directories(test_abi_v52 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src")
            target_link_libraries(test_abi_v52 PRIVATE geai_core geai_gpu geai_platform geai_module ws2_32 geai_build_options)
            add_test(NAME test_abi_v52 COMMAND test_abi_v52)
            set_tests_properties(test_abi_v52 PROPERTIES FAIL_REGULAR_EXPRESSION "Detected memory leaks")
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abi_v53.cpp")
            add_executable(test_abi_v53
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abi_v53.cpp"
                ${GEAI_HOST_BRIDGE_SOURCES}
                "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/agent_common.cpp")
            target_include_directories(test_abi_v53 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src")
            target_link_libraries(test_abi_v53 PRIVATE geai_core geai_gpu geai_platform geai_module ws2_32 geai_build_options)
            add_test(NAME test_abi_v53 COMMAND test_abi_v53)
            set_tests_properties(test_abi_v53 PROPERTIES FAIL_REGULAR_EXPRESSION "Detected memory leaks")
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abi_v54.cpp")
            add_executable(test_abi_v54
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abi_v54.cpp"
                ${GEAI_HOST_BRIDGE_SOURCES}
                "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/agent_common.cpp")
            target_include_directories(test_abi_v54 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src")
            target_link_libraries(test_abi_v54 PRIVATE geai_core geai_gpu geai_platform geai_module ws2_32 geai_build_options)
            add_test(NAME test_abi_v54 COMMAND test_abi_v54)
            set_tests_properties(test_abi_v54 PROPERTIES FAIL_REGULAR_EXPRESSION "Detected memory leaks")
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abi_v55.cpp")
            add_executable(test_abi_v55
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abi_v55.cpp"
                ${GEAI_HOST_BRIDGE_SOURCES}
                "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/agent_common.cpp")
            target_include_directories(test_abi_v55 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src")
            target_link_libraries(test_abi_v55 PRIVATE geai_core geai_gpu geai_platform geai_module ws2_32 geai_build_options)
            add_test(NAME test_abi_v55 COMMAND test_abi_v55)
            set_tests_properties(test_abi_v55 PROPERTIES FAIL_REGULAR_EXPRESSION "Detected memory leaks")
        endif()

        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abi_v56.cpp")
            add_executable(test_abi_v56
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_abi_v56.cpp"
                ${GEAI_HOST_BRIDGE_SOURCES}
                "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/agent/agent_common.cpp")
            target_include_directories(test_abi_v56 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/engine/src")
            target_link_libraries(test_abi_v56 PRIVATE geai_core geai_gpu geai_platform geai_module ws2_32 geai_build_options)
            add_test(NAME test_abi_v56 COMMAND test_abi_v56)
            set_tests_properties(test_abi_v56 PROPERTIES FAIL_REGULAR_EXPRESSION "Detected memory leaks")
        endif()
    endif()

    geai_add_test(test_physics3d_particles "tests/test_physics3d_particles.cpp")
    geai_add_test(test_nav_procgen "tests/test_nav_procgen.cpp")
    geai_add_test(test_anim_ui "tests/test_anim_ui.cpp")
    geai_add_test(test_save_net "tests/test_save_net.cpp")
    geai_add_test(test_style_audit "tests/test_style_audit.cpp")
    geai_add_test(test_agent_suite "tests/test_agent_suite.cpp")
    target_link_libraries(test_agent_suite PRIVATE geai_gpu geai_platform)
    geai_add_test(test_gltf "tests/test_gltf.cpp")
    geai_add_test(test_behavior_ai "tests/test_behavior_ai.cpp")
    geai_add_test(test_skeleton "tests/test_skeleton.cpp")
    geai_add_test(test_rpg_systems "tests/test_rpg_systems.cpp")
    geai_add_test(test_audio_dsp "tests/test_audio_dsp.cpp")
    geai_add_test(test_camera_i18n "tests/test_camera_i18n.cpp")
    geai_add_test(test_terrain "tests/test_terrain.cpp")
    geai_add_test(test_splines_triggers "tests/test_splines_triggers.cpp")
    geai_add_test(test_spatial "tests/test_spatial.cpp")
    geai_add_test(test_character_joints "tests/test_character_joints.cpp")
    geai_add_test(test_vehicle "tests/test_vehicle.cpp")
    geai_add_test(test_atmosphere "tests/test_atmosphere.cpp")
    geai_add_test(test_crafting_economy "tests/test_crafting_economy.cpp")
    geai_add_test(test_combat_frames "tests/test_combat_frames.cpp")
    geai_add_test(test_analytics "tests/test_analytics.cpp")
    geai_add_test(test_wav_loader "tests/test_wav_loader.cpp")
    geai_add_test(test_asset_cook "tests/test_asset_cook.cpp")
    geai_add_test(test_ik_solver "tests/test_ik_solver.cpp")
    geai_add_test(test_udp_transport "tests/test_udp_transport.cpp")
    if(WIN32)
        target_link_libraries(test_udp_transport PRIVATE ws2_32)
    endif()
    geai_add_test(test_game_templates "tests/test_game_templates.cpp")
    geai_add_test(test_physics_advanced "tests/test_physics_advanced.cpp")
    geai_add_test(test_ui_layout "tests/test_ui_layout.cpp")
    geai_add_test(test_netcode "tests/test_netcode.cpp")
    geai_add_test(test_pak_archive "tests/test_pak_archive.cpp")
    geai_add_test(test_platform_hal "tests/test_platform_hal.cpp")
    geai_add_test(test_resource_cache "tests/test_resource_cache.cpp")
    geai_add_test(test_prefab "tests/test_prefab.cpp")
    geai_add_test(test_audio_3d "tests/test_audio_3d.cpp")
    geai_add_test(test_navmesh_3d "tests/test_navmesh_3d.cpp")
    geai_add_test(test_ai_tactical "tests/test_ai_tactical.cpp")
    geai_add_test(test_world_streaming "tests/test_world_streaming.cpp")
    geai_add_test(test_render_graph "tests/test_render_graph.cpp")
    geai_add_test(test_reflection "tests/test_reflection.cpp")
    geai_add_test(test_destruction_acoustics "tests/test_destruction_acoustics.cpp")
    geai_add_test(test_motion_matching "tests/test_motion_matching.cpp")
    geai_add_test(test_trace_export "tests/test_trace_export.cpp")
    geai_add_test(test_procedural_mesh_3d "tests/test_procedural_mesh_3d.cpp")
    geai_add_test(test_level_3d "tests/test_level_3d.cpp")
    geai_add_test(test_vfx_lab "tests/test_vfx_lab.cpp")
    geai_add_test(test_visual_labs "tests/test_visual_labs.cpp")

    if(TARGET geai_agent)
        add_test(NAME agent_capabilities
            COMMAND geai_agent capabilities)
        add_test(NAME agent_style_init
            COMMAND geai_agent style-init agent_test.style.json --preset noir --overwrite)
        add_test(NAME agent_asset_gen
            COMMAND geai_agent asset-gen agent_test_brick.png --kind brick --size 64 --style pixel_art --seed 42)
        add_test(NAME agent_asset_gen_hd_hero
            COMMAND geai_agent asset-gen agent_test_hd_hero.png --kind hd_hero --size 256 --style tactical_clean)
        add_test(NAME agent_asset_gen_3d
            COMMAND geai_agent asset-gen-3d test_proc_tree.glb --kind tree)
        add_test(NAME agent_sfx_gen
            COMMAND geai_agent sfx-gen test_proc_laser.wav --kind laser --duration 0.2)
        add_test(NAME agent_vfx_init
            COMMAND geai_agent vfx-init agent_test_explosion.vfx.json --preset explosion --overwrite)
        add_test(NAME agent_vfx_validate
            COMMAND geai_agent vfx-validate agent_test_explosion.vfx.json)
        set_tests_properties(agent_vfx_validate PROPERTIES DEPENDS agent_vfx_init)
        add_test(NAME agent_mat_init
            COMMAND geai_agent mat-init agent_test_steel.mat.json --preset brushed_steel --overwrite)
        add_test(NAME agent_mat_validate
            COMMAND geai_agent mat-validate agent_test_steel.mat.json)
        set_tests_properties(agent_mat_validate PROPERTIES DEPENDS agent_mat_init)
        add_test(NAME agent_fx_init
            COMMAND geai_agent fx-init agent_test_cyber.fx.json --preset cyberpunk_bloom --overwrite)
        add_test(NAME agent_fx_validate
            COMMAND geai_agent fx-validate agent_test_cyber.fx.json)
        set_tests_properties(agent_fx_validate PROPERTIES DEPENDS agent_fx_init)
        if(WIN32)
            add_test(NAME agent_vfx_preview
                COMMAND geai_agent vfx-preview agent_test_explosion.vfx.json --out agent_test_vfx_strip.png --frames 4 --width 256 --height 192 --audit-visual)
            set_tests_properties(agent_vfx_preview PROPERTIES DEPENDS agent_vfx_validate)
            add_test(NAME agent_mat_preview
                COMMAND geai_agent mat-preview agent_test_steel.mat.json --out agent_test_mat_strip.png --width 256 --height 192 --audit-visual)
            set_tests_properties(agent_mat_preview PROPERTIES DEPENDS agent_mat_validate)
            add_test(NAME agent_fx_preview
                COMMAND geai_agent fx-preview agent_test_cyber.fx.json --out agent_test_fx_strip.png --width 256 --height 192 --audit-visual)
            set_tests_properties(agent_fx_preview PROPERTIES DEPENDS agent_fx_validate)
        endif()
        if(WIN32)
            add_test(NAME agent_new_game_fps3d
                COMMAND powershell -NoProfile -Command "Remove-Item -Recurse -Force -ErrorAction SilentlyContinue '${CMAKE_CURRENT_BINARY_DIR}/test_scaffold_fps3d'; & '$<TARGET_FILE:geai_agent>' new-game '${CMAKE_CURRENT_BINARY_DIR}/test_scaffold_fps3d' --name test_fps --template fps3d --style tactical_clean; exit $LASTEXITCODE")
            add_test(NAME agent_daemon_ping
                COMMAND powershell -NoProfile -Command "(@{cmd='ping'}|ConvertTo-Json -Compress),(@{cmd='quit'}|ConvertTo-Json -Compress) | & '$<TARGET_FILE:geai_agent>' daemon")
        else()
            add_test(NAME agent_new_game_fps3d
                COMMAND sh -c "rm -rf \"${CMAKE_CURRENT_BINARY_DIR}/test_scaffold_fps3d\" && \"$<TARGET_FILE:geai_agent>\" new-game \"${CMAKE_CURRENT_BINARY_DIR}/test_scaffold_fps3d\" --name test_fps --template fps3d --style tactical_clean")
            add_test(NAME agent_daemon_ping
                COMMAND sh -c "printf '{\"cmd\":\"ping\"}\\n{\"cmd\":\"quit\"}\\n' | \"$<TARGET_FILE:geai_agent>\" daemon")
        endif()
        set_tests_properties(agent_daemon_ping PROPERTIES
            PASS_REGULAR_EXPRESSION "\"pong\":true")
        add_test(NAME agent_verify_neon_crypt_conflicts
            COMMAND geai_agent verify-conflicts "${CMAKE_CURRENT_SOURCE_DIR}/games/neon_crypt/manifests" --check-files --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
        add_test(NAME agent_verify_neon_crypt_mermaid
            COMMAND geai_agent verify-conflicts "${CMAKE_CURRENT_SOURCE_DIR}/games/neon_crypt/manifests" --mermaid)
        if(WIN32)
            add_test(NAME agent_render_3d_demo
                COMMAND geai_agent render-3d-demo --out agent_demo_3d.png)
            add_test(NAME agent_diff_png_self
                COMMAND geai_agent diff-png agent_demo_3d.png agent_demo_3d.png)
            set_tests_properties(agent_diff_png_self PROPERTIES DEPENDS agent_render_3d_demo)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/games/neon_crypt/shaders/neon_crypt.hlsl")
                add_test(NAME agent_check_neon_crypt_shader
                    COMMAND geai_agent check-shader "${CMAKE_CURRENT_SOURCE_DIR}/games/neon_crypt/shaders/neon_crypt.hlsl")
            endif()
        endif()
        if(TARGET neon_crypt)
            add_test(NAME agent_inspect_neon_crypt
                COMMAND geai_agent inspect-dll $<TARGET_FILE:neon_crypt>)
            add_test(NAME agent_benchmark_neon_crypt
                COMMAND geai_agent benchmark $<TARGET_FILE:neon_crypt> --ticks 600)
            add_test(NAME agent_context_dump_neon_crypt
                COMMAND geai_agent context-dump $<TARGET_FILE:neon_crypt> --ticks 60)
            if(WIN32)
                add_test(NAME agent_run_neon_crypt
                    COMMAND geai_agent module-run $<TARGET_FILE:neon_crypt> --ticks 180 --frames 4 --debug --shader "${CMAKE_CURRENT_SOURCE_DIR}/games/neon_crypt/shaders/neon_crypt.hlsl" --verify-determinism --verify-snapshot --profile --out agent_neon_crypt_strip.png)
                add_test(NAME agent_fuzz_neon_crypt
                    COMMAND geai_agent module-run $<TARGET_FILE:neon_crypt> --fuzz-ticks 300 --seed 42 --out agent_neon_crypt_fuzz.png)
                add_test(NAME agent_export_wav_neon_crypt
                    COMMAND geai_agent module-run $<TARGET_FILE:neon_crypt> --ticks 60 --frames 1 --export-wav agent_neon_crypt.wav --out agent_wav_strip.png)
                add_test(NAME agent_record_inputs_neon_crypt
                    COMMAND geai_agent module-run $<TARGET_FILE:neon_crypt> --fuzz-ticks 90 --seed 13 --frames 1 --record-inputs agent_neon_rec.bin --out agent_rec_strip.png)
                add_test(NAME agent_replay_inputs_neon_crypt
                    COMMAND geai_agent module-run $<TARGET_FILE:neon_crypt> --replay-inputs agent_neon_rec.bin --frames 1 --verify-determinism --out agent_replay_strip.png)
                set_tests_properties(agent_replay_inputs_neon_crypt PROPERTIES DEPENDS agent_record_inputs_neon_crypt)
                add_test(NAME agent_context_window_neon_crypt
                    COMMAND geai_agent module-run $<TARGET_FILE:neon_crypt> --ticks 60 --frames 2 --context-window --out agent_neon_context.png)
                add_test(NAME agent_run_neon_crypt_noir_style
                    COMMAND geai_agent module-run $<TARGET_FILE:neon_crypt> --ticks 120 --frames 4 --style noir --verify-determinism --out agent_neon_noir_strip.png)
                add_test(NAME agent_audit_visual_neon_crypt
                    COMMAND geai_agent audit-visual agent_neon_crypt_strip.png --frames 4 --style tactical_clean)
                set_tests_properties(agent_audit_visual_neon_crypt PROPERTIES DEPENDS agent_run_neon_crypt)
                add_test(NAME agent_test_scenario_neon_crypt
                    COMMAND geai_agent test-scenario $<TARGET_FILE:neon_crypt> "${CMAKE_CURRENT_SOURCE_DIR}/games/neon_crypt/smoke.scenario.json")
                add_test(NAME agent_qa_gate_neon_crypt
                    COMMAND geai_agent qa-gate $<TARGET_FILE:neon_crypt> --manifests "${CMAKE_CURRENT_SOURCE_DIR}/games/neon_crypt/manifests" --scenario "${CMAKE_CURRENT_SOURCE_DIR}/games/neon_crypt/smoke.scenario.json" --repo-root "${CMAKE_CURRENT_SOURCE_DIR}" --style tactical_clean --out agent_neon_qa_gate.png)
            endif()
        endif()
        if(TARGET vfx_showcase)
            add_test(NAME agent_verify_vfx_showcase_conflicts
                COMMAND geai_agent verify-conflicts "${CMAKE_CURRENT_SOURCE_DIR}/games/vfx_showcase/manifests" --check-files --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
            add_test(NAME agent_inspect_vfx_showcase
                COMMAND geai_agent inspect-dll $<TARGET_FILE:vfx_showcase>)
            if(WIN32)
                add_test(NAME agent_run_vfx_showcase
                    COMMAND geai_agent module-run $<TARGET_FILE:vfx_showcase> --ticks 240 --frames 6 --verify-determinism --verify-snapshot --out agent_vfx_showcase_strip.png)
            endif()
        endif()

        if(TARGET cyber_arena)
            add_test(NAME agent_verify_cyber_arena_conflicts
                COMMAND geai_agent verify-conflicts "${CMAKE_CURRENT_SOURCE_DIR}/games/cyber_arena/manifests" --check-files --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
            add_test(NAME agent_inspect_cyber_arena
                COMMAND geai_agent inspect-dll $<TARGET_FILE:cyber_arena>)
            add_test(NAME agent_benchmark_cyber_arena
                COMMAND geai_agent benchmark $<TARGET_FILE:cyber_arena> --ticks 600)
            if(WIN32)
                add_test(NAME agent_run_cyber_arena
                    COMMAND geai_agent module-run $<TARGET_FILE:cyber_arena> --ticks 180 --frames 4 --verify-determinism --verify-snapshot --profile --out agent_cyber_arena_strip.png)
                add_test(NAME agent_fuzz_cyber_arena
                    COMMAND geai_agent module-run $<TARGET_FILE:cyber_arena> --fuzz-ticks 300 --seed 7 --out agent_cyber_arena_fuzz.png)
                add_test(NAME agent_qa_gate_cyber_arena
                    COMMAND geai_agent qa-gate $<TARGET_FILE:cyber_arena> --manifests "${CMAKE_CURRENT_SOURCE_DIR}/games/cyber_arena/manifests" --scenario "${CMAKE_CURRENT_SOURCE_DIR}/games/cyber_arena/smoke.scenario.json" --repo-root "${CMAKE_CURRENT_SOURCE_DIR}" --style tactical_clean --out agent_cyber_qa_gate.png)
            endif()
        endif()
        if(TARGET apex_horizon)
            add_test(NAME agent_verify_apex_horizon_conflicts
                COMMAND geai_agent verify-conflicts "${CMAKE_CURRENT_SOURCE_DIR}/games/apex_horizon/manifests" --check-files --repo-root "${CMAKE_CURRENT_SOURCE_DIR}")
            add_test(NAME agent_package_apex_horizon
                COMMAND geai_agent package $<TARGET_FILE:apex_horizon> --out agent_pkg_apex_horizon --assets "${CMAKE_CURRENT_SOURCE_DIR}/games/apex_horizon/manifests" --name apex_horizon)
            if(WIN32)
                add_test(NAME agent_run_apex_horizon
                    COMMAND geai_agent module-run $<TARGET_FILE:apex_horizon> --ticks 180 --frames 4 --width 1280 --height 720 --verify-determinism --verify-snapshot --profile --out agent_apex_horizon_strip.png)
                add_test(NAME agent_qa_gate_apex_horizon
                    COMMAND geai_agent qa-gate $<TARGET_FILE:apex_horizon> --manifests "${CMAKE_CURRENT_SOURCE_DIR}/games/apex_horizon/manifests" --scenario "${CMAKE_CURRENT_SOURCE_DIR}/games/apex_horizon/smoke.scenario.json" --repo-root "${CMAKE_CURRENT_SOURCE_DIR}" --style tactical_clean --out agent_apex_qa_gate.png)
                add_test(NAME agent_playtest_bot_apex_horizon
                    COMMAND geai_agent playtest-bot $<TARGET_FILE:apex_horizon> --persona explorer --ticks 300)
                add_test(NAME agent_playtest_bot_visual_audit
                    COMMAND geai_agent playtest-bot $<TARGET_FILE:apex_horizon> --persona combat --ticks 120 --visual-audit)
                add_test(NAME agent_som_apex_horizon
                    COMMAND geai_agent module-run $<TARGET_FILE:apex_horizon> --ticks 60 --frames 1 --som --som-json test_apex_som.json --out test_apex_som.png)
                add_test(NAME agent_multicam_apex_horizon
                    COMMAND geai_agent module-run $<TARGET_FILE:apex_horizon> --ticks 60 --multi-cam --out test_apex_multicam.png)
            endif()
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_agent_cli_security.cpp")
                add_executable(test_agent_cli_security "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_agent_cli_security.cpp")
                target_link_libraries(test_agent_cli_security PRIVATE geai_core geai_build_options)
                add_dependencies(test_agent_cli_security geai_agent apex_horizon)
                target_compile_definitions(test_agent_cli_security PRIVATE
                    GEAI_AGENT_EXE="$<TARGET_FILE:geai_agent>"
                    GEAI_APEX_DLL="$<TARGET_FILE:apex_horizon>"
                    GEAI_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
                add_test(NAME test_agent_cli_security COMMAND test_agent_cli_security)
                set_tests_properties(test_agent_cli_security PROPERTIES FAIL_REGULAR_EXPRESSION "Detected memory leaks")
            endif()
        endif()
        if(WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/games/aegis_bastion/assets/turret_tower.mesh.json")
            add_test(NAME agent_gen3d_turret_tower
                COMMAND geai_agent asset-gen-3d "${CMAKE_CURRENT_BINARY_DIR}/gen3d_turret_tower.glb" --mesh-json "${CMAKE_CURRENT_SOURCE_DIR}/games/aegis_bastion/assets/turret_tower.mesh.json" --preview-out "${CMAKE_CURRENT_BINARY_DIR}/turret_tower_turntable.png" --size 512)
            add_test(NAME agent_gen3d_hover_drone
                COMMAND geai_agent asset-gen-3d "${CMAKE_CURRENT_BINARY_DIR}/gen3d_hover_drone.glb" --mesh-json "${CMAKE_CURRENT_SOURCE_DIR}/games/aegis_bastion/assets/hover_drone.mesh.json" --preview-out "${CMAKE_CURRENT_BINARY_DIR}/hover_drone_turntable.png" --size 512)
            add_test(NAME agent_gen3d_bastion_mech
                COMMAND geai_agent asset-gen-3d "${CMAKE_CURRENT_BINARY_DIR}/gen3d_bastion_mech.glb" --mesh-json "${CMAKE_CURRENT_SOURCE_DIR}/games/aegis_bastion/assets/bastion_mech.mesh.json" --preview-out "${CMAKE_CURRENT_BINARY_DIR}/bastion_mech_turntable.png" --size 512)
            add_test(NAME agent_level3d_validate_bastion
                COMMAND geai_agent level3d-validate "${CMAKE_CURRENT_SOURCE_DIR}/games/aegis_bastion/assets/bastion_arena.level3d.json")
            add_test(NAME agent_level3d_preview_bastion
                COMMAND geai_agent level3d-preview "${CMAKE_CURRENT_SOURCE_DIR}/games/aegis_bastion/assets/bastion_arena.level3d.json" --out "${CMAKE_CURRENT_BINARY_DIR}/bastion_arena_multicam.png" --multi-cam --som --audit-visual)
            set_tests_properties(agent_level3d_preview_bastion PROPERTIES DEPENDS agent_level3d_validate_bastion)
        endif()
    endif()

    if(GEAI_BUILD_SHARED)
        add_executable(test_c_api "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_c_api.c")
        target_link_libraries(test_c_api PRIVATE geai_capi geai_build_options)
        if(MSVC)
            set_target_properties(test_c_api PROPERTIES
                MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:DebugDLL>"
            )
        endif()
        add_test(NAME test_c_api COMMAND test_c_api)
        set_tests_properties(test_c_api PROPERTIES FAIL_REGULAR_EXPRESSION "Detected memory leaks")
    endif()

    if(TARGET geai_cli)
        add_test(NAME cli_demo_deterministic COMMAND geai_cli --steps 120 --ppm cli_demo_test.ppm)
        set_tests_properties(cli_demo_deterministic PROPERTIES
            PASS_REGULAR_EXPRESSION "\"deterministic\":true")
        add_test(NAME cli_rejects_bad_number COMMAND geai_cli --steps -5)
        set_tests_properties(cli_rejects_bad_number PROPERTIES WILL_FAIL TRUE)
    endif()

    if(TARGET geai_studio)
        add_test(NAME studio_check_sample
            COMMAND geai_studio check "${CMAKE_CURRENT_SOURCE_DIR}/games/star_watch.json")
        add_test(NAME studio_rejects_unknown_command COMMAND geai_studio nonsense)
        set_tests_properties(studio_rejects_unknown_command PROPERTIES WILL_FAIL TRUE)
    endif()
endif()
