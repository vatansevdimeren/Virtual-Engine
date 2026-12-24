#pragma once

#include "geai/module_api.h"
#include "geai/types.hpp"

#include <string>
#include <vector>

namespace geai::module {

// ============================================================================
// Hot-Reloadable C++20 System DLL Host
//
// Copies the source DLL to a shadow temp file before loading so the compiler
// can overwrite the original DLL in-place while the engine is running.
// ============================================================================

class ModuleHost {
public:
    ModuleHost() noexcept = default;
    ~ModuleHost() noexcept;

    ModuleHost(const ModuleHost&) = delete;
    ModuleHost& operator=(const ModuleHost&) = delete;

    ModuleHost(ModuleHost&& other) noexcept;
    ModuleHost& operator=(ModuleHost&& other) noexcept;

    // Shadow-copies `dll_path` and loads it, verifying GEAI_MODULE_API_VERSION.
    // Returns false and populates `out_error` on failure.
    bool load(const std::string& dll_path, std::string& out_error);

    // Checks the source DLL modification time. If newer than the loaded version,
    // unloads the old library, shadow-copies & loads the new one, verifies
    // api_version, and calls on_hot_reload(ctx) while preserving persistent_state.
    // Returns true if a reload succeeded. If no change was detected, returns false
    // with `out_error` empty. If a reload failed, returns false with `out_error` set.
    bool check_and_reload(GeaiHostContext* ctx, std::string& out_error);

    // Calls on_shutdown(ctx) if ctx != nullptr and the export exists, unloads
    // the dynamic library, and removes the shadow temp file.
    void unload(GeaiHostContext* ctx = nullptr);

    bool is_loaded() const noexcept { return exports_ != nullptr; }
    const GeaiModuleExports* exports() const noexcept { return exports_; }
    u32 reload_count() const noexcept { return reload_count_; }
    const std::vector<GeaiSystemManifest>& manifests() const noexcept { return manifests_; }
    const std::string& source_path() const noexcept { return source_path_; }
    const std::string& shadow_path() const noexcept { return shadow_path_; }

private:
    void* lib_handle_ = nullptr;
    const GeaiModuleExports* exports_ = nullptr;
    std::string source_path_;
    std::string shadow_path_;
    std::vector<GeaiSystemManifest> manifests_;
    i64 loaded_mtime_ns_ = 0;
    u32 reload_count_ = 0;
};

}  // namespace geai::module
