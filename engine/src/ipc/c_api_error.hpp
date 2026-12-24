#pragma once

#include "geai/engine_api.h"

#include <string_view>

// Shared by the files of the C API; defined in c_api.cpp.
namespace geai::ipc {

// Sets geai_last_error() and returns the result. The detail is appended to the message.
GeaiResult fail(GeaiResult result, std::string_view message, std::string_view detail) noexcept;
// To be called in a catch block. Exceptions must not cross the C ABI.
GeaiResult fail_from_exception() noexcept;
GeaiResult buffer_too_small() noexcept;
GeaiResult write_text(std::string_view text, char* out_buffer, size_t buffer_size, size_t* out_written) noexcept;

}  // namespace geai::ipc
