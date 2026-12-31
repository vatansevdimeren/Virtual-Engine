#include "geai/studio.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <system_error>
#include <thread>
#include <utility>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

namespace geai::studio {

namespace {

// An empty path, which names no file, if the text is not valid UTF-8.
std::filesystem::path to_path(const std::string& utf8) {
    try {
        return std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
    } catch (const std::system_error&) {
        return {};
    }
}

std::string to_text(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

// Writes text into a file next to path that did not exist before. Returns an empty path on failure.
std::filesystem::path write_temporary(const std::string& path, std::string_view text) {
    if (to_path(path).empty()) {
        return {};
    }
    for (u32 n = 0; n < 100u; ++n) {
        const std::filesystem::path p = to_path(path + ".tmp" + (n == 0u ? std::string() : std::to_string(n)));
#if defined(_WIN32)
        std::FILE* file = nullptr;
        if (_wfopen_s(&file, p.c_str(), L"wbx") != 0) {
            file = nullptr;
        }
#else
        std::FILE* file = std::fopen(p.c_str(), "wbx");
#endif
        std::error_code ec;
        if (file == nullptr) {
            if (std::filesystem::exists(p, ec)) {
                continue;  // Somebody else's
            }
            return {};
        }
        const bool written = std::fwrite(text.data(), 1u, text.size(), file) == text.size();
        const bool closed = std::fclose(file) == 0;
        if (written && closed) {
            return p;
        }
        std::filesystem::remove(p, ec);
        return {};
    }
    return {};
}

}  // namespace

bool read_text_file(const std::string& path, std::string& out) {
    std::error_code ec;
    const std::filesystem::path p = to_path(path);
    if (!std::filesystem::is_regular_file(p, ec)) {
        return false;
    }
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return !in.bad();
}

bool file_exists(const std::string& path) {
    std::error_code ec;
    return std::filesystem::exists(to_path(path), ec);
}

bool write_text_file(const std::string& path, std::string_view text) {
    const std::filesystem::path temporary = write_temporary(path, text);
    if (temporary.empty()) {
        return false;
    }
    std::error_code ec;
    const std::filesystem::path target = to_path(path);
    for (u32 attempt = 0; attempt < 5u; ++attempt) {
        ec.clear();
        std::filesystem::rename(temporary, target, ec);
        if (!ec) {
            return true;
        }
        if (attempt + 1u < 5u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    return false;
}

WriteResult write_new_text_file(const std::string& path, std::string_view text) {
    if (file_exists(path)) {
        return WriteResult::Exists;
    }
    const std::filesystem::path temporary = write_temporary(path, text);
    if (temporary.empty()) {
        return WriteResult::Failed;
    }
    std::error_code ec;
#if defined(_WIN32)
    const bool moved = MoveFileExW(temporary.c_str(), to_path(path).c_str(), 0) != FALSE;  // Does not replace
#else
    std::filesystem::create_hard_link(temporary, to_path(path), ec);  // Does not replace
    const bool moved = !ec;
#endif
    std::filesystem::remove(temporary, ec);
    return moved ? WriteResult::Ok : (file_exists(path) ? WriteResult::Exists : WriteResult::Failed);
}

bool remove_file(const std::string& path) {
    std::error_code ec;
    return !path.empty() && std::filesystem::remove(to_path(path), ec) && !ec;
}

bool prepare_folder_of(const std::string& path) {
    std::error_code ec;
    const std::filesystem::path folder = to_path(path).parent_path();
    if (!folder.empty()) {
        std::filesystem::create_directories(folder, ec);
    }
    const std::filesystem::path probe = write_temporary(path, "");
    return !probe.empty() && std::filesystem::remove(probe, ec);
}

std::string free_path(const std::string& path) {
    const std::filesystem::path p = to_path(path);
    std::string candidate = path;
    for (u32 n = 2u; file_exists(candidate); ++n) {
        candidate = to_text(p.parent_path() / p.stem()) + "_" + std::to_string(n) + to_text(p.extension());
    }
    return candidate;
}

bool is_folder(const std::string& path) {
    std::error_code ec;
    return (!path.empty() && (path.back() == '/' || path.back() == '\\')) || std::filesystem::is_directory(to_path(path), ec);
}

std::string with_ending(std::string path, std::string_view ending) {
    const auto same = [](char a, char b) { return (a >= 'A' && a <= 'Z' ? static_cast<char>(a - 'A' + 'a') : a) == b; };
    if (path.size() <= ending.size() || !std::equal(path.end() - static_cast<isize>(ending.size()), path.end(), ending.begin(), same)) {
        path += ending;
    }
    return path;
}

std::string join_path(const std::string& folder, const std::string& name) {
    const bool has_slash = folder.empty() || folder.back() == '/' || folder.back() == '\\';
    return folder + (has_slash ? "" : "/") + name;
}

std::string temporary_folder() {
    std::error_code ec;
    const std::filesystem::path p = std::filesystem::temp_directory_path(ec);
    return ec ? std::string(".") : to_text(p);
}

std::string file_name_from_title(std::string_view title) {
    struct Letter {
        std::string_view from;
        char to;
    };
    constexpr Letter kLetters[] = {
        {"ç", 'c'}, {"Ç", 'c'}, {"ğ", 'g'}, {"Ğ", 'g'}, {"ı", 'i'}, {"İ", 'i'},
        {"ö", 'o'}, {"Ö", 'o'}, {"ş", 's'}, {"Ş", 's'}, {"ü", 'u'}, {"Ü", 'u'},
        {"â", 'a'}, {"î", 'i'}, {"û", 'u'}};
    std::string name;
    for (usize i = 0; i < title.size() && name.size() < 48u;) {
        const char c = title[i];
        char next = '_';
        usize length = 1u;
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            next = c;
        } else if (c >= 'A' && c <= 'Z') {
            next = static_cast<char>(c - 'A' + 'a');
        } else {
            for (const Letter& letter : kLetters) {
                if (title.substr(i, letter.from.size()) == letter.from) {
                    next = letter.to;
                    length = letter.from.size();
                    break;
                }
            }
        }
        if (next != '_' || (!name.empty() && name.back() != '_')) {
            name.push_back(next);
        }
        i += length;
    }
    while (!name.empty() && name.back() == '_') {
        name.pop_back();
    }
    // Names like "con" and "nul" are devices on Windows, whatever the extension.
    return name.size() < 5u ? "game" + (name.empty() ? std::string() : "_" + name) : name;
}

std::string beside(const std::string& path, std::string_view ending, std::string_view extension) {
    const std::filesystem::path p = to_path(path);
    return to_text(p.parent_path() / p.stem()) + std::string(ending) + std::string(extension);
}

// ----------------------------------------------------------------------------
// Attached games: [program][game][length: 8 bytes][hash of the game: 8 bytes][kMark]
// ----------------------------------------------------------------------------

namespace {

constexpr std::string_view kMark = "GEAI attached/1\n";
constexpr usize kTrailer = 16u + kMark.size();
constexpr u64 kMaxGameBytes = 64u << 20u;

void append_u64(std::string& out, u64 value) {
    for (u32 i = 0; i < 8u; ++i) {
        out.push_back(static_cast<char>(value >> (8u * i) & 0xFFu));
    }
}

u64 read_u64(std::string_view bytes) noexcept {
    u64 value = 0u;
    for (u32 i = 0; i < 8u; ++i) {
        value |= static_cast<u64>(static_cast<u8>(bytes[i])) << (8u * i);
    }
    return value;
}

// Marks a Windows program as one without a console window.
void hide_console(std::string& program) noexcept {
    constexpr usize kSizeOfOptionalHeader = 20u;
    constexpr usize kOptionalHeader = 24u;
    constexpr usize kSubsystem = kOptionalHeader + 68u;
    const auto byte = [&](usize at) noexcept { return static_cast<usize>(static_cast<u8>(program[at])); };
    const auto u16_le = [&](usize at) noexcept { return static_cast<u16>(byte(at) | (byte(at + 1u) << 8u)); };
    if (program.size() < 0x40u || program.compare(0u, 2u, "MZ") != 0) {
        return;
    }
    const usize header = byte(0x3Cu) | (byte(0x3Du) << 8u) | (byte(0x3Eu) << 16u) | (byte(0x3Fu) << 24u);
    if (header >= program.size() || program.size() - header < kOptionalHeader + 2u ||
        program.compare(header, 4u, std::string_view("PE\0\0", 4u)) != 0) {
        return;
    }
    const usize opt_size = u16_le(header + kSizeOfOptionalHeader);
    if (opt_size < 70u || program.size() - header - kOptionalHeader < opt_size) {
        return;
    }
    const u16 magic = u16_le(header + kOptionalHeader);
    if (magic != 0x010Bu && magic != 0x020Bu) {
        return;
    }
    if (u16_le(header + kSubsystem) == 3u) {
        program[header + kSubsystem] = 2;
        program[header + kSubsystem + 1u] = 0;
    }
}

}  // namespace

WriteResult export_game(const std::string& program, const std::string& target, std::string_view game) {
    std::string bytes;
    std::string attached;
    if (game.size() > kMaxGameBytes || !read_text_file(program, bytes) || read_attached_game(program, attached)) {
        return WriteResult::Failed;
    }
    hide_console(bytes);
    bytes += game;
    append_u64(bytes, game.size());
    append_u64(bytes, fnv1a_64(game.data(), game.size()));
    bytes += kMark;
    const WriteResult written = write_new_text_file(target, bytes);
#if !defined(_WIN32)
    if (written == WriteResult::Ok) {
        std::error_code ec;
        std::filesystem::permissions(to_path(target), std::filesystem::perms::owner_exec | std::filesystem::perms::group_exec,
                                     std::filesystem::perm_options::add, ec);
    }
#endif
    return written;
}

bool read_attached_game(const std::string& program, std::string& game) {
    std::ifstream file(to_path(program), std::ios::binary | std::ios::ate);
    const std::streamoff size = file ? static_cast<std::streamoff>(file.tellg()) : -1;
    if (size < static_cast<std::streamoff>(kTrailer)) {
        return false;
    }
    std::string trailer(kTrailer, '\0');
    file.seekg(size - static_cast<std::streamoff>(kTrailer));
    if (!file.read(trailer.data(), static_cast<std::streamsize>(kTrailer)) || trailer.compare(16u, kMark.size(), kMark) != 0) {
        return false;
    }
    const u64 length = read_u64(trailer);
    if (length > kMaxGameBytes || length > static_cast<u64>(size) - kTrailer) {
        return false;
    }
    game.assign(static_cast<usize>(length), '\0');
    file.seekg(size - static_cast<std::streamoff>(kTrailer) - static_cast<std::streamoff>(length));
    return static_cast<bool>(file.read(game.data(), static_cast<std::streamsize>(length))) &&
           fnv1a_64(game.data(), game.size()) == read_u64(std::string_view(trailer).substr(8u));
}

std::string describe_failure(ai::LlmResult::Status status, const std::string& details) {
    using S = ai::LlmResult::Status;
    const char* text = "AI request failed";
    switch (status) {
        case S::Ok: break;
        case S::Cancelled: return "Cancelled";
        case S::BadConfig: text = "AI connection is not configured"; break;
        case S::Network: text = "Could not connect to AI service"; break;
        case S::Auth: text = "API key was rejected; check your key and provider"; break;
        case S::NotFound: text = "Model or URL not found; list models with: geai_studio models"; break;
        case S::BadRequest: text = "Service rejected the request"; break;
        case S::RateLimited: text = "Rate limit reached or out of credits"; break;
        case S::ServerError: text = "Temporary service error"; break;
        case S::Refused: text = "Model declined this request"; break;
        case S::Truncated: text = "Model response was truncated"; break;
        case S::BadResponse: text = "Model response could not be used"; break;
    }
    return details.empty() ? std::string(text) : std::string(text) + " (" + details + ")";
}

}  // namespace geai::studio
