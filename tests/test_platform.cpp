#include "geai/audio_output.hpp"
#include "geai/blueprint.hpp"
#include "geai/game_view.hpp"
#include "geai/image.hpp"
#include "geai/window.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace geai;
using namespace geai::platform;

namespace {

std::atomic<std::size_t> g_allocations{0u};

}  // namespace

#if !defined(__SANITIZE_ADDRESS__)
void* operator new(std::size_t size) {
    ++g_allocations;
    if (void* p = std::malloc(size != 0u ? size : 1u)) {
        return p;
    }
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace {

// ============================================================================
// Gamepad
// ============================================================================

u32 buttons_of(u32 pressed, i32 x = 0, i32 y = 0, u32 trigger = 0u) {
    GamepadState s;
    s.buttons = static_cast<u16>(pressed);
    s.left_x = static_cast<i16>(x);
    s.left_y = static_cast<i16>(y);
    s.right_trigger = static_cast<u8>(trigger);
    return gamepad_buttons(s);
}

void test_gamepad_mapping() {
    using namespace game;
    CHECK(buttons_of(0u) == 0u);
    CHECK(buttons_of(PAD_A) == BUTTON_JUMP);
    CHECK(buttons_of(PAD_X) == BUTTON_FIRE);
    CHECK(buttons_of(PAD_B) == BUTTON_ACTION && buttons_of(PAD_Y) == BUTTON_ACTION);
    CHECK(buttons_of(PAD_START) == 0u);
    CHECK(buttons_of(PAD_LEFT) == BUTTON_LEFT && buttons_of(PAD_RIGHT) == BUTTON_RIGHT);
    CHECK(buttons_of(PAD_UP) == (BUTTON_UP | BUTTON_JUMP) && buttons_of(PAD_DOWN) == BUTTON_DOWN);
    CHECK(buttons_of(0u, 0, 0, 255u) == BUTTON_FIRE && buttons_of(0u, 0, 0, 20u) == 0u);

    // The stick: nothing in the dead zone, then eight directions, and up is only up.
    CHECK(buttons_of(0u, 7800, 0) == 0u && buttons_of(0u, -5000, 5000) == 0u);
    CHECK(buttons_of(0u, 32767, 0) == BUTTON_RIGHT && buttons_of(0u, -32768, 0) == BUTTON_LEFT);
    CHECK(buttons_of(0u, 0, 32767) == BUTTON_UP && buttons_of(0u, 0, -32768) == BUTTON_DOWN);
    CHECK(buttons_of(0u, 23000, 23000) == (BUTTON_RIGHT | BUTTON_UP));
    CHECK(buttons_of(0u, -32768, -32768) == (BUTTON_LEFT | BUTTON_DOWN));
    CHECK(buttons_of(0u, 30000, 11000) == BUTTON_RIGHT);                // 20 degrees
    CHECK(buttons_of(0u, 30000, 14000) == (BUTTON_RIGHT | BUTTON_UP));  // 25 degrees
    CHECK(buttons_of(0u, -11000, 30000) == BUTTON_UP);
    CHECK(buttons_of(PAD_A | PAD_X, 20000, 0) == (BUTTON_RIGHT | BUTTON_JUMP | BUTTON_FIRE));
}

struct FakePads {
    u32 connected = Gamepad::kSlots;  // The slot with a pad
    u32 reads = 0u;
};
FakePads g_pads;

bool read_fake_pad(u32 slot, GamepadState& out) {
    ++g_pads.reads;
    out.buttons = PAD_A;  // Also on failure, which must not leak out
    return slot == g_pads.connected;
}

void test_gamepad_search() {
    g_pads = FakePads{};
    Gamepad pad(&read_fake_pad);
    GamepadState s;
    CHECK(!pad.poll(1000u, s) && s.buttons == 0u);
    CHECK(g_pads.reads == Gamepad::kSlots);
    // Ten seconds of frames without a pad: every slot about once per second.
    g_pads.reads = 0u;
    for (u64 t = 1016u; t < 11000u; t += 16u) {
        CHECK(!pad.poll(t, s) && s.buttons == 0u);
    }
    CHECK(g_pads.reads >= 36u && g_pads.reads <= 40u);

    // Plugged in: found within a second, then read exactly once per frame.
    g_pads.connected = 2u;
    u64 t = 11000u;
    while (!pad.poll(t, s) && t < 20000u) {
        t += 16u;
    }
    CHECK(t <= 12016u && s.buttons == PAD_A);
    g_pads.reads = 0u;
    for (u32 i = 0; i < 100u; ++i) {
        t += 16u;
        CHECK(pad.poll(t, s));
    }
    CHECK(g_pads.reads == 100u);

    // Unplugged: one failed read, then the slow search again.
    g_pads.connected = Gamepad::kSlots;
    g_pads.reads = 0u;
    for (u32 i = 0; i < 60u; ++i) {
        t += 16u;
        CHECK(!pad.poll(t, s) && s.buttons == 0u);
    }
    CHECK(g_pads.reads <= 5u);

    Gamepad real;  // With or without XInput and a pad
    (void)real.poll(0u, s);
    (void)real.poll(5000u, s);
}

void test_first_window_size() {
    const auto is = [](WindowSize s, u32 w, u32 h) { return s.width == w && s.height == h; };
    const WindowSize wanted{1280u, 720u};
    CHECK(is(first_window_size(wanted, 96u, {1904u, 1001u}), 1280u, 720u));
    CHECK(is(first_window_size(wanted, 120u, {1904u, 1001u}), 1280u, 720u));    // 125 %: not in half steps
    CHECK(is(first_window_size(wanted, 144u, {3824u, 2020u}), 1920u, 1080u));
    CHECK(is(first_window_size(wanted, 192u, {3824u, 2020u}), 2560u, 1440u));
    CHECK(is(first_window_size(wanted, 192u, {2544u, 1500u}), 1920u, 1080u));   // Would not fit at 200 %
    const WindowSize small = first_window_size(wanted, 96u, {1350u, 689u});     // 1366 x 768
    CHECK(small.height == 689u && small.width == 1224u);
    CHECK(is(first_window_size({100u, 5000u}, 96u, {100u, 10u}), 1u, 10u));
    CHECK(is(first_window_size({}, 96u, {100u, 100u}), 0u, 0u));
}

// ============================================================================
// PNG: an independent decoder, strict about everything the format demands
// ============================================================================

class Inflater {
public:
    Inflater(const u8* data, usize size) : data_(data), size_(size) {}

    bool run(std::vector<u8>& out) {
        for (;;) {
            const u32 last = bits(1u);
            const u32 type = bits(2u);
            ++blocks[type];
            if (type == 3u || !(type == 0u ? stored(out) : packed(out, type == 2u))) {
                return false;
            }
            if (last != 0u) {
                break;
            }
        }
        return ok_;
    }
    usize position() const { return pos_ + (used_ > 0u ? 1u : 0u); }

    u32 blocks[4]{};
    u32 longest_code = 0u;

private:
    struct Table {
        u32 count[16]{};
        std::vector<u32> symbols;
    };

    u32 bits(u32 n) {
        u32 value = 0u;
        for (u32 i = 0; i < n; ++i) {
            if (pos_ >= size_) {
                ok_ = false;
                return 0u;
            }
            value |= ((static_cast<u32>(data_[pos_]) >> used_) & 1u) << i;
            used_ = (used_ + 1u) & 7u;
            pos_ += used_ == 0u ? 1u : 0u;
        }
        return value;
    }

    // Codes must be complete: neither too many nor too few.
    static bool build(Table& t, const std::vector<u32>& lengths) {
        i64 left = 1;
        for (const u32 n : lengths) {
            ++t.count[n];
        }
        t.count[0] = 0u;
        for (u32 n = 1; n < 16u; ++n) {
            left = left * 2 - t.count[n];
            if (left < 0) {
                return false;
            }
            for (u32 s = 0; s < lengths.size(); ++s) {
                if (lengths[s] == n) {
                    t.symbols.push_back(s);
                }
            }
        }
        return left == 0;
    }

    u32 decode(const Table& t) {
        u32 code = 0u;
        u32 first = 0u;
        u32 index = 0u;
        for (u32 n = 1; n < 16u && ok_; ++n) {
            code |= bits(1u);
            if (code < first + t.count[n]) {
                return t.symbols[index + code - first];
            }
            index += t.count[n];
            first = (first + t.count[n]) << 1u;
            code <<= 1u;
        }
        ok_ = false;
        return 0u;
    }

    bool stored(std::vector<u8>& out) {
        if (used_ != 0u) {
            used_ = 0u;
            ++pos_;
        }
        const u32 n = bits(16u);
        if (bits(16u) != (n ^ 0xFFFFu) || !ok_ || size_ - pos_ < n) {
            return false;
        }
        out.insert(out.end(), data_ + pos_, data_ + pos_ + n);
        pos_ += n;
        return true;
    }

    bool packed(std::vector<u8>& out, bool dynamic) {
        std::vector<u32> literal_lengths;
        std::vector<u32> distance_lengths(32u, 5u);
        if (dynamic) {
            const u32 literals = bits(5u) + 257u;
            const u32 distances = bits(5u) + 1u;
            const u32 codes = bits(4u) + 4u;
            if (literals > 286u || distances > 30u) {
                return false;
            }
            constexpr u32 kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            std::vector<u32> lengths(19u, 0u);
            for (u32 i = 0; i < codes; ++i) {
                lengths[kOrder[i]] = bits(3u);
            }
            Table table;
            if (!build(table, lengths)) {
                return false;
            }
            std::vector<u32> all;
            while (all.size() < literals + distances && ok_) {
                const u32 symbol = decode(table);
                if (symbol < 16u) {
                    all.push_back(symbol);
                    longest_code = std::max(longest_code, symbol);
                    continue;
                }
                if (symbol == 16u && all.empty()) {
                    return false;
                }
                const u32 value = symbol == 16u ? all.back() : 0u;
                const u32 n = symbol == 16u ? 3u + bits(2u) : symbol == 17u ? 3u + bits(3u) : 11u + bits(7u);
                all.insert(all.end(), n, value);
            }
            if (all.size() != literals + distances) {
                return false;
            }
            literal_lengths.assign(all.begin(), all.begin() + literals);
            distance_lengths.assign(all.begin() + literals, all.end());
        } else {
            for (u32 s = 0; s < 288u; ++s) {
                literal_lengths.push_back(s < 144u ? 8u : s < 256u ? 9u : s < 280u ? 7u : 8u);
            }
        }
        Table literal;
        Table distance;
        if (!build(literal, literal_lengths) || !build(distance, distance_lengths)) {
            return false;
        }
        while (ok_) {
            const u32 symbol = decode(literal);
            if (symbol < 256u) {
                out.push_back(static_cast<u8>(symbol));
                continue;
            }
            if (symbol == 256u) {
                return ok_;
            }
            u32 length = 3u;
            if (symbol == 285u) {
                length = 258u;
            } else if (symbol > 285u) {
                return false;
            } else {
                const u32 s = symbol - 257u;
                const u32 extra = s < 8u ? 0u : s / 4u - 1u;
                length += s < 8u ? s : ((4u + s % 4u) << extra) + bits(extra);
            }
            const u32 d = decode(distance);
            if (d >= 30u) {
                return false;
            }
            const u32 extra = d < 4u ? 0u : d / 2u - 1u;
            const usize back = 1u + (d < 4u ? d : ((2u + d % 2u) << extra) + bits(extra));
            if (back > out.size()) {
                return false;
            }
            for (u32 i = 0; i < length; ++i) {
                out.push_back(out[out.size() - back]);
            }
        }
        return false;
    }

    const u8* data_;
    usize size_;
    usize pos_ = 0u;
    u32 used_ = 0u;  // Bits of the current byte
    bool ok_ = true;
};

struct Picture {
    u32 width = 0u;
    u32 height = 0u;
    std::vector<u8> pixels;
    u32 filters[5]{};
    u32 blocks[4]{};
    u32 longest_code = 0u;
};

u32 read_u32(const u8* p) {
    return (static_cast<u32>(p[0]) << 24u) | (static_cast<u32>(p[1]) << 16u) | (static_cast<u32>(p[2]) << 8u) | p[3];
}

u32 slow_crc(const u8* p, usize n) {
    u32 c = 0xFFFFFFFFu;
    for (usize i = 0; i < n; ++i) {
        c ^= p[i];
        for (u32 k = 0; k < 8u; ++k) {
            c = (c >> 1u) ^ (0xEDB88320u & (0u - (c & 1u)));
        }
    }
    return ~c;
}

bool decode_png(const std::vector<u8>& png, Picture& out) {
    constexpr u8 kSignature[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (png.size() < 8u || !std::equal(std::begin(kSignature), std::end(kSignature), png.begin())) {
        return false;
    }
    std::vector<u8> stream;
    std::string order;
    for (usize pos = 8u; pos < png.size();) {
        if (png.size() - pos < 12u) {
            return false;
        }
        const u32 n = read_u32(&png[pos]);
        if (n > png.size() - pos - 12u || slow_crc(&png[pos + 4u], n + 4u) != read_u32(&png[pos + 8u + n])) {
            return false;
        }
        const std::string type(png.begin() + static_cast<isize>(pos) + 4, png.begin() + static_cast<isize>(pos) + 8);
        const u8* body = &png[pos + 8u];
        order += type + ' ';
        if (type == "IHDR") {
            constexpr u8 kFormat[5] = {8, 2, 0, 0, 0};
            if (n != 13u || !std::equal(std::begin(kFormat), std::end(kFormat), body + 8)) {
                return false;
            }
            out.width = read_u32(body);
            out.height = read_u32(body + 4);
        } else if (type == "IDAT") {
            stream.insert(stream.end(), body, body + n);
        }
        pos += n + 12u;
    }
    if (order != "IHDR IDAT IEND " || stream.size() < 6u || stream[0] != 0x78u || (stream[0] * 256u + stream[1]) % 31u != 0u) {
        return false;
    }
    Inflater inflater(stream.data() + 2, stream.size() - 6u);
    std::vector<u8> raw;
    if (!inflater.run(raw) || inflater.position() != stream.size() - 6u) {
        return false;
    }
    std::copy(std::begin(inflater.blocks), std::end(inflater.blocks), std::begin(out.blocks));
    out.longest_code = inflater.longest_code;
    u32 a = 1u;
    u32 b = 0u;
    for (const u8 v : raw) {
        a = (a + v) % 65521u;
        b = (b + a) % 65521u;
    }
    const usize stride = out.width * 3u;
    if (((b << 16u) | a) != read_u32(&stream[stream.size() - 4u]) || raw.size() != (stride + 1u) * out.height) {
        return false;
    }
    out.pixels.assign(stride * out.height, 0u);
    for (u32 y = 0; y < out.height; ++y) {
        const u32 filter = raw[y * (stride + 1u)];
        if (filter > 4u) {
            return false;
        }
        ++out.filters[filter];
        for (usize x = 0; x < stride; ++x) {
            const usize at = y * stride + x;
            const int left = x >= 3u ? out.pixels[at - 3u] : 0;
            const int up = y > 0u ? out.pixels[at - stride] : 0;
            const int corner = x >= 3u && y > 0u ? out.pixels[at - stride - 3u] : 0;
            const int p = left + up - corner;
            const int paeth = std::abs(p - left) <= std::abs(p - up) && std::abs(p - left) <= std::abs(p - corner) ? left
                              : std::abs(p - up) <= std::abs(p - corner)                                          ? up
                                                                                                                  : corner;
            const int guess[5] = {0, left, up, (left + up) / 2, paeth};
            out.pixels[at] = static_cast<u8>(raw[y * (stride + 1u) + 1u + x] + guess[filter]);
        }
    }
    return true;
}

u32 next_random(u32& state) {
    state ^= state << 13u;
    state ^= state >> 17u;
    state ^= state << 5u;
    return state;
}

// Encodes, decodes and compares. Returns the size of the file.
usize round_trip(const std::vector<u8>& pixels, u32 width, u32 height, Picture* result = nullptr) {
    const std::vector<u8> png = observer::encode_png(pixels.data(), width, height);
    Picture p;
    CHECK(decode_png(png, p));
    CHECK(p.width == width && p.height == height && p.pixels == pixels);
    if (result != nullptr) {
        *result = std::move(p);
    }
    return png.size();
}

std::vector<u8> read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void test_png(const char* picture_path) {
    const u8 pixel[3] = {1, 2, 3};
    CHECK(observer::encode_png(nullptr, 1u, 1u).empty() && observer::encode_png(pixel, 0u, 1u).empty());
    CHECK(observer::encode_png(pixel, 1u, 0u).empty() && observer::encode_png(pixel, 65536u, 1u).empty());
    CHECK(observer::encode_png(pixel, 65535u, 65535u).empty());

    // Sizes around the edges of the format.
    u32 seed = 7u;
    for (const WindowSize s : {WindowSize{1u, 1u}, {1u, 9u}, {9u, 1u}, {2u, 2u}, {3u, 5u}, {86u, 3u}, {87u, 2u}, {257u, 3u}}) {
        std::vector<u8> pixels(static_cast<usize>(s.width) * s.height * 3u, 200u);
        (void)round_trip(pixels, s.width, s.height);
        for (u8& v : pixels) {
            v = static_cast<u8>(next_random(seed) & 3u);
        }
        (void)round_trip(pixels, s.width, s.height);
    }

    // One color: almost nothing is left of 173 KB.
    const std::vector<u8> flat(320u * 180u * 3u, 40u);
    CHECK(round_trip(flat, 320u, 180u) < 600u);

    // Noise cannot be compressed, but must not grow either.
    std::vector<u8> noise(200u * 150u * 3u);
    for (u8& v : noise) {
        v = static_cast<u8>(next_random(seed) >> 11u);
    }
    Picture p;
    CHECK(round_trip(noise, 200u, 150u, &p) < noise.size() + 300u);
    CHECK(p.blocks[0] > 0u);

    // Gradients need the row filters.
    std::vector<u8> gradient;
    for (u32 i = 0; i < 256u * 128u; ++i) {
        const u32 x = i % 256u;
        const u32 y = i / 256u;
        gradient.insert(gradient.end(), {static_cast<u8>(x + y), static_cast<u8>(x * 2u), static_cast<u8>(x * y / 64u)});
    }
    CHECK(round_trip(gradient, 256u, 128u, &p) < gradient.size() / 12u);
    CHECK(p.filters[1] + p.filters[2] + p.filters[3] + p.filters[4] > 100u);

    // Very uneven frequencies: without the limit some codes would get 16 bits.
    std::vector<u8> uneven(300u * 1200u);
    for (u8& v : uneven) {
        u32 n = 0u;
        while (n < 40u && (next_random(seed) >> 8u) % 5u < 3u) {
            ++n;
        }
        v = static_cast<u8>(n * 13u);
    }
    (void)round_trip(uneven, 100u, 1200u, &p);
    CHECK(p.longest_code == 15u);

    // A real picture of a game, through a file with a name that is not ASCII.
    game::Blueprint bp;
    game::Diagnostics d;
    CHECK(game::load_blueprint(game::blueprint_example(), bp, d));
    game::GameRuntime g;
    CHECK(g.init(bp));
    observer::SoftwareRenderer canvas;
    CHECK(game::draw_game(canvas, g, 640u, 360u));
    const std::vector<u8> frame(canvas.data(), canvas.data() + canvas.byte_size());
    const auto start = std::chrono::steady_clock::now();
    const std::vector<u8> png = observer::encode_png(frame.data(), 640u, 360u);
    const f64 ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("game picture: %u KB -> %.1f KB in %.1f ms\n", 640u * 360u * 3u / 1024u, static_cast<f64>(png.size()) / 1024.0, ms);
    CHECK(round_trip(frame, 640u, 360u, &p) < frame.size() / 60u);

    const std::filesystem::path path(u8"test_platform_café_bild.png");
    const std::u8string name = path.u8string();
    const char* name_utf8 = reinterpret_cast<const char*>(name.c_str());
    CHECK(observer::write_png(name_utf8, frame.data(), 640u, 360u));
    CHECK(read_file(path) == png);  // Also: the same picture gives the same bytes
    std::error_code ec;
    CHECK(std::filesystem::remove(path, ec));
    CHECK(!observer::write_png(nullptr, frame.data(), 640u, 360u) && !observer::write_png("", frame.data(), 640u, 360u));
    CHECK(!observer::write_png("no_such_folder/x.png", frame.data(), 640u, 360u));
    CHECK(!observer::write_png("test_platform_bad.png", frame.data(), 0u, 360u));
    CHECK(!std::filesystem::exists("test_platform_bad.png", ec));
    if (picture_path != nullptr) {
        CHECK(observer::write_png(picture_path, frame.data(), 640u, 360u));
    }
}

// ============================================================================
// Speakers: all with the volume at 0, and the same with or without a sound card
// ============================================================================

#if defined(_WIN32)
template <typename F>
bool wait_until(F&& done, u32 ms) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (!done()) {
        if (std::chrono::steady_clock::now() > end) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return true;
}

void test_audio() {
    using Clock = std::chrono::steady_clock;
    const auto seconds_since = [](Clock::time_point t) { return std::chrono::duration<f64>(Clock::now() - t).count(); };
    audio::Sound beep;
    beep.name = "beep";
    beep.step_seconds = 0.05f;
    beep.notes.assign(3u, audio::Note{});  // 0.15 s
    audio::Mixer mixer;
    mixer.set_volume(0.0f);
    mixer.load({&beep, 1u}, {});

    {
        AudioOutput output;
        CHECK(!output.is_open() && !output.has_device());
        output.close();
        output.reconnect();
        CHECK(output.open(mixer) && output.is_open() && !output.open(mixer));

        // The sound ends in real time, not earlier and not never.
        mixer.play(0u);
        const Clock::time_point start = Clock::now();
        CHECK(mixer.active_voices() == 1u);
        CHECK(wait_until([&] { return mixer.active_voices() == 0u; }, 5000u));
        const f64 seconds = seconds_since(start);
        std::printf("sound device: %s, 0.15 s of sound took %.3f s\n", output.has_device() ? "yes" : "no", seconds);
        CHECK(seconds > 0.1);  // Up to one queue shorter

#if !defined(__SANITIZE_ADDRESS__)
        const std::size_t before = g_allocations;
        mixer.play(0u);
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        CHECK(g_allocations == before);
#else
        mixer.play(0u);
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
#endif

        // Another default device: the mixer goes on.
        for (u32 i = 0; i < 2u; ++i) {
            output.reconnect();
            mixer.play(0u);
            CHECK(wait_until([&] { return mixer.active_voices() == 0u; }, 5000u));
        }
        const Clock::time_point closing = Clock::now();
        output.close();
        std::printf("close took %.0f ms\n", seconds_since(closing) * 1000.0);
        CHECK(seconds_since(closing) < 2.0 && !output.is_open() && !output.has_device());

        mixer.play(0u);  // Nobody listens any more
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        CHECK(mixer.active_voices() == 1u);
        CHECK(output.open(mixer));  // Closed by the destructor, right away
    }
    for (u32 i = 0; i < 3u; ++i) {
        AudioOutput output;
        CHECK(output.open(mixer));
        std::this_thread::sleep_for(std::chrono::milliseconds(i * 5u));
    }
}
#endif

}  // namespace

int main(int argc, char** argv) {
    test_gamepad_mapping();
    test_gamepad_search();
    test_first_window_size();
    test_png(argc > 1 ? argv[1] : nullptr);
#if defined(_WIN32)
    test_audio();
#endif
    return test::finish("test_platform");
}
