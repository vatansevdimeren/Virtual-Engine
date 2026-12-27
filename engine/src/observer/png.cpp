#include "geai/image.hpp"

#include "geai/observer.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <utility>

#if GEAI_PLATFORM_WINDOWS
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

namespace geai::observer {

namespace {

// ============================================================================
// DEFLATE (RFC 1951)
// ============================================================================

constexpr u32 kWindow = 32768u;
constexpr u32 kMinMatch = 3u;
constexpr u32 kMaxMatch = 258u;
constexpr u32 kFarMatch = 4096u;       // A match of 3 bytes from farther away costs more than it saves
constexpr u32 kHashSize = 1u << 15u;
constexpr u32 kMaxChain = 48u;         // Candidates tried per position
constexpr u32 kGoodMatch = 32u;        // Long enough to not look for a better one at the next byte
constexpr usize kBlockTokens = 32768u;
constexpr u32 kNone = 0xFFFFFFFFu;

constexpr u32 kLiteralCodes = 286u;
constexpr u32 kDistanceCodes = 30u;
constexpr u32 kLengthCodes = 19u;      // The code that describes the other two
constexpr u32 kEndOfBlock = 256u;

constexpr std::array<u16, 29> kLengthBase = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                             31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr std::array<u8, 29> kLengthExtra = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                             2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr std::array<u16, 30> kDistanceBase = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,
                                               33,  49,  65,  97,  129, 193,  257,  385,  513,  769,
                                               1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr std::array<u8, 30> kDistanceExtra = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                               6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
constexpr std::array<u8, 19> kLengthCodeOrder = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

template <usize N>
u32 code_for(const std::array<u16, N>& base, u32 value) noexcept {
    return static_cast<u32>(std::upper_bound(base.begin(), base.end(), value) - base.begin()) - 1u;
}

// A literal (distance 0, the byte in length) or a match.
struct Token {
    u16 length;
    u16 distance;
};

class BitWriter {
public:
    explicit BitWriter(std::vector<u8>& out) noexcept : out_(out) {}

    void put(u32 value, u32 count) {  // Lowest bit first, count <= 16
        bits_ |= value << used_;
        used_ += count;
        while (used_ >= 8u) {
            out_.push_back(static_cast<u8>(bits_));
            bits_ >>= 8u;
            used_ -= 8u;
        }
    }
    void align() {
        if (used_ > 0u) {
            put(0u, 8u - used_);
        }
    }

private:
    std::vector<u8>& out_;
    u32 bits_ = 0u;
    u32 used_ = 0u;
};

struct Code {
    std::array<u8, 288> length{};
    std::array<u16, 288> bits{};  // Reversed, ready for BitWriter

    void put(BitWriter& out, u32 symbol) const { out.put(bits[symbol], length[symbol]); }
};

void assign_bits(Code& code, u32 symbols) noexcept {
    u32 count[17]{};
    for (u32 s = 0; s < symbols; ++s) {
        ++count[code.length[s]];
    }
    count[0] = 0u;
    u32 next[17]{};
    for (u32 n = 1; n <= 15u; ++n) {
        next[n + 1u] = (next[n] + count[n]) << 1u;
    }
    for (u32 s = 0; s < symbols; ++s) {
        const u32 length = code.length[s];
        if (length == 0u) {
            continue;
        }
        u32 value = next[length]++;
        u32 reversed = 0u;
        for (u32 i = 0; i < length; ++i, value >>= 1u) {
            reversed = (reversed << 1u) | (value & 1u);
        }
        code.bits[s] = static_cast<u16>(reversed);
    }
}

// Huffman code lengths of at most max_length bits. Decoders want complete codes, so at least two
// symbols always get one.
void build_code(Code& code, const u32* frequency, u32 symbols, u32 max_length) noexcept {
    struct Node {
        u32 weight;
        u32 parent;
    };
    std::array<u16, 288> order{};
    u32 used = 0u;
    for (u32 s = 0; s < symbols; ++s) {
        code.length[s] = 0u;
        if (frequency[s] != 0u) {
            order[used++] = static_cast<u16>(s);
        }
    }
    for (u32 s = 0; used < 2u; ++s) {
        if (frequency[s] == 0u) {
            order[used++] = static_cast<u16>(s);
        }
    }
    std::sort(order.begin(), order.begin() + used, [&](u16 a, u16 b) noexcept {
        return frequency[a] != frequency[b] ? frequency[a] < frequency[b] : a < b;
    });

    // Leaves come sorted and inner nodes are created in rising order, so the two smallest are always
    // at the front of one of the two queues.
    std::array<Node, 576> nodes{};
    for (u32 i = 0; i < used; ++i) {
        nodes[i].weight = std::max(frequency[order[i]], 1u);
    }
    const u32 total = 2u * used - 1u;
    u32 leaf = 0u;
    u32 inner = used;
    for (u32 n = used; n < total; ++n) {
        for (u32 k = 0; k < 2u; ++k) {
            const bool take_leaf = leaf < used && (inner >= n || nodes[leaf].weight <= nodes[inner].weight);
            const u32 child = take_leaf ? leaf++ : inner++;
            nodes[child].parent = n;
            nodes[n].weight += nodes[child].weight;
        }
    }
    // From here on weight is the depth.
    nodes[total - 1u].weight = 0u;
    u32 count[17]{};
    for (u32 n = total - 1u; n-- > 0u;) {
        nodes[n].weight = nodes[nodes[n].parent].weight + 1u;
        if (n < used) {
            ++count[std::min(nodes[n].weight, max_length)];
        }
    }

    // Codes that were cut to max_length take too much space: lengthen others until everything fits,
    // then use up what is left over.
    const u32 space = 1u << max_length;
    u32 taken = 0u;
    for (u32 n = 1; n <= max_length; ++n) {
        taken += count[n] << (max_length - n);
    }
    while (taken > space) {
        u32 n = max_length - 1u;
        while (count[n] == 0u) {
            --n;
        }
        --count[n];
        ++count[n + 1u];
        taken -= 1u << (max_length - n - 1u);
    }
    while (taken < space) {
        --count[max_length];
        ++count[max_length - 1u];
        ++taken;
    }
    u32 i = 0u;
    for (u32 n = max_length; n > 0u; --n) {  // The rarest symbols get the longest codes
        for (u32 k = 0; k < count[n]; ++k) {
            code.length[order[i++]] = static_cast<u8>(n);
        }
    }
    assign_bits(code, symbols);
}

const Code& fixed_literals() noexcept {
    static const Code code = [] {
        Code c;
        for (u32 s = 0; s < 288u; ++s) {
            c.length[s] = static_cast<u8>(s < 144u ? 8u : s < 256u ? 9u : s < 280u ? 7u : 8u);
        }
        assign_bits(c, 288u);
        return c;
    }();
    return code;
}

const Code& fixed_distances() noexcept {
    static const Code code = [] {
        Code c;
        for (u32 s = 0; s < 32u; ++s) {
            c.length[s] = 5u;
        }
        assign_bits(c, 32u);
        return c;
    }();
    return code;
}

class Deflater {
public:
    explicit Deflater(std::vector<u8>& out) : out_(out), head_(kHashSize, kNone), previous_(kWindow, kNone) {
        tokens_.reserve(kBlockTokens);
    }

    void run(const u8* data, u32 size) {
        data_ = data;
        size_ = size;
        u32 pos = 0u;
        u32 block_start = 0u;
        Token pending = find(0u);
        while (pos < size_) {
            bool inserted = false;
            // A better match one byte later is worth a literal here.
            if (pending.distance != 0u && pending.length < kGoodMatch && pos + 1u < size_) {
                insert(pos);
                inserted = true;
                const Token next = find(pos + 1u);
                if (next.distance != 0u && next.length > pending.length) {
                    emit({data_[pos], 0u});
                    ++pos;
                    pending = next;
                    flush_if_full(block_start, pos);
                    continue;
                }
            }
            if (pending.distance == 0u) {
                emit({data_[pos], 0u});
                insert(pos);
                ++pos;
            } else {
                emit(pending);
                for (u32 i = inserted ? 1u : 0u; i < pending.length; ++i) {
                    insert(pos + i);
                }
                pos += pending.length;
            }
            flush_if_full(block_start, pos);
            pending = pos < size_ ? find(pos) : Token{};
        }
        write_block(block_start, size_, true);
        bits_.align();
    }

private:
    u32 hash(u32 pos) const noexcept {
        const u32 v = data_[pos] | (static_cast<u32>(data_[pos + 1u]) << 8u) | (static_cast<u32>(data_[pos + 2u]) << 16u);
        return (v * 0x9E3779B1u) >> 17u;
    }

    void insert(u32 pos) noexcept {
        if (pos + kMinMatch <= size_) {
            u32& head = head_[hash(pos)];
            previous_[pos % kWindow] = head;
            head = pos;
        }
    }

    // The longest earlier text that repeats at pos; a literal if there is none.
    Token find(u32 pos) const noexcept {
        Token best{static_cast<u16>(pos < size_ ? data_[pos] : 0u), 0u};
        if (pos + kMinMatch > size_) {
            return best;
        }
        const u32 limit = std::min(kMaxMatch, size_ - pos);
        u32 best_length = kMinMatch - 1u;
        u32 candidate = head_[hash(pos)];
        for (u32 tries = 0; tries < kMaxChain && candidate != kNone && pos - candidate <= kWindow; ++tries) {
            const u8* a = data_ + candidate;
            const u8* b = data_ + pos;
            if (a[best_length] == b[best_length] && a[0] == b[0]) {
                u32 length = 1u;
                while (length < limit && a[length] == b[length]) {
                    ++length;
                }
                if (length > best_length && (length > kMinMatch || pos - candidate <= kFarMatch)) {
                    best_length = length;
                    best = Token{static_cast<u16>(length), static_cast<u16>(pos - candidate)};
                    if (length == limit) {
                        break;
                    }
                }
            }
            candidate = previous_[candidate % kWindow];
        }
        return best;
    }

    void emit(Token token) {
        tokens_.push_back(token);
        if (token.distance == 0u) {
            ++literal_frequency_[token.length];
        } else {
            ++literal_frequency_[257u + code_for(kLengthBase, token.length)];
            ++distance_frequency_[code_for(kDistanceBase, token.distance)];
        }
    }

    void flush_if_full(u32& block_start, u32 pos) {
        if (tokens_.size() >= kBlockTokens && pos < size_) {
            write_block(block_start, pos, false);
            block_start = pos;
        }
    }

    u64 cost(const Code& literals, const Code& distances) const noexcept {
        u64 bits = 0u;
        for (u32 s = 0; s < kLiteralCodes; ++s) {
            const u32 extra = s > kEndOfBlock ? kLengthExtra[s - 257u] : 0u;
            bits += static_cast<u64>(literal_frequency_[s]) * (literals.length[s] + extra);
        }
        for (u32 s = 0; s < kDistanceCodes; ++s) {
            bits += static_cast<u64>(distance_frequency_[s]) * (distances.length[s] + kDistanceExtra[s]);
        }
        return bits;
    }

    // Writes the tokens collected so far in the cheapest of the three block types.
    void write_block(u32 from, u32 to, bool last) {
        ++literal_frequency_[kEndOfBlock];
        Code literals;
        Code distances;
        build_code(literals, literal_frequency_.data(), kLiteralCodes, 15u);
        build_code(distances, distance_frequency_.data(), kDistanceCodes, 15u);
        u32 literal_count = kLiteralCodes;
        while (literals.length[literal_count - 1u] == 0u) {  // At least 257: the end of the block has a code
            --literal_count;
        }
        u32 distance_count = kDistanceCodes;
        while (distances.length[distance_count - 1u] == 0u) {
            --distance_count;
        }

        // The code lengths themselves, with runs shortened: 16 repeats, 17 and 18 are zeros.
        struct Run {
            u8 symbol;
            u8 extra;
        };
        std::array<Run, kLiteralCodes + kDistanceCodes> runs{};
        u32 run_count = 0u;
        std::array<u32, kLengthCodes> run_frequency{};
        const u32 lengths = literal_count + distance_count;
        const auto length_at = [&](u32 i) noexcept {
            return i < literal_count ? literals.length[i] : distances.length[i - literal_count];
        };
        const auto add_run = [&](u32 symbol, u32 extra) noexcept {
            runs[run_count++] = Run{static_cast<u8>(symbol), static_cast<u8>(extra)};
            ++run_frequency[symbol];
        };
        for (u32 i = 0; i < lengths;) {
            const u32 value = length_at(i);
            u32 repeat = 1u;
            while (i + repeat < lengths && length_at(i + repeat) == value) {
                ++repeat;
            }
            i += repeat;
            if (value != 0u) {
                add_run(value, 0u);
                --repeat;
            }
            while (repeat >= 3u) {
                const u32 n = std::min(repeat, value != 0u ? 6u : 138u);
                add_run(value != 0u ? 16u : n <= 10u ? 17u : 18u, n - (value == 0u && n > 10u ? 11u : 3u));
                repeat -= n;
            }
            for (; repeat > 0u; --repeat) {
                add_run(value, 0u);
            }
        }
        Code run_code;
        build_code(run_code, run_frequency.data(), kLengthCodes, 7u);
        u32 order_count = kLengthCodes;
        while (order_count > 4u && run_code.length[kLengthCodeOrder[order_count - 1u]] == 0u) {
            --order_count;
        }

        u64 dynamic_bits = cost(literals, distances) + 14u + 3u * order_count + 2u * run_frequency[16] +
                           3u * run_frequency[17] + 7u * run_frequency[18];
        for (u32 s = 0; s < kLengthCodes; ++s) {
            dynamic_bits += static_cast<u64>(run_frequency[s]) * run_code.length[s];
        }
        const u64 fixed_bits = cost(fixed_literals(), fixed_distances());
        const u64 stored_bits = (static_cast<u64>(to - from) + 5u * ((to - from) / 65535u + 1u)) * 8u;

        if (stored_bits < std::min(dynamic_bits, fixed_bits)) {
            write_stored(from, to, last);
        } else if (fixed_bits <= dynamic_bits) {
            bits_.put(last ? 3u : 2u, 3u);
            write_tokens(fixed_literals(), fixed_distances());
        } else {
            bits_.put(last ? 5u : 4u, 3u);
            bits_.put(literal_count - 257u, 5u);
            bits_.put(distance_count - 1u, 5u);
            bits_.put(order_count - 4u, 4u);
            for (u32 i = 0; i < order_count; ++i) {
                bits_.put(run_code.length[kLengthCodeOrder[i]], 3u);
            }
            for (u32 i = 0; i < run_count; ++i) {
                run_code.put(bits_, runs[i].symbol);
                if (runs[i].symbol >= 16u) {
                    bits_.put(runs[i].extra, runs[i].symbol == 16u ? 2u : runs[i].symbol == 17u ? 3u : 7u);
                }
            }
            write_tokens(literals, distances);
        }
        tokens_.clear();
        literal_frequency_.fill(0u);
        distance_frequency_.fill(0u);
    }

    void write_tokens(const Code& literals, const Code& distances) {
        for (const Token& t : tokens_) {
            if (t.distance == 0u) {
                literals.put(bits_, t.length);
                continue;
            }
            const u32 length = code_for(kLengthBase, t.length);
            literals.put(bits_, 257u + length);
            bits_.put(static_cast<u32>(t.length) - kLengthBase[length], kLengthExtra[length]);
            const u32 distance = code_for(kDistanceBase, t.distance);
            distances.put(bits_, distance);
            bits_.put(static_cast<u32>(t.distance) - kDistanceBase[distance], kDistanceExtra[distance]);
        }
        literals.put(bits_, kEndOfBlock);
    }

    void write_stored(u32 from, u32 to, bool last) {
        do {
            const u32 n = std::min(to - from, 65535u);
            bits_.put(last && from + n == to ? 1u : 0u, 3u);
            bits_.align();
            bits_.put(n, 16u);
            bits_.put(n ^ 0xFFFFu, 16u);
            out_.insert(out_.end(), data_ + from, data_ + from + n);
            from += n;
        } while (from < to);
    }

    std::vector<u8>& out_;
    BitWriter bits_{out_};
    std::vector<u32> head_;       // Newest position per hash
    std::vector<u32> previous_;   // The one before it with the same hash, per position in the window
    std::vector<Token> tokens_;
    std::array<u32, kLiteralCodes> literal_frequency_{};
    std::array<u32, kDistanceCodes> distance_frequency_{};
    const u8* data_ = nullptr;
    u32 size_ = 0u;
};

// ============================================================================
// PNG
// ============================================================================

constexpr std::array<u32, 256> kCrcTable = [] {
    std::array<u32, 256> table{};
    for (u32 n = 0; n < 256u; ++n) {
        u32 c = n;
        for (u32 k = 0; k < 8u; ++k) {
            c = (c & 1u) != 0u ? 0xEDB88320u ^ (c >> 1u) : c >> 1u;
        }
        table[n] = c;
    }
    return table;
}();

u32 crc32(const u8* data, usize size) noexcept {
    u32 c = 0xFFFFFFFFu;
    for (usize i = 0; i < size; ++i) {
        c = kCrcTable[(c ^ data[i]) & 0xFFu] ^ (c >> 8u);
    }
    return ~c;
}

u32 adler32(const u8* data, usize size) noexcept {
    u32 a = 1u;
    u32 b = 0u;
    while (size > 0u) {
        const usize n = std::min<usize>(size, 5552u);  // As many as fit before b overflows
        for (usize i = 0; i < n; ++i) {
            a += data[i];
            b += a;
        }
        a %= 65521u;
        b %= 65521u;
        data += n;
        size -= n;
    }
    return (b << 16u) | a;
}

void put_u32(std::vector<u8>& out, u32 value) {
    for (u32 shift = 32u; shift > 0u; shift -= 8u) {
        out.push_back(static_cast<u8>(value >> (shift - 8u)));
    }
}

// Appends a chunk without data; the caller adds the data and calls end_chunk().
usize begin_chunk(std::vector<u8>& out, const char (&type)[5]) {
    const usize start = out.size();
    put_u32(out, 0u);
    out.insert(out.end(), type, type + 4);
    return start;
}

void end_chunk(std::vector<u8>& out, usize start) {
    const u32 length = static_cast<u32>(out.size() - start - 8u);
    for (u32 i = 0; i < 4u; ++i) {
        out[start + i] = static_cast<u8>(length >> (24u - 8u * i));
    }
    put_u32(out, crc32(out.data() + start + 4u, out.size() - start - 4u));
}

u8 predict(u32 filter, u32 left, u32 up, u32 corner) noexcept {
    switch (filter) {
        case 1u: return static_cast<u8>(left);
        case 2u: return static_cast<u8>(up);
        case 3u: return static_cast<u8>((left + up) / 2u);
        case 4u: {
            const i32 p = static_cast<i32>(left + up) - static_cast<i32>(corner);
            const i32 a = std::abs(p - static_cast<i32>(left));
            const i32 b = std::abs(p - static_cast<i32>(up));
            const i32 c = std::abs(p - static_cast<i32>(corner));
            return static_cast<u8>(a <= b && a <= c ? left : b <= c ? up : corner);
        }
        default: return 0u;
    }
}

// Writes the filter number and the filtered row to out; returns how far it is from all zeros.
u64 filter_row(u32 filter, const u8* row, const u8* above, u32 stride, u32 channels, u8* out) noexcept {
    *out++ = static_cast<u8>(filter);
    u64 sum = 0u;
    for (u32 x = 0; x < stride; ++x) {
        const u32 left = x >= channels ? row[x - channels] : 0u;
        const u32 up = above != nullptr ? above[x] : 0u;
        const u32 corner = above != nullptr && x >= channels ? above[x - channels] : 0u;
        const u8 v = static_cast<u8>(row[x] - predict(filter, left, up, corner));
        out[x] = v;
        sum += v < 128u ? v : 256u - v;
    }
    return sum;
}

std::vector<u8> compress(const std::vector<u8>& raw) {
    std::vector<u8> out = {0x78u, 0x9Cu};  // zlib header: 32 KiB window
    Deflater(out).run(raw.data(), static_cast<u32>(raw.size()));
    put_u32(out, adler32(raw.data(), raw.size()));
    return out;
}

std::FILE* open_for_write(const char* path_utf8) {
#if GEAI_PLATFORM_WINDOWS
    const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path_utf8, -1, nullptr, 0);
    if (length <= 0) {
        return nullptr;
    }
    std::vector<wchar_t> wide(static_cast<usize>(length));
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path_utf8, -1, wide.data(), length) != length) {
        return nullptr;
    }
    return _wfopen(wide.data(), L"wb");
#else
    return std::fopen(path_utf8, "wb");
#endif
}

std::vector<u8> encode_png_impl(const u8* pixels, u32 width, u32 height, u32 channels, u8 color_type) {
    if (pixels == nullptr || width == 0u || height == 0u || width > SoftwareRenderer::kMaxDimension ||
        height > SoftwareRenderer::kMaxDimension ||
        static_cast<u64>(width) * height > SoftwareRenderer::kMaxPixels) {
        return {};
    }
    const u32 stride = width * channels;
    const usize line = static_cast<usize>(stride) + 1u;

    // Flat areas compress best unfiltered, gradients with the filter that leaves the smallest numbers
    // in each row. Which one wins depends on the whole picture, so try both.
    std::vector<u8> raw(line * height);
    for (u32 y = 0; y < height; ++y) {
        const u8* row = pixels + static_cast<usize>(y) * stride;
        raw[y * line] = 0u;
        std::copy(row, row + stride, raw.data() + y * line + 1u);
    }
    std::vector<u8> data = compress(raw);
    std::vector<u8> attempt(line);
    for (u32 y = 0; y < height; ++y) {
        const u8* row = pixels + static_cast<usize>(y) * stride;
        const u8* above = y > 0u ? row - stride : nullptr;
        u64 best = ~0ULL;
        for (const u32 filter : {2u, 1u, 4u, 3u, 0u}) {
            const u64 sum = filter_row(filter, row, above, stride, channels, attempt.data());
            if (sum < best) {
                best = sum;
                std::copy(attempt.begin(), attempt.end(), raw.data() + y * line);
            }
        }
    }
    std::vector<u8> filtered = compress(raw);
    if (filtered.size() < data.size()) {
        std::swap(data, filtered);
    }

    std::vector<u8> png = {0x89u, 'P', 'N', 'G', '\r', '\n', 0x1Au, '\n'};
    png.reserve(data.size() + 64u);
    usize chunk = begin_chunk(png, "IHDR");
    put_u32(png, width);
    put_u32(png, height);
    const u8 format[5] = {8u, color_type, 0u, 0u, 0u};  // 8 bits per channel, no interlacing
    png.insert(png.end(), std::begin(format), std::end(format));
    end_chunk(png, chunk);
    chunk = begin_chunk(png, "IDAT");
    png.insert(png.end(), data.begin(), data.end());
    end_chunk(png, chunk);
    end_chunk(png, begin_chunk(png, "IEND"));
    return png;
}

bool write_png_bytes(const char* path_utf8, const std::vector<u8>& png) {
    if (path_utf8 == nullptr || path_utf8[0] == '\0' || png.empty()) {
        return false;
    }
    std::FILE* file = open_for_write(path_utf8);
    if (file == nullptr) {
        return false;
    }
    const usize written = std::fwrite(png.data(), 1u, png.size(), file);
    const bool closed = std::fclose(file) == 0;
    return written == png.size() && closed;
}

}  // namespace

std::vector<u8> encode_png(const u8* rgb24, u32 width, u32 height) {
    return encode_png_impl(rgb24, width, height, 3u, 2u);
}

bool write_png(const char* path_utf8, const u8* rgb24, u32 width, u32 height) {
    if (path_utf8 == nullptr || path_utf8[0] == '\0') {
        return false;
    }
    return write_png_bytes(path_utf8, encode_png(rgb24, width, height));
}

std::vector<u8> encode_png_rgba(const u8* rgba32, u32 width, u32 height) {
    return encode_png_impl(rgba32, width, height, 4u, 6u);
}

bool write_png_rgba(const char* path_utf8, const u8* rgba32, u32 width, u32 height) {
    if (path_utf8 == nullptr || path_utf8[0] == '\0') {
        return false;
    }
    return write_png_bytes(path_utf8, encode_png_rgba(rgba32, width, height));
}

}  // namespace geai::observer
