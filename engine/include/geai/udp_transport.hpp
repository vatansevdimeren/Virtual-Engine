#pragma once

#include "geai/types.hpp"

#include <array>
#include <cstring>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <mstcpip.h>
#include <ws2tcpip.h>
#if defined(_MSC_VER)
#pragma comment(lib, "ws2_32.lib")
#endif
#endif

namespace geai::net::udp {

// ============================================================================
// Constants & Framed Packet Protocol ("GEU1")
// ============================================================================

inline constexpr u32 kPacketMagic = 0x47455531u;  // "GEU1"
inline constexpr u16 kMaxPayloadBytes = 1200u;
inline constexpr usize kPacketHeaderBytes = 20u;
inline constexpr usize kPacketCrcOffset = 16u;
inline constexpr usize kMaxPacketBytes = kPacketHeaderBytes + static_cast<usize>(kMaxPayloadBytes);

struct PacketHeader {
    u32 magic = kPacketMagic;
    u32 seq = 0u;
    u32 ack = 0u;
    u16 payload_len = 0u;
    u16 flags = 0u;
    u32 crc32 = 0u;
};

static_assert(sizeof(PacketHeader) == kPacketHeaderBytes, "PacketHeader must be 20 bytes");
static_assert(std::is_trivially_copyable_v<PacketHeader>, "PacketHeader must be trivially copyable");

// ============================================================================
// Little-Endian Encoding Helpers
// ============================================================================

namespace detail {

constexpr void write_le16(u8* dst, u16 value) noexcept {
    dst[0] = static_cast<u8>(value & 0xFFu);
    dst[1] = static_cast<u8>((value >> 8u) & 0xFFu);
}

constexpr void write_le32(u8* dst, u32 value) noexcept {
    dst[0] = static_cast<u8>(value & 0xFFu);
    dst[1] = static_cast<u8>((value >> 8u) & 0xFFu);
    dst[2] = static_cast<u8>((value >> 16u) & 0xFFu);
    dst[3] = static_cast<u8>((value >> 24u) & 0xFFu);
}

constexpr u16 read_le16(const u8* src) noexcept {
    return static_cast<u16>(static_cast<u16>(src[0]) | (static_cast<u16>(src[1]) << 8u));
}

constexpr u32 read_le32(const u8* src) noexcept {
    return static_cast<u32>(src[0]) |
           (static_cast<u32>(src[1]) << 8u) |
           (static_cast<u32>(src[2]) << 16u) |
           (static_cast<u32>(src[3]) << 24u);
}

constexpr std::array<u32, 256> make_crc32_table() noexcept {
    std::array<u32, 256> table{};
    for (u32 i = 0u; i < 256u; ++i) {
        u32 c = i;
        for (u32 bit = 0u; bit < 8u; ++bit) {
            c = ((c & 1u) != 0u) ? ((c >> 1u) ^ 0xEDB88320u) : (c >> 1u);
        }
        table[i] = c;
    }
    return table;
}

inline constexpr std::array<u32, 256> kCrc32Table = make_crc32_table();

}  // namespace detail

// IEEE 802.3 CRC32 (polynomial 0xEDB88320 reflected).
constexpr u32 crc32_update(u32 state, std::span<const u8> data) noexcept {
    u32 crc = state;
    for (u8 b : data) {
        const u32 idx = (crc ^ static_cast<u32>(b)) & 0xFFu;
        crc = detail::kCrc32Table[idx] ^ (crc >> 8u);
    }
    return crc;
}

constexpr u32 crc32_compute(std::span<const u8> data) noexcept {
    return crc32_update(0xFFFFFFFFu, data) ^ 0xFFFFFFFFu;
}

// Computes the packet CRC32 over header bytes [0..16) followed by payload bytes.
constexpr u32 compute_packet_crc32(std::span<const u8> header_first_16,
                                   std::span<const u8> payload) noexcept {
    u32 crc = crc32_update(0xFFFFFFFFu, header_first_16);
    crc = crc32_update(crc, payload);
    return crc ^ 0xFFFFFFFFu;
}

// ============================================================================
// IPv4 UDP Endpoint
// ============================================================================

struct UdpEndpoint {
    u32 ipv4_host_order = 0u;
    u16 port = 0u;

    constexpr UdpEndpoint() noexcept = default;
    constexpr UdpEndpoint(u32 ipv4_host, u16 port_num) noexcept
        : ipv4_host_order(ipv4_host), port(port_num) {}

    static constexpr UdpEndpoint loopback(u16 port_num) noexcept {
        return UdpEndpoint{0x7F000001u, port_num};
    }

    static constexpr std::optional<u32> parse_ipv4(std::string_view text) noexcept {
        if (text.empty() || text.size() > 15u) {
            return std::nullopt;
        }

        u32 result = 0u;
        usize pos = 0u;
        for (u32 octet_idx = 0u; octet_idx < 4u; ++octet_idx) {
            if (pos >= text.size()) {
                return std::nullopt;
            }

            u32 value = 0u;
            u32 digits = 0u;
            while (pos < text.size() && text[pos] != '.') {
                const char c = text[pos];
                if (c < '0' || c > '9') {
                    return std::nullopt;
                }
                if (digits == 1u && value == 0u) {
                    // Reject leading zeros on multi-digit octets.
                    return std::nullopt;
                }
                value = value * 10u + static_cast<u32>(c - '0');
                ++digits;
                if (digits > 3u || value > 255u) {
                    return std::nullopt;
                }
                ++pos;
            }

            if (digits == 0u) {
                return std::nullopt;
            }

            result = (result << 8u) | value;

            if (octet_idx < 3u) {
                if (pos >= text.size() || text[pos] != '.') {
                    return std::nullopt;
                }
                ++pos;
            }
        }

        if (pos != text.size()) {
            return std::nullopt;
        }
        return result;
    }

    constexpr bool operator==(const UdpEndpoint& rhs) const noexcept {
        return ipv4_host_order == rhs.ipv4_host_order && port == rhs.port;
    }

    constexpr bool operator!=(const UdpEndpoint& rhs) const noexcept {
        return !(*this == rhs);
    }
};

// ============================================================================
// Packet Encode / Decode
// ============================================================================

inline bool encode_packet_into(u32 seq,
                               u32 ack,
                               u16 flags,
                               std::span<const u8> payload,
                               std::span<u8> out_buffer,
                               usize& out_size) noexcept {
    if (payload.size() > static_cast<usize>(kMaxPayloadBytes)) {
        return false;
    }
    const usize total_size = kPacketHeaderBytes + payload.size();
    if (out_buffer.size() < total_size) {
        return false;
    }

    u8* dst = out_buffer.data();
    detail::write_le32(dst + 0u, kPacketMagic);
    detail::write_le32(dst + 4u, seq);
    detail::write_le32(dst + 8u, ack);
    detail::write_le16(dst + 12u, static_cast<u16>(payload.size()));
    detail::write_le16(dst + 14u, flags);

    if (!payload.empty()) {
        std::memcpy(dst + kPacketHeaderBytes, payload.data(), payload.size());
    }

    const u32 crc = compute_packet_crc32(std::span<const u8>(dst, kPacketCrcOffset), payload);
    detail::write_le32(dst + kPacketCrcOffset, crc);

    out_size = total_size;
    return true;
}

inline bool encode_packet(u32 seq,
                          u32 ack,
                          u16 flags,
                          std::span<const u8> payload,
                          std::vector<u8>& out_packet) {
    if (payload.size() > static_cast<usize>(kMaxPayloadBytes)) {
        return false;
    }
    const usize total_size = kPacketHeaderBytes + payload.size();
    out_packet.resize(total_size);

    usize written = 0u;
    if (!encode_packet_into(seq, ack, flags, payload, out_packet, written)) {
        out_packet.clear();
        return false;
    }
    return written == total_size;
}

inline bool decode_packet_view(std::span<const u8> packet_bytes,
                               PacketHeader& out_hdr,
                               std::span<const u8>& out_payload) noexcept {
    if (packet_bytes.size() < kPacketHeaderBytes) {
        return false;
    }

    const u8* src = packet_bytes.data();
    PacketHeader hdr{};
    hdr.magic = detail::read_le32(src + 0u);
    if (hdr.magic != kPacketMagic) {
        return false;
    }

    hdr.seq = detail::read_le32(src + 4u);
    hdr.ack = detail::read_le32(src + 8u);
    hdr.payload_len = detail::read_le16(src + 12u);
    hdr.flags = detail::read_le16(src + 14u);
    hdr.crc32 = detail::read_le32(src + 16u);

    if (hdr.payload_len > kMaxPayloadBytes) {
        return false;
    }
    const usize expected_size = kPacketHeaderBytes + static_cast<usize>(hdr.payload_len);
    if (packet_bytes.size() != expected_size) {
        return false;
    }

    const std::span<const u8> payload_view(src + kPacketHeaderBytes, static_cast<usize>(hdr.payload_len));
    const u32 computed_crc = compute_packet_crc32(std::span<const u8>(src, kPacketCrcOffset), payload_view);
    if (computed_crc != hdr.crc32) {
        return false;
    }

    out_hdr = hdr;
    out_payload = payload_view;
    return true;
}

inline bool decode_packet(std::span<const u8> packet_bytes,
                          PacketHeader& out_hdr,
                          std::vector<u8>& out_payload) {
    std::span<const u8> payload_view{};
    if (!decode_packet_view(packet_bytes, out_hdr, payload_view)) {
        return false;
    }
    out_payload.assign(payload_view.begin(), payload_view.end());
    return true;
}

// ============================================================================
// WinSock2 Non-Blocking UDP Socket (RAII + Ref-Counted WSA Init/Shutdown)
// ============================================================================

#if defined(_WIN32)
namespace detail {

struct WsaRefCounter {
    std::mutex mutex{};
    usize ref_count = 0u;

    static WsaRefCounter& instance() noexcept {
        static WsaRefCounter counter;
        return counter;
    }

    bool acquire() noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        if (ref_count == 0u) {
            WSADATA wsa_data{};
            const int rc = ::WSAStartup(MAKEWORD(2, 2), &wsa_data);
            if (rc != 0) {
                return false;
            }
        }
        ++ref_count;
        return true;
    }

    void release() noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        if (ref_count == 0u) {
            return;
        }
        --ref_count;
        if (ref_count == 0u) {
            ::WSACleanup();
        }
    }
};

}  // namespace detail
#endif

class UdpSocket {
public:
    UdpSocket() noexcept = default;

    ~UdpSocket() noexcept {
        close();
    }

    UdpSocket(const UdpSocket&) = delete;
    UdpSocket& operator=(const UdpSocket&) = delete;

    UdpSocket(UdpSocket&& other) noexcept {
        move_from(other);
    }

    UdpSocket& operator=(UdpSocket&& other) noexcept {
        if (this != &other) {
            close();
            move_from(other);
        }
        return *this;
    }

    bool bind(u16 port, bool loopback_only = true) noexcept {
#if defined(_WIN32)
        close();

        if (!detail::WsaRefCounter::instance().acquire()) {
            last_error_ = -1;
            return false;
        }
        wsa_acquired_ = true;

        const SOCKET sock = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (sock == INVALID_SOCKET) {
            last_error_ = ::WSAGetLastError();
            close();
            return false;
        }
        socket_ = sock;

        u_long non_blocking = 1u;
        if (::ioctlsocket(socket_, FIONBIO, &non_blocking) == SOCKET_ERROR) {
            last_error_ = ::WSAGetLastError();
            close();
            return false;
        }

#if defined(SIO_UDP_CONNRESET)
        // Prevent ICMP Port Unreachable from producing spurious WSAECONNRESET on recvfrom.
        BOOL conn_reset = FALSE;
        DWORD bytes_returned = 0u;
        (void)::WSAIoctl(socket_,
                         SIO_UDP_CONNRESET,
                         &conn_reset,
                         sizeof(conn_reset),
                         nullptr,
                         0u,
                         &bytes_returned,
                         nullptr,
                         nullptr);
#endif

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = ::htons(port);
        addr.sin_addr.s_addr = ::htonl(loopback_only ? INADDR_LOOPBACK : INADDR_ANY);

        if (::bind(socket_, reinterpret_cast<const sockaddr*>(&addr), static_cast<int>(sizeof(addr))) == SOCKET_ERROR) {
            last_error_ = ::WSAGetLastError();
            close();
            return false;
        }

        sockaddr_in bound{};
        int bound_len = static_cast<int>(sizeof(bound));
        if (::getsockname(socket_, reinterpret_cast<sockaddr*>(&bound), &bound_len) == SOCKET_ERROR) {
            last_error_ = ::WSAGetLastError();
            close();
            return false;
        }

        local_port_ = ::ntohs(bound.sin_port);
        last_error_ = 0;
        return true;
#else
        (void)port;
        (void)loopback_only;
        return false;
#endif
    }

    bool send_packet(const UdpEndpoint& to,
                     u32 seq,
                     u32 ack,
                     u16 flags,
                     std::span<const u8> payload) noexcept {
#if defined(_WIN32)
        if (!is_open()) {
            return false;
        }

        std::array<u8, kMaxPacketBytes> frame{};
        usize frame_size = 0u;
        if (!encode_packet_into(seq, ack, flags, payload, frame, frame_size)) {
            return false;
        }

        sockaddr_in dst{};
        dst.sin_family = AF_INET;
        dst.sin_port = ::htons(to.port);
        dst.sin_addr.s_addr = ::htonl(to.ipv4_host_order);

        const int sent = ::sendto(
            socket_,
            reinterpret_cast<const char*>(frame.data()),
            static_cast<int>(frame_size),
            0,
            reinterpret_cast<const sockaddr*>(&dst),
            static_cast<int>(sizeof(dst)));

        if (sent == SOCKET_ERROR) {
            last_error_ = ::WSAGetLastError();
            return false;
        }
        last_error_ = 0;
        return sent == static_cast<int>(frame_size);
#else
        (void)to;
        (void)seq;
        (void)ack;
        (void)flags;
        (void)payload;
        return false;
#endif
    }

    bool recv_packet(UdpEndpoint& from,
                     PacketHeader& out_hdr,
                     std::vector<u8>& out_payload) {
#if defined(_WIN32)
        if (!is_open()) {
            return false;
        }

        std::array<u8, kMaxPacketBytes> frame{};
        sockaddr_in src{};
        int src_len = static_cast<int>(sizeof(src));

        const int received = ::recvfrom(
            socket_,
            reinterpret_cast<char*>(frame.data()),
            static_cast<int>(frame.size()),
            0,
            reinterpret_cast<sockaddr*>(&src),
            &src_len);

        if (received == SOCKET_ERROR) {
            const int err = ::WSAGetLastError();
            if (err == WSAEWOULDBLOCK) {
                last_error_ = 0;
                return false;
            }
            last_error_ = err;
            return false;
        }

        if (received < static_cast<int>(kPacketHeaderBytes)) {
            return false;
        }

        const std::span<const u8> packet_view(frame.data(), static_cast<usize>(received));
        if (!decode_packet(packet_view, out_hdr, out_payload)) {
            return false;
        }

        from.ipv4_host_order = ::ntohl(src.sin_addr.s_addr);
        from.port = ::ntohs(src.sin_port);
        last_error_ = 0;
        return true;
#else
        (void)from;
        (void)out_hdr;
        (void)out_payload;
        return false;
#endif
    }

    void close() noexcept {
#if defined(_WIN32)
        if (socket_ != INVALID_SOCKET) {
            ::closesocket(socket_);
            socket_ = INVALID_SOCKET;
        }
        local_port_ = 0u;
        if (wsa_acquired_) {
            detail::WsaRefCounter::instance().release();
            wsa_acquired_ = false;
        }
#else
        local_port_ = 0u;
#endif
    }

    bool is_open() const noexcept {
#if defined(_WIN32)
        return socket_ != INVALID_SOCKET;
#else
        return false;
#endif
    }

    u16 local_port() const noexcept { return local_port_; }
    int last_error() const noexcept { return last_error_; }

private:
    void move_from(UdpSocket& other) noexcept {
#if defined(_WIN32)
        socket_ = other.socket_;
        wsa_acquired_ = other.wsa_acquired_;
        other.socket_ = INVALID_SOCKET;
        other.wsa_acquired_ = false;
#endif
        local_port_ = other.local_port_;
        last_error_ = other.last_error_;
        other.local_port_ = 0u;
        other.last_error_ = 0;
    }

#if defined(_WIN32)
    SOCKET socket_ = INVALID_SOCKET;
    bool wsa_acquired_ = false;
#endif
    u16 local_port_ = 0u;
    int last_error_ = 0;
};

}  // namespace geai::net::udp
