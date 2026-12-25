#include "test_support.hpp"

#include "geai/udp_transport.hpp"

#include <array>
#include <cstring>
#include <span>
#include <vector>

int main() {
    using namespace geai;
    using namespace geai::net::udp;

    // ------------------------------------------------------------------------
    // 1. Endpoint helpers & IPv4 parsing
    // ------------------------------------------------------------------------
    {
        constexpr UdpEndpoint ep = UdpEndpoint::loopback(4242u);
        CHECK(ep.ipv4_host_order == 0x7F000001u);
        CHECK(ep.port == 4242u);

        const auto parsed_loopback = UdpEndpoint::parse_ipv4("127.0.0.1");
        CHECK(parsed_loopback.has_value());
        CHECK(*parsed_loopback == 0x7F000001u);

        const auto parsed_any = UdpEndpoint::parse_ipv4("0.0.0.0");
        CHECK(parsed_any.has_value());
        CHECK(*parsed_any == 0x00000000u);

        const auto parsed_lan = UdpEndpoint::parse_ipv4("192.168.10.255");
        CHECK(parsed_lan.has_value());
        CHECK(*parsed_lan == ((192u << 24u) | (168u << 16u) | (10u << 8u) | 255u));

        CHECK(!UdpEndpoint::parse_ipv4("").has_value());
        CHECK(!UdpEndpoint::parse_ipv4("127.0.0").has_value());
        CHECK(!UdpEndpoint::parse_ipv4("127.0.0.1.1").has_value());
        CHECK(!UdpEndpoint::parse_ipv4("256.0.0.1").has_value());
        CHECK(!UdpEndpoint::parse_ipv4("127.00.0.1").has_value());
        CHECK(!UdpEndpoint::parse_ipv4("127.0.0.a").has_value());
        CHECK(!UdpEndpoint::parse_ipv4(" 127.0.0.1").has_value());
        CHECK(!UdpEndpoint::parse_ipv4("127.0.0.1 ").has_value());
    }

    // ------------------------------------------------------------------------
    // 2. IEEE CRC32 standard test vector
    // ------------------------------------------------------------------------
    {
        const u8 msg[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
        const u32 crc = crc32_compute(std::span<const u8>(msg, sizeof(msg)));
        CHECK(crc == 0xCBF43926u);
    }

    // ------------------------------------------------------------------------
    // 3. Framed packet encode / decode round-trip & corruption rejection
    // ------------------------------------------------------------------------
    {
        const std::array<u8, 6> payload = {'h', 'e', 'l', 'l', 'o', '!'};
        std::vector<u8> encoded;
        CHECK(encode_packet(101u, 99u, 0x00A5u, payload, encoded));
        CHECK(encoded.size() == kPacketHeaderBytes + payload.size());

        PacketHeader hdr{};
        std::vector<u8> decoded_payload;
        CHECK(decode_packet(encoded, hdr, decoded_payload));
        CHECK(hdr.magic == kPacketMagic);
        CHECK(hdr.seq == 101u);
        CHECK(hdr.ack == 99u);
        CHECK(hdr.payload_len == payload.size());
        CHECK(hdr.flags == 0x00A5u);
        CHECK(decoded_payload.size() == payload.size());
        CHECK(std::memcmp(decoded_payload.data(), payload.data(), payload.size()) == 0);

        // Corrupt a payload byte -> CRC32 rejection
        {
            std::vector<u8> bad = encoded;
            bad.back() ^= 0x01u;
            PacketHeader bad_hdr{};
            std::vector<u8> bad_payload;
            CHECK(!decode_packet(bad, bad_hdr, bad_payload));
        }

        // Corrupt a header byte (seq) -> CRC32 rejection
        {
            std::vector<u8> bad = encoded;
            bad[4] ^= 0x80u;
            PacketHeader bad_hdr{};
            std::vector<u8> bad_payload;
            CHECK(!decode_packet(bad, bad_hdr, bad_payload));
        }

        // Corrupt magic -> magic rejection
        {
            std::vector<u8> bad = encoded;
            bad[0] ^= 0xFFu;
            PacketHeader bad_hdr{};
            std::vector<u8> bad_payload;
            CHECK(!decode_packet(bad, bad_hdr, bad_payload));
        }

        // Truncated buffer
        {
            PacketHeader bad_hdr{};
            std::vector<u8> bad_payload;
            CHECK(!decode_packet(std::span<const u8>(encoded.data(), encoded.size() - 1u), bad_hdr, bad_payload));
            CHECK(!decode_packet(std::span<const u8>(encoded.data(), 4u), bad_hdr, bad_payload));
        }

        // Extra trailing byte -> length mismatch rejection
        {
            std::vector<u8> bad = encoded;
            bad.push_back(0x00u);
            PacketHeader bad_hdr{};
            std::vector<u8> bad_payload;
            CHECK(!decode_packet(bad, bad_hdr, bad_payload));
        }

        // Empty payload round-trip
        {
            std::vector<u8> empty_pkt;
            CHECK(encode_packet(1u, 0u, 0x0001u, std::span<const u8>{}, empty_pkt));
            CHECK(empty_pkt.size() == kPacketHeaderBytes);

            PacketHeader empty_hdr{};
            std::vector<u8> empty_payload;
            CHECK(decode_packet(empty_pkt, empty_hdr, empty_payload));
            CHECK(empty_hdr.seq == 1u);
            CHECK(empty_hdr.payload_len == 0u);
            CHECK(empty_payload.empty());
        }

        // Max payload round-trip & oversized rejection
        {
            std::vector<u8> max_payload(kMaxPayloadBytes, static_cast<u8>(0x5Au));
            std::vector<u8> max_pkt;
            CHECK(encode_packet(777u, 555u, 0x1234u, max_payload, max_pkt));
            CHECK(max_pkt.size() == kMaxPacketBytes);

            PacketHeader max_hdr{};
            std::vector<u8> out_max;
            CHECK(decode_packet(max_pkt, max_hdr, out_max));
            CHECK(max_hdr.payload_len == kMaxPayloadBytes);
            CHECK(out_max == max_payload);

            std::vector<u8> too_big(static_cast<usize>(kMaxPayloadBytes) + 1u, static_cast<u8>(0x11u));
            std::vector<u8> rejected;
            CHECK(!encode_packet(1u, 1u, 0u, too_big, rejected));
        }
    }

    // ------------------------------------------------------------------------
    // 4. Real local loopback UDP send/recv (127.0.0.1:0)
    // ------------------------------------------------------------------------
    {
        UdpSocket sock_a;
        UdpSocket sock_b;
        CHECK(sock_a.bind(0u, true));
        CHECK(sock_b.bind(0u, true));
        CHECK(sock_a.is_open());
        CHECK(sock_b.is_open());
        CHECK(sock_a.local_port() != 0u);
        CHECK(sock_b.local_port() != 0u);
        CHECK(sock_a.local_port() != sock_b.local_port());

        // Non-blocking poll on empty socket must return false immediately.
        {
            UdpEndpoint from{};
            PacketHeader hdr{};
            std::vector<u8> payload;
            CHECK(!sock_b.recv_packet(from, hdr, payload));
        }

        const UdpEndpoint ep_a = UdpEndpoint::loopback(sock_a.local_port());
        const UdpEndpoint ep_b = UdpEndpoint::loopback(sock_b.local_port());

        // Send A -> B
        const std::array<u8, 8> msg_ab = {'V', 'E', '_', 'P', 'I', 'N', 'G', '!'};
        CHECK(sock_a.send_packet(ep_b, 42u, 7u, 0x0003u, msg_ab));

        bool got_ab = false;
        UdpEndpoint from_b{};
        PacketHeader hdr_b{};
        std::vector<u8> recv_b;
        for (int attempt = 0; attempt < 100 && !got_ab; ++attempt) {
            got_ab = sock_b.recv_packet(from_b, hdr_b, recv_b);
        }
        CHECK(got_ab);
        CHECK(from_b == ep_a);
        CHECK(hdr_b.magic == kPacketMagic);
        CHECK(hdr_b.seq == 42u);
        CHECK(hdr_b.ack == 7u);
        CHECK(hdr_b.flags == 0x0003u);
        CHECK(hdr_b.payload_len == msg_ab.size());
        CHECK(recv_b.size() == msg_ab.size());
        CHECK(std::memcmp(recv_b.data(), msg_ab.data(), msg_ab.size()) == 0);

        // Send B -> A
        const std::array<u8, 7> msg_ba = {'V', 'E', '_', 'P', 'O', 'N', 'G'};
        CHECK(sock_b.send_packet(ep_a, 100u, 42u, 0x0004u, msg_ba));

        bool got_ba = false;
        UdpEndpoint from_a{};
        PacketHeader hdr_a{};
        std::vector<u8> recv_a;
        for (int attempt = 0; attempt < 100 && !got_ba; ++attempt) {
            got_ba = sock_a.recv_packet(from_a, hdr_a, recv_a);
        }
        CHECK(got_ba);
        CHECK(from_a == ep_b);
        CHECK(hdr_a.seq == 100u);
        CHECK(hdr_a.ack == 42u);
        CHECK(hdr_a.flags == 0x0004u);
        CHECK(recv_a.size() == msg_ba.size());
        CHECK(std::memcmp(recv_a.data(), msg_ba.data(), msg_ba.size()) == 0);

        // Move semantics preserve open socket & port without double-close.
        const u16 port_a = sock_a.local_port();
        UdpSocket sock_a_moved(std::move(sock_a));
        CHECK(!sock_a.is_open());
        CHECK(sock_a.local_port() == 0u);
        CHECK(sock_a_moved.is_open());
        CHECK(sock_a_moved.local_port() == port_a);

        sock_a_moved.close();
        sock_b.close();
        CHECK(!sock_a_moved.is_open());
        CHECK(!sock_b.is_open());
    }

    return ::test::finish("test_udp_transport");
}
