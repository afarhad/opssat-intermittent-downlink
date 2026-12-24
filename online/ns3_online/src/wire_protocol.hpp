#pragma once

// OPS-SAT research telemetry wire format v1, not a CCSDS Space Packet.
// Every multibyte field is big-endian. CRC32/ISO-HDLC covers bytes [0,39].
// Offset: 0 magic(4) 4 version(1) 5 type(1) 6 length(2) 8 spacecraft(4)
// 12 channel(1) 13 nominal sample interval seconds(1) 14 reserved(2)
// 16 sequence(8) 24 acquisition_ns(8)
// 32 IEEE-754 binary64 value(8) 40 CRC32(4). Total 44 bytes.
// Labels, segment identities, scores, and expert endpoints are never encoded.

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace opssat_online {

constexpr std::size_t kWireSize = 44;
using WireBytes = std::array<std::uint8_t, kWireSize>;
struct Sample {
    std::uint32_t spacecraft;
    std::uint8_t channel;
    std::uint8_t nominal_interval_s;
    std::uint64_t sequence;
    std::int64_t acquisition_ns;
    double value;
};

inline void put_be(WireBytes& b, std::size_t offset, std::uint64_t v, unsigned n) {
    for (unsigned i = 0; i < n; ++i) b[offset + n - 1 - i] = static_cast<std::uint8_t>(v >> (8 * i));
}
inline std::uint64_t get_be(const WireBytes& b, std::size_t offset, unsigned n) {
    std::uint64_t v = 0;
    for (unsigned i = 0; i < n; ++i) v = (v << 8) | b[offset + i];
    return v;
}
inline std::uint32_t crc32(const std::uint8_t* data, std::size_t size) {
    std::uint32_t c = 0xffffffffU;
    for (std::size_t i = 0; i < size; ++i) {
        c ^= data[i];
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xedb88320U & (0U - (c & 1U)));
    }
    return ~c;
}
inline bool valid(const Sample& s) {
    return s.spacecraft != 0 && s.channel < 9 &&
           (s.nominal_interval_s == 1 || s.nominal_interval_s == 5) && s.sequence != 0 &&
           s.acquisition_ns >= 0 && std::isfinite(s.value);
}
inline WireBytes encode(const Sample& s) {
    if (!valid(s)) throw std::invalid_argument("invalid telemetry sample");
    WireBytes b{};
    b[0]='O'; b[1]='S'; b[2]='A'; b[3]='T'; b[4]=1; b[5]=1;
    put_be(b, 6, kWireSize, 2);
    put_be(b, 8, s.spacecraft, 4); b[12]=s.channel; b[13]=s.nominal_interval_s;
    put_be(b, 16, s.sequence, 8);
    put_be(b, 24, static_cast<std::uint64_t>(s.acquisition_ns), 8);
    std::uint64_t bits; std::memcpy(&bits, &s.value, sizeof bits);
    put_be(b, 32, bits, 8);
    put_be(b, 40, crc32(b.data(), 40), 4);
    return b;
}
inline bool decode(const std::uint8_t* data, std::size_t size, Sample& out, std::string& reason) {
    if (size != kWireSize) { reason="length"; return false; }
    WireBytes b; std::memcpy(b.data(), data, kWireSize);
    if (b[0]!='O'||b[1]!='S'||b[2]!='A'||b[3]!='T') { reason="magic"; return false; }
    if (b[4]!=1||b[5]!=1||get_be(b,6,2)!=kWireSize) { reason="version_type_length"; return false; }
    if (b[14]||b[15]) { reason="reserved"; return false; }
    if (get_be(b,40,4)!=crc32(b.data(),40)) { reason="crc"; return false; }
    out.spacecraft=static_cast<std::uint32_t>(get_be(b,8,4));
    out.channel=b[12]; out.nominal_interval_s=b[13]; out.sequence=get_be(b,16,8);
    out.acquisition_ns=static_cast<std::int64_t>(get_be(b,24,8));
    const std::uint64_t bits=get_be(b,32,8);
    std::memcpy(&out.value, &bits, sizeof bits);
    if (!valid(out)) { reason="invalid_value_or_identity"; return false; }
    reason.clear(); return true;
}
}
