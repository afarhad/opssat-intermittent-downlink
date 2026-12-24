#pragma once
// OPS-SAT telemetry frame v2: a CCSDS Space Packet-style container (not a
// compliant CCSDS implementation). One telemetry unit (one acquisition segment
// of one sensor channel) is split across one or more frames, like segmented
// user data in a CCSDS Space Packet:
//   primary header   version/type, APID (= sensor channel), sequence flags
//                    (first / continuation / last / unsegmented), 14-bit
//                    per-APID sequence count, data length
//   secondary header spacecraft id, unit counter, frame index in the unit,
//                    cadence, number of samples in this frame, total samples
//                    of the unit (last or unsegmented frame only)
//   data             n x (acquisition time [ns, int64], value [IEEE-754 binary64])
//   trailer          CRC-32 over all preceding bytes
// All multibyte fields are big-endian. No label, benchmark segment id, feature
// or score is ever encoded.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace opssat_histgb {

constexpr std::size_t kPrimaryHeader = 6;    ///< bytes
constexpr std::size_t kSecondaryHeader = 16; ///< bytes
constexpr std::size_t kSampleBytes = 16;     ///< bytes per sample
constexpr std::size_t kCrcBytes = 4;         ///< bytes
constexpr std::size_t kMaxSamplesPerFrame = 64;
constexpr std::uint16_t kSeqCountModulo = 1u << 14;

/** CCSDS-style sequence flags. */
enum class SeqFlag : std::uint8_t { Continuation = 0, First = 1, Last = 2, Unsegmented = 3 };

/** One timestamped sensor reading. */
struct TelemetrySample {
    std::int64_t acquisition_ns; ///< onboard acquisition time
    double value;                ///< raw sensor value
};

/** Decoded frame. */
struct Frame {
    std::uint8_t apid = 0;            ///< sensor channel 0..8
    SeqFlag flag = SeqFlag::Unsegmented; ///< position of the frame in its unit
    std::uint16_t seq_count = 0;      ///< per-APID sequence count (mod 2^14)
    std::uint32_t spacecraft = 0;     ///< spacecraft id
    std::uint32_t unit = 0;           ///< onboard telemetry-unit counter
    std::uint16_t frame_index = 0;    ///< index of this frame inside its unit
    std::uint8_t cadence_s = 0;       ///< nominal sampling interval of the unit
    std::uint16_t unit_samples = 0;   ///< total samples of the unit (last/unsegmented frames), else 0
    std::vector<TelemetrySample> samples; ///< readings carried by this frame
};

/** @return true when the frame ends its unit. */
inline bool closes_unit(SeqFlag f) { return f == SeqFlag::Last || f == SeqFlag::Unsegmented; }

inline void put(std::vector<std::uint8_t>& b, std::size_t o, std::uint64_t v, unsigned n) {
    for (unsigned i = 0; i < n; ++i) b[o + n - 1 - i] = static_cast<std::uint8_t>(v >> (8 * i));
}
inline std::uint64_t get(const std::uint8_t* b, std::size_t o, unsigned n) {
    std::uint64_t v = 0;
    for (unsigned i = 0; i < n; ++i) v = (v << 8) | b[o + i];
    return v;
}
inline std::uint32_t crc32(const std::uint8_t* d, std::size_t n) {
    std::uint32_t c = 0xffffffffU;
    for (std::size_t i = 0; i < n; ++i) {
        c ^= d[i];
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xedb88320U & (0U - (c & 1U)));
    }
    return ~c;
}

/** @return encoded size of a frame with n samples. */
inline std::size_t frame_size(std::size_t n) {
    return kPrimaryHeader + kSecondaryHeader + n * kSampleBytes + kCrcBytes;
}

/**
 * Encode a frame.
 * @param f frame to encode
 * @return wire bytes
 */
inline std::vector<std::uint8_t> encode(const Frame& f) {
    const std::size_t n = f.samples.size();
    if (n == 0 || n > kMaxSamplesPerFrame || f.apid > 8 || f.spacecraft == 0 || f.unit == 0 ||
        f.seq_count >= kSeqCountModulo || (f.cadence_s != 1 && f.cadence_s != 5) ||
        (closes_unit(f.flag) != (f.unit_samples != 0)))
        throw std::invalid_argument("invalid telemetry frame");
    std::vector<std::uint8_t> b(frame_size(n), 0);
    // version 0 (3 bits) | type 0 = telemetry | secondary header flag 1 | APID (11 bits)
    put(b, 0, (1u << 11) | f.apid, 2);
    put(b, 2, (std::uint32_t(f.flag) << 14) | f.seq_count, 2);
    put(b, 4, b.size() - kPrimaryHeader - 1, 2); // CCSDS: data length minus one
    put(b, 6, f.spacecraft, 4);
    put(b, 10, f.unit, 4);
    put(b, 14, f.frame_index, 2);
    b[16] = f.cadence_s;
    b[17] = static_cast<std::uint8_t>(n);
    put(b, 18, f.unit_samples, 2);
    // bytes 20..21 reserved (zero)
    std::size_t o = kPrimaryHeader + kSecondaryHeader;
    for (const auto& s : f.samples) {
        if (s.acquisition_ns < 0 || !std::isfinite(s.value)) throw std::invalid_argument("invalid sample");
        put(b, o, static_cast<std::uint64_t>(s.acquisition_ns), 8);
        std::uint64_t bits;
        std::memcpy(&bits, &s.value, 8);
        put(b, o + 8, bits, 8);
        o += kSampleBytes;
    }
    put(b, o, crc32(b.data(), o), 4);
    return b;
}

/**
 * Decode and validate a frame.
 * @param d bytes
 * @param size number of bytes
 * @param f output frame
 * @param reason failure reason
 * @return true when the frame is valid
 */
inline bool decode(const std::uint8_t* d, std::size_t size, Frame& f, std::string& reason) {
    if (size < frame_size(1)) { reason = "short"; return false; }
    const auto w0 = get(d, 0, 2);
    if ((w0 >> 11) != 1) { reason = "version_type_shf"; return false; }
    if (get(d, 4, 2) + 1 + kPrimaryHeader != size) { reason = "length"; return false; }
    if (get(d, size - kCrcBytes, 4) != crc32(d, size - kCrcBytes)) { reason = "crc"; return false; }
    const std::size_t n = d[17];
    if (n == 0 || n > kMaxSamplesPerFrame || frame_size(n) != size) { reason = "sample_count"; return false; }
    if (d[20] || d[21]) { reason = "reserved"; return false; }
    Frame out;
    out.apid = static_cast<std::uint8_t>(w0 & 0x7ff);
    const auto w1 = get(d, 2, 2);
    out.flag = static_cast<SeqFlag>(w1 >> 14);
    out.seq_count = static_cast<std::uint16_t>(w1 & 0x3fff);
    out.spacecraft = static_cast<std::uint32_t>(get(d, 6, 4));
    out.unit = static_cast<std::uint32_t>(get(d, 10, 4));
    out.frame_index = static_cast<std::uint16_t>(get(d, 14, 2));
    out.cadence_s = d[16];
    out.unit_samples = static_cast<std::uint16_t>(get(d, 18, 2));
    if (out.apid > 8 || out.spacecraft == 0 || out.unit == 0 || (out.cadence_s != 1 && out.cadence_s != 5) ||
        closes_unit(out.flag) != (out.unit_samples != 0)) {
        reason = "header_values";
        return false;
    }
    std::size_t o = kPrimaryHeader + kSecondaryHeader;
    for (std::size_t i = 0; i < n; ++i, o += kSampleBytes) {
        const auto bits = get(d, o + 8, 8);
        TelemetrySample s{static_cast<std::int64_t>(get(d, o, 8)), 0};
        std::memcpy(&s.value, &bits, 8);
        if (s.acquisition_ns < 0 || !std::isfinite(s.value)) { reason = "sample_value"; return false; }
        out.samples.push_back(s);
    }
    f = std::move(out);
    reason.clear();
    return true;
}

}  // namespace opssat_histgb
