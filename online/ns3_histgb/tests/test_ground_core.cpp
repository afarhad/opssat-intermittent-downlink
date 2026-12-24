// Unit tests: frame codec, unit reassembly and the three reporting policies.
// g++ -std=c++17 -Wall -Wextra -Werror -o test_ground_core test_ground_core.cpp && ./test_ground_core
#include "../src/ground_station_core.hpp"

#include <cassert>
#include <iostream>

using namespace opssat_histgb;

static int failures = 0;
#define CHECK(c)                                                                 \
    do {                                                                         \
        if (!(c)) {                                                              \
            std::cerr << "FAIL line " << __LINE__ << ": " #c "\n";               \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

static Frame make(std::uint32_t unit, std::uint16_t idx, SeqFlag flag, std::int64_t t0, unsigned n,
                  std::uint16_t total = 0, std::uint8_t apid = 2) {
    Frame f;
    f.apid = apid;
    f.flag = flag;
    f.seq_count = static_cast<std::uint16_t>(unit * 10 + idx);
    f.spacecraft = 1;
    f.unit = unit;
    f.frame_index = idx;
    f.cadence_s = 1;
    f.unit_samples = total;
    for (unsigned i = 0; i < n; ++i) f.samples.push_back({t0 + std::int64_t(i) * 1'000'000'000LL, 0.5 * i});
    return f;
}

int main() {
    // codec round trip and corruption
    {
        Frame f = make(7, 1, SeqFlag::Last, 5'000'000'000LL, 3, 35);
        auto b = encode(f);
        CHECK(b.size() == frame_size(3));
        Frame g;
        std::string why;
        CHECK(decode(b.data(), b.size(), g, why));
        CHECK(g.unit == 7 && g.frame_index == 1 && g.flag == SeqFlag::Last && g.unit_samples == 35 &&
              g.samples.size() == 3 && g.samples[2].value == 1.0 && g.apid == 2);
        b[30] ^= 0x01;
        CHECK(!decode(b.data(), b.size(), g, why) && why == "crc");
        CHECK(!decode(b.data(), b.size() - 1, g, why));
        bool threw = false;
        try { Frame bad = make(1, 0, SeqFlag::Last, 0, 2, 0); encode(bad); } catch (...) { threw = true; }
        CHECK(threw);  // a LAST frame must carry the unit total
    }
    // complete unit out of order, with duplicate
    {
        UnitReassembler r;
        std::vector<ReadyUnit> ready;
        CHECK(r.receive(make(1, 1, SeqFlag::Last, 3'000'000'000LL, 2, 5), 10, ready) == Intake::Accepted);
        CHECK(ready.empty());
        CHECK(r.receive(make(1, 1, SeqFlag::Last, 3'000'000'000LL, 2, 5), 11, ready) == Intake::Duplicate);
        CHECK(r.receive(make(1, 0, SeqFlag::First, 0, 3), 12, ready) == Intake::Accepted);
        CHECK(ready.size() == 1 && ready[0].status == UnitStatus::Complete && ready[0].samples.size() == 5 &&
              ready[0].samples.front().acquisition_ns == 0 && *ready[0].frames_expected == 2);
        CHECK(r.receive(make(1, 0, SeqFlag::First, 0, 3), 13, ready) == Intake::LateAfterClose);
    }
    // lost middle frame: closed as partial by the next unit of the same APID only
    {
        UnitReassembler r;
        std::vector<ReadyUnit> ready;
        r.receive(make(1, 0, SeqFlag::First, 0, 3), 1, ready);
        r.receive(make(1, 2, SeqFlag::Last, 6'000'000'000LL, 2, 8), 2, ready);
        CHECK(ready.empty());
        r.receive(make(2, 0, SeqFlag::Unsegmented, 20'000'000'000LL, 4, 4, 5), 3, ready);  // other APID
        CHECK(ready.size() == 1 && ready[0].unit == 2 && ready[0].status == UnitStatus::Complete);
        ready.clear();
        r.receive(make(3, 0, SeqFlag::First, 30'000'000'000LL, 3), 4, ready);  // same APID, later unit
        CHECK(ready.size() == 1 && ready[0].unit == 1 && ready[0].status == UnitStatus::PartialSuperseded &&
              ready[0].samples.size() == 5 && *ready[0].samples_expected == 8);
        ready.clear();
        r.flush(ready);
        CHECK(ready.size() == 1 && ready[0].unit == 3 && ready[0].status == UnitStatus::HorizonFlush &&
              !ready[0].frames_expected);
        CHECK(r.open_units() == 0);
    }
    // reporting policies
    {
        const std::int64_t tau = 100;
        ChannelDisplay d(tau);
        auto v = d.at(0, true);
        CHECK(v.anomaly_only == "unknown" && v.freshness_only == "unknown" && v.contact_aware == "unknown");
        CHECK(d.observe({50, 40, true, 0.9, 1}));
        v = d.at(60, false);
        CHECK(v.anomaly_only == "anomalous" && v.freshness_only == "anomalous" && v.contact_aware == "anomalous");
        CHECK(*d.stale_at() == 141);
        v = d.at(140, true);
        CHECK(!v.stale && v.freshness_only == "anomalous");
        v = d.at(141, false);
        CHECK(v.stale && v.anomaly_only == "anomalous" && v.freshness_only == "unknown" &&
              v.contact_aware == "contact_deferred");
        v = d.at(141, true);
        CHECK(v.contact_aware == "unexpected_silence");
        CHECK(!d.observe({200, 30, false, 0.1, 2}));  // older evidence does not replace the display
        CHECK(d.last()->unit == 1);
        CHECK(d.observe({210, 205, false, 0.1, 3}));
        CHECK(d.at(215, true).contact_aware == "nominal");
    }
    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "all ground-core tests passed\n";
    return 0;
}
