#pragma once
// Ground-station logic for the HistGB study, independent of ns-3 so it can be
// unit-tested: unit reassembly from delivered frames, and the three
// non-actuating reporting policies of Figure 4.
//
// Reassembly uses only frame headers. A unit is complete when its last frame
// (sequence flag LAST/UNSEGMENTED, which carries the unit's sample total) and
// all frames before it have arrived. Because the spacecraft downlinks frames in
// formation order (FIFO) and the units of one sensor channel (APID) follow each
// other in time, the arrival of any frame from a LATER unit of the same APID
// proves that the missing frames of an earlier open unit were lost on the link;
// that unit is then closed as PARTIAL and classified from the samples received.
#include "segment_frame.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace opssat_histgb {

/** Why a unit was handed to the classifier. */
enum class UnitStatus { Complete, PartialSuperseded, HorizonFlush };

inline const char* to_string(UnitStatus s) {
    switch (s) {
    case UnitStatus::Complete: return "complete";
    case UnitStatus::PartialSuperseded: return "partial_superseded";
    default: return "horizon_flush";
    }
}

/** A reassembled unit ready for classification. */
struct ReadyUnit {
    std::uint32_t spacecraft = 0;            ///< spacecraft id
    std::uint32_t unit = 0;                  ///< onboard unit counter
    std::uint8_t apid = 0;                   ///< channel
    std::uint8_t cadence_s = 0;              ///< nominal cadence
    UnitStatus status = UnitStatus::Complete;///< closing reason
    std::uint32_t frames_received = 0;       ///< distinct frames received
    std::optional<std::uint32_t> frames_expected; ///< known when the last frame arrived
    std::optional<std::uint32_t> samples_expected;///< known when the last frame arrived
    std::int64_t first_rx_ns = 0;            ///< first frame arrival
    std::int64_t last_rx_ns = 0;             ///< last frame arrival
    std::vector<TelemetrySample> samples;    ///< received readings in acquisition order
};

/** Frame-intake outcome. */
enum class Intake { Accepted, Duplicate, LateAfterClose };

/** Reassembles telemetry units from delivered frames. */
class UnitReassembler {
  public:
    /**
     * Accept one decoded frame.
     * @param f frame
     * @param now_ns arrival time
     * @param ready units closed by this arrival (appended)
     * @return intake outcome
     */
    Intake receive(const Frame& f, std::int64_t now_ns, std::vector<ReadyUnit>& ready) {
        const Key key{f.spacecraft, f.unit};
        if (closed_.count(key)) return Intake::LateAfterClose;
        // A frame of a later unit on the same APID closes every earlier open unit of that APID.
        for (auto it = open_.begin(); it != open_.end();) {
            if (it->second.apid == f.apid && it->first.first == f.spacecraft && it->first.second < f.unit) {
                ready.push_back(close(it->first, it->second, UnitStatus::PartialSuperseded));
                closed_.insert(it->first);
                it = open_.erase(it);
            } else {
                ++it;
            }
        }
        auto& u = open_[key];
        if (u.frames.empty()) {
            u.apid = f.apid;
            u.cadence = f.cadence_s;
            u.first_rx = now_ns;
        } else if (u.apid != f.apid || u.cadence != f.cadence_s) {
            throw std::runtime_error("inconsistent unit header");
        }
        if (u.frames.count(f.frame_index)) return Intake::Duplicate;
        u.frames[f.frame_index] = f.samples;
        u.last_rx = now_ns;
        if (closes_unit(f.flag)) {
            u.last_index = f.frame_index;
            u.total = f.unit_samples;
        }
        if (u.last_index && u.frames.size() == std::size_t(*u.last_index) + 1) {
            ready.push_back(close(key, u, UnitStatus::Complete));
            closed_.insert(key);
            open_.erase(key);
        }
        return Intake::Accepted;
    }

    /**
     * Close every open unit (end of the monitoring horizon).
     * @param ready closed units (appended)
     */
    void flush(std::vector<ReadyUnit>& ready) {
        for (auto& [k, u] : open_) {
            ready.push_back(close(k, u, UnitStatus::HorizonFlush));
            closed_.insert(k);
        }
        open_.clear();
    }

    /** @return number of open units. */
    std::size_t open_units() const { return open_.size(); }

  private:
    using Key = std::pair<std::uint32_t, std::uint32_t>;
    struct Open {
        std::uint8_t apid = 0, cadence = 0;
        std::map<std::uint16_t, std::vector<TelemetrySample>> frames;
        std::optional<std::uint16_t> last_index;
        std::uint16_t total = 0;
        std::int64_t first_rx = 0, last_rx = 0;
    };
    static ReadyUnit close(const Key& k, const Open& u, UnitStatus s) {
        ReadyUnit r;
        r.spacecraft = k.first;
        r.unit = k.second;
        r.apid = u.apid;
        r.cadence_s = u.cadence;
        r.status = s;
        r.frames_received = static_cast<std::uint32_t>(u.frames.size());
        if (u.last_index) {
            r.frames_expected = std::uint32_t(*u.last_index) + 1;
            r.samples_expected = u.total;
        }
        r.first_rx_ns = u.first_rx;
        r.last_rx_ns = u.last_rx;
        for (const auto& [i, v] : u.frames) r.samples.insert(r.samples.end(), v.begin(), v.end());
        std::sort(r.samples.begin(), r.samples.end(),
                  [](const TelemetrySample& a, const TelemetrySample& b) { return a.acquisition_ns < b.acquisition_ns; });
        r.samples.erase(std::unique(r.samples.begin(), r.samples.end(),
                                    [](const TelemetrySample& a, const TelemetrySample& b) {
                                        return a.acquisition_ns == b.acquisition_ns;
                                    }),
                        r.samples.end());
        return r;
    }
    std::map<Key, Open> open_;
    std::set<Key> closed_;
};

/** One ground classification as seen by the reporting layer. */
struct GroundDecision {
    std::int64_t decision_ns; ///< when the ground classified the unit
    std::int64_t evidence_ns; ///< acquisition time of the newest sample used
    bool anomalous;           ///< HistGB decision
    double probability;       ///< HistGB probability
    std::uint32_t unit;       ///< unit counter (for logs)
};

/** States shown by the three policies. */
struct PolicyView {
    std::string anomaly_only;   ///< last label, even when stale
    std::string freshness_only; ///< last label while fresh, otherwise unknown
    std::string contact_aware;  ///< last label while fresh, otherwise contact_deferred / unexpected_silence
    bool stale = false;         ///< evidence age > tau
    std::optional<std::int64_t> age_ns; ///< evidence age
};

/**
 * Per-channel display state. The display follows the newest evidence: a
 * decision whose evidence is older than the one already displayed (e.g. a
 * partial unit closed late) is logged but does not replace the display.
 */
class ChannelDisplay {
  public:
    /** @param tau_ns evidence freshness limit. */
    explicit ChannelDisplay(std::int64_t tau_ns) : tau_(tau_ns) {}

    /**
     * Offer a new decision.
     * @param d decision
     * @return true when the display now follows this decision
     */
    bool observe(const GroundDecision& d) {
        if (d.decision_ns < d.evidence_ns) throw std::invalid_argument("decision before evidence");
        if (last_ && d.evidence_ns <= last_->evidence_ns) return false;
        last_ = d;
        return true;
    }

    /** @return displayed decision, if any. */
    const std::optional<GroundDecision>& last() const { return last_; }

    /** @return time at which the displayed evidence becomes stale. */
    std::optional<std::int64_t> stale_at() const {
        if (!last_) return std::nullopt;
        return last_->evidence_ns + tau_ + 1;
    }

    /**
     * Evaluate the three policies.
     * @param now_ns current time
     * @param contact_expected predeclared contact flag c(t) (after the acquisition grace)
     * @return policy states
     */
    PolicyView at(std::int64_t now_ns, bool contact_expected) const {
        if (!last_) return {"unknown", "unknown", "unknown", false, std::nullopt};
        const std::int64_t age = now_ns - last_->evidence_ns;
        const std::string b = last_->anomalous ? "anomalous" : "nominal";
        if (age <= tau_) return {b, b, b, false, age};
        return {b, "unknown", contact_expected ? "unexpected_silence" : "contact_deferred", true, age};
    }

  private:
    std::int64_t tau_;
    std::optional<GroundDecision> last_;
};

}  // namespace opssat_histgb
