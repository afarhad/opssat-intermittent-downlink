#pragma once
// Predeclared expected-contact plan (output of opssat-pass-plan), read by both
// the spacecraft (when to downlink) and the ground station (reporting).
// c(t) for reporting = expected contact that has lasted at least `grace`
// (time allowed for link acquisition and backlog delivery after AOS).
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace opssat_histgb {

/** Expected-contact plan with piecewise-constant intervals covering [0, horizon). */
class ContactPlan {
  public:
    /**
     * Load expected_contact.csv.
     * @param path CSV path (start_ms,end_ms,expected)
     * @param horizon_ns required horizon
     * @param grace_ns reporting grace after each contact start
     */
    ContactPlan(const std::string& path, std::int64_t horizon_ns, std::int64_t grace_ns) : grace_(grace_ns) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("contact plan missing");
        std::string line;
        std::getline(f, line);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line != "start_ms,end_ms,expected") throw std::runtime_error("contact plan schema");
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::stringstream s(line);
            std::string a, b, e;
            std::getline(s, a, ',');
            std::getline(s, b, ',');
            std::getline(s, e, ',');
            const std::int64_t x = std::stoll(a) * 1'000'000LL, y = std::stoll(b) * 1'000'000LL;
            if (x >= y || (iv_.empty() ? x != 0 : iv_.back().end != x))
                throw std::runtime_error("contact plan gap/overlap");
            iv_.push_back({x, y, e == "1"});
        }
        if (iv_.empty() || iv_.back().end < horizon_ns) throw std::runtime_error("contact plan shorter than horizon");
    }

    /** @return true when contact is expected at t. */
    bool expected(std::int64_t t) const { return find(t).expected; }

    /** @return true when contact is expected and has lasted at least the grace period. */
    bool expected_after_grace(std::int64_t t) const {
        const auto& i = find(t);
        return i.expected && t - i.start >= grace_;
    }

    /** @return start times of expected-contact intervals. */
    std::vector<std::int64_t> contact_starts() const {
        std::vector<std::int64_t> r;
        for (const auto& i : iv_)
            if (i.expected) r.push_back(i.start);
        return r;
    }

    /** @return every time at which expected() or expected_after_grace() can change. */
    std::vector<std::int64_t> reporting_transitions() const {
        std::vector<std::int64_t> r;
        for (const auto& i : iv_) {
            if (i.start > 0) r.push_back(i.start);
            if (i.expected && i.start + grace_ < i.end) r.push_back(i.start + grace_);
        }
        return r;
    }

  private:
    struct Interval {
        std::int64_t start, end;
        bool expected;
    };
    const Interval& find(std::int64_t t) const {
        for (const auto& i : iv_)
            if (i.start <= t && t < i.end) return i;
        throw std::out_of_range("time outside contact plan");
    }
    std::int64_t grace_;
    std::vector<Interval> iv_;
};

}  // namespace opssat_histgb
