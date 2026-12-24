#pragma once

// Receiver-only causal sequence/reordering state. Feed this class exclusively
// from the ground application socket callback; no spacecraft/shared state.
#include "wire_protocol.hpp"
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace opssat_online {
struct ReceivedSample {
    Sample sample;
    std::int64_t receiver_ns;
};
enum class Intake { accepted, buffered_gap, duplicate_or_late, invalid_time, overflow };
class ReceiverHistory {
  public:
    explicit ReceiverHistory(std::int64_t grace_ns=2'000'000'000LL,
                             std::size_t pending_limit=256, std::size_t history_limit=4096)
        : grace_(grace_ns), pending_limit_(pending_limit), history_limit_(history_limit) {}

    // Called only from ground RX. released_now identifies observations newly
    // exposed to inference at this receiver time (never at acquisition time).
    Intake receive(const Sample& s, std::int64_t receiver_ns,
                   std::vector<ReceivedSample>& released_now) {
        released_now.clear();
        if (!valid(s) || receiver_ns < s.acquisition_ns || receiver_ns < 0)
            return Intake::invalid_time;
        auto& stream=streams_[{s.spacecraft,s.channel}];
        if (s.sequence < stream.next_seq || stream.pending.count(s.sequence))
            return Intake::duplicate_or_late;
        if (stream.pending.size() >= pending_limit_) return Intake::overflow;
        stream.pending.emplace(s.sequence,ReceivedSample{s,receiver_ns});
        bool gap=(s.sequence != stream.next_seq);
        // A gap is skipped only after a ground-local grace interval and only
        // when a later packet reaches the receiver callback. No silence is
        // interpreted as a fresh or nominal measurement.
        if (!stream.pending.empty() && stream.pending.begin()->first > stream.next_seq &&
            receiver_ns - stream.pending.begin()->second.receiver_ns >= grace_)
            stream.next_seq=stream.pending.begin()->first;
        release_contiguous(stream,released_now);
        return released_now.empty() ? Intake::buffered_gap : (gap ? Intake::accepted : Intake::accepted);
    }
    // A receiver-local timer may release buffered, delivered samples after a
    // missing sequence's grace deadline, even if no later packet arrives.
    std::optional<std::int64_t> gap_deadline(std::uint32_t source,std::uint8_t channel) const {
        auto it=streams_.find({source,channel});
        if(it==streams_.end() || it->second.pending.empty() ||
           it->second.pending.begin()->first<=it->second.next_seq)
            return std::nullopt;
        return it->second.pending.begin()->second.receiver_ns+grace_;
    }
    void flush_due(std::uint32_t source,std::uint8_t channel,std::int64_t now_ns,
                   std::vector<ReceivedSample>& released_now) {
        released_now.clear();
        auto it=streams_.find({source,channel});
        if(it==streams_.end())return;
        auto deadline=gap_deadline(source,channel);
        if(!deadline || now_ns<*deadline)return;
        it->second.next_seq=it->second.pending.begin()->first;
        release_contiguous(it->second,released_now);
    }
    const std::vector<ReceivedSample>& history(std::uint32_t source, std::uint8_t channel) const {
        static const std::vector<ReceivedSample> empty;
        auto it=streams_.find({source,channel});
        return it==streams_.end()?empty:it->second.history;
    }
  private:
    struct Stream {
        std::uint64_t next_seq=1;
        std::map<std::uint64_t,ReceivedSample> pending;
        std::vector<ReceivedSample> history;
    };
    void release_contiguous(Stream& stream,std::vector<ReceivedSample>& released_now) {
        while (true) {
            auto it=stream.pending.find(stream.next_seq);
            if (it==stream.pending.end())break;
            stream.history.push_back(it->second);
            released_now.push_back(it->second);
            stream.pending.erase(it);
            ++stream.next_seq;
        }
        if (stream.history.size()>history_limit_)
            stream.history.erase(stream.history.begin(),
                                 stream.history.begin()+(stream.history.size()-history_limit_));
    }
    std::map<std::pair<std::uint32_t,std::uint8_t>,Stream> streams_;
    std::int64_t grace_;
    std::size_t pending_limit_,history_limit_;
};
}
