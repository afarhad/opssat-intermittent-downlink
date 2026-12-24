/*
 * OPS-SAT HistGB ground station over SNS3 (ns-3.48).
 *
 * Spacecraft side (orbiter node): an onboard application acquires the replayed
 * official-test telemetry units, packs each unit into CCSDS-style frames
 * (segment_frame.hpp), stores them (store-and-forward, FIFO) and downlinks them
 * only during predeclared expected contact. Frames enter the orbiter's SNS3
 * feeder MAC as UDP/IPv4 datagrams and traverse the modelled feeder MAC, PHY,
 * channel and gateway stack.
 *
 * Ground side (gateway user node): a UDP application receives the datagrams,
 * reassembles units from frame headers only, computes the 110 training
 * features from the delivered samples, applies the sealed HistGB detector
 * (101 inputs, 300 trees, theta 0.45) and drives the three non-actuating
 * reporting policies (anomaly-only, freshness-only, contact-aware).
 *
 * The ground station never reads simulator state, labels, benchmark ids or the
 * source trace; it sees only the bytes delivered to its socket and the
 * predeclared contact plan.
 */
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/satellite-module.h"

#include "../../../online/ns3_histgb/src/contact_plan.hpp"
#include "../../../online/ns3_histgb/src/ground_station_core.hpp"
#include "../../../online/ns3_histgb/src/histgb_model.hpp"
#include "../../../online/ns3_histgb/src/segment_frame.hpp"
#include "../../../online/ns3_online/src/feature_builder.hpp"

#include <chrono>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>

using namespace ns3;
namespace oh = opssat_histgb;

namespace
{
constexpr uint16_t kGroundPort = 9013;
constexpr std::size_t kMinSamples = 4;

/** Replay row as seen onboard (no label, no benchmark id). */
struct SourceSample
{
    uint32_t spacecraft;
    uint8_t channel;
    uint8_t cadence;
    uint32_t unit;
    int64_t acquisition_ns;
    double value;
    bool last_in_unit;
    uint16_t unit_total;
};

/** Read a small JSON number (manifest.json). */
double
JsonNumber(const std::string& path, const std::string& key)
{
    std::ifstream f(path);
    std::stringstream b;
    b << f.rdbuf();
    const std::string t = b.str();
    const auto k = t.find("\"" + key + "\"");
    if (k == std::string::npos)
    {
        throw std::runtime_error("manifest key missing: " + key);
    }
    return std::stod(t.substr(t.find(':', k) + 1));
}

/** Parse "a-b,c-d" millisecond windows. */
std::vector<std::pair<int64_t, int64_t>>
ParseWindows(const std::string& s)
{
    std::vector<std::pair<int64_t, int64_t>> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
    {
        if (item.empty())
        {
            continue;
        }
        const auto dash = item.find('-');
        if (dash == std::string::npos)
        {
            throw std::runtime_error("bad window: " + item);
        }
        const int64_t a = std::stoll(item.substr(0, dash)) * 1'000'000LL;
        const int64_t b = std::stoll(item.substr(dash + 1)) * 1'000'000LL;
        if (a >= b)
        {
            throw std::runtime_error("empty window: " + item);
        }
        out.emplace_back(a, b);
    }
    return out;
}
} // namespace

/**
 * Onboard store-and-forward telemetry application (orbiter node).
 */
class OnboardTelemetrySource : public Application
{
  public:
    /** Configuration. */
    struct Config
    {
        Ptr<SatOrbiterFeederMac> mac;           ///< selected feeder MAC
        Mac48Address satMac;                    ///< orbiter feeder address
        Mac48Address gwMac;                     ///< gateway address
        uint32_t beam = 0;                      ///< feeder beam
        Ipv4Address destination;                ///< ground user address
        std::shared_ptr<oh::ContactPlan> plan;  ///< predeclared contact plan
        std::size_t samplesPerFrame = 32;       ///< frame payload size
        std::size_t storeCapacity = 50000;      ///< onboard frames
        int64_t txIntervalNs = 20'000'000;      ///< downlink pacing
        int64_t horizonNs = 0;                  ///< end of run
        std::vector<std::pair<int64_t, int64_t>> outages; ///< transmitter outages
        std::string outputDir;                  ///< log directory
    };

    /** @param cfg configuration @param samples replay rows (time ordered) */
    void Configure(Config cfg, std::vector<SourceSample> samples)
    {
        m_cfg = std::move(cfg);
        m_samples = std::move(samples);
        m_log.open(m_cfg.outputDir + "/spacecraft_frames.csv");
        m_log << "time_ns,event,apid,seq_count,unit,frame_index,flag,n_samples,first_acq_ns,last_acq_ns,"
                 "bytes,store_occupancy\n";
        m_ctl.open(m_cfg.outputDir + "/spacecraft_control_events.csv");
        m_ctl << "time_ns,event\n";
    }

    uint64_t FramesFormed() const { return m_formed; }
    uint64_t FramesSent() const { return m_sent; }
    uint64_t FramesOverflow() const { return m_overflow; }
    std::size_t FramesRemaining() const { return m_store.size(); }
    uint64_t SamplesAcquired() const { return m_acquired; }

  private:
    struct Stored
    {
        oh::Frame frame;
        std::vector<uint8_t> bytes;
    };

    void StartApplication() override
    {
        const int64_t now = Simulator::Now().GetNanoSeconds();
        for (std::size_t i = 0; i < m_samples.size(); ++i)
        {
            if (m_samples[i].acquisition_ns < now)
            {
                throw std::runtime_error("acquisition before application start");
            }
            Simulator::Schedule(NanoSeconds(m_samples[i].acquisition_ns - now),
                                &OnboardTelemetrySource::Acquire,
                                this,
                                i);
        }
        for (int64_t s : m_cfg.plan->contact_starts())
        {
            if (s >= now && s < m_cfg.horizonNs)
            {
                Simulator::Schedule(NanoSeconds(s - now), &OnboardTelemetrySource::MaybeDrain, this);
            }
        }
        for (const auto& [a, b] : m_cfg.outages)
        {
            Simulator::Schedule(NanoSeconds(a - now), &OnboardTelemetrySource::Control, this,
                                std::string("transmitter_outage_start"));
            Simulator::Schedule(NanoSeconds(b - now), &OnboardTelemetrySource::Control, this,
                                std::string("transmitter_outage_end"));
        }
    }

    void Control(std::string event)
    {
        m_ctl << Simulator::Now().GetNanoSeconds() << ',' << event << '\n';
        MaybeDrain();
    }

    bool InOutage(int64_t t) const
    {
        for (const auto& [a, b] : m_cfg.outages)
        {
            if (t >= a && t < b)
            {
                return true;
            }
        }
        return false;
    }

    void Acquire(std::size_t i)
    {
        const auto& s = m_samples[i];
        ++m_acquired;
        auto& open = m_open[s.channel];
        if (!open.samples.empty() && open.unit != s.unit)
        {
            throw std::runtime_error("unit changed before its last sample");
        }
        if (open.samples.empty())
        {
            open.unit = s.unit;
            open.cadence = s.cadence;
            open.spacecraft = s.spacecraft;
        }
        open.samples.push_back({s.acquisition_ns, s.value});
        if (open.samples.size() == m_cfg.samplesPerFrame || s.last_in_unit)
        {
            FormFrame(s.channel, s.last_in_unit, s.unit_total);
        }
    }

    void FormFrame(uint8_t apid, bool unitEnds, uint16_t unitTotal)
    {
        auto& open = m_open[apid];
        oh::Frame f;
        f.apid = apid;
        f.spacecraft = open.spacecraft;
        f.unit = open.unit;
        f.cadence_s = open.cadence;
        f.frame_index = open.nextIndex;
        f.seq_count = m_seq[apid];
        m_seq[apid] = static_cast<uint16_t>((m_seq[apid] + 1) % oh::kSeqCountModulo);
        f.samples = std::move(open.samples);
        open.samples.clear();
        if (unitEnds)
        {
            f.flag = open.nextIndex == 0 ? oh::SeqFlag::Unsegmented : oh::SeqFlag::Last;
            f.unit_samples = unitTotal;
            open.nextIndex = 0;
        }
        else
        {
            f.flag = open.nextIndex == 0 ? oh::SeqFlag::First : oh::SeqFlag::Continuation;
            ++open.nextIndex;
        }
        Stored st{f, oh::encode(f)};
        ++m_formed;
        const int64_t now = Simulator::Now().GetNanoSeconds();
        if (m_store.size() >= m_cfg.storeCapacity)
        {
            ++m_overflow;
            Log(now, "store_overflow", st);
            return;
        }
        m_store.push_back(std::move(st));
        Log(now, "stored", m_store.back());
        MaybeDrain();
    }

    void MaybeDrain()
    {
        const int64_t now = Simulator::Now().GetNanoSeconds();
        if (m_drainScheduled || m_store.empty() || now >= m_cfg.horizonNs || !m_cfg.plan->expected(now) ||
            InOutage(now))
        {
            return;
        }
        m_drainScheduled = true;
        const int64_t wait = std::max<int64_t>(0, m_nextTxNs - now);
        Simulator::Schedule(NanoSeconds(wait), &OnboardTelemetrySource::Drain, this);
    }

    void Drain()
    {
        m_drainScheduled = false;
        const int64_t now = Simulator::Now().GetNanoSeconds();
        if (m_store.empty() || now >= m_cfg.horizonNs || !m_cfg.plan->expected(now) || InOutage(now))
        {
            return;
        }
        Stored st = std::move(m_store.front());
        m_store.pop_front();
        Send(st);
        m_nextTxNs = now + m_cfg.txIntervalNs;
        MaybeDrain();
    }

    void Send(const Stored& st)
    {
        Ptr<Packet> packet = Create<Packet>(st.bytes.data(), st.bytes.size());
        UdpHeader udp;
        udp.SetSourcePort(34567);
        udp.SetDestinationPort(kGroundPort);
        packet->AddHeader(udp);
        Ipv4Header ip;
        ip.SetSource(Ipv4Address("10.255.255.1"));
        ip.SetDestination(m_cfg.destination);
        ip.SetProtocol(17);
        ip.SetTtl(64);
        ip.SetPayloadSize(packet->GetSize());
        packet->AddHeader(ip);
        // SNS3 addressing tags normally attached by the orbiter net device when
        // it forwards traffic; required for an onboard-origin datagram.
        SatAddressE2ETag e2e;
        e2e.SetE2ESourceAddress(m_cfg.satMac);
        e2e.SetE2EDestAddress(m_cfg.gwMac);
        packet->AddPacketTag(e2e);
        SatMacTag mtag;
        mtag.SetSourceAddress(m_cfg.satMac);
        mtag.SetDestAddress(m_cfg.gwMac);
        packet->AddPacketTag(mtag);
        SatGroundStationAddressTag ground;
        ground.SetGroundStationAddress(m_cfg.gwMac);
        packet->AddPacketTag(ground);
        SatUplinkInfoTag uplink;
        // Onboard origin: no feeder uplink hop (SNS3 convention: infinite SINR);
        // the downlink uses the modelled channel, SINR and PHY error handling.
        uplink.SetSinr(std::numeric_limits<double>::infinity(), 0);
        uplink.SetBeamId(m_cfg.beam);
        packet->AddPacketTag(uplink);
        m_cfg.mac->EnquePacket(packet);
        ++m_sent;
        Log(Simulator::Now().GetNanoSeconds(), "sent_to_feeder_mac", st);
    }

    void Log(int64_t now, const char* event, const Stored& st)
    {
        const auto& f = st.frame;
        m_log << now << ',' << event << ',' << unsigned(f.apid) << ',' << f.seq_count << ',' << f.unit << ','
              << f.frame_index << ',' << unsigned(f.flag) << ',' << f.samples.size() << ','
              << f.samples.front().acquisition_ns << ',' << f.samples.back().acquisition_ns << ','
              << st.bytes.size() << ',' << m_store.size() << '\n';
    }

    struct OpenUnit
    {
        uint32_t spacecraft = 0;
        uint32_t unit = 0;
        uint8_t cadence = 0;
        uint16_t nextIndex = 0;
        std::vector<oh::TelemetrySample> samples;
    };

    Config m_cfg;
    std::vector<SourceSample> m_samples;
    std::array<OpenUnit, 9> m_open{};
    std::array<uint16_t, 9> m_seq{};
    std::deque<Stored> m_store;
    bool m_drainScheduled = false;
    int64_t m_nextTxNs = 0;
    uint64_t m_formed = 0, m_sent = 0, m_overflow = 0, m_acquired = 0;
    std::ofstream m_log, m_ctl;
};

/**
 * HistGB ground station (gateway user node).
 */
class HistGbGroundStation : public Application
{
  public:
    /** Configuration. */
    struct Config
    {
        std::string bundle;                    ///< exported model bundle
        std::shared_ptr<oh::ContactPlan> plan; ///< predeclared contact plan
        int64_t tauNs = 0;                     ///< freshness limit
        int64_t horizonNs = 0;                 ///< end of run
        std::string outputDir;                 ///< log directory
        bool displayPartial = false;           ///< let partial units drive the display
    };

    /** @param cfg configuration */
    void Configure(Config cfg)
    {
        m_cfg = std::move(cfg);
        const std::string man = m_cfg.bundle + "/manifest.json";
        m_model = std::make_unique<oh::HistGbModel>(m_cfg.bundle + "/histgb_trees.csv",
                                                    JsonNumber(man, "baseline_raw"),
                                                    JsonNumber(man, "theta"));
        m_cal = opssat_online::load_calibration(m_cfg.bundle + "/channel_calibration.csv");
        for (unsigned c = 0; c < 9; ++c)
        {
            m_display.emplace_back(m_cfg.tauNs);
        }
        const std::string d = m_cfg.outputDir;
        m_rx.open(d + "/ground_frames_rx.csv");
        m_rx << "time_ns,status,reason,spacecraft,apid,seq_count,unit,frame_index,flag,n_samples,intake\n";
        m_dec.open(d + "/ground_unit_decisions.csv");
        m_dec << "decision_ns,spacecraft,unit,apid,cadence_s,status,frames_received,frames_expected,"
                 "samples_received,samples_expected,first_rx_ns,last_rx_ns,first_acq_ns,last_acq_ns,outcome,"
                 "raw_score,probability,anomalous,comparisons,feature_us,inference_us,display_updated\n";
        m_feat.open(d + "/ground_unit_features.csv");
        m_feat << "unit";
        for (unsigned i = 0; i < 110; ++i)
        {
            m_feat << ",f" << i;
        }
        m_feat << '\n';
        m_rep.open(d + "/ground_reporting_transitions.csv");
        m_rep << "time_ns,apid,trigger,contact_expected,contact_after_grace,unit,evidence_ns,age_ns,stale,"
                 "anomaly_only,freshness_only,contact_aware\n";
    }

    uint64_t FramesValid() const { return m_valid; }
    uint64_t FramesInvalid() const { return m_invalid; }
    uint64_t FramesDuplicate() const { return m_dup; }
    uint64_t FramesLate() const { return m_late; }
    uint64_t UnitsClassified() const { return m_classified; }
    uint64_t UnitsInsufficient() const { return m_insufficient; }

  private:
    void StartApplication() override
    {
        m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
        if (m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), kGroundPort)) != 0)
        {
            throw std::runtime_error("ground socket bind failed");
        }
        m_socket->SetRecvCallback(MakeCallback(&HistGbGroundStation::OnReceive, this));
        const int64_t now = Simulator::Now().GetNanoSeconds();
        for (unsigned c = 0; c < 9; ++c)
        {
            Emit(c, "start");
        }
        for (int64_t t : m_cfg.plan->reporting_transitions())
        {
            if (t > now && t < m_cfg.horizonNs)
            {
                Simulator::Schedule(NanoSeconds(t - now), &HistGbGroundStation::OnContactTransition, this);
            }
        }
        // Close units still open at the end of the horizon (1 ms before the stop).
        Simulator::Schedule(NanoSeconds(m_cfg.horizonNs - 1'000'000 - now), &HistGbGroundStation::Flush, this);
    }

    void StopApplication() override
    {
        if (m_socket)
        {
            m_socket->SetRecvCallback(MakeNullCallback<void, Ptr<Socket>>());
            m_socket->Close();
        }
    }

    void OnReceive(Ptr<Socket> socket)
    {
        Ptr<Packet> p;
        Address from;
        while ((p = socket->RecvFrom(from)))
        {
            const int64_t now = Simulator::Now().GetNanoSeconds();
            std::vector<uint8_t> bytes(p->GetSize());
            p->CopyData(bytes.data(), bytes.size());
            oh::Frame f;
            std::string reason;
            if (!oh::decode(bytes.data(), bytes.size(), f, reason))
            {
                ++m_invalid;
                m_rx << now << ",invalid," << reason << ",,,,,,,,\n";
                continue;
            }
            ++m_valid;
            std::vector<oh::ReadyUnit> ready;
            const auto intake = m_reasm.receive(f, now, ready);
            m_dup += intake == oh::Intake::Duplicate;
            m_late += intake == oh::Intake::LateAfterClose;
            m_rx << now << ",valid,," << f.spacecraft << ',' << unsigned(f.apid) << ',' << f.seq_count << ','
                 << f.unit << ',' << f.frame_index << ',' << unsigned(f.flag) << ',' << f.samples.size() << ','
                 << (intake == oh::Intake::Accepted ? "accepted"
                                                    : intake == oh::Intake::Duplicate ? "duplicate" : "late")
                 << '\n';
            for (auto& u : ready)
            {
                Classify(u);
            }
        }
    }

    void Flush()
    {
        std::vector<oh::ReadyUnit> ready;
        m_reasm.flush(ready);
        for (auto& u : ready)
        {
            Classify(u);
        }
    }

    void Classify(oh::ReadyUnit& u)
    {
        const int64_t now = Simulator::Now().GetNanoSeconds();
        m_dec << now << ',' << u.spacecraft << ',' << u.unit << ',' << unsigned(u.apid) << ','
              << unsigned(u.cadence_s) << ',' << oh::to_string(u.status) << ',' << u.frames_received << ','
              << (u.frames_expected ? std::to_string(*u.frames_expected) : "") << ',' << u.samples.size() << ','
              << (u.samples_expected ? std::to_string(*u.samples_expected) : "") << ',' << u.first_rx_ns << ','
              << u.last_rx_ns << ',' << u.samples.front().acquisition_ns << ','
              << u.samples.back().acquisition_ns << ',';
        if (u.samples.size() < kMinSamples)
        {
            ++m_insufficient;
            m_dec << "insufficient_samples,,,,,,,0\n";
            return;
        }
        std::vector<opssat_online::Sample> in;
        in.reserve(u.samples.size());
        uint64_t seq = 0;
        for (const auto& s : u.samples)
        {
            in.push_back({u.spacecraft, u.apid, u.cadence_s, ++seq, s.acquisition_ns, s.value});
        }
        try
        {
            const auto t0 = std::chrono::steady_clock::now();
            const auto x = opssat_online::build_features(in, m_cal[u.apid]);
            const auto t1 = std::chrono::steady_clock::now();
            const auto r = m_model->score(oh::HistGbModel::prepare(x));
            const auto t2 = std::chrono::steady_clock::now();
            const double fu = std::chrono::duration<double, std::micro>(t1 - t0).count();
            const double iu = std::chrono::duration<double, std::micro>(t2 - t1).count();
            ++m_classified;
            // The model was trained on complete segments; by default a partial unit is
            // scored and logged but does not drive the operator display.
            const bool eligible = u.status == oh::UnitStatus::Complete || m_cfg.displayPartial;
            const bool updated = eligible && m_display[u.apid].observe(
                {now, u.samples.back().acquisition_ns, r.anomalous, r.probability, u.unit});
            m_dec << "classified," << std::setprecision(17) << r.raw << ',' << r.probability << ','
                  << int(r.anomalous) << ',' << r.comparisons << ',' << std::setprecision(6) << fu << ',' << iu
                  << ',' << int(updated) << '\n';
            m_feat << u.unit;
            for (float v : x)
            {
                m_feat << ',' << std::setprecision(9) << v;
            }
            m_feat << '\n';
            if (updated)
            {
                Emit(u.apid, "prediction");
                const auto staleAt = m_display[u.apid].stale_at();
                if (staleAt && *staleAt > now && *staleAt < m_cfg.horizonNs)
                {
                    Simulator::Schedule(NanoSeconds(*staleAt - now), &HistGbGroundStation::OnStale, this,
                                        unsigned(u.apid), u.unit);
                }
            }
        }
        catch (const std::exception& e)
        {
            m_dec << "feature_error,,,,,,,0\n";
            std::cerr << "unit " << u.unit << " rejected: " << e.what() << '\n';
        }
    }

    void OnStale(unsigned apid, uint32_t unit)
    {
        const auto& last = m_display[apid].last();
        if (last && last->unit == unit)
        {
            Emit(apid, "freshness_expiry");
        }
    }

    void OnContactTransition()
    {
        for (unsigned c = 0; c < 9; ++c)
        {
            Emit(c, "contact_transition");
        }
    }

    void Emit(unsigned apid, const char* trigger)
    {
        const int64_t now = Simulator::Now().GetNanoSeconds();
        if (now >= m_cfg.horizonNs)
        {
            return;
        }
        const bool c = m_cfg.plan->expected(now);
        const bool cg = m_cfg.plan->expected_after_grace(now);
        const auto v = m_display[apid].at(now, cg);
        const auto& last = m_display[apid].last();
        m_rep << now << ',' << apid << ',' << trigger << ',' << int(c) << ',' << int(cg) << ','
              << (last ? std::to_string(last->unit) : "") << ','
              << (last ? std::to_string(last->evidence_ns) : "") << ','
              << (v.age_ns ? std::to_string(*v.age_ns) : "") << ',' << int(v.stale) << ',' << v.anomaly_only << ','
              << v.freshness_only << ',' << v.contact_aware << '\n';
    }

    Config m_cfg;
    Ptr<Socket> m_socket;
    std::unique_ptr<oh::HistGbModel> m_model;
    std::array<opssat_online::Calibration, 9> m_cal{};
    oh::UnitReassembler m_reasm;
    std::vector<oh::ChannelDisplay> m_display;
    uint64_t m_valid = 0, m_invalid = 0, m_dup = 0, m_late = 0, m_classified = 0, m_insufficient = 0;
    std::ofstream m_rx, m_dec, m_feat, m_rep;
};

int
main(int argc, char* argv[])
{
    std::string outputDir, source, bundle, contactPath, outages, beamSet = "all";
    uint64_t horizonMs = 0;
    uint32_t runSeed = 1, samplesPerFrame = 32, storeCapacity = 50000, txIntervalMs = 20;
    double tauSeconds = 1800, graceSeconds = 120, gatewayPhyErrorRate = 0, feederExtraLossDb = 0;
    bool packetTrace = false;
    std::string partialUnits = "withhold";
    CommandLine cmd;
    cmd.AddValue("outputDir", "New, nonexistent output directory", outputDir);
    cmd.AddValue("source", "Onboard replay CSV (no labels, no benchmark ids)", source);
    cmd.AddValue("bundle", "Exported HistGB bundle directory", bundle);
    cmd.AddValue("contactPlan", "Predeclared expected_contact.csv", contactPath);
    cmd.AddValue("horizonMs", "Simulation and monitoring horizon", horizonMs);
    cmd.AddValue("runSeed", "ns-3 RNG run number", runSeed);
    cmd.AddValue("samplesPerFrame", "Telemetry samples per frame (1..64)", samplesPerFrame);
    cmd.AddValue("storeCapacity", "Onboard frame storage", storeCapacity);
    cmd.AddValue("txIntervalMs", "Minimum interval between downlinked frames", txIntervalMs);
    cmd.AddValue("tauSeconds", "Evidence freshness limit", tauSeconds);
    cmd.AddValue("graceSeconds", "Contact-aware grace after each expected contact start", graceSeconds);
    cmd.AddValue("gatewayPhyErrorRate", "SNS3 gateway return-link constant PHY error probability",
                 gatewayPhyErrorRate);
    cmd.AddValue("feederExtraLossDb", "Additional orbiter feeder transmit loss (dB)", feederExtraLossDb);
    cmd.AddValue("txOutagesMs", "Spacecraft transmitter outages, e.g. 11500000-11900000", outages);
    cmd.AddValue("partialUnits", "'withhold' (log only) or 'display' partial-unit decisions", partialUnits);
    cmd.AddValue("beamSet", "'all' (72 beams, as earlier runs) or 'feeder' (beam 1 only)", beamSet);
    cmd.AddValue("packetTrace", "Verbose SNS3 packet trace (short debugging only)", packetTrace);
    cmd.Parse(argc, argv);
    if (outputDir.empty() || source.empty() || bundle.empty() || contactPath.empty() || horizonMs < 10000 ||
        runSeed == 0 || samplesPerFrame == 0 || samplesPerFrame > oh::kMaxSamplesPerFrame || storeCapacity == 0 ||
        txIntervalMs == 0 || !(tauSeconds > 0) || graceSeconds < 0 || gatewayPhyErrorRate < 0 ||
        gatewayPhyErrorRate > 1 || feederExtraLossDb < 0 || feederExtraLossDb > 40 ||
        (beamSet != "all" && beamSet != "feeder") || (partialUnits != "withhold" && partialUnits != "display") || std::filesystem::exists(outputDir))
    {
        std::cerr << "invalid arguments or output directory already exists\n";
        return 2;
    }
    const int64_t horizonNs = int64_t(horizonMs) * 1'000'000LL;
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(runSeed);
    auto plan = std::make_shared<oh::ContactPlan>(contactPath, horizonNs, int64_t(graceSeconds * 1e9));

    // ---- onboard replay (label-blind)
    std::vector<SourceSample> samples;
    {
        std::ifstream f(source);
        std::string line;
        std::getline(f, line);
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back();
        }
        if (line != "spacecraft,channel,cadence_s,unit,acquisition_ns,value")
        {
            std::cerr << "unexpected source schema\n";
            return 2;
        }
        while (std::getline(f, line))
        {
            if (!line.empty() && line.back() == '\r')
            {
                line.pop_back();
            }
            std::stringstream ss(line);
            std::string c[6];
            for (auto& x : c)
            {
                std::getline(ss, x, ',');
            }
            SourceSample s{uint32_t(std::stoul(c[0])),
                           uint8_t(std::stoul(c[1])),
                           uint8_t(std::stoul(c[2])),
                           uint32_t(std::stoul(c[3])),
                           std::stoll(c[4]),
                           std::stod(c[5]),
                           false,
                           0};
            if (s.channel > 8 || s.acquisition_ns < 1'000'000'000LL || s.acquisition_ns >= horizonNs ||
                (!samples.empty() && s.acquisition_ns < samples.back().acquisition_ns))
            {
                std::cerr << "invalid or non-chronological source row\n";
                return 2;
            }
            samples.push_back(s);
        }
    }
    // The onboard acquisition knows when a session (unit) ends: mark each unit's
    // last sample and its sample total.
    {
        std::map<uint32_t, std::size_t> lastIndex, count;
        for (std::size_t i = 0; i < samples.size(); ++i)
        {
            lastIndex[samples[i].unit] = i;
            ++count[samples[i].unit];
        }
        for (const auto& [u, i] : lastIndex)
        {
            samples[i].last_in_unit = true;
            samples[i].unit_total = uint16_t(count[u]);
        }
    }
    const std::size_t sourceRows = samples.size();

    std::filesystem::create_directories(outputDir);
    Config::SetDefault("ns3::SatConf::ForwardLinkRegenerationMode", EnumValue(SatEnums::REGENERATION_NETWORK));
    Config::SetDefault("ns3::SatConf::ReturnLinkRegenerationMode", EnumValue(SatEnums::REGENERATION_NETWORK));
    Config::SetDefault("ns3::SatSGP4MobilityModel::UpdatePositionEachRequest", BooleanValue(false));
    Config::SetDefault("ns3::SatSGP4MobilityModel::UpdatePositionPeriod", TimeValue(Seconds(1)));
    Config::SetDefault("ns3::SatGwMac::DisableSchedulingIfNoDeviceConnected", BooleanValue(true));
    Config::SetDefault("ns3::SatOrbiterMac::DisableSchedulingIfNoDeviceConnected", BooleanValue(true));
    Config::SetDefault("ns3::SatHelper::PacketTraceEnabled", BooleanValue(packetTrace));
    Config::SetDefault("ns3::SatEnvVariables::EnableSimulationOutputOverwrite", BooleanValue(true));
    if (gatewayPhyErrorRate > 0)
    {
        Config::SetDefault("ns3::SatGwHelper::RtnLinkErrorModel", EnumValue(SatPhyRxCarrierConf::EM_CONSTANT));
        Config::SetDefault("ns3::SatGwHelper::RtnLinkConstantErrorRate", DoubleValue(gatewayPhyErrorRate));
    }
    Ptr<SimulationHelper> sim = CreateObject<SimulationHelper>("opssat-histgb-ground-station");
    sim->SetOutputPath(outputDir);
    sim->SetSimulationTime(NanoSeconds(horizonNs));
    sim->SetGwUserCount(1);
    sim->SetUserCountPerUt(1);
    sim->SetUtCountPerBeam(1);
    std::set<uint32_t> beams;
    if (beamSet == "all")
    {
        for (uint32_t i = 1; i <= 72; ++i)
        {
            beams.insert(i);
        }
    }
    else
    {
        beams.insert(1);
    }
    sim->SetBeamSet(beams);
    sim->LoadScenario("constellation-leo-2-satellites");
    Ptr<SatHelper> sat = sim->CreateSatScenario(SatHelper::NONE);

    Ptr<Node> groundNode = Singleton<SatTopology>::Get()->GetGwUserNodes().Get(0);
    Ptr<Node> gw = Singleton<SatTopology>::Get()->GetGwNode(0);
    NodeContainer orbiters = Singleton<SatTopology>::Get()->GetOrbiterNodes();
    Mac48Address gwMac;
    bool gwFound = false;
    for (uint32_t k = 0; k < gw->GetNDevices() && !gwFound; ++k)
    {
        Ptr<SatNetDevice> d = DynamicCast<SatNetDevice>(gw->GetDevice(k));
        if (d)
        {
            gwMac = Mac48Address::ConvertFrom(d->GetAddress());
            gwFound = true;
        }
    }
    Ptr<SatOrbiterFeederMac> feeder;
    Ptr<Node> orbiter;
    Mac48Address satMac;
    uint32_t beam = 0, orbiterIndex = 0;
    for (uint32_t i = 0; i < orbiters.GetN() && !feeder && gwFound; ++i)
    {
        Ptr<SatOrbiterNetDevice> dev = DynamicCast<SatOrbiterNetDevice>(orbiters.Get(i)->GetDevice(0));
        if (!dev || !dev->GetGwConnected().count(gwMac))
        {
            continue;
        }
        for (const auto& [beamId, mac] : dev->GetFeederMac())
        {
            Ptr<SatOrbiterFeederMac> m = DynamicCast<SatOrbiterFeederMac>(mac);
            if (m)
            {
                feeder = m;
                orbiter = orbiters.Get(i);
                orbiterIndex = i;
                beam = beamId;
                satMac = dev->GetSatelliteFeederAddress(beamId);
                break;
            }
        }
    }
    if (!feeder)
    {
        std::cerr << "no orbiter feeder MAC connected to the gateway\n";
        return 3;
    }
    Ptr<SatOrbiterNetDevice> orbDev = DynamicCast<SatOrbiterNetDevice>(orbiter->GetDevice(0));
    Ptr<SatPhy> feederPhy = orbDev->GetFeederPhy(beam);
    feederPhy->SetTxOutputLossDb(feederPhy->GetTxOutputLossDb() + feederExtraLossDb);

    Ptr<HistGbGroundStation> station = CreateObject<HistGbGroundStation>();
    station->Configure({bundle, plan, int64_t(tauSeconds * 1e9), horizonNs, outputDir, partialUnits == "display"});
    groundNode->AddApplication(station);
    station->SetStartTime(Seconds(0.5));
    station->SetStopTime(NanoSeconds(horizonNs));

    OnboardTelemetrySource::Config sc;
    sc.mac = feeder;
    sc.satMac = satMac;
    sc.gwMac = gwMac;
    sc.beam = beam;
    sc.destination = sat->GetUserAddress(groundNode);
    sc.plan = plan;
    sc.samplesPerFrame = samplesPerFrame;
    sc.storeCapacity = storeCapacity;
    sc.txIntervalNs = int64_t(txIntervalMs) * 1'000'000LL;
    sc.horizonNs = horizonNs;
    sc.outages = ParseWindows(outages);
    sc.outputDir = outputDir;
    Ptr<OnboardTelemetrySource> onboard = CreateObject<OnboardTelemetrySource>();
    onboard->Configure(sc, std::move(samples));
    orbiter->AddApplication(onboard);
    onboard->SetStartTime(Seconds(1));
    onboard->SetStopTime(NanoSeconds(horizonNs));
    feeder->StartPeriodicTransmissions();

    {
        std::ofstream p(outputDir + "/run_parameters.csv");
        p << "run_seed,horizon_ms,samples_per_frame,store_capacity,tx_interval_ms,tau_s,grace_s,"
             "gateway_phy_error_rate,feeder_extra_loss_db,tx_outages_ms,beam_set,partial_units,source_rows,orbiter_index,"
             "orbiter_node,gateway_node,gateway_mac,feeder_beam,feeder_tx_output_loss_db\n";
        p << runSeed << ',' << horizonMs << ',' << samplesPerFrame << ',' << storeCapacity << ',' << txIntervalMs
          << ',' << tauSeconds << ',' << graceSeconds << ',' << gatewayPhyErrorRate << ',' << feederExtraLossDb
          << ",\"" << outages << "\"," << beamSet << ',' << partialUnits << ',' << sourceRows << ',' << orbiterIndex << ','
          << orbiter->GetId() << ',' << gw->GetId() << ',' << gwMac << ',' << beam << ','
          << feederPhy->GetTxOutputLossDb() << '\n';
    }
    const auto wall0 = std::chrono::steady_clock::now();
    sim->RunSimulation();
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    std::ofstream s(outputDir + "/run_summary.csv");
    s << "source_rows,samples_acquired,frames_formed,frames_store_overflow,frames_sent,frames_left_onboard,"
         "frames_valid_rx,frames_invalid_rx,frames_duplicate,frames_late,units_classified,units_insufficient,"
         "wall_seconds\n";
    s << sourceRows << ',' << onboard->SamplesAcquired() << ',' << onboard->FramesFormed() << ','
      << onboard->FramesOverflow() << ',' << onboard->FramesSent() << ',' << onboard->FramesRemaining() << ','
      << station->FramesValid() << ',' << station->FramesInvalid() << ',' << station->FramesDuplicate() << ','
      << station->FramesLate() << ',' << station->UnitsClassified() << ',' << station->UnitsInsufficient() << ','
      << wall << '\n';
    std::cout << "acquired=" << onboard->SamplesAcquired() << " frames formed=" << onboard->FramesFormed()
              << " sent=" << onboard->FramesSent() << " rx valid=" << station->FramesValid()
              << " units classified=" << station->UnitsClassified() << " wall=" << wall << " s\n";
    return 0;
}
