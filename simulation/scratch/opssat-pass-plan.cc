/*
 * Predeclared multi-pass contact plan for the OPS-SAT HistGB ground-station study.
 *
 * Geometry only: the elevation of the selected orbiter (the same orbiter, gateway
 * and feeder beam that the telemetry sender uses) is evaluated from its SGP4
 * model at every second of the horizon. The SGP4 epoch is advanced instead of
 * the simulator clock, so no MAC or PHY event has to be simulated; the result
 * is identical to sampling the orbiter position at simulation time t.
 * The receiver and the spacecraft read only the CSV written here.
 */
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/satellite-module.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>

using namespace ns3;

/**
 * Elevation of a satellite above the local horizon of a ground point.
 * @param ground ground mobility model
 * @param satellite satellite mobility model
 * @return elevation in degrees
 */
static double
Elevation(Ptr<SatMobilityModel> ground, Ptr<SatMobilityModel> satellite)
{
    const Vector g = ground->GetGeoPosition().ToVector();
    const Vector s = satellite->GetGeoPosition().ToVector();
    const Vector l = s - g;
    const double gn = std::sqrt(g.x * g.x + g.y * g.y + g.z * g.z);
    const double ln = std::sqrt(l.x * l.x + l.y * l.y + l.z * l.z);
    const double dot = l.x * g.x + l.y * g.y + l.z * g.z;
    if (gn <= 0 || ln <= 0)
    {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::asin(std::max(-1.0, std::min(1.0, dot / (gn * ln)))) * 180.0 / M_PI;
}

int
main(int argc, char* argv[])
{
    std::string outputDir;
    uint64_t horizonMs = 0;
    double minElevation = 1.0;
    int64_t orbitEpochOffsetSeconds = 0;
    bool writeTrack = false;
    uint32_t trackStepS = 10;
    CommandLine cmd;
    cmd.AddValue("outputDir", "New output directory", outputDir);
    cmd.AddValue("horizonMs", "Plan horizon in ms (multiple of 1000)", horizonMs);
    cmd.AddValue("minElevationDeg", "Elevation threshold for expected contact", minElevation);
    cmd.AddValue("orbitEpochOffsetSeconds", "Shift of the installed TLE epoch", orbitEpochOffsetSeconds);
    cmd.AddValue("writeTrack",
                 "Also write the orbiter ground track (ground_track.csv) and gateway position",
                 writeTrack);
    cmd.AddValue("trackStepS", "Sampling step of the ground track in s", trackStepS);
    cmd.Parse(argc, argv);
    if (outputDir.empty() || horizonMs < 1000 || horizonMs % 1000 != 0 || !std::isfinite(minElevation) ||
        minElevation < 0 || minElevation > 90 || trackStepS == 0 || std::filesystem::exists(outputDir))
    {
        std::cerr << "invalid arguments or output directory exists\n";
        return 2;
    }
    std::filesystem::create_directories(outputDir);
    Config::SetDefault("ns3::SatConf::ForwardLinkRegenerationMode",
                       EnumValue(SatEnums::REGENERATION_NETWORK));
    Config::SetDefault("ns3::SatConf::ReturnLinkRegenerationMode",
                       EnumValue(SatEnums::REGENERATION_NETWORK));
    Config::SetDefault("ns3::SatSGP4MobilityModel::UpdatePositionEachRequest", BooleanValue(true));
    Config::SetDefault("ns3::SatEnvVariables::EnableSimulationOutputOverwrite", BooleanValue(true));
    Ptr<SimulationHelper> sim = CreateObject<SimulationHelper>("opssat-pass-plan");
    sim->SetOutputPath(outputDir);
    sim->SetSimulationTime(Seconds(1));
    sim->SetGwUserCount(1);
    sim->SetUserCountPerUt(1);
    sim->SetUtCountPerBeam(1);
    std::set<uint32_t> beams;
    for (uint32_t i = 1; i <= 72; ++i)
    {
        beams.insert(i);
    }
    sim->SetBeamSet(beams);
    sim->LoadScenario("constellation-leo-2-satellites");
    sim->CreateSatScenario(SatHelper::NONE);
    Ptr<Node> gw = Singleton<SatTopology>::Get()->GetGwNode(0);
    Ptr<SatMobilityModel> gwMobility = gw->GetObject<SatMobilityModel>();
    NodeContainer sats = Singleton<SatTopology>::Get()->GetOrbiterNodes();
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
    // Same selection rule as the telemetry sender: first orbiter connected to
    // this gateway, first feeder MAC.
    Ptr<Node> chosen;
    uint32_t chosenIndex = 0;
    uint32_t chosenBeam = 0;
    for (uint32_t i = 0; i < sats.GetN() && !chosen && gwFound; ++i)
    {
        Ptr<SatOrbiterNetDevice> dev = DynamicCast<SatOrbiterNetDevice>(sats.Get(i)->GetDevice(0));
        if (!dev || !dev->GetGwConnected().count(gwMac))
        {
            continue;
        }
        for (const auto& [beamId, mac] : dev->GetFeederMac())
        {
            if (DynamicCast<SatOrbiterFeederMac>(mac))
            {
                chosen = sats.Get(i);
                chosenIndex = i;
                chosenBeam = beamId;
                break;
            }
        }
    }
    if (!gwMobility || !chosen)
    {
        std::cerr << "gateway or connected orbiter not found\n";
        return 3;
    }
    Ptr<SatSGP4MobilityModel> sgp4 = chosen->GetObject<SatSGP4MobilityModel>();
    Ptr<SatMobilityModel> satMobility = chosen->GetObject<SatMobilityModel>();
    if (!sgp4 || !satMobility)
    {
        std::cerr << "selected orbiter lacks SGP4 mobility\n";
        return 3;
    }
    const JulianDate base = sgp4->GetStartTime() + Seconds(orbitEpochOffsetSeconds);
    std::ofstream plan(outputDir + "/expected_contact.csv");
    std::ofstream elev(outputDir + "/elevation_1s.csv");
    plan << "start_ms,end_ms,expected\n";
    elev << "t_s,elevation_deg\n";
    // Optional geometry output for figures: orbiter geodetic position from the same SGP4 model.
    std::ofstream track;
    if (writeTrack)
    {
        track.open(outputDir + "/ground_track.csv");
        track << "t_s,latitude_deg,longitude_deg,altitude_m,elevation_deg\n";
        track.precision(10);
        const GeoCoordinate g = gwMobility->GetGeoPosition();
        std::ofstream gwPos(outputDir + "/gateway_position.csv");
        gwPos.precision(10);
        gwPos << "gateway_node_id,latitude_deg,longitude_deg,altitude_m\n";
        gwPos << gw->GetId() << ',' << g.GetLatitude() << ',' << g.GetLongitude() << ',' << g.GetAltitude()
              << '\n';
    }
    int last = -1;
    uint64_t start = 0;
    double emin = 90, emax = -90;
    const uint64_t steps = horizonMs / 1000;
    for (uint64_t t = 0; t < steps; ++t)
    {
        sgp4->SetStartTime(base + Seconds(double(t)));
        const double e = Elevation(gwMobility, satMobility);
        elev << t << ',' << e << '\n';
        if (writeTrack && t % trackStepS == 0)
        {
            const GeoCoordinate p = satMobility->GetGeoPosition();
            track << t << ',' << p.GetLatitude() << ',' << p.GetLongitude() << ',' << p.GetAltitude() << ','
                  << e << '\n';
        }
        if (std::isfinite(e))
        {
            emin = std::min(emin, e);
            emax = std::max(emax, e);
        }
        const int expected = std::isfinite(e) && e >= minElevation ? 1 : 0;
        if (last < 0)
        {
            last = expected;
        }
        else if (expected != last)
        {
            plan << start << ',' << t * 1000 << ',' << last << '\n';
            start = t * 1000;
            last = expected;
        }
    }
    plan << start << ',' << horizonMs << ',' << last << '\n';
    std::ofstream meta(outputDir + "/contact_plan_metadata.csv");
    meta << "criterion,min_elevation_deg,step_ms,horizon_ms,orbiter_index,orbiter_node_id,gateway_node_id,"
            "gateway_mac,selected_beam_id,observed_elevation_min_deg,observed_elevation_max_deg,"
            "orbit_epoch_offset_seconds\n";
    meta << "geometric_selected_orbiter_to_gateway_sgp4_epoch_scan," << minElevation << ",1000," << horizonMs
         << ',' << chosenIndex << ',' << chosen->GetId() << ',' << gw->GetId() << ',' << gwMac << ','
         << chosenBeam << ',' << emin << ',' << emax << ',' << orbitEpochOffsetSeconds << '\n';
    std::cout << "plan written: orbiter " << chosenIndex << " beam " << chosenBeam << " elevation [" << emin
              << ", " << emax << "]\n";
    return 0;
}
