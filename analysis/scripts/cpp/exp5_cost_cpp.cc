// Experiment 5, C++ part: cost per segment of the ground-station implementation (one thread, one segment at a time).
// Uses the ORIGINAL headers of the online phase; training segments only; reported separately from the Python results.
//   g++ -std=c++17 -O2 -o exp5_cost_cpp exp5_cost_cpp.cc
//   ./exp5_cost_cpp <online/ns3_histgb> <output.csv> <repeats>
#include "../../../online/ns3_histgb/src/histgb_model.hpp"
#include "../../../online/ns3_online/src/feature_builder.hpp"
#include <chrono>
#include <iostream>
#include <map>
#include <random>
using Clock = std::chrono::steady_clock;
struct Seg { int decision = 0; int channel = 0; std::vector<opssat_online::Sample> s; };
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const std::string dir = argv[1];
    std::ifstream mf(dir + "/bundle/manifest.json");
    std::stringstream b; b << mf.rdbuf();
    const std::string t = b.str();
    auto num = [&](const std::string& k) { return std::stod(t.substr(t.find(':', t.find("\"" + k + "\"")) + 1)); };
    const opssat_histgb::HistGbModel model(dir + "/bundle/histgb_trees.csv", num("baseline_raw"), num("theta"));
    const auto cal = opssat_online::load_calibration(dir + "/bundle/channel_calibration.csv");
    std::map<std::string, Seg> m;
    std::string line, c;
    std::ifstream r(dir + "/golden/reference_scores.csv");
    std::getline(r, line);
    while (std::getline(r, line)) {
        std::stringstream s(line); std::vector<std::string> f;
        for (int i = 0; i < 7 && std::getline(s, c, ','); ++i) f.push_back(c);
        if (f[1] == "train") m[f[0]].decision = std::stoi(f[6]);
    }
    std::ifstream g(dir + "/golden/segment_samples.csv");
    std::getline(g, line);
    std::uint64_t q = 0;
    while (std::getline(g, line)) {
        std::stringstream s(line); std::vector<std::string> f;
        while (std::getline(s, c, ',')) f.push_back(c);
        auto it = m.find(f[0]);
        if (it == m.end()) continue;
        it->second.channel = std::stoi(f[1]);
        it->second.s.push_back({1, std::uint8_t(std::stoi(f[1])), std::uint8_t(std::stoi(f[2])), ++q, std::stoll(f[3]), std::stod(f[4])});
    }
    std::vector<const Seg*> v;
    for (auto& [k, x] : m) v.push_back(&x);
    std::mt19937 rng(0);
    std::ofstream o(argv[2]);
    o << "repeat,samples,features_us,trees_us,e2e_us\n";
    unsigned differ = 0;
    for (int rep = -1; rep < std::stoi(argv[3]); ++rep) {  // rep -1 is the warm-up pass over all segments
        std::shuffle(v.begin(), v.end(), rng);
        for (auto* x : v) {
            const auto a = Clock::now();
            const auto in = opssat_histgb::HistGbModel::prepare(opssat_online::build_features(x->s, cal[x->channel]));
            const auto e = Clock::now();
            const auto y = model.score(in);
            const auto z = Clock::now();
            differ += int(y.anomalous) != x->decision;
            auto us = [](auto d) { return std::chrono::duration<double, std::micro>(d).count(); };
            if (rep >= 0) o << rep << ',' << x->s.size() << ',' << us(e - a) << ',' << us(z - e) << ',' << us(z - a) << '\n';
        }
    }
    std::cout << "segments " << v.size() << ", decisions differing from Python " << differ << "\n";
}
