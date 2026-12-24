// Parity of the C++ ground-station detector against the sealed Python model.
// (1) Model parity: C++ trees on the Python feature vectors (all 2,123 segments).
// (2) End-to-end parity: C++ features built from raw samples -> C++ trees.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -o test_histgb_parity test_histgb_parity.cpp
// Run:   ./test_histgb_parity <ns3_histgb dir> <output dir>
#include "../src/histgb_model.hpp"
#include "../../ns3_online/src/feature_builder.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {
std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream s(line);
    std::string c;
    while (std::getline(s, c, ',')) out.push_back(c);
    return out;
}
double json_number(const std::string& path, const std::string& key) {
    std::ifstream f(path);
    std::stringstream b;
    b << f.rdbuf();
    const std::string t = b.str();
    const auto k = t.find("\"" + key + "\"");
    if (k == std::string::npos) throw std::runtime_error("manifest key missing: " + key);
    return std::stod(t.substr(t.find(':', k) + 1));
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: test_histgb_parity <ns3_histgb dir> <output dir>\n";
        return 2;
    }
    const std::string dir = argv[1], out = argv[2];
    const std::string man = dir + "/bundle/manifest.json";
    opssat_histgb::HistGbModel model(dir + "/bundle/histgb_trees.csv", json_number(man, "baseline_raw"),
                                     json_number(man, "theta"));
    const auto cal = opssat_online::load_calibration(dir + "/bundle/channel_calibration.csv");

    struct Ref {
        std::string split;
        int channel = 0, label = 0, decision = 0;
        double raw = 0, p = 0;
        std::array<float, 110> x{};
    };
    std::map<std::string, Ref> ref;
    std::vector<std::string> order;
    {
        std::ifstream f(dir + "/golden/reference_scores.csv");
        std::string line;
        std::getline(f, line);
        while (std::getline(f, line)) {
            auto c = split(line);
            if (c.size() != 117) throw std::runtime_error("bad reference row");
            Ref r;
            r.split = c[1];
            for (unsigned k = 0; k < 9; ++k)
                if (c[2] == opssat_online::kChannels[k]) r.channel = int(k);
            r.label = std::stoi(c[3]);
            r.raw = std::stod(c[4]);
            r.p = std::stod(c[5]);
            r.decision = std::stoi(c[6]);
            for (unsigned i = 0; i < 110; ++i) r.x[i] = std::stof(c[7 + i]);
            ref[c[0]] = r;
            order.push_back(c[0]);
        }
    }
    std::map<std::string, std::vector<opssat_online::Sample>> samples;
    std::map<std::string, int> cadence;
    {
        std::ifstream f(dir + "/golden/segment_samples.csv");
        std::string line;
        std::getline(f, line);
        std::map<std::string, std::uint64_t> seq;
        while (std::getline(f, line)) {
            auto c = split(line);
            opssat_online::Sample s{1, static_cast<std::uint8_t>(std::stoi(c[1])),
                                    static_cast<std::uint8_t>(std::stoi(c[2])), ++seq[c[0]],
                                    std::stoll(c[3]), std::stod(c[4])};
            samples[c[0]].push_back(s);
        }
    }
    std::ofstream rows(out + "/cpp_parity_per_segment.csv");
    rows << "segment_id,split,label,py_raw,py_decision,cpp_raw_on_py_features,cpp_decision_on_py_features,"
            "cpp_raw_end_to_end,cpp_decision_end_to_end,n_feature_cells_differing,differing_features,"
            "comparisons\n";
    double max_model_diff = 0, max_e2e_diff = 0;
    unsigned model_dec_diff = 0, e2e_dec_diff = 0, seg_feature_diff = 0, n = 0;
    unsigned test_tp = 0, test_fp = 0, test_fn = 0, e2e_tp = 0, e2e_fp = 0, e2e_fn = 0;
    unsigned long long comparisons = 0;
    std::map<std::string, unsigned> feature_cells;
    for (const auto& id : order) {
        const auto& r = ref.at(id);
        const auto a = model.score(opssat_histgb::HistGbModel::prepare(r.x));
        const auto x = opssat_online::build_features(samples.at(id), cal[r.channel]);
        const auto b = model.score(opssat_histgb::HistGbModel::prepare(x));
        unsigned ndiff = 0;
        std::string which;
        for (unsigned i = 0; i < 101; ++i) {
            const double u = r.x[i], v = x[i];
            if (std::fabs(u - v) > 1e-4 * std::max(1.0, std::fabs(u))) {
                ++ndiff;
                which += (which.empty() ? "" : ";") + std::to_string(i);
                ++feature_cells[std::to_string(i)];
            }
        }
        max_model_diff = std::max(max_model_diff, std::fabs(a.raw - r.raw));
        max_e2e_diff = std::max(max_e2e_diff, std::fabs(b.raw - r.raw));
        model_dec_diff += int(a.anomalous) != r.decision;
        e2e_dec_diff += int(b.anomalous) != r.decision;
        seg_feature_diff += ndiff > 0;
        comparisons += b.comparisons;
        ++n;
        if (r.split == "test") {
            test_tp += r.decision && r.label;
            test_fp += r.decision && !r.label;
            test_fn += !r.decision && r.label;
            e2e_tp += b.anomalous && r.label;
            e2e_fp += b.anomalous && !r.label;
            e2e_fn += !b.anomalous && r.label;
        }
        rows << id << ',' << r.split << ',' << r.label << ',' << std::setprecision(17) << r.raw << ','
             << r.decision << ',' << a.raw << ',' << int(a.anomalous) << ',' << b.raw << ',' << int(b.anomalous)
             << ',' << ndiff << ',' << which << ',' << b.comparisons << '\n';
    }
    auto f1 = [](unsigned tp, unsigned fp, unsigned fn) { return 2.0 * tp / (2.0 * tp + fp + fn); };
    std::ofstream js(out + "/cpp_parity_summary.json");
    js << std::setprecision(12) << "{\n  \"segments\": " << n << ",\n  \"trees\": " << model.n_trees()
       << ",\n  \"model_parity_max_abs_raw_diff\": " << max_model_diff
       << ",\n  \"model_parity_decision_disagreements\": " << model_dec_diff
       << ",\n  \"end_to_end_max_abs_raw_diff\": " << max_e2e_diff
       << ",\n  \"end_to_end_decision_disagreements\": " << e2e_dec_diff
       << ",\n  \"segments_with_feature_difference\": " << seg_feature_diff
       << ",\n  \"official_test_f1_python\": " << f1(test_tp, test_fp, test_fn)
       << ",\n  \"official_test_f1_cpp_end_to_end\": " << f1(e2e_tp, e2e_fp, e2e_fn)
       << ",\n  \"mean_comparisons_per_segment\": " << double(comparisons) / n << ",\n  \"feature_cells\": {";
    bool first = true;
    for (const auto& [k, v] : feature_cells) {
        js << (first ? "" : ", ") << '"' << k << "\": " << v;
        first = false;
    }
    js << "}\n}\n";
    std::cout << "model parity: max|raw diff|=" << max_model_diff << " decisions differ=" << model_dec_diff
              << "\nend-to-end: max|raw diff|=" << max_e2e_diff << " decisions differ=" << e2e_dec_diff
              << " segments with feature diff=" << seg_feature_diff << "\ntest F1 python="
              << f1(test_tp, test_fp, test_fn) << " cpp e2e=" << f1(e2e_tp, e2e_fp, e2e_fn)
              << "\nmean comparisons/segment=" << double(comparisons) / n << '\n';
    return model_dec_diff == 0 ? 0 : 1;
}
