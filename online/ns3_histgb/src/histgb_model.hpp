#pragma once
// Native evaluator for the sealed HistGB detector (300 trees, 101 inputs).
// Reproduces scikit-learn 1.5 HistGradientBoostingClassifier prediction:
//   go left iff x <= threshold (NaN -> missing_go_to_left),
//   raw = baseline + sum of leaf values (shrinkage already applied),
//   p = 1 / (1 + exp(-raw)).
// Inputs are rounded to float32 first, exactly as during training.
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace opssat_histgb {

/** One node of one regression tree. */
struct TreeNode {
    bool leaf = false;          ///< leaf flag
    std::uint32_t feature = 0;  ///< input column for a split
    double threshold = 0;       ///< numerical threshold for a split
    bool missing_left = false;  ///< NaN routing for a split
    std::uint32_t left = 0;     ///< left child index
    std::uint32_t right = 0;    ///< right child index
    double value = 0;           ///< leaf value (raw-score contribution)
};

/** Result of one evaluation. */
struct Score {
    double raw = 0;               ///< log-odds
    double probability = 0;       ///< anomaly probability
    bool anomalous = false;       ///< probability >= theta
    std::uint64_t comparisons = 0;///< split comparisons executed
};

/** Frozen HistGB model loaded from the exported bundle. */
class HistGbModel {
  public:
    static constexpr std::size_t kInputs = 101;  ///< columns 0..100 of the 110-feature vector

    /**
     * Load trees from bundle/histgb_trees.csv.
     * @param path CSV path.
     * @param baseline baseline raw prediction (manifest.json).
     * @param theta decision threshold (manifest.json).
     */
    HistGbModel(const std::string& path, double baseline, double theta)
        : baseline_(baseline), theta_(theta) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("histgb trees missing: " + path);
        std::string line;
        std::getline(f, line);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line != "tree,node,is_leaf,feature,threshold,missing_go_to_left,left,right,value")
            throw std::runtime_error("histgb tree schema mismatch");
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::stringstream s(line);
            std::string c[9];
            for (auto& x : c)
                if (!std::getline(s, x, ',')) throw std::runtime_error("bad tree row");
            const auto tree = std::stoul(c[0]), node = std::stoul(c[1]);
            if (tree == trees_.size()) trees_.emplace_back();
            if (tree + 1 != trees_.size() || node != trees_.back().size())
                throw std::runtime_error("tree rows out of order");
            TreeNode n;
            n.leaf = c[2] == "1";
            n.feature = std::stoul(c[3]);
            n.threshold = std::stod(c[4]);
            n.missing_left = c[5] == "1";
            n.left = std::stoul(c[6]);
            n.right = std::stoul(c[7]);
            n.value = std::stod(c[8]);
            if (!n.leaf && n.feature >= kInputs) throw std::runtime_error("feature index out of range");
            trees_.back().push_back(n);
        }
        if (trees_.empty()) throw std::runtime_error("no trees");
        for (const auto& t : trees_)
            for (const auto& n : t)
                if (!n.leaf && (n.left >= t.size() || n.right >= t.size()))
                    throw std::runtime_error("child index out of range");
    }

    /** @return number of trees. */
    std::size_t n_trees() const { return trees_.size(); }

    /** @return decision threshold. */
    double theta() const { return theta_; }

    /**
     * Apply the training-time input transform to the 110-feature vector:
     * float32, non-finite -> 0, clip [-1e9, 1e9], keep columns 0..100, clip [-1e7, 1e7].
     * @param x110 feature vector in the frozen 110-feature order.
     * @return 101 model inputs.
     */
    static std::array<double, kInputs> prepare(const std::array<float, 110>& x110) {
        std::array<double, kInputs> out{};
        for (std::size_t i = 0; i < kInputs; ++i) {
            float v = x110[i];
            if (!std::isfinite(v)) v = 0.0f;
            v = std::fmin(std::fmax(v, -1e9f), 1e9f);
            double d = static_cast<double>(v);
            out[i] = std::fmin(std::fmax(d, -1e7), 1e7);
        }
        return out;
    }

    /**
     * Score prepared inputs.
     * @param x 101 inputs from prepare().
     * @return raw score, probability, decision and comparison count.
     */
    Score score(const std::array<double, kInputs>& x) const {
        Score r;
        double sum = baseline_;  // same accumulation order as scikit-learn
        for (const auto& t : trees_) {
            std::uint32_t k = 0;
            while (!t[k].leaf) {
                const auto& n = t[k];
                const double v = x[n.feature];
                ++r.comparisons;
                k = std::isnan(v) ? (n.missing_left ? n.left : n.right) : (v <= n.threshold ? n.left : n.right);
            }
            sum += t[k].value;
        }
        r.raw = sum;
        r.probability = 1.0 / (1.0 + std::exp(-r.raw));
        r.anomalous = r.probability >= theta_;
        return r;
    }

  private:
    std::vector<std::vector<TreeNode>> trees_;  ///< node arrays per tree
    double baseline_;                           ///< baseline raw prediction
    double theta_;                              ///< decision threshold
};

}  // namespace opssat_histgb
