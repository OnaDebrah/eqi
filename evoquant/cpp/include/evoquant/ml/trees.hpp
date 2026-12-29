#pragma once
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace evoquant {
namespace ml {

// Inference-only tree ensemble: training happens in Python (evoquant.ml.trees)
// and the fitted structure is exported as flat arrays, exactly the
// representation that RegressionTree.to_arrays() produces. The split rule is
// `x[feature] < threshold`, matching the Python side, and a feature index of -1
// marks a leaf.
//
// The arrays are validated on construction: out-of-range child indices, a
// negative feature other than -1, or a tree with no nodes throw. A prediction
// walks at most `nodes_.size()` steps, so a malformed cycle cannot hang the
// caller.

struct TreeNode {
    int feature;
    double threshold;
    int left;
    int right;
    double value;
};

class Tree {
public:
    Tree(std::vector<TreeNode> nodes) : nodes_(std::move(nodes)) {
        if (nodes_.empty()) throw std::invalid_argument("tree must have a node");
        for (const auto& node : nodes_) {
            if (node.feature < -1)
                throw std::invalid_argument("feature must be -1 or non-negative");
            if (node.feature >= 0) {
                if (node.left < 0 || node.right < 0
                    || node.left >= static_cast<int>(nodes_.size())
                    || node.right >= static_cast<int>(nodes_.size()))
                    throw std::invalid_argument("child index out of range");
            }
        }
    }

    double predict(const double* x) const {
        int i = 0;
        for (std::size_t step = 0; step < nodes_.size(); ++step) {
            const auto& node = nodes_[static_cast<std::size_t>(i)];
            if (node.feature < 0) return node.value;
            i = (x[node.feature] < node.threshold) ? node.left : node.right;
        }
        throw std::runtime_error("tree is deeper than its node count");
    }

    double predict(const std::vector<double>& x) const {
        if (x.empty()) throw std::invalid_argument("empty feature vector");
        return predict(x.data());
    }

    std::size_t size() const { return nodes_.size(); }

private:
    std::vector<TreeNode> nodes_;
};

class Forest {
public:
    explicit Forest(std::vector<Tree> trees) : trees_(std::move(trees)) {
        if (trees_.empty()) throw std::invalid_argument("forest must have a tree");
    }

    double predict(const std::vector<double>& x) const {
        double total = 0.0;
        for (const auto& tree : trees_) total += tree.predict(x);
        return total / static_cast<double>(trees_.size());
    }

    double predict(const std::vector<double>& x, std::size_t n_trees) const {
        if (n_trees == 0 || n_trees > trees_.size())
            throw std::invalid_argument("n_trees out of range");
        double total = 0.0;
        for (std::size_t k = 0; k < n_trees; ++k) total += trees_[k].predict(x);
        return total / static_cast<double>(n_trees);
    }

    std::size_t size() const { return trees_.size(); }

private:
    std::vector<Tree> trees_;
};

}  // namespace ml
}  // namespace evoquant
