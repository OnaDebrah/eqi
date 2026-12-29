#include "evoquant/ml/trees.hpp"

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {
bool near(double a, double b, double tol = 1e-12) {
    return std::abs(a - b) <= tol * std::max(1.0, std::abs(b));
}
}  // namespace

int main() {
    using namespace evoquant::ml;

    // Fixture exported from Python: a depth-2 tree on two features, fitted to
    // the target y = 2 if x0 > 0.5 else -1, plus 0.5*x1.
    const std::vector<TreeNode> nodes{
        {0, 0.537590, 1, 4, 0.275456},
        {1, 0.252912, 2, 3, -0.886333},
        {-1, 0.0, -1, -1, -1.410387},
        {-1, 0.0, -1, -1, -0.373924},
        {1, -0.067035, 5, 6, 1.970526},
        {-1, 0.0, -1, -1, 1.487263},
        {-1, 0.0, -1, -1, 2.453789},
    };
    const Tree tree(nodes);
    assert(tree.size() == 7);
    assert(near(tree.predict(std::vector<double>{0.7, 0.0}), 2.453789));
    assert(near(tree.predict(std::vector<double>{0.6, 1.5}), 2.453789,
                1e-6));
    assert(near(tree.predict(std::vector<double>{0.2, -1.0}), -1.410387));
    // Each branch of the tree is reachable, and the rule is strict: a probe
    // below the root threshold goes left, one above goes right.
    assert(near(tree.predict(std::vector<double>{0.5, 0.0}), -1.410387,
                1e-6));
    assert(near(tree.predict(std::vector<double>{0.6, 0.0}), 2.453789,
                1e-6));
    assert(near(tree.predict(std::vector<double>{0.6, -0.5}), 1.487263,
                1e-6));

    // A forest averages its trees; the prefix overload averages the first k.
    const Tree flat({{-1, 0.0, -1, -1, 1.0}});
    const Tree up({{-1, 0.0, -1, -1, 3.0}});
    const Forest forest(std::vector<Tree>{flat, up});
    assert(near(forest.predict(std::vector<double>{0.0}), 2.0));
    assert(near(forest.predict(std::vector<double>{0.0}, 1), 1.0));
    assert(near(forest.predict(std::vector<double>{0.0}, 2), 2.0));

    // --- failure behaviour ------------------------------------------------- //
    bool threw = false;
    try { Tree bad({}); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { Tree bad({{0, 1.0, 9, 9, 0.0}}); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { Tree bad({{-2, 0.0, -1, -1, 0.0}}); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { tree.predict(std::vector<double>{}); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { Forest bad(std::vector<Tree>{}); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { forest.predict(std::vector<double>{0.0}, 0); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    return 0;
}
