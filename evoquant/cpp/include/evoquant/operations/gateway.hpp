#pragma once
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_set>

namespace evoquant {
namespace operations {

// The pretrade check and the idempotency guard that must run on the sending
// path. The Python reference implementation in evoquant.operations.core is the
// specification; this header is the part that has to complete inside the
// latency budget between the decision and the send.
//
// The check is a pure function of the order, the current position and the
// reference price, so it can be tested exhaustively.

enum class Verdict { Ok, Duplicate, Notional, Position, Collar, Halted };

struct Limits {
    double max_notional = 1e18;
    double max_position = 1e18;
    double collar = 0.10;
    bool halted = false;
};

struct Order {
    std::string client_id;
    long long symbol_id = 0;
    int side = 1;              // +1 buy, -1 sell
    double quantity = 0.0;
    double limit_price = 0.0;  // 0 means market
};

class Gateway {
public:
    explicit Gateway(Limits limits) : limits_(std::move(limits)) {}

    // Returns the rejection reason, or Verdict::Ok if the order may be sent.
    // A repeated client_id is a no-op (`Verdict::Duplicate`), which is what
    // makes a retry after a timeout safe.
    Verdict check(const Order& o, double reference, double position) {
        if (seen_.count(o.client_id)) return Verdict::Duplicate;
        if (limits_.halted) return Verdict::Halted;
        if (o.quantity * reference > limits_.max_notional) return Verdict::Notional;
        const double after = position + o.side * o.quantity;
        if (std::abs(after) > limits_.max_position) return Verdict::Position;
        if (o.limit_price > 0.0 && reference > 0.0) {
            const double dev = std::abs(o.limit_price / reference - 1.0);
            if (dev > limits_.collar) return Verdict::Collar;
        }
        seen_.insert(o.client_id);
        return Verdict::Ok;
    }

    void set_halted(bool h) { limits_.halted = h; }
    std::size_t applied() const { return seen_.size(); }

private:
    Limits limits_;
    std::unordered_set<std::string> seen_;
};

}  // namespace operations
}  // namespace evoquant
