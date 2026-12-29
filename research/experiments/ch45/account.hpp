// The account transition printed in Chapter 45.
#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_set>

struct Fill {
    std::string event_id;
    std::size_t instrument;
    int side;                 // +1 buy, -1 sell
    long long quantity;       // positive units
    double price;
    double fee;
};

struct Account {
    double cash;
    std::array<long long, 2> position{};
    std::unordered_set<std::string> seen;

    void apply(const Fill& f) {
        if (seen.contains(f.event_id))
            throw std::invalid_argument("duplicate event id");
        if (f.instrument >= position.size() ||
            (f.side != 1 && f.side != -1) || f.quantity <= 0 ||
            !std::isfinite(f.price) || f.price <= 0.0 ||
            !std::isfinite(f.fee) || f.fee < 0.0)
            throw std::invalid_argument("invalid fill");
        const auto signed_qty = f.side * f.quantity;
        const double next_cash = cash -
            static_cast<double>(signed_qty) * f.price - f.fee;
        const auto next_position = position[f.instrument] + signed_qty;
        // Commit only after all calculations and validation succeed.
        cash = next_cash;
        position[f.instrument] = next_position;
        seen.insert(f.event_id);
    }

    double equity(const std::array<double, 2>& marks) const {
        for (double p : marks)
            if (!std::isfinite(p) || p <= 0.0)
                throw std::invalid_argument("invalid mark");
        return cash + static_cast<double>(position[0]) * marks[0]
                    + static_cast<double>(position[1]) * marks[1];
    }
};
