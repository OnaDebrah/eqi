#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace evoquant {
namespace execution {

// Transaction-cost primitives: a pluggable power-law cost model, Perold's
// implementation shortfall decomposition and a closed-form capacity estimate.
// Header-only; one definition of each constant so the Python and C++ paths
// cannot drift.

struct PowerLawCost {
    double c_bp;   // size-independent cost, basis points (half-spread + fees)
    double eta;    // impact coefficient
    double delta;  // impact exponent in [0, 1]; 0.5 is the square-root law

    PowerLawCost(double c_bp_, double eta_, double delta_ = 0.5)
        : c_bp(c_bp_), eta(eta_), delta(delta_) {
        if (c_bp < 0.0) throw std::invalid_argument("c_bp must be non-negative");
        if (eta < 0.0) throw std::invalid_argument("eta must be non-negative");
        if (delta < 0.0 || delta > 1.0)
            throw std::invalid_argument("delta must lie in [0, 1]");
    }

    double cost_bp(double participation, double sigma_bp) const {
        if (participation < 0.0 || sigma_bp < 0.0)
            throw std::invalid_argument(
                "participation and sigma_bp must be non-negative");
        if (eta == 0.0 || participation == 0.0) return c_bp;
        return c_bp + eta * sigma_bp * std::pow(participation, delta);
    }

    double cost_currency(double quantity, double price, double adv_shares,
                         double sigma_bp) const {
        if (quantity < 0.0 || price <= 0.0 || adv_shares <= 0.0)
            throw std::invalid_argument("quantity >= 0, price > 0, adv > 0");
        return cost_bp(quantity / adv_shares, sigma_bp) * 1e-4 * quantity * price;
    }

    double annual_cost_bp(double capital, double turnover, double rebalances,
                          double days_per_trade, double adv_currency,
                          double sigma_bp) const {
        if (capital < 0.0 || turnover < 0.0 || rebalances <= 0.0 ||
            days_per_trade <= 0.0 || adv_currency <= 0.0)
            throw std::invalid_argument("invalid annual-cost arguments");
        const double participation =
            capital * turnover / (rebalances * days_per_trade * adv_currency);
        return turnover * cost_bp(participation, sigma_bp);
    }
};

struct Fill {
    double price;
    double quantity;
};

// Perold's implementation shortfall. Costs are positive for the investor.
class Shortfall {
public:
    Shortfall(std::string side_, double decision_price_, double arrival_price_,
              double final_price_, double target_quantity_,
              std::vector<Fill> fills_ = {}, double fees_ = 0.0)
        : side(std::move(side_)), decision_price(decision_price_),
          arrival_price(arrival_price_), final_price(final_price_),
          target_quantity(target_quantity_), fills(std::move(fills_)), fees(fees_) {
        if (side != "buy" && side != "sell")
            throw std::invalid_argument("side must be buy or sell");
        if (decision_price <= 0.0 || arrival_price <= 0.0 || final_price <= 0.0)
            throw std::invalid_argument("prices must be positive");
        if (target_quantity <= 0.0)
            throw std::invalid_argument("target_quantity must be positive");
        for (const auto& f : fills)
            if (f.price <= 0.0 || f.quantity <= 0.0)
                throw std::invalid_argument("fill price and quantity positive");
    }

    double sign() const { return side == "buy" ? 1.0 : -1.0; }

    double executed() const {
        double q = 0.0;
        for (const auto& f : fills) q += f.quantity;
        return q;
    }

    double unfilled() const { return target_quantity - executed(); }

    double average_price() const {
        if (fills.empty()) throw std::invalid_argument("no fills");
        double notional = 0.0;
        for (const auto& f : fills) notional += f.price * f.quantity;
        return notional / executed();
    }

    double delay_cost() const {
        return sign() * target_quantity * (arrival_price - decision_price);
    }

    double execution_cost() const {
        double c = 0.0;
        for (const auto& f : fills) c += f.quantity * (f.price - arrival_price);
        return sign() * c;
    }

    double opportunity_cost() const {
        return sign() * unfilled() * (final_price - arrival_price);
    }

    double fixed_cost() const { return fees; }

    double total() const {
        double traded = 0.0;
        for (const auto& f : fills)
            traded += f.quantity * (f.price - decision_price);
        return sign() * (traded + unfilled() * (final_price - decision_price)) +
               fees;
    }

    double reconcile() const {
        return total() - (delay_cost() + execution_cost() + opportunity_cost() +
                          fixed_cost());
    }

    double total_bp() const {
        return total() / (1e-4 * target_quantity * decision_price);
    }

    std::string side;
    double decision_price;
    double arrival_price;
    double final_price;
    double target_quantity;
    std::vector<Fill> fills;
    double fees;
};

inline double participation_for_aum(double capital, double turnover,
                                    double rebalances, double days_per_trade,
                                    double adv_currency) {
    if (capital < 0.0 || turnover < 0.0 || rebalances <= 0.0 ||
        days_per_trade <= 0.0 || adv_currency <= 0.0)
        throw std::invalid_argument("invalid participation arguments");
    return capital * turnover / (rebalances * days_per_trade * adv_currency);
}

struct CapacityResult {
    double capacity;
    double participation;
    std::string binding;  // "alpha", "participation_cap" or "none"
};

inline CapacityResult capacity_aum(const PowerLawCost& model, double alpha_gross_bp,
                                   double turnover, double rebalances,
                                   double days_per_trade, double adv_currency,
                                   double sigma_bp,
                                   double participation_cap = 1.0) {
    if (turnover <= 0.0) throw std::invalid_argument("turnover must be positive");
    if (!(participation_cap > 0.0 && participation_cap <= 1.0))
        throw std::invalid_argument("participation_cap must lie in (0, 1]");
    const double scale = rebalances * days_per_trade * adv_currency / turnover;
    const double cost_at_cap = turnover * model.cost_bp(participation_cap, sigma_bp);
    if (alpha_gross_bp <= turnover * model.c_bp)
        return {0.0, 0.0, "alpha"};
    if (model.eta == 0.0 || model.delta == 0.0) {
        if (cost_at_cap < alpha_gross_bp)
            return {participation_cap * scale, participation_cap,
                    "participation_cap"};
        return {0.0, 0.0, "alpha"};
    }
    const double excess = alpha_gross_bp / turnover - model.c_bp;
    const double p_star = std::pow(excess / (model.eta * sigma_bp),
                                   1.0 / model.delta);
    if (p_star >= participation_cap)
        return {participation_cap * scale, participation_cap,
                "participation_cap"};
    return {p_star * scale, p_star, "alpha"};
}

}  // namespace execution
}  // namespace evoquant
