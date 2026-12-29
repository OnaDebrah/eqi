#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace evoquant::order_flow {

struct Config {
    std::size_t replications{300};
    std::size_t steps{40000};
    double dt{0.001};
    double decision_interval{0.010};
    double hold_time{0.020};
    double baseline{30.0};
    double excitation{75.0};
    double decay{150.0};
    double impact_per_event{0.001};
    double sigma{0.001};
    double full_spread{0.0001};
    double fee_per_side{0.00001};
    double impact_coefficient{0.00002};
    std::array<double, 3> latencies{0.0, 0.005, 0.020};
    std::array<double, 3> depths{1.0, 5.0, 20.0};
};

struct Result {
    std::size_t replication{};
    double latency_ms{};
    double depth{};
    std::size_t trades{};
    double gross_pnl{};
    double net_pnl{};
    double forecast_mse{};
    double zero_forecast_mse{};
    double directional_accuracy{};
    std::size_t directional_count{};
};

inline double expected_signed_count(double lambda_buy, double lambda_sell,
                                    double latency, double horizon,
                                    double excitation, double decay) {
    const double kappa = decay - excitation;
    if (!(kappa > 0.0)) throw std::invalid_argument("unstable Hawkes kernel");
    return (lambda_buy - lambda_sell) * std::exp(-kappa * latency)
           * (-std::expm1(-kappa * horizon)) / kappa;
}

inline std::vector<Result> simulate(const Config& cfg, const std::string& output) {
    if (cfg.steps == 0 || cfg.dt <= 0.0 || cfg.baseline <= 0.0 ||
        cfg.excitation < 0.0 || cfg.decay <= cfg.excitation)
        throw std::invalid_argument("invalid or unstable Hawkes configuration");
    const std::size_t hold_steps = static_cast<std::size_t>(std::llround(cfg.hold_time / cfg.dt));
    const std::size_t decision_steps = static_cast<std::size_t>(std::llround(cfg.decision_interval / cfg.dt));
    const double root_dt = std::sqrt(cfg.dt);
    const double decay_factor = std::exp(-cfg.decay * cfg.dt);
    const std::size_t max_delay = static_cast<std::size_t>(std::llround(
        *std::max_element(cfg.latencies.begin(), cfg.latencies.end()) / cfg.dt));

    std::ofstream out(output);
    if (!out) throw std::runtime_error("cannot open output file: " + output);
    out << "rep,latency_ms,depth,trades,gross_pnl,net_pnl,forecast_mse,zero_forecast_mse,directional_accuracy,directional_count\n";
    out << std::setprecision(12);
    std::vector<Result> results;
    results.reserve(cfg.replications * cfg.latencies.size() * cfg.depths.size());

    for (std::size_t rep = 0; rep < cfg.replications; ++rep) {
        std::mt19937_64 rng(410000ULL + rep);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        std::normal_distribution<double> normal(0.0, 1.0);
        std::vector<double> lambda_buy(cfg.steps), lambda_sell(cfg.steps), mid(cfg.steps + 1);
        std::vector<int> signed_events(cfg.steps);
        double x_buy = 0.0, x_sell = 0.0;
        mid[0] = 100.0;
        for (std::size_t t = 0; t < cfg.steps; ++t) {
            const double lb = cfg.baseline + x_buy;
            const double ls = cfg.baseline + x_sell;
            lambda_buy[t] = lb;
            lambda_sell[t] = ls;
            const bool buy = uniform(rng) < -std::expm1(-lb * cfg.dt);
            const bool sell = uniform(rng) < -std::expm1(-ls * cfg.dt);
            const int signed_count = static_cast<int>(buy) - static_cast<int>(sell);
            signed_events[t] = signed_count;
            mid[t + 1] = mid[t] + cfg.impact_per_event * signed_count
                         + cfg.sigma * root_dt * normal(rng);
            x_buy = decay_factor * x_buy + (buy ? cfg.excitation : 0.0);
            x_sell = decay_factor * x_sell + (sell ? cfg.excitation : 0.0);
        }
        std::vector<int> prefix(cfg.steps + 1, 0);
        for (std::size_t t = 0; t < cfg.steps; ++t)
            prefix[t + 1] = prefix[t] + signed_events[t];

        for (const double latency : cfg.latencies) {
            const std::size_t delay_steps = static_cast<std::size_t>(std::llround(latency / cfg.dt));
            for (const double depth : cfg.depths) {
                Result row;
                row.replication = rep;
                row.latency_ms = latency * 1000.0;
                row.depth = depth;
                const double cost = cfg.full_spread + 2.0 * cfg.fee_per_side
                                  + 2.0 * cfg.impact_coefficient / depth;
                double squared_error = 0.0, zero_error = 0.0;
                std::size_t correct = 0;
                std::size_t accuracy_count = 0;
                std::size_t active_until = 0;
                const std::size_t last_decision = cfg.steps - hold_steps - delay_steps;
                for (std::size_t t = 0; t < last_decision; t += decision_steps) {
                    const double forecast_count = expected_signed_count(
                        lambda_buy[t], lambda_sell[t], latency, cfg.hold_time,
                        cfg.excitation, cfg.decay);
                    const std::size_t start = t + delay_steps;
                    const std::size_t end = start + hold_steps;
                    const int realized_count = prefix[end] - prefix[start];
                    const double err = forecast_count - static_cast<double>(realized_count);
                    squared_error += err * err;
                    zero_error += static_cast<double>(realized_count * realized_count);
                    if (realized_count != 0) {
                        ++accuracy_count;
                        if ((forecast_count > 0.0 && realized_count > 0) ||
                            (forecast_count < 0.0 && realized_count < 0)) ++correct;
                    }
                    if (t < active_until) continue;
                    const double expected_move = cfg.impact_per_event * forecast_count;
                    if (std::abs(expected_move) <= cost) continue;
                    const int side = expected_move > 0.0 ? 1 : -1;
                    const double gross = static_cast<double>(side) * (mid[end] - mid[start]);
                    row.gross_pnl += gross;
                    row.net_pnl += gross - cost;
                    ++row.trades;
                    active_until = end;
                }
                const std::size_t decisions = (last_decision + decision_steps - 1) / decision_steps;
                row.forecast_mse = decisions ? squared_error / static_cast<double>(decisions) : 0.0;
                row.zero_forecast_mse = decisions ? zero_error / static_cast<double>(decisions) : 0.0;
                row.directional_count = accuracy_count;
                row.directional_accuracy = accuracy_count
                    ? static_cast<double>(correct) / static_cast<double>(accuracy_count) : 0.0;
                if (!std::isfinite(row.net_pnl) || row.trades > decisions || depth < 1.0)
                    throw std::runtime_error("simulation invariant failed");
                out << row.replication << ',' << row.latency_ms << ',' << row.depth << ','
                    << row.trades << ',' << row.gross_pnl << ',' << row.net_pnl << ','
                    << row.forecast_mse << ',' << row.zero_forecast_mse << ','
                    << row.directional_accuracy << ',' << row.directional_count << '\n';
                results.push_back(row);
            }
        }
    }
    return results;
}

} // namespace evoquant::order_flow
