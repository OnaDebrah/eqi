#include "evoquant/order_flow/hawkes_simulator.hpp"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: simulate_order_flow OUTPUT.csv\n";
        return 2;
    }
    try {
        evoquant::order_flow::Config config;
        const auto rows = evoquant::order_flow::simulate(config, argv[1]);
        if (rows.size() != config.replications * config.latencies.size() * config.depths.size())
            return 3;
        std::cout << "wrote " << rows.size() << " path-condition rows\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
