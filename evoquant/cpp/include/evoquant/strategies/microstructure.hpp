#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <tuple>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

namespace evoquant {
// Price-time priority limit order book with integer-tick prices (header-only).

class OrderBook {
public:
    using Level = std::vector<std::pair<int, std::size_t>>;  // size, id

    std::size_t add(const std::string& side, int price, int size) {
        if ((side != "bid" && side != "ask") || price <= 0 || size <= 0)
            throw std::invalid_argument("add: side, positive price and size");
        const std::size_t id = next_id_++;
        auto* book = (side == "bid") ? &bids_ : &asks_;
        (*book)[price].push_back({size, id});
        live_[id] = std::make_tuple(side, price, size);
        return id;
    }

    void cancel(std::size_t id) {
        auto it = live_.find(id);
        if (it == live_.end()) throw std::invalid_argument("cancel: unknown order");
        const std::string side = std::get<0>(it->second);
        const int price = std::get<1>(it->second);
        auto* book = (side == "bid") ? &bids_ : &asks_;
        auto level = book->find(price);
        if (level != book->end()) {
            auto& entries = level->second;
            entries.erase(std::remove_if(entries.begin(), entries.end(),
                                         [id](const auto& e) { return e.second == id; }),
                          entries.end());
            if (entries.empty()) book->erase(level);
        }
        live_.erase(it);
    }

    bool has_bid() const { return !bids_.empty(); }
    bool has_ask() const { return !asks_.empty(); }
    int best_bid() const {
        if (bids_.empty()) throw std::invalid_argument("empty bid side");
        return bids_.rbegin()->first;
    }
    int best_ask() const {
        if (asks_.empty()) throw std::invalid_argument("empty ask side");
        return asks_.begin()->first;
    }
    double mid() const { return 0.5 * (best_bid() + best_ask()); }
    double spread() const { return static_cast<double>(best_ask() - best_bid()); }

    std::pair<int, int> depth(int levels = 1) const {
        int bid_depth = 0, ask_depth = 0;
        int count = 0;
        for (auto it = bids_.rbegin(); it != bids_.rend() && count < levels; ++it, ++count)
            for (const auto& e : it->second) bid_depth += e.first;
        count = 0;
        for (auto it = asks_.begin(); it != asks_.end() && count < levels; ++it, ++count)
            for (const auto& e : it->second) ask_depth += e.first;
        return {bid_depth, ask_depth};
    }

    double obi(int levels = 1) const {
        const auto [bid_depth, ask_depth] = depth(levels);
        const int total = bid_depth + ask_depth;
        return total == 0 ? 0.0 : static_cast<double>(bid_depth - ask_depth) / total;
    }

    std::vector<std::pair<int, int>> market(const std::string& side, int size) {
        if ((side != "buy" && side != "sell") || size <= 0)
            throw std::invalid_argument("market: side and positive size");
        std::vector<std::pair<int, int>> fills;
        const bool buy = side == "buy";
        auto* book = buy ? &asks_ : &bids_;
        int remaining = size;
        while (remaining > 0) {
            if (book->empty()) throw std::invalid_argument("market: insufficient depth");
            auto it = buy ? book->begin() : std::prev(book->end());
            const int price = it->first;
            auto& entries = it->second;
            while (remaining > 0 && !entries.empty()) {
                auto& entry = entries.front();
                const int take = std::min(entry.first, remaining);
                entry.first -= take;
                remaining -= take;
                fills.push_back({price, take});
                if (entry.first == 0) {
                    live_.erase(entry.second);
                    entries.erase(entries.begin());
                }
            }
            if (entries.empty()) book->erase(it);
        }
        return fills;
    }

private:
    std::map<int, Level> bids_;
    std::map<int, Level> asks_;
    std::size_t next_id_ = 1;
    std::map<std::size_t, std::tuple<std::string, int, int>> live_;
};
}  // namespace evoquant
