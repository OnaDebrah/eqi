// Event-driven engine for C45-ENGINE-01. It shares no code with vectorized.py.
// Usage: engine fixture.csv open|close capped|uncapped
#include "account.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <queue>
#include <sstream>
#include <tuple>
#include <vector>

enum class Kind { Open, Close, Signal, SessionEnd };

struct Event {
    std::string session;
    Kind kind;
    std::size_t instrument;
    double price = 0.0;
    long long volume = 0;
    long long target = 0;
    bool operator>(const Event& o) const {
        return std::tie(session, kind, instrument) > std::tie(o.session, o.kind, o.instrument);
    }
};

struct Order { int side; long long remaining; long long requested; };

class Engine {
public:
    Engine(bool same_close, bool capped) : same_close_(same_close), capped_(capped) {}

    void on(const Event& e) {
        switch (e.kind) {
        case Kind::Open:
            volume_[e.instrument] = e.volume;
            if (working_[e.instrument]) match(e.instrument, e.price);
            break;
        case Kind::Close:
            close_[e.instrument] = e.price;
            // An order lives for one session: cancel what the open left unfilled.
            working_[e.instrument].reset();
            break;
        case Kind::Signal: {
            const long long gap = e.target - account_.position[e.instrument];
            if (gap == 0) break;
            const long long size = std::llabs(gap);
            working_[e.instrument] = Order{gap > 0 ? 1 : -1, size, size};
            if (same_close_) {
                match(e.instrument, close_[e.instrument]);
                working_[e.instrument].reset();
            }
            break;
        }
        case Kind::SessionEnd:
            std::printf("M,%d,%.17g,%lld,%lld,%.17g\n", session_, account_.cash,
                        account_.position[0], account_.position[1], account_.equity(close_));
            ++session_;
            break;
        }
    }

private:
    void match(std::size_t i, double reference) {
        Order& order = *working_[i];
        long long quantity = order.remaining;
        if (capped_) quantity = std::min(quantity, volume_[i] / 10);
        if (quantity == 0) return;
        const double price = reference + (order.side > 0 ? 0.02 : -0.02);
        account_.apply({"fill-" + std::to_string(++fills_), i, order.side, quantity, price, 1.0});
        if (account_.cash < 0.0) throw std::runtime_error("cash would be negative");
        order.remaining -= quantity;
        std::printf("F,%d,%zu,%lld,%lld,%.17g,%.17g,%lld,%lld\n", session_, i,
                    order.side * order.requested, order.side * quantity, price, account_.cash,
                    account_.position[0], account_.position[1]);
    }

    bool same_close_, capped_;
    Account account_{100000.0, {}, {}};
    std::array<std::optional<Order>, 2> working_{};
    std::array<long long, 2> volume_{};
    std::array<double, 2> close_{};
    int session_ = 0;
    long long fills_ = 0;
};

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("usage: engine fixture open|close capped|uncapped");
    const std::string timing = argv[2], capacity = argv[3];
    if ((timing != "open" && timing != "close") || (capacity != "capped" && capacity != "uncapped"))
        throw std::invalid_argument("unknown mode");
    std::ifstream file(argv[1]);
    if (!file) throw std::runtime_error("cannot read fixture");
    std::priority_queue<Event, std::vector<Event>, std::greater<>> queue;
    std::map<std::string, std::size_t> ids{{"ALFA", 0}, {"BETA", 1}};
    std::map<std::string, int> sessions;
    std::string line;
    std::getline(file, line);
    while (std::getline(file, line)) {
        std::stringstream row(line);
        std::string session, name, open, close, volume, target;
        std::getline(row, session, ','); std::getline(row, name, ',');
        std::getline(row, open, ','); std::getline(row, close, ',');
        std::getline(row, volume, ','); std::getline(row, target, ',');
        const std::size_t i = ids.at(name);
        queue.push({session, Kind::Open, i, std::stod(open), std::stoll(volume), 0});
        queue.push({session, Kind::Close, i, std::stod(close), 0, 0});
        if (!target.empty()) queue.push({session, Kind::Signal, i, 0.0, 0, std::stoll(target)});
        if (++sessions[session] == 1) queue.push({session, Kind::SessionEnd, 0});
    }
    Engine engine(timing == "close", capacity == "capped");
    for (; !queue.empty(); queue.pop()) engine.on(queue.top());
} catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
}
