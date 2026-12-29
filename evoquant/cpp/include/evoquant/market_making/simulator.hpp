#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>
namespace evoquant::market_making {
struct Event {double z;int flow;};
struct Result {int fills_bid=0,fills_ask=0,max_abs_inventory=0,terminal_inventory=0;double gross_pnl=0,net_pnl=0,spread_capture=0,fees=0,terminal_cost=0,inventory_q2_time=0,max_drawdown=0,ledger_error=0;};
struct Point {int t;double mid;int inventory;double cash;double marked_net;};
inline std::vector<Event> make_path(std::uint64_t seed,int n){
 std::mt19937_64 rng(seed);std::normal_distribution<double> normal(0.,1.);std::uniform_int_distribution<int> sign(0,1);std::vector<Event>x;x.reserve(n);
 for(int i=0;i<n;++i)x.push_back({normal(rng),sign(rng)?1:-1});return x;
}
inline Result simulate(const std::vector<Event>& path,double alpha,bool inventory_aware,std::uint64_t fill_seed,std::vector<Point>* history=nullptr){
 constexpr double s0=100.,dt=.001,T=1.,sigma=.10,gamma=2.,k=10.,A=40.,fee=.0002,terminal_half_spread=.01,cap=3.;
 if(path.empty()||!std::isfinite(alpha)||alpha<0.)throw std::invalid_argument("invalid market path or impact");
 std::mt19937_64 rng(fill_seed);std::uniform_real_distribution<double> uniform(0.,1.);double mid=s0,cash=0.,spread=0.,fees=0.;int q=0,maxq=0;double peak=300.,mdd=0.,q2time=0.,ledger=0.;Result out;
 if(history)history->clear();
 const double c=std::log1p(gamma/k)/gamma;
 for(std::size_t t=0;t<path.size();++t){
  const double tau=T-static_cast<double>(t)*dt;
  const double inventory_skew=inventory_aware?static_cast<double>(q)*gamma*sigma*sigma*tau:0.;
  const double base=c+.5*gamma*sigma*sigma*tau;
  const double db=base+inventory_skew,da=base-inventory_skew;
  const double prior_equity=cash+static_cast<double>(q)*mid;
  const double old_mid=mid;
  bool fill=false;double execution_fee=0.,capture=0.;
  if(path[t].flow<0&&q<cap){const double prob=-std::expm1(-A*std::exp(-k*db)*dt);if(uniform(rng)<prob){capture=db;execution_fee=fee;cash-=mid-db+fee;++q;++out.fills_bid;fill=true;}}
  else if(path[t].flow>0&&q>-cap){const double prob=-std::expm1(-A*std::exp(-k*da)*dt);if(uniform(rng)<prob){capture=da;execution_fee=fee;cash+=mid+da-fee;--q;++out.fills_ask;fill=true;}}
  if(fill){spread+=capture;fees+=execution_fee;}
  const double after_fill=cash+static_cast<double>(q)*old_mid;
  ledger=std::max(ledger,std::abs((after_fill-prior_equity)-(capture-execution_fee)));
  mid+=sigma*std::sqrt(dt)*path[t].z+alpha*static_cast<double>(path[t].flow);
  const double marked=cash+static_cast<double>(q)*mid;
  ledger=std::max(ledger,std::abs((marked-after_fill)-static_cast<double>(q)*(mid-old_mid)));
  const double equity=300.+marked;peak=std::max(peak,equity);if(peak>0.)mdd=std::max(mdd,(peak-equity)/peak);
  maxq=std::max(maxq,std::abs(q));q2time+=static_cast<double>(q*q)*dt;
  if(history)history->push_back({static_cast<int>(t),mid,q,cash,marked});
 }
 const double gross=cash+static_cast<double>(q)*mid+fees;const double close=terminal_half_spread*std::abs(q)+fee*std::abs(q);
 out.terminal_inventory=q;out.max_abs_inventory=maxq;out.gross_pnl=gross;out.spread_capture=spread;out.fees=fees;out.terminal_cost=close;out.net_pnl=gross-fees-close;out.inventory_q2_time=q2time;out.max_drawdown=mdd;out.ledger_error=ledger;return out;
}
}
