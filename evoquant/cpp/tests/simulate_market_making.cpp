#include "evoquant/market_making/simulator.hpp"
#include <cassert>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
using namespace evoquant::market_making;
int main(int argc,char**argv){
 if(argc!=2)throw std::runtime_error("usage: simulate_market_making output.csv");
 std::ofstream out(argv[1]);if(!out)throw std::runtime_error("cannot create output");
 out<<"rep,alpha,policy,seed,fills_bid,fills_ask,max_abs_inventory,terminal_inventory,gross_pnl,net_pnl,spread_capture,fees,terminal_cost,inventory_q2_time,max_drawdown,ledger_error\n"<<std::setprecision(17);
 for(int rep=0;rep<300;++rep){auto path=make_path(400000+rep,1000);
  for(double alpha:{0.,.001,.002})for(int policy=0;policy<2;++policy){std::vector<Point> history;auto r=simulate(path,alpha,policy==1,800000+rep*10+policy,rep==0&&alpha==.001?&history:nullptr);
   assert(r.max_abs_inventory<=3);assert(r.ledger_error<1e-10);assert(std::abs(r.net_pnl-(r.gross_pnl-r.fees-r.terminal_cost))<1e-12);assert(std::isfinite(r.net_pnl));
   out<<rep<<','<<alpha<<','<<(policy?"inventory_aware":"fixed")<<','<<800000+rep*10+policy<<','<<r.fills_bid<<','<<r.fills_ask<<','<<r.max_abs_inventory<<','<<r.terminal_inventory<<','<<r.gross_pnl<<','<<r.net_pnl<<','<<r.spread_capture<<','<<r.fees<<','<<r.terminal_cost<<','<<r.inventory_q2_time<<','<<r.max_drawdown<<','<<r.ledger_error<<'\n';
   if(!history.empty()){std::ofstream h("research/experiments/ch40/example_path.csv");h<<"policy,t,mid,inventory,cash,marked_net\n"<<std::setprecision(17);for(int j=0;j<2;++j){simulate(path,.001,j==1,800000+rep*10+j,&history);for(auto&p:history)h<<(j?"inventory_aware":"fixed")<<','<<p.t<<','<<p.mid<<','<<p.inventory<<','<<p.cash<<','<<p.marked_net<<'\n';}}
  }
 }
}
