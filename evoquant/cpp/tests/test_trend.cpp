#include "evoquant/strategies/trend.hpp"
#include <cassert>
int main(){using evoquant::breakout_stream; using evoquant::regression_signal; using evoquant::vol_target_weights; assert((breakout_stream({100,103,101,104,104,99,105},3)==std::vector<int>{0,0,0,1,1,0,1})); assert((breakout_stream({1,1,1},1)==std::vector<int>{0,0,0}));
 const std::vector<double> px{100,101,102,101,103,104,103,105,106,107};
 const auto reg=regression_signal(px,5);
 for(std::size_t i=0;i<4;++i) assert(!std::isfinite(reg[i]));
 for(std::size_t i=4;i<reg.size();++i) assert(reg[i]==1.0);
 const auto w=vol_target_weights({1,-1,std::nan(""),1},{.2,.1,.2,.001},.10,3.);
 assert(std::abs(w[0]-.5)<1e-15 && std::abs(w[1]+1)<1e-15 && w[2]==0. && w[3]==3.);
 bool threw=false; try{regression_signal(px,2);}catch(const std::invalid_argument&){threw=true;} assert(threw);
}

