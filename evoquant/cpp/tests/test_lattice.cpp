#include "evoquant/statistics/lattice.hpp"
#include <iostream>
int main(){
 using evoquant::lattice_price;
 double u=1.2,r=std::log(1.05),delta=20/(100*(u-1/u));
 double exact=delta*100-delta*100/u/1.05;
 if(std::abs(lattice_price(100,100,std::log(u),1,r,0,1)-exact)>1e-11)return 1;
 for(bool tri:{false,true}){
  double c=lattice_price(100,100,.2,1,.05,0,256,false,false,tri);
  double p=lattice_price(100,100,.2,1,.05,0,256,true,false,tri);
  if(std::abs(c-p-100+100*std::exp(-.05))>1e-9)return 2;
  if(std::abs(c-lattice_price(100,100,.2,1,.05,0,256,false,true,tri))>1e-10)return 3;
  if(lattice_price(100,100,.2,1,.05,0,256,true,true,tri)<p)return 4;
 }
 if(std::abs(lattice_price(100,100,.2,1,.05,0,64,false,false,true)-
             lattice_price(100,100,.2,1,.05,0,128))>1e-10)return 5;
 if(lattice_price(90,100,0,1,.05,0,64,true,true)!=10)return 6;
 try{lattice_price(100,100,.01,1,.2,0,1);return 7;}catch(const std::invalid_argument&){}
 std::cout<<"lattice fixtures pass\n";
}
