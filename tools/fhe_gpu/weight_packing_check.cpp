#include "weight_packing.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

// Independent dense-matvec oracle versus the exact public table ordering and
// rotation schedule consumed by ConvolutionTransform. No FHE/GPU dependency.
static double w(int row,int col){
  unsigned x=unsigned(row+1)*2654435761u ^ unsigned(col+3)*2246822519u;
  x^=x>>13;return (int(x%2001)-1000)/32768.0;
}
static std::vector<double> rotate(const std::vector<double>&v,int r){
  int n=v.size();std::vector<double> out(n);
  for(int i=0;i<n;++i)out[i]=v[(i+r+n)%n];return out;
}
static void addRotate(std::vector<double>&v,int r){
  auto t=rotate(v,r);for(size_t i=0;i<v.size();++i)v[i]+=t[i];
}
static void check(int inputs,int period,int rows,int broadcast,bool rectangular){
  const int slots=16384;
  WeightPacking p(period,rectangular?rows:period/broadcast,broadcast,
                  rectangular?rows:0,broadcast);
  std::vector<double> x(slots),out(slots,0.0);
  for(int m=0;m<slots;++m)x[m]=(m%period<inputs)?std::sin((m%period)*0.17):0;
  auto row=[&](int m){return rectangular?m:m/broadcast;};
  auto weight=[&](int r,int c){return r<rows?w(r,c):0;};
  for(int d=0;d<p.diagonals;++d){
    auto weights=packedWeightDiagonal(p,d,slots,inputs,row,weight);
    int rotation=p.rotation(d),baby=(d%p.baby)*p.columnStride;
    for(int m=0;m<slots;++m){int k=(m+rotation)%slots;
      out[m]+=weights[k]*x[(k+baby)%slots];}
  }
  if(rectangular)for(int r=rows;r<period;r*=2)addRotate(out,r);
  if(broadcast>1){
    for(int r=1;r<broadcast;r*=2)addRotate(out,r);
    for(int m=0;m<slots;++m)if(m%broadcast)out[m]=0;
    for(int r=1;r<broadcast;r*=2)addRotate(out,-r);
  }
  double error=0;
  // Sample boundaries and uneven rows on the large matrix; all small rows.
  for(int m=0;m<slots;++m){
    int r=rectangular?(m%rows):row(m);
    if(rectangular&&rows>256&&r%37&&r!=rows-1&&r!=0)continue;
    double expected=0;if(r<rows)for(int c=0;c<inputs;++c)expected+=w(r,c)*x[c];
    error=std::max(error,std::abs(out[m]-expected));
  }
  std::printf("inputs=%d period=%d rows=%d broadcast=%d rectangular=%d diagonals=%d max_error=%.3g\n",
              inputs,period,rows,broadcast,rectangular,p.diagonals,error);
  if(error>1e-10)throw std::runtime_error("packed projection differs from dense matvec");
}
static void checkLegacyTable(int inputs,int period){
  const int slots=16384;WeightPacking p(period,period);
  for(int tableIndex:{0,1,p.baby-1,p.baby,period/2,period-1}){
    auto values=packedWeightDiagonal(p,tableIndex,slots,inputs,[](int k){return k;},w);
    const int J=(p.giants-tableIndex/p.baby)%p.giants,it=tableIndex%p.baby;
    for(int m=0;m<slots;++m){
      int oldM=J==0?(m-period+slots)%slots:m;
      int oldRow=(oldM-J*p.baby+slots)%slots,oldCol=(oldM+it)%period;
      double oldValue=oldCol<inputs?w(oldRow,oldCol):0;
      if(values[m]!=oldValue)throw std::runtime_error("default-off table differs from legacy encoder");
    }
  }
}
int main(){
  checkLegacyTable(768,1024);checkLegacyTable(1536,2048);
  checkLegacyTable(4096,4096);checkLegacyTable(8192,8192);
  std::puts("PASS: default-off diagonal values exactly equal the legacy encoder");
  check(29,32,17,1,false);
  check(768,1024,256,64,false); // trained B/C layout
  check(768,1024,24,64,false);  // trained dt: explicitly zero high rows
  check(4096,4096,256,64,false);
  check(4096,4096,128,64,false);
  check(1536,2048,1024,1,true); // padded trained out-projection
  check(8192,8192,4096,1,true);
  std::puts("PASS: packed layouts match independent dense matrix-vector products");
}
