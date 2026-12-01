#pragma once

#include <vector>

// Public-weight layouts for the existing ConvolutionTransform kernel. A table
// entry in giant group j is rotated by (giants-j)*baby*columnStride. Generate
// coefficients for that actual rotation, including the nonzero group-0 wrap.
// This matters when a rectangular transform uses fewer diagonals than inputs.
struct WeightPacking {
  int period, diagonals, columnStride, rowPeriod, broadcast;
  int baby=1, giants=1;
  WeightPacking(int p,int d,int stride=1,int rows=0,int lanes=1)
      :period(p),diagonals(d),columnStride(stride),rowPeriod(rows),broadcast(lanes){
    while(baby*baby<diagonals)baby<<=1;
    giants=(diagonals+baby-1)/baby;
  }
  int rotation(int tableIndex) const {
    return (giants-tableIndex/baby)*baby*columnStride;
  }
};

template<class Row,class Weight>
std::vector<double> packedWeightDiagonal(const WeightPacking& p,int tableIndex,
    int slots,int inputs,Row row,Weight weight){
  std::vector<double> values(slots,0.0);
  const int rotation=p.rotation(tableIndex),babyIndex=tableIndex%p.baby;
  for(int m=0;m<slots;++m){
    int output=(m-rotation)%slots;if(output<0)output+=slots;
    if(p.rowPeriod)output%=p.rowPeriod;
    const int column=(m+babyIndex*p.columnStride)%p.period;
    if(column<inputs)values[m]=weight(row(output),column);
  }
  return values;
}
