#include "plaintext_value_cache.hpp"
#include <cassert>
#include <cstdio>
#include <stdexcept>

struct CollidingHash {
  uint64_t operator()(uint32_t,const std::vector<double>&)const{return 0;}
};
int main(){
  PlaintextValueCache<int,CollidingHash> cache;
  int count=0;auto encode=[&](){return ++count;};
  assert(cache.get(14,{1,2},encode)==1);
  assert(cache.get(14,{1,2},encode)==1);
  assert(cache.get(15,{1,2},encode)==2); // identical mask, different level
  assert(cache.get(14,{1,3},encode)==3); // same position/level, different values
  assert(cache.get(14,{1},encode)==4);   // hash collision and length mismatch
  assert(cache.get(14,{0.0},encode)==5);
  assert(cache.get(14,{-0.0},encode)==6); // exact bits, including signed zero
  assert(cache.get(15,{1,2},encode)==2);
  try{cache.get(1,{9},[]()->int{throw std::runtime_error("encoder failure");});assert(false);}
  catch(const std::runtime_error&){}
  assert(cache.get(1,{9},encode)==7); // failed encode never poisons the cache
  assert(cache.hits==2&&cache.misses==7);
  cache.clear();assert(cache.get(14,{1,2},encode)==8);
  std::puts("PASS: exact values/levels, forced collisions, encode failure, layer eviction");
}
