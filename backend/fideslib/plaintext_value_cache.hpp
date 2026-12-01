#pragma once

#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

struct PlaintextValueHash {
  uint64_t operator()(uint32_t level,const std::vector<double>& values) const {
    uint64_t hash=14695981039346656037ull ^ level;
    for(double value:values){uint64_t bits;std::memcpy(&bits,&value,sizeof bits);
      hash=(hash^bits)*1099511628211ull;}
    return hash;
  }
};

// One cache per context/layer, used by its calling thread. Hashes only select
// a bucket: level, length and every value bit must match before reuse. This
// handles multiple CKKS levels and avoids positional aliasing between tokens.
template<class Plaintext,class Hash=PlaintextValueHash>
class PlaintextValueCache {
  struct Entry {uint32_t level;std::vector<double> values;Plaintext plaintext;};
  std::unordered_map<uint64_t,std::vector<Entry>> buckets;
public:
  uint64_t hits=0,misses=0;
  template<class Factory>
  Plaintext get(uint32_t level,const std::vector<double>& values,Factory encode){
    auto&bucket=buckets[Hash{}(level,values)];
    for(const auto&entry:bucket){
      if(entry.level==level&&entry.values.size()==values.size()&&
         (values.empty()||std::memcmp(entry.values.data(),values.data(),values.size()*sizeof(double))==0)){
        ++hits;return entry.plaintext;
      }
    }
    auto plaintext=encode();
    bucket.push_back({level,values,plaintext});++misses;return plaintext;
  }
  void clear(){buckets.clear();}
};
