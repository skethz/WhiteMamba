//
// Created by carlosad on 25/03/24.
//

#include "CudaUtils.cuh"
#include <cassert>
#include <cstdlib>
#include <list>
#include <string>

#include "nvtx3/nvtx3.hpp"
#include <iostream>

// #include "driver_types.h"
#include "CKKS/Context.cuh"
#define DISABLE_STREAMS false

#include <cuda_runtime.h>

namespace FIDESlib {

extern std::vector<cudaDeviceProp> GPUprop;

struct my_domain {
	static constexpr char const* name{ "FIDESlib" };
};

nvtx3::domain const& D = nvtx3::domain::get<my_domain>();

std::map<std::string, std::pair<std::unique_ptr<nvtx3::unique_range_in<my_domain>>, int>> lifetimes_map;

void CudaNvtxStart(const std::string msg, NVTX_CATEGORIES cat, int val) {

	if (cat == FUNCTION) {
		using namespace nvtx3;
		int size = msg.size();
		const event_attributes attr{ msg,
			rgb{ (uint8_t)(255 - 101 * msg[size / 6]), (uint8_t)(255 - 101 * msg[size * 3 / 6]), (uint8_t)(255 - 101 * msg[size * 5 / 6]) },
			payload{ val },
			category{ static_cast<unsigned int>(cat) } };

		nvtxDomainRangePushEx_impl_init_v3(D, reinterpret_cast<const nvtxEventAttributes_t*>(&attr));
		// nvtxRangePushEx(reinterpret_cast<const nvtxEventAttributes_t*>(&attr));
	} else if (cat == LIFETIME) {

		using namespace nvtx3;
		int size	  = msg.size();
		auto& [r, i]  = lifetimes_map[msg];
		std::string m = std::to_string(i + 1) + std::string(" x ") + msg;
		const event_attributes attr{ m,
			rgb{ (uint8_t)(255 - 101 * msg[size / 6]), (uint8_t)(255 - 101 * msg[size * 3 / 6]), (uint8_t)(255 - 101 * msg[size * 5 / 6]) },
			payload{ i + 1 },
			category{ static_cast<unsigned int>(cat) } };
		i = i + 1;
		if (!r) {
			r = std::make_unique<unique_range_in<my_domain>>(attr);
		} else {
			*r = unique_range_in<my_domain>(attr);
		}
	}
	// nvtxRangePushA(msg.c_str());
}

void CudaNvtxStop(const std::string msg, NVTX_CATEGORIES cat) {
	if (cat == FUNCTION) {
		nvtxDomainRangePop(D);
	} else if (cat == LIFETIME) {
		using namespace nvtx3;
		int size = msg.size();

		auto& [r, i]  = lifetimes_map[msg];
		std::string m = std::to_string(i - 1) + std::string(" x ") + msg;
		const event_attributes attr{ m,
			rgb{ (uint8_t)(255 - 101 * msg[size / 6]), (uint8_t)(255 - 101 * msg[size * 3 / 6]), (uint8_t)(255 - 101 * msg[size * 5 / 6]) },
			payload{ i - 1 },
			category{ static_cast<unsigned int>(cat) } };

		i = i - 1;
		if (i <= 0) {
			if (r) {
				r.reset();
			}
		} else {
			*r = unique_range_in<my_domain>(attr);
		}

		// nvtxRangePushEx(reinterpret_cast<const nvtxEventAttributes_t*>(&attr));
	}
}

int getNumDevices() {
	int d;
	cudaGetDeviceCount(&d);
	return d;
};

void CudaHostSync() {
	cudaDeviceSynchronize();
}

template <bool capture> void run_in_graph(cudaGraphExec_t& exec, Stream& s, std::function<void()> run) {
	cudaGraph_t graph;
	if constexpr (capture) {
		cudaStreamBeginCapture(s.ptr(), cudaStreamCaptureModeRelaxed);
		CudaCheckErrorModNoSync;
	}
	run();
	if constexpr (capture) {
		cudaStreamEndCapture(s.ptr(), &graph);
		if (!exec) {
			cudaGraphInstantiateWithFlags(&exec, graph, cudaGraphInstantiateFlagUseNodePriority);
			// cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);
			CudaCheckErrorModNoSync;
		} else {
			if (cudaGraphExecUpdate(exec, graph, NULL) != cudaSuccess) {
				CudaCheckErrorModNoSync;
				// only instantiate a new graph if update fails
				cudaGraphExecDestroy(exec);
				cudaGraphInstantiateWithFlags(&exec, graph, cudaGraphInstantiateFlagUseNodePriority);
				// cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);
				CudaCheckErrorModNoSync;
			}
		}
		cudaGraphDestroy(graph);
		cudaGraphLaunch(exec, s.ptr());
	}
}

template void run_in_graph<false>(cudaGraphExec_t& exec, Stream& s, std::function<void()> run);

template void run_in_graph<true>(cudaGraphExec_t& exec, Stream& s, std::function<void()> run);

/*
	void Stream::wait(const Event &ev) const {
		cudaStreamWaitEvent(ptr, ev.ptr());
	}
*/
void Stream::capture_begin() {
	CudaCheckErrorMod;
	std::cout << "Hello capture" << std::endl;
	cudaStreamCaptureStatus cap;
	cudaStreamIsCapturing(ptr(), &cap);

	CudaCheckErrorMod;
	if (cap == cudaStreamCaptureStatusNone) {
		std::cout << "None" << std::endl;
		cudaStreamBeginCapture(ptr(), cudaStreamCaptureModeGlobal);
	} else if (cap == cudaStreamCaptureStatusActive) {
		std::cout << "Fail: activo" << std::endl;
	} else if (cap == cudaStreamCaptureStatusInvalidated) {
		std::cout << "Fail: invalidado" << std::endl;
	} else {
		std::cout << "Fail" << std::endl;
	}
	CudaCheckErrorMod;
}

void Stream::capture_end() {
	cudaGraph_t graph;
	cudaStreamEndCapture(ptr(), &graph);
	CudaCheckErrorMod;
	cudaGraphExec_t graphExec;
	cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0);
	CudaCheckErrorMod;
	cudaGraphDestroy(graph);
	CudaCheckErrorMod;
	cudaGraphLaunch(graphExec, 0);
	cudaGraphExecDestroy(graphExec);

	cudaStreamSynchronize(0);
}

void Stream::record(bool external) {
	if (ptr_ == 0)
		return;
	CudaCheckErrorModNoSync;
#if !DISABLE_STREAMS
	// cudaEventDestroy(ev);
	// cudaEventCreate(&ev, cudaEventDisableTiming);
	assert(ptr_ != nullptr);
	assert(ev != nullptr);
	cudaEventRecordWithFlags(ev, ptr_, external ? cudaEventRecordExternal : cudaEventRecordDefault);
	updated = true;
#endif
}

void Stream::wait_recorded(const Stream& s) {
	if (ptr_ == 0 || s.ptr_ == 0 || ptr_ == s.ptr_)
		return;
#if !DISABLE_STREAMS
	assert(s.updated);
	cudaStreamWaitEvent(ptr_, s.ev);
	this->updated = false;
#endif
}

void Stream::wait(Stream& s, bool external) {

#if !DISABLE_STREAMS
	// CudaCheckErrorModNoSync;
	if (ptr_ == 0 || s.ptr_ == 0 || ptr_ == s.ptr_) {
		updated = false;
		return;
	}
	assert(ptr_ != nullptr);
	assert(s.ptr_ != nullptr);
	assert(ev != nullptr);
	if (!s.updated) {
		assert(!external); // Has to be recorded in the origin graph
		CudaCheckErrorModNoSync;
		cudaEventRecordWithFlags(s.ev, s.ptr_, cudaEventRecordDefault);
		s.updated = true;
		CudaCheckErrorModNoSync;
	}
	CudaCheckErrorModNoSync;
	cudaStreamWaitEvent(ptr_, s.ev, external ? cudaEventWaitExternal : cudaEventWaitDefault);
	this->updated = false;
#endif
	CudaCheckErrorModNoSync;
}

void Stream::wait(cudaStream_t s) {

#if !DISABLE_STREAMS
	// CudaCheckErrorModNoSync;
	if (s == 0 || ptr_ == 0)
		return;
	assert(ptr_ != nullptr);
	assert(ev != nullptr);
	CudaCheckErrorModNoSync;
	cudaEventRecordWithFlags(ev, s, cudaEventRecordDefault);
	updated = false;
	CudaCheckErrorModNoSync;

	CudaCheckErrorModNoSync;
	cudaStreamWaitEvent(ptr_, ev, cudaEventWaitDefault);
#endif
	CudaCheckErrorModNoSync;
}

int low	 = -1;
int high = -1;

constexpr int POOL_SIZE = 37;
cudaStream_t stream_pool[MAXD][POOL_SIZE];

bool initPool() {
	int devs;
	cudaGetDeviceCount(&devs);
	for (int j = 0; j < devs; j++) {
		cudaSetDevice(j);
		for (int i = 0; i < POOL_SIZE; ++i) {
			cudaStreamCreateWithFlags(&stream_pool[j][i], 0);
		}
	}
	return true;
}

bool initialized = initPool();

void Stream::init(int priority) {
	static int assigner_idx[MAXD] = { 0 };
	if (ptr_) {
		// free[ptr]++;
		cudaEventDestroy(ev);
		// cudaStreamDestroy(ptr_);
		ptr_ = nullptr;
		ev	 = nullptr;
	}

#if !DISABLE_STREAMS
	if (high == -1) {
		cudaDeviceGetStreamPriorityRange(&low, &high);
	}

	// int prio = low + priority * ((high - low - 1)) / 100;

	int dev;
	cudaGetDevice(&dev);

	ptr_ = stream_pool[dev][assigner_idx[dev]];
	assigner_idx[dev] += 1;
	if (assigner_idx[dev] >= POOL_SIZE)
		assigner_idx[dev] -= POOL_SIZE;
	// cudaStreamCreateWithPriority(&ptr_, 0 /*cudaStreamNonBlocking*/, prio);
	//   cudaStreamCreateWithFlags(&ptr, cudaStreamNonBlocking);

	cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
	cudaEventCreate(&ev, cudaEventDisableTiming);
#else
	ptr_ = nullptr;
	ev	 = nullptr;
#endif
	// free[ptr] = 0;
}

void Stream::initDefault() {
	ptr_	= 0;
	ev		= nullptr;
	updated = true;
}

// std::map<void *, int> free;

Stream::~Stream() {
	if (ptr_) {
		// free[ptr]++;
		// cudaStreamDestroy(ptr_);
		ptr_ = nullptr;
	}
	if (ev) {
		cudaEventDestroy(ev);
		ev = nullptr;
	}
}

Stream::Stream() = default;

Stream::Stream(Stream&& s) noexcept : ptr_(s.ptr_), ev(s.ev) {
	s.ptr_ = nullptr;
	s.ev   = nullptr;
}

std::vector<cudaDeviceProp> GPUprop;

void initGPUprop() {
	if (GPUprop.empty()) {
		int count = 0;
		cudaGetDeviceCount(&count);
		for (int i = 0; i < count; ++i) {
			GPUprop.emplace_back();
			cudaGetDeviceProperties(&GPUprop.back(), i);

			std::cout << "GPU " << i << ": " << GPUprop[i].name << "\n SMs: " << GPUprop[i].multiProcessorCount
					  << ", SharedMem: " << GPUprop[i].sharedMemPerMultiprocessor / 1024l << " KB, Blocks/SM: " << GPUprop[i].maxBlocksPerMultiProcessor
					  << ", Threads/SM: " << GPUprop[i].maxThreadsPerMultiProcessor << ", L2 size: " << GPUprop[i].l2CacheSize / (1024l * 1024l)
					  << " MB, Bus: " << (long long)GPUprop[i].memoryBusWidth

					  << "-bit" << std::endl;
		}
	}
}

std::mutex mempool_lock[8];

std::map<int, std::vector<void*>> size_to_memory[8];

FIDESlib::Stream s[8];

static long g_dbg_slab = 0, g_dbg_pop = 0, g_dbg_free = 0; // [lever1] allocator diagnostics (FIDESLIB_ALLOCDBG)
// [g0-diag] per-GPU allocator accounting
#include <cstdio>
static long g_slab_bytes[8]={0}; static long g_pop_dev[8]={0}; static long g_free_dev[8]={0};
static long g_async_n[8]={0}; static long g_async_mis[8]={0}; static long g_async_free_dev[8]={0};

// [leaktrace] env FIDESLIB_LEAKTRACE: record backtrace per pooled pop; dump histogram of unfreed stacks.
#include <execinfo.h>
#include <unordered_map>
#include <array>
#include <algorithm>
static std::mutex g_lt_mtx;
struct LtStack{std::array<void*,12> f{}; int n=0; bool operator==(const LtStack&o)const{return n==o.n&&std::equal(f.begin(),f.begin()+n,o.f.begin());}};
struct LtHash{size_t operator()(const LtStack&s)const{size_t h=1469598103934665603ULL;for(int i=0;i<s.n;++i){h^=(size_t)s.f[i];h*=1099511628211ULL;}return h;}};
static std::unordered_map<void*,LtStack> g_lt_live;
static bool lt_on(){static int v=-1; if(v<0)v=getenv("FIDESLIB_LEAKTRACE")?1:0; return v==1;}
static void lt_pop(void*ptr){if(!lt_on())return; LtStack st; st.n=backtrace(st.f.data(),12); std::lock_guard<std::mutex> g(g_lt_mtx); g_lt_live[ptr]=st;}
static void lt_free(void*ptr){if(!lt_on())return; std::lock_guard<std::mutex> g(g_lt_mtx); g_lt_live.erase(ptr);}
extern "C" void fideslib_leak_mark(){ std::lock_guard<std::mutex> g(g_lt_mtx); g_lt_live.clear(); fprintf(stderr,"  [LEAKMARK] tracker reset\n"); }
extern "C" void fideslib_leak_dump(){ if(!lt_on())return; std::lock_guard<std::mutex> g(g_lt_mtx);
  std::unordered_map<LtStack,long,LtHash> hist; for(auto&kv:g_lt_live)++hist[kv.second];
  std::vector<std::pair<long,const LtStack*>> v; for(auto&kv:hist)v.push_back({kv.second,&kv.first});
  std::sort(v.begin(),v.end(),[](auto&a,auto&b){return a.first>b.first;});
  fprintf(stderr,"  [LEAKDUMP] live=%zu stacks=%zu\n",g_lt_live.size(),hist.size());
  int k=0; for(auto&e:v){ if(k++>=10)break; fprintf(stderr,"  [LEAKDUMP] count=%ld\n",e.first);
    char** sym=backtrace_symbols(const_cast<void**>(e.second->f.data()),e.second->n);
    for(int i=2;i<e.second->n&&i<10;++i)fprintf(stderr,"      %s\n",sym[i]); ::free(sym);} fflush(stderr);}
extern "C" void vgpu_orphan_stats();
extern "C" void fideslib_alloc_stats(){ vgpu_orphan_stats();
  for(int i=0;i<2;++i) fprintf(stderr,"  [ALLOCSTAT g%d] slab=%.2fGB pop=%ld free=%ld live=%ld(%.2fGB) asyncN=%ld asyncMis=%ld asyncFree=%ld\n",
    i, g_slab_bytes[i]/1e9, g_pop_dev[i], g_free_dev[i], g_pop_dev[i]-g_free_dev[i], (g_pop_dev[i]-g_free_dev[i])*524288.0/1e9, g_async_n[i], g_async_mis[i], g_async_free_dev[i]);
}

// void* GPUmalloc(int id, int bytes, cudaStream_t stream, FIDESlib::CKKS::Context& cc) {
void* GPUmalloc(int id, int bytes, cudaStream_t stream, bool cache) {
	void* ptr = nullptr;

	uint64_t MBs = 1024;

	if (bytes < 64 * 1024) {
		int next_pow2 = 1024;
		while (next_pow2 < bytes) {
			next_pow2 *= 2;
		}
		bytes = next_pow2;
		cache = true;
		MBs	  = bytes / 1024;
	}

	if (cache && (bytes & (bytes - 1)) == 0) {
		// [loader-r2b] the WHOLE pool path sits under the per-device lock: size_to_memory operator[]
		// can INSERT (rehash) and the bucket vector is mutated by fill/pop — concurrent loader threads
		// corrupted the glibc heap ("double free or corruption") through the previously unguarded map
		// access. cudaMallocAsync on slab growth is rare; holding the lock through it is acceptable.
		CudaCheckErrorModNoSync;
		mempool_lock[id].lock();
		std::vector<void*>& free_limb = size_to_memory[id][bytes];
		if (s[id].ptr() == nullptr) {
			s[id].init();
		}
		if (free_limb.empty()) {
			uint64_t* base;
			cudaMallocAsync(&base, MBs * 1024 * 1024, s[id].ptr()); g_slab_bytes[id]+=(long)MBs*1024*1024;
			if (getenv("FIDESLIB_ALLOCDBG")) { ++g_dbg_slab; std::cerr << "[SLAB] class=" << bytes << "B n=" << g_dbg_slab << " pops=" << g_dbg_pop << " frees=" << g_dbg_free << std::endl; }
			for (uint32_t i = 0; i < MBs * 1024 * 1024; i += bytes) {
				free_limb.emplace_back(((char*)base) + i);
			}
		}
		if (stream != nullptr) {
			s[id].record();
			cudaStreamWaitEvent(stream, s[id].ev);
		}
		ptr = free_limb.back();
		free_limb.pop_back();
		if (getenv("FIDESLIB_ALLOCDBG")) ++g_dbg_pop; ++g_pop_dev[id];
		mempool_lock[id].unlock();
		lt_pop(ptr);
		// ptr = free_limb.front();
		// free_limb.pop_front();
		// std::cout << "get " << ptr << std::endl;
		return ptr;
	}

	// std::cout << bytes << std::endl;
	if (0) {
		cudaMalloc(&ptr, bytes);
	} else if (1) {
		cudaMallocAsync(&ptr, bytes, 0); {int _cd=-1;cudaGetDevice(&_cd); ++g_async_n[id]; if(_cd!=id)++g_async_mis[id];}
	} else {
		if (size_to_memory[id][bytes].empty()) {
			cudaSetDevice(id);
			cudaMallocAsync(&ptr, bytes, stream);
		} else {
			mempool_lock[id].lock();
			if (size_to_memory[id][bytes].empty()) {
				mempool_lock[id].unlock();
				cudaSetDevice(id);
				cudaMallocAsync(&ptr, bytes, stream);
			} else {
				ptr = size_to_memory[id][bytes].back();
				size_to_memory[id][bytes].pop_back();
				mempool_lock[id].unlock();
			}
		}
	}

	return ptr;
}

struct pointerdata {
	void* pointer;
	int id;
	int bytes;
};

void CUDART_CB streamCallback(void* userData) {

	auto* p = reinterpret_cast<pointerdata*>(userData);

	mempool_lock[p->id].lock();
	size_to_memory[p->id][p->bytes].push_back(p->pointer);
	mempool_lock[p->id].unlock();
	delete p;
}

void GPUfree(void* ptr, int id, int bytes, cudaStream_t stream, bool cache) {

	// uint64_t MBs;

	if (bytes < 64 * 1024) {
		int next_pow2 = 1024;
		while (next_pow2 < bytes) {
			next_pow2 *= 2;
		}
		bytes = next_pow2;
		cache = true;
		// MBs	  = bytes / 1024;
	}

	if (s[id].ptr() == nullptr) {
		s[id].init();
	}
	if (cache && (bytes & (bytes - 1)) == 0) {
		CudaCheckErrorModNoSync;
		// cudaDeviceSynchronize();
		if (stream != nullptr) {
			s[id].wait(stream);
		}
		CudaCheckErrorModNoSync;
		mempool_lock[id].lock();
		std::vector<void*>& free_limb = size_to_memory[id][bytes]; // [loader-r2b] map access under the lock (cf GPUmalloc)
		free_limb.emplace_back(ptr);
		if (getenv("FIDESLIB_ALLOCDBG")) ++g_dbg_free; ++g_free_dev[id];
		mempool_lock[id].unlock();
		lt_free(ptr);
		// std::cout << "free " << ptr << std::endl;
		return;
	}

	if (0) {
		cudaFree(ptr);
	} else if (1) {
		cudaFreeAsync(ptr, stream);
	} else {
		auto* p	   = new pointerdata;
		p->id	   = id;
		p->bytes   = bytes;
		p->pointer = ptr;
		cudaLaunchHostFunc(stream, streamCallback, p);
	}
}

int GetTargetThreads(int id) {
	return GPUprop[id].multiProcessorCount * GPUprop[id].maxThreadsPerMultiProcessor;
}

} // namespace FIDESlib