#include "CryptoContext.hpp"
#include <atomic>
#include "CKKS/AccumulateBroadcast.cuh"
#include "CKKS/ApproxModEval.cuh"
#include "CKKS/Bootstrap.cuh"
#include "CKKS/BootstrapPrecomputation.cuh"
#include "CKKS/Ciphertext.cuh"
#include "CKKS/Context.cuh"
#include "CKKS/KeySwitchingKey.cuh"
#include "CKKS/LinearTransform.cuh"
#include "CKKS/Parameters.cuh"
#include "CKKS/Plaintext.cuh"
#include "CKKS/forwardDefs.cuh"
#include "CKKS/openfhe-interface/RawCiphertext.cuh"
#include "CudaUtils.cuh"
#include "Definitions.hpp"
#include "PolyApprox.cuh"
#include "PublicKey.hpp"
#include "Serialize.hpp"
#include "ciphertext-fwd.h"
#include "cryptocontext-fwd.h"
#include "lattice/hal/lat-backend.h"

#include <algorithm>
#include <any>
#include <chrono>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <openfhe.h>
// Serialization headers - required for cereal type registration.
#include <ciphertext-ser.h>
#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>

#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

template <> std::map<std::string, std::vector<lbcrypto::EvalKey<lbcrypto::DCRTPoly>>> lbcrypto::CryptoContextImpl<lbcrypto::DCRTPoly>::s_evalMultKeyMap;
template <>
std::map<std::string, std::shared_ptr<std::map<usint, lbcrypto::EvalKey<lbcrypto::DCRTPoly>>>> lbcrypto::CryptoContextImpl<lbcrypto::DCRTPoly>::s_evalAutomorphismKeyMap;

namespace fideslib {

namespace {
inline void EnsureMutableCpuCiphertext(Ciphertext<DCRTPoly>& ct) {
	if (ct->need_lazy_copy) {
		ct->EnsureLazyCPUCopy();
	}
}
} // namespace

static std::vector<FIDESlib::PrimeRecord> p64{ { .p = 2305843009218281473 },
	{ .p = 2251799661248513 },
	{ .p = 2251799661641729 },
	{ .p = 2251799665180673 },
	{ .p = 2251799682088961 },
	{ .p = 2251799678943233 },
	{ .p = 2251799717609473 },
	{ .p = 2251799710138369 },
	{ .p = 2251799708827649 },
	{ .p = 2251799707385857 },
	{ .p = 2251799713677313 },
	{ .p = 2251799712366593 },
	{ .p = 2251799716691969 },
	{ .p = 2251799714856961 },
	{ .p = 2251799726522369 },
	{ .p = 2251799726129153 },
	{ .p = 2251799747493889 },
	{ .p = 2251799741857793 },
	{ .p = 2251799740416001 },
	{ .p = 2251799746707457 },
	{ .p = 2251799756013569 },
	{ .p = 2251799775805441 },
	{ .p = 2251799763091457 },
	{ .p = 2251799767154689 },
	{ .p = 2251799765975041 },
	{ .p = 2251799770562561 },
	{ .p = 2251799769776129 },
	{ .p = 2251799772266497 },
	{ .p = 2251799775281153 },
	{ .p = 2251799774887937 },
	{ .p = 2251799797432321 },
	{ .p = 2251799787995137 },
	{ .p = 2251799787601921 },
	{ .p = 2251799791403009 },
	{ .p = 2251799789568001 },
	{ .p = 2251799795466241 },
	{ .p = 2251799807131649 },
	{ .p = 2251799806345217 },
	{ .p = 2251799805165569 },
	{ .p = 2251799813554177 },
	{ .p = 2251799809884161 },
	{ .p = 2251799810670593 },
	{ .p = 2251799818928129 },
	{ .p = 2251799816568833 },
	{ .p = 2251799815520257 } };

static std::vector<FIDESlib::PrimeRecord> sp64{ { .p = 2305843009218936833 },
	{ .p = 2305843009220116481 },
	{ .p = 2305843009221820417 },
	{ .p = 2305843009224179713 },
	{ .p = 2305843009225228289 },
	{ .p = 2305843009227980801 },
	{ .p = 2305843009229160449 },
	{ .p = 2305843009229946881 },
	{ .p = 2305843009231650817 },
	{ .p = 2305843009235189761 },
	{ .p = 2305843009240301569 },
	{ .p = 2305843009242923009 },
	{ .p = 2305843009244889089 },
	{ .p = 2305843009245413377 },
	{ .p = 2305843009247641601 } };

static std::unordered_map<PKESchemeFeature, lbcrypto::PKESchemeFeature> PKESchemeFeatureMap = {
	{ PKESchemeFeature::PKE, lbcrypto::PKE },
	{ PKESchemeFeature::KEYSWITCH, lbcrypto::KEYSWITCH },
	{ PKESchemeFeature::PRE, lbcrypto::PRE },
	{ PKESchemeFeature::LEVELEDSHE, lbcrypto::LEVELEDSHE },
	{ PKESchemeFeature::ADVANCEDSHE, lbcrypto::ADVANCEDSHE },
	{ PKESchemeFeature::MULTIPARTY, lbcrypto::MULTIPARTY },
	{ PKESchemeFeature::FHE, lbcrypto::FHE },
	{ PKESchemeFeature::SCHEMESWITCH, lbcrypto::SCHEMESWITCH },
};

CryptoContextImpl<DCRTPoly>::~CryptoContextImpl() {
	FIDESlib::CudaNvtxRange r("API");
	if (this->loaded) {
		auto& context_gpu = std::any_cast<FIDESlib::CKKS::Context&>(this->gpu);
		FIDESlib::CKKS::DeregisterCryptoContextGPU(context_gpu);
		this->gpu = std::any();
	}
	lbcrypto::CryptoContextImpl<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>::ClearEvalMultKeys();
	lbcrypto::CryptoContextImpl<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>::ClearEvalAutomorphismKeys();
}

// ---- Enable features ----

void CryptoContextImpl<DCRTPoly>::Enable(PKESchemeFeature feature) {
	FIDESlib::CudaNvtxRange r("API");
	auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	context->Enable(PKESchemeFeatureMap[feature]);
}

void CryptoContextImpl<DCRTPoly>::Enable(uint32_t featureMask) {
	FIDESlib::CudaNvtxRange r("API");
	auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	context->Enable(featureMask);
}

// ---- Getters ----

uint32_t CryptoContextImpl<DCRTPoly>::GetCyclotomicOrder() const {
	FIDESlib::CudaNvtxRange r("API");
	auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	return context->GetCyclotomicOrder();
}

uint32_t CryptoContextImpl<DCRTPoly>::GetRingDimension() const {
	FIDESlib::CudaNvtxRange r("API");
	auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	return context->GetRingDimension();
}

double CryptoContextImpl<DCRTPoly>::GetPreScaleFactor(uint32_t slots) {
	FIDESlib::CudaNvtxRange r("API");
	if (!this->loaded) {
		FIDESlib::CudaNvtxRange r("API");
		OPENFHE_THROW("CryptoContext not loaded to any device");
	}
	auto& context_gpu = std::any_cast<FIDESlib::CKKS::Context&>(this->gpu);
	return FIDESlib::CKKS::GetPreScaleFactor(context_gpu, static_cast<int32_t>(slots));
}

// ---- Setters ----

void CryptoContextImpl<DCRTPoly>::SetAutoLoadPlaintexts(bool autoload) {
	FIDESlib::CudaNvtxRange r("API");
	this->auto_load_plaintexts = autoload;
}

void CryptoContextImpl<DCRTPoly>::SetAutoLoadCiphertexts(bool autoload) {
	FIDESlib::CudaNvtxRange r("API");
	this->auto_load_ciphertexts = autoload;
}

void CryptoContextImpl<DCRTPoly>::SetDevices(const std::vector<int>& devices) {
	FIDESlib::CudaNvtxRange r("API");
	if (this->loaded) {
		FIDESlib::CudaNvtxRange r("API");
		OPENFHE_THROW("SetDevices must be called before LoadContext");
	}

	this->devices = devices;
}

// ---- Load to devices ----

void CryptoContextImpl<DCRTPoly>::LoadContext(const PublicKey<DCRTPoly>& publicKey) {
	FIDESlib::CudaNvtxRange r("API");
	if (this->loaded || this->devices.empty())
		return;

	auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	FIDESlib::CKKS::Parameters params{ .logN = 16, .L = 6, .dnum = 2, .primes = std::vector(p64), .Sprimes = std::vector(sp64), .batch = 100 };

	// Determine the boot configuration based on the secret key distribution.
	const auto cryptoParams = std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(context->GetCryptoParameters());
	FIDESlib::BOOT_CONFIG bootConfig;
	switch (this->keyDist) {
	case fideslib::UNIFORM_TERNARY: bootConfig = FIDESlib::UNIFORM; break;
	case fideslib::SPARSE_TERNARY: bootConfig = FIDESlib::SPARSE; break;
	case fideslib::SPARSE_ENCAPSULATED: bootConfig = FIDESlib::ENCAPS; break;
	default: bootConfig = FIDESlib::UNIFORM; break;
	}

	FIDESlib::CKKS::RawParams rawParams = FIDESlib::CKKS::GetRawParams(context, bootConfig);
	params								= params.adaptTo(rawParams);
	FIDESlib::CKKS::Context c			= FIDESlib::CKKS::GenCryptoContextGPU(params, this->devices);

	auto& pkImpl = std::any_cast<const lbcrypto::PublicKey<lbcrypto::DCRTPoly>&>(publicKey->pimpl);

	// Multiplicative key switching key.
	auto& keyMap = context->GetAllEvalMultKeys(); // lbcrypto::CryptoContextImpl<lbcrypto::DCRTPoly>::s_evalMultKeyMap;
	if (keyMap.find(pkImpl->GetKeyTag()) != keyMap.end()) {
		auto raw_eval_ksk = FIDESlib::CKKS::GetEvalKeySwitchKey(pkImpl);
		FIDESlib::CKKS::KeySwitchingKey eval_ksk(c);
		eval_ksk.Initialize(raw_eval_ksk);
		c->AddEvalKey(std::move(eval_ksk));
	}
	// Rotational key switching keys.
	const int conjugateIndex = 2 * static_cast<int>(context->GetRingDimension()) - 1;
	for (const auto& step : this->rotation_indexes) {
		auto raw_rot_ksk = (step == conjugateIndex) ? FIDESlib::CKKS::GetConjugateKeySwitchKey(pkImpl)
		                                             : FIDESlib::CKKS::GetRotationKeySwitchKey(pkImpl, step);
		FIDESlib::CKKS::KeySwitchingKey rot_ksk(c);
		rot_ksk.Initialize(raw_rot_ksk);
		c->AddRotationKey(step, std::move(rot_ksk));
	}
	// Bootstrapping keys.
	for (const auto& slot : this->slots_bootstrap) {
		FIDESlib::CKKS::AddBootstrapPrecomputation(pkImpl, slot, c);
	}

	this->gpu	 = std::make_any<FIDESlib::CKKS::Context>(std::move(c));
	this->loaded = true;
}

// [loader-r4] raw_cache_map guard: with the orchestrator doing concurrent raw-cache FINDs, the
// (previously main-thread-only) inserts from LoadPlaintext/PrefetchPlaintextRaws need a lock.
// Declared here (before first use in LoadPlaintext); the LoaderPool/DevPrefetch namespace is below.
namespace { std::mutex g_rawcache_mtx; }

void CryptoContextImpl<DCRTPoly>::LoadPlaintext(Plaintext& pt) {
	FIDESlib::CudaNvtxRange r("API");
	if (pt->loaded || this->devices.empty())
		return;

	if (!this->loaded) {
		OPENFHE_THROW("CryptoContext not loaded to any device");
	}

	auto& context_gpu								  = std::any_cast<FIDESlib::CKKS::Context&>(this->gpu);
	auto& context									  = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	const auto& ptImpl								  = std::any_cast<const lbcrypto::Plaintext&>(pt->cpu);
	static const bool LOADPROF = (getenv("FIDESLIB_LOADPROF") != nullptr); // [loadprof] F decomposition: raw-extract vs device-ctor
	static double lp_raw = 0, lp_ctor = 0; static long lp_n = 0;
	std::chrono::steady_clock::time_point _lp0, _lp1, _lp2;
	if (LOADPROF) _lp0 = std::chrono::steady_clock::now();
	static const bool CACHE_RAW = (getenv("FIDESLIB_CACHE_RAW") != nullptr); // [lever#1]
	std::shared_ptr<FIDESlib::CKKS::RawPlainText> raw_sp;
	if (CACHE_RAW) {
		const void* key = static_cast<const void*>(pt.get());
		std::unique_lock<std::mutex> _rcl(g_rawcache_mtx); // [loader-r4] orchestrator does concurrent finds
		auto it = raw_cache_map.find(key);
		if (it != raw_cache_map.end() && !it->second.first.expired() && it->second.first.lock().get() == key) {
			raw_sp = std::static_pointer_cast<FIDESlib::CKKS::RawPlainText>(it->second.second);
		} else {
			_rcl.unlock();
			raw_sp = std::make_shared<FIDESlib::CKKS::RawPlainText>(FIDESlib::CKKS::GetRawPlainText(context, ptImpl));
			_rcl.lock();
			raw_cache_map[key] = std::make_pair(std::weak_ptr<void>(pt), std::static_pointer_cast<void>(raw_sp));
			// [g0-fix] periodically evict orphaned entries (pt freed -> weak_ptr expired) to bound the host map
			// (cold-forward leak): a bloated map stalls the host -> GPU runs ahead -> rank-0 NCCL gather spike.
			{ static unsigned _rcmiss=0; if(((++_rcmiss)&0xFF)==0){ for(auto _it=raw_cache_map.begin(); _it!=raw_cache_map.end();){ if(_it->second.first.expired()) _it=raw_cache_map.erase(_it); else ++_it; } } }
		}
	} else {
		raw_sp = std::make_shared<FIDESlib::CKKS::RawPlainText>(FIDESlib::CKKS::GetRawPlainText(context, ptImpl));
	}
	if (LOADPROF) _lp1 = std::chrono::steady_clock::now();
	std::shared_ptr<FIDESlib::CKKS::Plaintext> gpu_pt = std::make_shared<FIDESlib::CKKS::Plaintext>(context_gpu, *raw_sp);
	if (LOADPROF) { _lp2 = std::chrono::steady_clock::now();
		lp_raw += std::chrono::duration<double>(_lp1 - _lp0).count();
		lp_ctor += std::chrono::duration<double>(_lp2 - _lp1).count();
		if (((++lp_n) & 0x3FF) == 0) fprintf(stderr, "[LOADPROF] n=%ld raw=%.2fs ctor=%.2fs (avg raw=%.3fms ctor=%.3fms)\n", lp_n, lp_raw, lp_ctor, 1e3*lp_raw/lp_n, 1e3*lp_ctor/lp_n); }
	uint32_t handle									  = this->RegisterDevicePlaintext(std::move(gpu_pt));
	pt->gpu											  = handle;
	pt->loaded										  = true;
}

// [loader-r2] Parallel host-side GetRawPlainText for a batch of plaintexts (conv-site diagonals).
// LOADPROF (2026-07-08, 8B): raw extraction = 8.0 ms/diagonal (88%% of F) vs device ctor 1.07 ms (12%%).
// Extractions are independent per plaintext -> thread pool; results land in raw_cache_map so the
// subsequent serial LoadPlaintext calls hit the cache. No-op unless FIDESLIB_CACHE_RAW is on
// (the cache is the handoff mechanism). Kill-switch: FIDESLIB_PREFETCH=0.
// [loader-r3] Persistent loader thread pool. The r2a/r2b loader spawned FRESH std::threads per
// call; each exiting worker destroyed its thread_local pinned rings (Limb.cu PinnedRing), so every
// warm batch call re-ran cuMemHostAlloc/free for its staging buffers (8B Ts=128 steady state:
// 28.7k cudaMallocHost calls / 290 s) and the host-VA (de)registration storms took the driver lock,
// inflating EVERY concurrent cudaMemcpyAsync submission to ~110-350 us (measured; nominal ~5-10 us).
// Persistent workers keep their rings alive across calls -> pinned churn happens once, steady-state
// H2D submits at nominal cost. Semantics preserved: same worker count caps, same work partitioning
// (atomic index), caller blocks until done. NOT reentrant (single harness thread calls it).
// Kill-switch: FIDESLIB_POOL=0 restores per-call thread spawning.
namespace {
class LoaderPool {
   public:
	static bool enabled() {
		static const bool on = !(getenv("FIDESLIB_POOL") && atoi(getenv("FIDESLIB_POOL")) == 0);
		return on;
	}
	static LoaderPool& instance() {
		static LoaderPool p;
		return p;
	}
	// Run fn(j) for j in [0,n) on min(max_threads, pool size, n) workers; blocks until complete.
	void parallel_for(size_t n, unsigned max_threads, const std::function<void(size_t)>& fn) {
		if (n == 0)
			return;
		std::unique_lock<std::mutex> lk(m_);
		fn_ = &fn;
		next_.store(0, std::memory_order_relaxed);
		total_ = n;
		use_   = std::min({(size_t)max_threads, workers_.size(), n});
		done_  = 0;
		++epoch_;
		cv_start_.notify_all();
		cv_done_.wait(lk, [&] { return done_ == use_; });
		fn_ = nullptr;
	}

   private:
	LoaderPool() {
		unsigned nt = std::thread::hardware_concurrency();
		if (nt > 64) nt = 64;
		if (nt < 4) nt = 4;
		workers_.reserve(nt);
		for (unsigned k = 0; k < nt; ++k)
			workers_.emplace_back([this, k] { loop(k); });
	}
	~LoaderPool() {
		{
			std::lock_guard<std::mutex> g(m_);
			stop_ = true;
		}
		cv_start_.notify_all();
		for (auto& t : workers_)
			t.join();
	}
	void loop(unsigned k) {
		uint64_t seen = 0;
		for (;;) {
			std::unique_lock<std::mutex> lk(m_);
			cv_start_.wait(lk, [&] { return stop_ || epoch_ != seen; });
			if (stop_)
				return;
			seen = epoch_;
			if (k >= use_)
				continue; // not participating this round
			const std::function<void(size_t)>* fn = fn_;
			const size_t total					  = total_;
			lk.unlock();
			for (size_t j; (j = next_.fetch_add(1)) < total;)
				(*fn)(j);
			lk.lock();
			if (++done_ == use_)
				cv_done_.notify_all();
		}
	}
	std::mutex m_;
	std::condition_variable cv_start_, cv_done_;
	std::vector<std::thread> workers_;
	const std::function<void(size_t)>* fn_ = nullptr;
	std::atomic<size_t> next_{0};
	size_t total_ = 0, use_ = 0, done_ = 0;
	uint64_t epoch_ = 0;
	bool stop_		= false;
};
// [loader-r4] device-prefetch handoff: a single persistent orchestrator thread builds the NEXT
// conv site's device Plaintexts (via the LoaderPool) while the main thread runs the current
// site's applies; the next LoadPlaintextsBatch ADOPTS them under the handoff mutex and registers
// serially (the handle registries have no locks — workers must never register). parked storage is
// replaced wholesale on each submit, so never-adopted leftovers (e.g. a PMLVL rebuild cleared the
// pts between prefetch and use) are freed deterministically. LoaderPool calls are serialized:
// the orchestrator owns it while busy; LoadPlaintextsBatch waits for idle before its own use.
class DevPrefetch {
   public:
	static DevPrefetch& instance() {
		static DevPrefetch p;
		return p;
	}
	void submit(std::vector<Plaintext> pts, std::function<std::shared_ptr<void>(Plaintext&)> build) {
		std::unique_lock<std::mutex> lk(m_);
		cv_.wait(lk, [&] { return !busy_; });
		parked_.clear(); // replace-wholesale: frees any never-adopted leftovers
		job_	   = std::move(pts);
		builder_   = std::move(build);
		busy_	   = true;
		have_job_  = true;
		cv_.notify_all();
	}
	// Adopt a parked device pt (nullptr if absent). Caller must hold no other loader state.
	std::shared_ptr<void> adopt(const void* key) {
		std::lock_guard<std::mutex> g(m_);
		auto it = parked_.find(key);
		if (it == parked_.end())
			return nullptr;
		auto sp = std::move(it->second);
		parked_.erase(it);
		return sp;
	}
	void wait_idle() {
		std::unique_lock<std::mutex> lk(m_);
		cv_.wait(lk, [&] { return !busy_ && !have_job_; });
	}

   private:
	DevPrefetch() {
		LoaderPool::instance(); // force construction order: the pool must outlive the orchestrator thread
		th_ = std::thread([this] { loop(); });
	}
	~DevPrefetch() {
		{
			std::lock_guard<std::mutex> g(m_);
			stop_ = true;
		}
		cv_.notify_all();
		th_.join();
	}
	void loop() {
		for (;;) {
			std::vector<Plaintext> job;
			std::function<std::shared_ptr<void>(Plaintext&)> build;
			{
				std::unique_lock<std::mutex> lk(m_);
				cv_.wait(lk, [&] { return stop_ || have_job_; });
				if (stop_)
					return;
				job		  = std::move(job_);
				build	  = builder_;
				have_job_ = false;
			}
			std::vector<std::pair<const void*, std::shared_ptr<void>>> built(job.size());
			LoaderPool::instance().parallel_for(job.size(), 32, [&](size_t j) {
				auto& pt = job[j];
				if (pt && !pt->loaded)
					built[j] = { static_cast<const void*>(pt.get()), build(pt) };
			});
			{
				std::lock_guard<std::mutex> g(m_);
				for (auto& kv : built)
					if (kv.second)
						parked_.emplace(kv.first, std::move(kv.second));
				busy_ = false;
			}
			cv_.notify_all();
		}
	}
	std::mutex m_;
	std::condition_variable cv_;
	std::thread th_;
	std::vector<Plaintext> job_;
	std::function<std::shared_ptr<void>(Plaintext&)> builder_;
	std::unordered_map<const void*, std::shared_ptr<void>> parked_;
	bool busy_ = false, have_job_ = false, stop_ = false;
};
} // namespace

void CryptoContextImpl<DCRTPoly>::PrefetchPlaintextRaws(std::vector<Plaintext>& pts) {
	FIDESlib::CudaNvtxRange r("API");
	static const bool CACHE_RAW = (getenv("FIDESLIB_CACHE_RAW") != nullptr);
	static const bool OFF = (getenv("FIDESLIB_PREFETCH") && atoi(getenv("FIDESLIB_PREFETCH")) == 0);
	if (!CACHE_RAW || OFF || !this->loaded || this->devices.empty()) return;
	auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	std::vector<size_t> todo;
	{
		std::lock_guard<std::mutex> _rcl(g_rawcache_mtx); // [loader-r4]
		for (size_t i = 0; i < pts.size(); ++i) {
			auto& pt = pts[i];
			if (!pt || pt->loaded) continue;
			const void* key = static_cast<const void*>(pt.get());
			auto it = raw_cache_map.find(key);
			if (it != raw_cache_map.end() && !it->second.first.expired() && it->second.first.lock().get() == key) continue;
			todo.push_back(i);
		}
	}
	if (todo.size() < 8) return;
	unsigned nt = std::thread::hardware_concurrency(); if (nt > 64) nt = 64; if (nt < 2) return;
	std::vector<std::shared_ptr<FIDESlib::CKKS::RawPlainText>> out(todo.size());
	auto item = [&](size_t j) {
		const auto& ptImpl = std::any_cast<const lbcrypto::Plaintext&>(pts[todo[j]]->cpu);
		out[j] = std::make_shared<FIDESlib::CKKS::RawPlainText>(FIDESlib::CKKS::GetRawPlainText(context, ptImpl));
	};
	if (LoaderPool::enabled()) {
		LoaderPool::instance().parallel_for(todo.size(), nt, item); // [loader-r3] persistent workers
	} else {
		std::atomic<size_t> next{0};
		auto worker = [&]() {
			for (size_t j; (j = next.fetch_add(1)) < todo.size();) item(j);
		};
		std::vector<std::thread> th; th.reserve(nt);
		for (unsigned k = 0; k < nt; ++k) th.emplace_back(worker);
		for (auto& t : th) t.join();
	}
	std::lock_guard<std::mutex> _rcl(g_rawcache_mtx); // [loader-r4]
	for (size_t j = 0; j < todo.size(); ++j) {
		auto& pt = pts[todo[j]];
		raw_cache_map[static_cast<const void*>(pt.get())] = std::make_pair(std::weak_ptr<void>(pt), std::static_pointer_cast<void>(out[j]));
	}
}

// [loader-r2b] Batched device load for conv-site diagonals: after the (round-2a) parallel raw
// prefetch, the residual F is the DEVICE ctor (~1.3 ms/diagonal), dominated by the serial per-limb
// host-memcpy into pinned staging (~344 GB of host copies per 8B layer). The ctor chain is
// thread-safe for our schedule: SetCurrentContext is compare-guarded (single context), the slab
// allocator locks its pops/fills (already exercised from OMP regions), pinring is per-(thread,device),
// and CUDA stream calls are thread-safe. Registration is NOT thread-safe -> kept serial.
// Kill-switch: FIDESLIB_BATCHLOAD=0 (falls back to serial LoadPlaintext calls).
void CryptoContextImpl<DCRTPoly>::LoadPlaintextsBatch(std::vector<Plaintext>& pts) {
	FIDESlib::CudaNvtxRange r("API");
	static const bool OFF = (getenv("FIDESLIB_BATCHLOAD") && atoi(getenv("FIDESLIB_BATCHLOAD")) == 0);
	static const bool CACHE_RAW = (getenv("FIDESLIB_CACHE_RAW") != nullptr);
	if (!this->loaded || this->devices.empty()) return;
	std::vector<size_t> todo; todo.reserve(pts.size());
	for (size_t i = 0; i < pts.size(); ++i) if (pts[i] && !pts[i]->loaded) todo.push_back(i);
	if (todo.empty()) return;
	if (OFF || todo.size() < 8) { for (size_t i : todo) LoadPlaintext(pts[i]); return; }
	DevPrefetch::instance().wait_idle(); // [loader-r4] settle the orchestrator (also frees the LoaderPool for us)
	PrefetchPlaintextRaws(pts); // [loader-r2a] raws in parallel first (also the cache handoff)
	auto& context_gpu = std::any_cast<FIDESlib::CKKS::Context&>(this->gpu);
	auto& context	  = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	auto raw_of = [&](Plaintext& pt) -> std::shared_ptr<FIDESlib::CKKS::RawPlainText> {
		if (CACHE_RAW) {
			const void* key = static_cast<const void*>(pt.get());
			std::lock_guard<std::mutex> _rcl(g_rawcache_mtx); // [loader-r4]
			auto it = raw_cache_map.find(key);
			if (it != raw_cache_map.end() && !it->second.first.expired() && it->second.first.lock().get() == key)
				return std::static_pointer_cast<FIDESlib::CKKS::RawPlainText>(it->second.second);
		}
		const auto& ptImpl = std::any_cast<const lbcrypto::Plaintext&>(pt->cpu);
		return std::make_shared<FIDESlib::CKKS::RawPlainText>(FIDESlib::CKKS::GetRawPlainText(context, ptImpl));
	};
	std::vector<std::shared_ptr<FIDESlib::CKKS::Plaintext>> built(todo.size());
	size_t n_adopted = 0; // [loader-r4] adopt pre-built device pts from the orchestrator
	for (size_t j = 0; j < todo.size(); ++j) {
		if (auto sp = DevPrefetch::instance().adopt(static_cast<const void*>(pts[todo[j]].get()))) {
			built[j] = std::static_pointer_cast<FIDESlib::CKKS::Plaintext>(sp);
			++n_adopted;
		}
	}
	if (!built[0]) { auto raw0 = raw_of(pts[todo[0]]); built[0] = std::make_shared<FIDESlib::CKKS::Plaintext>(context_gpu, *raw0); } // serial warm-up build (lazy globals)
	unsigned nt = std::thread::hardware_concurrency(); if (nt > 32) nt = 32; if (nt < 2) nt = 2;
	auto item = [&](size_t j) {
		if (built[j]) return; // [loader-r4] adopted
		auto raw = raw_of(pts[todo[j]]);
		built[j] = std::make_shared<FIDESlib::CKKS::Plaintext>(context_gpu, *raw);
	};
	if (LoaderPool::enabled()) {
		if (n_adopted < todo.size())
			LoaderPool::instance().parallel_for(todo.size() - 1, nt, [&](size_t j) { item(j + 1); }); // [loader-r3] persistent workers (slot 0 = the serial warm-up above)
	} else {
		std::atomic<size_t> next{1};
		auto worker = [&]() {
			for (size_t j; (j = next.fetch_add(1)) < todo.size();) item(j);
		};
		std::vector<std::thread> th; th.reserve(nt);
		for (unsigned k = 0; k < nt; ++k) th.emplace_back(worker);
		for (auto& t : th) t.join();
	}
	this->Synchronize(); // defensive barrier before use (cf the chunk-schedule async race)
	for (size_t j = 0; j < todo.size(); ++j) { // registration: serial (registry has no lock)
		auto& pt = pts[todo[j]];
		pt->gpu = this->RegisterDevicePlaintext(std::move(built[j]));
		pt->loaded = true;
	}
}

// [loader-r4] Kick the orchestrator: build device Plaintexts for `pts` (the NEXT conv site) on
// the LoaderPool while the caller runs the current site's applies. No registration happens here;
// the next LoadPlaintextsBatch adopts the parked builds and registers them serially.
void CryptoContextImpl<DCRTPoly>::PrefetchPlaintextsDeviceAsync(std::vector<Plaintext>& pts) {
	FIDESlib::CudaNvtxRange r("API");
	if (!this->loaded || this->devices.empty() || !LoaderPool::enabled()) return;
	auto& context_gpu = std::any_cast<FIDESlib::CKKS::Context&>(this->gpu);
	auto& context	  = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	static const bool CACHE_RAW = (getenv("FIDESLIB_CACHE_RAW") != nullptr);
	std::function<std::shared_ptr<void>(Plaintext&)> build = [this, &context_gpu, &context](Plaintext& pt) -> std::shared_ptr<void> {
		std::shared_ptr<FIDESlib::CKKS::RawPlainText> raw;
		if (CACHE_RAW) {
			const void* key = static_cast<const void*>(pt.get());
			std::lock_guard<std::mutex> _rcl(g_rawcache_mtx);
			auto it = raw_cache_map.find(key);
			if (it != raw_cache_map.end() && !it->second.first.expired() && it->second.first.lock().get() == key)
				raw = std::static_pointer_cast<FIDESlib::CKKS::RawPlainText>(it->second.second);
		}
		if (!raw) {
			const auto& ptImpl = std::any_cast<const lbcrypto::Plaintext&>(pt->cpu);
			raw = std::make_shared<FIDESlib::CKKS::RawPlainText>(FIDESlib::CKKS::GetRawPlainText(context, ptImpl));
		}
		return std::static_pointer_cast<void>(std::make_shared<FIDESlib::CKKS::Plaintext>(context_gpu, *raw));
	};
	DevPrefetch::instance().submit(pts, std::move(build));
}

void CryptoContextImpl<DCRTPoly>::LoadCiphertext(Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");
	if (ct->loaded || this->devices.empty())
		return;

	if (!this->loaded) {
		OPENFHE_THROW("CryptoContext not loaded to any device");
	}

	auto& context_gpu								   = std::any_cast<FIDESlib::CKKS::Context&>(this->gpu);
	auto& context									   = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	const auto& ctImpl								   = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
	FIDESlib::CKKS::RawCipherText raw_ct			   = FIDESlib::CKKS::GetRawCipherText(context, ctImpl);
	std::shared_ptr<FIDESlib::CKKS::Ciphertext> gpu_ct = std::make_shared<FIDESlib::CKKS::Ciphertext>(context_gpu, raw_ct);
	uint32_t handle									   = this->RegisterDeviceCiphertext(std::move(gpu_ct));
	ct->gpu											   = handle;
	ct->loaded										   = true;
	ct->original_level								   = this->multiplicative_depth - ct->GetLevel();
}

// ---- Key Generation ----

KeyPair<DCRTPoly> CryptoContextImpl<DCRTPoly>::KeyGen() {
	FIDESlib::CudaNvtxRange r("API");
	auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	auto keys	  = context->KeyGen();

	KeyPair<DCRTPoly> keypair;
	keypair.publicKey = std::make_shared<PublicKeyImpl<DCRTPoly>>();
	keypair.secretKey = std::make_shared<PrivateKeyImpl<DCRTPoly>>();

	keypair.publicKey->pimpl = std::make_any<lbcrypto::PublicKey<lbcrypto::DCRTPoly>>(keys.publicKey);
	keypair.secretKey->pimpl = std::make_any<lbcrypto::PrivateKey<lbcrypto::DCRTPoly>>(keys.secretKey);

	return keypair;
}

void CryptoContextImpl<DCRTPoly>::EvalMultKeyGen(const PrivateKey<DCRTPoly>& sk) {
	FIDESlib::CudaNvtxRange r("API");

	if (!this->devices.empty() && this->loaded) {
		OPENFHE_THROW("EvalMultKeyGen must be called before LoadContext");
	}

	auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	auto& skImpl  = std::any_cast<const lbcrypto::PrivateKey<lbcrypto::DCRTPoly>&>(sk->pimpl);
	context->EvalMultKeyGen(skImpl);
}

void CryptoContextImpl<DCRTPoly>::EvalRotateKeyGen(const PrivateKey<DCRTPoly>& sk, const std::vector<int32_t>& steps) {
	FIDESlib::CudaNvtxRange r("API");

	if (!this->devices.empty() && this->loaded) {
		OPENFHE_THROW("EvalRotateKeyGen must be called before LoadContext");
	}

	auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	auto& skImpl  = std::any_cast<const lbcrypto::PrivateKey<lbcrypto::DCRTPoly>&>(sk->pimpl);
	context->EvalRotateKeyGen(skImpl, steps);
	this->rotation_indexes.insert(this->rotation_indexes.end(), steps.begin(), steps.end());
}

void CryptoContextImpl<DCRTPoly>::EvalConjugateKeyGen(const PrivateKey<DCRTPoly>& sk) {
	FIDESlib::CudaNvtxRange r("API");
	if (!this->devices.empty() && this->loaded)
		OPENFHE_THROW("EvalConjugateKeyGen must be called before LoadContext");
	auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	auto& skImpl = std::any_cast<const lbcrypto::PrivateKey<lbcrypto::DCRTPoly>&>(sk->pimpl);
	const int32_t index = 2 * static_cast<int32_t>(context->GetRingDimension()) - 1;
	context->EvalAutomorphismKeyGen(skImpl, { static_cast<uint32_t>(index) });
	if (std::find(this->rotation_indexes.begin(), this->rotation_indexes.end(), index) == this->rotation_indexes.end())
		this->rotation_indexes.push_back(index);
}

// ---- Bootstrapping ----

void CryptoContextImpl<DCRTPoly>::EvalBootstrapSetup(const std::vector<uint32_t>& levelBudget, std::vector<uint32_t> dim1, uint32_t slots, uint32_t correctionFactor, bool precompute, bool btsfirstboot) {
	FIDESlib::CudaNvtxRange r("API");

	// Only before loading one must compute the bootstrapping auxiliary data.
	if (this->loaded) {
		OPENFHE_THROW("Context is already loaded");
	}auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);

	std::vector<double> coeffchebyshev;
	int doubleAngleIts = 3;

	if (this->keyDist == fideslib::SPARSE_ENCAPSULATED) {
		coeffchebyshev = lbcrypto::FHECKKSRNS::g_coefficientsSparseEncapsulated;
		doubleAngleIts = lbcrypto::FHECKKSRNS::R_SPARSE;
	} else if (this->keyDist == fideslib::SPARSE_TERNARY) {
		coeffchebyshev = lbcrypto::FHECKKSRNS::g_coefficientsSparse;
		doubleAngleIts = lbcrypto::FHECKKSRNS::R_SPARSE;
	} else if (this->keyDist == fideslib::UNIFORM_TERNARY) {
		coeffchebyshev = lbcrypto::FHECKKSRNS::g_coefficientsUniform;
		doubleAngleIts = lbcrypto::FHECKKSRNS::R_UNIFORM;
	} else {
		OPENFHE_THROW("Unsupported key distribution");
	}

	int32_t modall = static_cast<int>(lbcrypto::GetMultiplicativeDepthByCoeffVector(coeffchebyshev, false)) + doubleAngleIts;

	if (this->devices.empty()) {
		context->EvalBootstrapSetup(levelBudget, std::move(dim1), slots, correctionFactor, true);
		return;
	}

	// Also prepare OpenFHE's full-slot bootstrap tables for the CPU correctness fallback.
	auto dim1Full = dim1;
	context->EvalBootstrapSetup(levelBudget, std::move(dim1Full), context->GetRingDimension() / 2, correctionFactor, true);
	context->EvalBootstrapSetup(levelBudget, std::move(dim1), slots, correctionFactor, precompute, btsfirstboot, modall);
}

void CryptoContextImpl<DCRTPoly>::EvalBootstrapKeyGen(const PrivateKey<DCRTPoly>& secretKey, uint32_t slots) {
	FIDESlib::CudaNvtxRange r("API");

	if (this->loaded) {
		OPENFHE_THROW("Context is already loaded");
	}

	auto& skImpl  = std::any_cast<const lbcrypto::PrivateKey<lbcrypto::DCRTPoly>&>(secretKey->pimpl);

	this->slots_bootstrap.push_back(slots);

	auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	context->EvalBootstrapKeyGen(skImpl, context->GetRingDimension() / 2);
	context->EvalBootstrapKeyGen(skImpl, slots);
	FIDESlib::CKKS::GenBootstrapKeys(skImpl, slots, this->keyDist == fideslib::SPARSE_ENCAPSULATED);
}

// ---- Serialization ----

bool CryptoContextImpl<DCRTPoly>::SerializeEvalMultKey(std::ostream& ser, const fideslib::SerType& sertype, const std::string& keyTag) {
	FIDESlib::CudaNvtxRange r("API");
	bool res;
	switch (sertype) {
	case fideslib::SerType::BINARY:
		res = lbcrypto::CryptoContextImpl<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>::SerializeEvalMultKey(
		  ser, lbcrypto::SerType::BINARY, keyTag);
		break;
	case fideslib::SerType::JSON:
		res = lbcrypto::CryptoContextImpl<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>::SerializeEvalMultKey(
		  ser, lbcrypto::SerType::JSON, keyTag);
		break;
	default: OPENFHE_THROW("Unsupported serialization type");
	}

	return res;
}

bool CryptoContextImpl<DCRTPoly>::SerializeEvalAutomorphismKey(std::ostream& ser, const SerType& sertype, const std::string& keyTag) {
	FIDESlib::CudaNvtxRange r("API");
	bool res;
	switch (sertype) {
	case SerType::BINARY:
		res = lbcrypto::CryptoContextImpl<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>::SerializeEvalAutomorphismKey(
		  ser, lbcrypto::SerType::BINARY, keyTag);
		break;
	case SerType::JSON:
		res = lbcrypto::CryptoContextImpl<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>::SerializeEvalAutomorphismKey(
		  ser, lbcrypto::SerType::JSON, keyTag);
		break;
	default: OPENFHE_THROW("Unsupported serialization type");
	}

	return res;
}

// ---- Deserialization ----

bool CryptoContextImpl<DCRTPoly>::DeserializeEvalMultKey(std::istream& ser, const SerType& sertype) const {
	FIDESlib::CudaNvtxRange r("API");

	if (!this->devices.empty() && this->loaded) {
		OPENFHE_THROW("DeserializeEvalMultKey must be called before LoadContext");
	}

	bool res;
	switch (sertype) {
	case SerType::BINARY:
		res = lbcrypto::CryptoContextImpl<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>::DeserializeEvalMultKey(
		  ser, lbcrypto::SerType::BINARY);
		break;
	case SerType::JSON:
		res = lbcrypto::CryptoContextImpl<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>::DeserializeEvalMultKey(
		  ser, lbcrypto::SerType::JSON);
		break;
	default: OPENFHE_THROW("Unsupported serialization type");
	}

	return res;
}

bool CryptoContextImpl<DCRTPoly>::DeserializeEvalAutomorphismKey(std::istream& ser, const SerType& sertype) const {
	FIDESlib::CudaNvtxRange r("API");

	if (!this->devices.empty() && this->loaded) {
		OPENFHE_THROW("DeserializeEvalAutomorphismKey must be called before LoadContext");
	}

	bool res;
	switch (sertype) {
	case SerType::BINARY:
		res = lbcrypto::CryptoContextImpl<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>::DeserializeEvalAutomorphismKey(
		  ser, lbcrypto::SerType::BINARY);
		break;
	case SerType::JSON:
		res = lbcrypto::CryptoContextImpl<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>::DeserializeEvalAutomorphismKey(
		  ser, lbcrypto::SerType::JSON);
		break;
	default: OPENFHE_THROW("Unsupported serialization type");
	}

	return res;
}

// ---- Encoding ----

Plaintext CryptoContextImpl<DCRTPoly>::MakeCKKSPackedPlaintext(const std::vector<std::complex<double>>& value,
  size_t noiseScaleDeg,
  uint32_t level,
  const std::shared_ptr<void> params,
  uint32_t slots) {
	FIDESlib::CudaNvtxRange r("API");

	auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	auto pt		  = context->MakeCKKSPackedPlaintext(value, noiseScaleDeg, level, nullptr, slots);

	Plaintext plaintext = std::make_shared<PlaintextImpl>(this->self_reference.lock());
	plaintext->cpu		= std::make_any<lbcrypto::Plaintext>(pt);
	plaintext->loaded	= false;

	if (this->devices.empty() || !this->auto_load_plaintexts) {
		return plaintext;
	}

	this->LoadPlaintext(plaintext);

	return plaintext;
}

Plaintext
CryptoContextImpl<DCRTPoly>::MakeCKKSPackedPlaintext(const std::vector<double>& value, size_t noiseScaleDeg, uint32_t level, const std::shared_ptr<void> params, uint32_t slots) {
	FIDESlib::CudaNvtxRange r("API");

	auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	auto pt		  = context->MakeCKKSPackedPlaintext(value, noiseScaleDeg, level, nullptr, slots);

	Plaintext plaintext = std::make_shared<PlaintextImpl>(this->self_reference.lock());
	plaintext->cpu		= std::make_any<lbcrypto::Plaintext>(pt);
	plaintext->loaded	= false;

	if (this->devices.empty() || !this->auto_load_plaintexts) {
		return plaintext;
	}

	this->LoadPlaintext(plaintext);

	return plaintext;
}

// ---- Encryption ----

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::Encrypt(Plaintext& pt, const PublicKey<DCRTPoly>& pk) {
	FIDESlib::CudaNvtxRange r("API");

	auto& context	   = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	const auto& pkImpl = std::any_cast<const lbcrypto::PublicKey<lbcrypto::DCRTPoly>&>(pk->pimpl);
	const auto& ptImpl = std::any_cast<lbcrypto::Plaintext&>(pt->cpu);

	auto ct							= context->Encrypt(pkImpl, ptImpl);
	Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
	ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);

	if (this->devices.empty() || !this->auto_load_ciphertexts) {
		return ciphertext;
	}

	this->LoadCiphertext(ciphertext);

	return ciphertext;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::Encrypt(const PublicKey<DCRTPoly>& pk, Plaintext& pt) {
	FIDESlib::CudaNvtxRange r("API");
	return Encrypt(pt, pk);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::Encrypt(Plaintext& pt, const PrivateKey<DCRTPoly>& sk) {
	FIDESlib::CudaNvtxRange r("API");

	auto& context	   = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	const auto& skImpl = std::any_cast<const lbcrypto::PrivateKey<lbcrypto::DCRTPoly>&>(sk->pimpl);
	const auto& ptImpl = std::any_cast<lbcrypto::Plaintext&>(pt->cpu);

	auto ct							= context->Encrypt(skImpl, ptImpl);
	Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
	ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);

	if (this->devices.empty() || !this->auto_load_ciphertexts) {
		return ciphertext;
	}

	this->LoadCiphertext(ciphertext);

	return ciphertext;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::Encrypt(const PrivateKey<DCRTPoly>& sk, Plaintext& pt) {
	FIDESlib::CudaNvtxRange r("API");
	return Encrypt(pt, sk);
}

DecryptResult CryptoContextImpl<DCRTPoly>::Decrypt(Ciphertext<DCRTPoly>& ct, const PrivateKey<DCRTPoly>& sk, Plaintext* pt) {
	FIDESlib::CudaNvtxRange r("API");

	if (pt == nullptr) {
		OPENFHE_THROW("Plaintext pointer is null");
	}

	auto& context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);

	if (ct->loaded) {
		EnsureMutableCpuCiphertext(ct);
	}

	auto& ct_cpu = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);

	// Copy ciphertext to CPU if needed.
	if (ct->loaded) {
		auto ct_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));
		FIDESlib::CKKS::RawCipherText raw_ct;
		ct_gpu->store(raw_ct);

		// Check if CPU ciphertext has enough levels to hold GPU ciphertext.
		size_t cpu_levels = ct_cpu->GetElements()[0].GetAllElements().size();
		size_t gpu_levels = raw_ct.numRes;

		if (cpu_levels < gpu_levels) {
			// Create a fresh ciphertext at the top level with enough space
			std::vector<double> dummy(1, 0.0);
			auto pt_dummy = context->MakeCKKSPackedPlaintext(dummy, 1, this->multiplicative_depth - ct_gpu->getLevel());
			auto& skImpl  = std::any_cast<const lbcrypto::PrivateKey<lbcrypto::DCRTPoly>&>(sk->pimpl);
			ct_cpu		  = context->Encrypt(skImpl, pt_dummy);
		}

		// Overwrite cpu ct with the data from GPU.
		FIDESlib::CKKS::GetOpenFHECipherText(ct_cpu, raw_ct);
	}

	auto& skImpl = std::any_cast<const lbcrypto::PrivateKey<lbcrypto::DCRTPoly>&>(sk->pimpl);
	lbcrypto::Plaintext ptImpl;
	auto res = context->Decrypt(skImpl, ct_cpu, &ptImpl);

	if (pt->get() != nullptr) {

		if ((*pt)->loaded && !this->devices.empty()) {
			OPENFHE_THROW("Inconsistent state: Plaintext is marked as loaded but no devices are available");
		}
		if ((*pt)->loaded && !this->EvictDevicePlaintext((*pt)->gpu)) {
			OPENFHE_THROW("Plaintext eviction error: could not evict Plaintext from device");
		}

		(*pt)->cpu	  = std::make_any<lbcrypto::Plaintext>(std::move(ptImpl));
		(*pt)->loaded = false;
		(*pt)->gpu	  = 0;
	} else {
		*pt			  = std::make_shared<PlaintextImpl>();
		(*pt)->cpu	  = std::make_any<lbcrypto::Plaintext>(std::move(ptImpl));
		(*pt)->loaded = false;
		(*pt)->gpu	  = 0;
	}

	DecryptResult result{};
	result.isValid		 = res.isValid;
	result.messageLength = res.messageLength;
	return result;
}

DecryptResult CryptoContextImpl<DCRTPoly>::Decrypt(const PrivateKey<DCRTPoly>& sk, Ciphertext<DCRTPoly>& ct, Plaintext* pt) {
	FIDESlib::CudaNvtxRange r("API");
	return Decrypt(ct, sk, pt);
}

// ---- Operations ----

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalNegate(const Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {
		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto ct							= context->EvalNegate(ctImpl);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	res_gpu->multScalar(-1.0);
	return result;
}

void CryptoContextImpl<DCRTPoly>::EvalNegateInPlace(Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct);
		auto& ctImpl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		context->EvalNegateInPlace(ctImpl);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ct);

	auto ct_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));
	ct_gpu->multScalar(-1.0);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalAdd(const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ct1Impl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		auto& ct2Impl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct2->cpu);
		auto ct							= context->EvalAdd(ct1Impl, ct2Impl);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct1));
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct2));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct1);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	auto ct2_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct2->gpu));
	res_gpu->add(*ct2_gpu);

	return result;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalAdd(const Ciphertext<DCRTPoly>& ct, Plaintext& pt) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {
		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto& ptImpl					= std::any_cast<lbcrypto::Plaintext&>(pt->cpu);
		auto ct							= context->EvalAdd(ctImpl, ptImpl);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));
	this->LoadPlaintext(pt);

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	auto pt_gpu					= std::static_pointer_cast<FIDESlib::CKKS::Plaintext>(this->GetDevicePlaintext(pt->gpu));
	res_gpu->addPt(*pt_gpu);

	return result;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalAdd(Plaintext& pt, const Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalAdd(ct, pt);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalAdd(const Ciphertext<DCRTPoly>& ct, double scalar) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {
		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto ct							= context->EvalAdd(ctImpl, scalar);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	res_gpu->addScalar(scalar);

	return result;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalAdd(double scalar, const Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalAdd(ct, scalar);
}

void CryptoContextImpl<DCRTPoly>::EvalAddInPlace(Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct1);
		auto& ct1Impl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		auto& ct2Impl = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct2->cpu);
		context->EvalAddInPlace(ct1Impl, ct2Impl);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ct1);
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct2));

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct1->gpu));
	auto ct2_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct2->gpu));
	res_gpu->add(*ct2_gpu);
}

void CryptoContextImpl<DCRTPoly>::EvalAddInPlace(Ciphertext<DCRTPoly>& ct1, Plaintext& pt) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct1);
		auto& ct1Impl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		auto& ptImpl  = std::any_cast<lbcrypto::Plaintext&>(pt->cpu);
		context->EvalAddInPlace(ct1Impl, ptImpl);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ct1);
	this->LoadPlaintext(pt);

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct1->gpu));
	auto pt_gpu	 = std::static_pointer_cast<FIDESlib::CKKS::Plaintext>(this->GetDevicePlaintext(pt->gpu));
	res_gpu->addPt(*pt_gpu);
}

void CryptoContextImpl<DCRTPoly>::EvalAddInPlace(Plaintext& pt, Ciphertext<DCRTPoly>& ct1) {
	FIDESlib::CudaNvtxRange r("API");
	EvalAddInPlace(ct1, pt);
}

void CryptoContextImpl<DCRTPoly>::EvalAddInPlace(Ciphertext<DCRTPoly>& ct1, double scalar) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct1);
		auto& ct1Impl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		context->EvalAddInPlace(ct1Impl, scalar);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ct1);

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct1->gpu));
	res_gpu->addScalar(scalar);
}

void CryptoContextImpl<DCRTPoly>::EvalAddInPlace(double scalar, Ciphertext<DCRTPoly>& ct1) {
	FIDESlib::CudaNvtxRange r("API");
	EvalAddInPlace(ct1, scalar);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalAddMutable(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalAdd(ct1, ct2);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalAddMutable(Ciphertext<DCRTPoly>& ct, Plaintext& pt) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalAdd(ct, pt);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalAddMutable(Plaintext& pt, Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalAdd(ct, pt);
}

void CryptoContextImpl<DCRTPoly>::EvalAddMutableInPlace(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2) {
	FIDESlib::CudaNvtxRange r("API");
	EvalAddInPlace(ct1, ct2);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalAddMany(const std::vector<Ciphertext<DCRTPoly>>& ciphertexts) {
	FIDESlib::CudaNvtxRange r("API");

	if (ciphertexts.empty()) {
		OPENFHE_THROW("EvalAddMany: input ciphertext vector is empty");
	}

	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		std::vector<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>> ctImpls;
		ctImpls.reserve(ciphertexts.size());
		for (const auto& ct : ciphertexts) {
			ctImpls.push_back(std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu));
		}
		auto ct							= context->EvalAddMany(ctImpls);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.

	for (const auto& ct : ciphertexts) {
		this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));
	}

	// Initialize result with the first ciphertext.
	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ciphertexts[0]);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));

	const size_t inSize = ciphertexts.size();
	const size_t lim	= inSize * 2 - 2;
	std::vector<Ciphertext<DCRTPoly>> ciphertextSumVec;
	ciphertextSumVec.resize(inSize - 1);
	size_t ctrIndex = 0;

	for (size_t i = 0; i < lim; i = i + 2) {
		ciphertextSumVec[ctrIndex++] =
		  this->EvalAdd(i < inSize ? ciphertexts[i] : ciphertextSumVec[i - inSize], i + 1 < inSize ? ciphertexts[i + 1] : ciphertextSumVec[i + 1 - inSize]);
	}

	return ciphertextSumVec.back();
}

void CryptoContextImpl<DCRTPoly>::EvalAddManyInPlace(std::vector<Ciphertext<DCRTPoly>>& ciphertexts) {
	FIDESlib::CudaNvtxRange r("API");

	if (ciphertexts.empty()) {
		OPENFHE_THROW("EvalAddManyInPlace: input ciphertext vector is empty");
	}

	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		std::vector<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>> ctImpls;
		ctImpls.reserve(ciphertexts.size());
		for (const auto& ct : ciphertexts) {
			ctImpls.push_back(std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu));
		}
		context->EvalAddManyInPlace(ctImpls);
		ciphertexts[0]->cpu = std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ctImpls[0]);
		return;
	}

	// GPU path.

	for (const auto& ct : ciphertexts) {
		this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));
	}

	for (size_t j = 1; j < ciphertexts.size(); j = j * 2) {
		for (size_t i = 0; i < ciphertexts.size(); i = i + 2 * j) {
			if ((i + j) < ciphertexts.size()) {
				if (ciphertexts[i] != nullptr && ciphertexts[i + j] != nullptr) {
					this->EvalAddInPlace(ciphertexts[i], ciphertexts[i + j]);
				} else if (ciphertexts[i] == nullptr && ciphertexts[i + j] != nullptr) {
					ciphertexts[i] = ciphertexts[i + j];
				}
			}
		}
	}
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalSub(const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ct1Impl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		auto& ct2Impl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct2->cpu);
		auto ct							= context->EvalSub(ct1Impl, ct2Impl);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct1));
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct2));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct1);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	auto ct2_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct2->gpu));
	res_gpu->sub(*ct2_gpu);

	return result;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalSub(const Ciphertext<DCRTPoly>& ct, Plaintext& pt) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto& ptImpl					= std::any_cast<lbcrypto::Plaintext&>(pt->cpu);
		auto ct							= context->EvalSub(ctImpl, ptImpl);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));
	this->LoadPlaintext(pt);

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	auto pt_gpu					= std::static_pointer_cast<FIDESlib::CKKS::Plaintext>(this->GetDevicePlaintext(pt->gpu));
	res_gpu->subPt(*pt_gpu);

	return result;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalSub(Plaintext& pt, const Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto& ptImpl					= std::any_cast<lbcrypto::Plaintext&>(pt->cpu);
		auto ct							= context->EvalSub(ptImpl, ctImpl);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));
	this->LoadPlaintext(pt);

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	auto pt_gpu					= std::static_pointer_cast<FIDESlib::CKKS::Plaintext>(this->GetDevicePlaintext(pt->gpu));
	res_gpu->multScalar(-1.0);
	res_gpu->addPt(*pt_gpu);

	return result;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalSub(const Ciphertext<DCRTPoly>& ct, double scalar) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto ct							= context->EvalSub(ctImpl, scalar);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	res_gpu->addScalar(-scalar);

	return result;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalSub(double scalar, const Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto ct							= context->EvalSub(scalar, ctImpl);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	res_gpu->multScalar(-1.0);
	res_gpu->addScalar(scalar);
	res_gpu->multScalar(-1.0);

	return result;
}

void CryptoContextImpl<DCRTPoly>::EvalSubInPlace(Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct1);
		auto& ct1Impl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		auto& ct2Impl = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct2->cpu);
		context->EvalSubInPlace(ct1Impl, ct2Impl);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ct1);
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct2));

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct1->gpu));
	auto ct2_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct2->gpu));
	res_gpu->sub(*ct2_gpu);
}

void CryptoContextImpl<DCRTPoly>::EvalSubInPlace(Ciphertext<DCRTPoly>& ct1, double scalar) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct1);
		auto& ct1Impl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		context->EvalSubInPlace(ct1Impl, scalar);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ct1);

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct1->gpu));
	res_gpu->addScalar(-scalar);
}

void CryptoContextImpl<DCRTPoly>::EvalSubInPlace(double scalar, Ciphertext<DCRTPoly>& ct1) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct1);
		auto& ct1Impl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		context->EvalSubInPlace(scalar, ct1Impl);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ct1);

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct1->gpu));
	res_gpu->multScalar(-1.0);
	res_gpu->addScalar(scalar);
	res_gpu->multScalar(-1.0);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalSubMutable(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalSub(ct1, ct2);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalSubMutable(Ciphertext<DCRTPoly>& ct, Plaintext& pt) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalSub(ct, pt);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalSubMutable(Plaintext& pt, Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalSub(pt, ct);
}

void CryptoContextImpl<DCRTPoly>::EvalSubMutableInPlace(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2) {
	FIDESlib::CudaNvtxRange r("API");
	EvalSubInPlace(ct1, ct2);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalMult(const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ct1Impl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		auto& ct2Impl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct2->cpu);
		auto ct							= context->EvalMult(ct1Impl, ct2Impl);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct1));
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct2));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct1);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	auto ct2_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct2->gpu));
	res_gpu->mult(*ct2_gpu);

	return result;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalMult(const Ciphertext<DCRTPoly>& ct1, Plaintext& pt) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ct1Impl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		auto& ptImpl					= std::any_cast<const lbcrypto::ConstPlaintext&>(pt->cpu);
		auto ct							= context->EvalMult(ct1Impl, ptImpl);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct1));
	this->LoadPlaintext(pt);

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct1);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	auto pt_gpu					= std::static_pointer_cast<FIDESlib::CKKS::Plaintext>(this->GetDevicePlaintext(pt->gpu));
	res_gpu->multPt(*pt_gpu);

	return result;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalMult(Plaintext& pt, const Ciphertext<DCRTPoly>& ct1) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalMult(ct1, pt);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalMult(const Ciphertext<DCRTPoly>& ct1, double scalar) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ct1Impl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		auto ct							= context->EvalMult(ct1Impl, scalar);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct1));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct1);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	res_gpu->multScalar(scalar);

	return result;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalMult(double scalar, const Ciphertext<DCRTPoly>& ct1) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalMult(ct1, scalar);
}

// [inplace] ct x ct in-place mult (relin path identical to EvalMult, minus the result deep copy).
void CryptoContextImpl<DCRTPoly>::EvalMultInPlace(Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct1);
		auto& ct1Impl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		auto& ct2Impl = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct2->cpu);
		auto res	  = context->EvalMult(ct1Impl, ct2Impl);
		ct1->cpu	  = std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(res);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ct1);
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct2));

	auto ct1_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct1->gpu));
	auto ct2_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct2->gpu));
	ct1_gpu->mult(*ct2_gpu);
}

void CryptoContextImpl<DCRTPoly>::EvalMultInPlace(Ciphertext<DCRTPoly>& ct1, Plaintext& pt) {
	FIDESlib::CudaNvtxRange r("API");

	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct1);
		auto& ct1Impl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		auto& ptImpl  = std::any_cast<const lbcrypto::ConstPlaintext&>(pt->cpu);
		auto res	  = context->EvalMult(ct1Impl, ptImpl);
		ct1->cpu	  = std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(res);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ct1);
	this->LoadPlaintext(pt);

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct1->gpu));
	auto pt_gpu	 = std::static_pointer_cast<FIDESlib::CKKS::Plaintext>(this->GetDevicePlaintext(pt->gpu));
	res_gpu->multPt(*pt_gpu);
}

void CryptoContextImpl<DCRTPoly>::EvalMultInPlace(Ciphertext<DCRTPoly>& ct1, double scalar) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct1);
		auto& ct1Impl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		context->EvalMultInPlace(ct1Impl, scalar);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ct1);

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct1->gpu));
	res_gpu->multScalar(scalar);
}

void CryptoContextImpl<DCRTPoly>::EvalMultInPlace(double scalar, Ciphertext<DCRTPoly>& ct1) {
	FIDESlib::CudaNvtxRange r("API");
	EvalMultInPlace(ct1, scalar);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalMultMutable(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalMult(ct1, ct2);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalMultMutable(Ciphertext<DCRTPoly>& ct, Plaintext& pt) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalMult(ct, pt);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalMultMutable(Plaintext& pt, Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalMult(ct, pt);
}

void CryptoContextImpl<DCRTPoly>::EvalMultMutableInPlace(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {
		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct1);
		EnsureMutableCpuCiphertext(ct2);
		auto& ct1Impl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
		auto& ct2Impl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct2->cpu);
		context->EvalMultMutableInPlace(ct1Impl, ct2Impl);
		return;
	}

	this->LoadCiphertext(ct1);
	this->LoadCiphertext(ct2);

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct1->gpu));
	auto ct2_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct2->gpu));
	res_gpu->mult(*ct2_gpu);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalSquare(const Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {
		auto& context					= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl					= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto ct							= context->EvalSquare(ctImpl);
		Ciphertext<DCRTPoly> ciphertext = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		ciphertext->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return ciphertext;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	res_gpu->square();

	return result;
}

void CryptoContextImpl<DCRTPoly>::EvalSquareInPlace(Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct);
		auto& ctImpl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		context->EvalSquareInPlace(ctImpl);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ct);

	auto ct_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));
	ct_gpu->square();
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalSquareMutable(Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");
	return EvalSquare(ct);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalRotate(const Ciphertext<DCRTPoly>& ciphertext, int32_t index) {
	FIDESlib::CudaNvtxRange r("API");

	{
		FIDESlib::CudaNvtxRange r("API_fallback");
		// Fall back to CPU.
		if (this->devices.empty()) {

			auto& context				= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
			auto& ctImpl				= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ciphertext->cpu);
			auto ct						= context->EvalRotate(ctImpl, index);
			Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
			result->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
			return result;
		}
	}
	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ciphertext));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ciphertext);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	res_gpu->rotate(index);

	return result;
}

void CryptoContextImpl<DCRTPoly>::EvalRotateInPlace(Ciphertext<DCRTPoly>& ciphertext, int32_t index) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {
		auto& context	= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl	= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ciphertext->cpu);
		auto ct			= context->EvalRotate(ctImpl, index);
		ciphertext->cpu = std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ciphertext);

	auto ct_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ciphertext->gpu));
	ct_gpu->rotate(index);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalConjugate(const Ciphertext<DCRTPoly>& ciphertext) {
	FIDESlib::CudaNvtxRange r("API");
	if (this->devices.empty()) {
		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto ctImpl = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ciphertext->cpu);
		auto& evalKeys = context->GetEvalAutomorphismKeyMap(ctImpl->GetKeyTag());
		auto ct = context->EvalAutomorphism(ctImpl,
		  2 * static_cast<uint32_t>(context->GetRingDimension()) - 1,
		  evalKeys);
		Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		result->cpu = std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return result;
	}
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ciphertext));
	auto src_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ciphertext->gpu));
	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ciphertext);
	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	res_gpu->conjugate(*src_gpu);
	return result;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalMultMonomial(const Ciphertext<DCRTPoly>& ciphertext, int32_t power) {
	FIDESlib::CudaNvtxRange r("API");
	if (this->devices.empty())
		OPENFHE_THROW("EvalMultMonomial is implemented only by the FIDESlib GPU path");
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ciphertext));
	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ciphertext);
	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	res_gpu->multMonomial(power);
	return result;
}

// [s11-shbatch] Batched rotation: cross product out[c*n + j] = EvalRotate(inputs[c], indexes[j]).
// One SHARED rotation key per index, applied across all inputs. Wraps the validated
// RNSPoly::fusedHoistedRotateBatch (bit-exact both axes, self-synchronizing after the LimbPartitionBatch
// stream-wait fix). Batches the shard-loop rotate ladders into ONE kernel launch (×(K*n) grids, ÷ api ops).
// indexes MUST be nonzero (identity/index-0 has no rotation key; the caller handles a sh==0 shard by copy).
// All inputs must share a level (same op trajectory across shards). See docs/superpowers/2026-07-09-session11-*.
std::vector<Ciphertext<DCRTPoly>> CryptoContextImpl<DCRTPoly>::EvalRotateBatch(
  const std::vector<Ciphertext<DCRTPoly>>& inputs, const std::vector<int32_t>& indexes) {
	FIDESlib::CudaNvtxRange r("API");
	const int K = (int)inputs.size();
	const int n = (int)indexes.size();
	std::vector<Ciphertext<DCRTPoly>> results;
	results.resize((size_t)K * n);
	if (K == 0 || n == 0)
		return results;

	// CPU / no-device fallback: sequential rotates (same cross-product order).
	// [s11-shbatch] WM_RB_SEQ diagnostic: force the same sequential path on GPU to isolate wiring (Prot_sb/nmexp_pre)
	// from the batched primitive at production crypto scale. If M1a passes under this and fails without, the
	// primitive (not the caller wiring) is the defect.
	static const bool RB_SEQ = getenv("WM_RB_SEQ") != nullptr;
	if (this->devices.empty() || RB_SEQ) {
		for (int c = 0; c < K; ++c)
			for (int j = 0; j < n; ++j)
				results[(size_t)c * n + j] = EvalRotate(inputs[c], indexes[j]);
		return results;
	}

	// [s11-shbatch] ODD stride (=#input cts) >= 3 hits a value-dependent single-ct precision corruption in the
	// fused kernel's odd-block.z path (validated: K in {3,5,7} corrupt one output; even-padding only RELOCATES
	// it, it does NOT fix it). Even K (2,4,6,8..) and K=1 are bit-exact. Route odd K>=3 through sequential singles
	// (proven safe). The shard loop only uses K=1 (nmexp stage-1) and K=64 (ladders) — both even — so this is
	// a defensive fallback, not a hot path. Kernel odd-block.z fix deferred (see design doc / memory).
	if (K >= 3 && (K % 2 == 1)) {
		for (int c = 0; c < K; ++c)
			for (int j = 0; j < n; ++j)
				results[(size_t)c * n + j] = EvalRotate(inputs[c], indexes[j]);
		return results;
	}

	auto& context_gpu = std::any_cast<FIDESlib::CKKS::Context&>(this->gpu);

	// [s11-shbatch] Barrier before acquiring inputs: the input ciphertexts are typically the fresh result of a
	// preceding op (bootstrap/rescale/BG or the nmexp/ladder feeder) with device work STILL IN FLIGHT across many
	// streams (main + digit + special limbs). Deep-copying/moduping them before that completes captures stale
	// limbs -> batch outputs go -nan (non-deterministic race; ~50% isolated, ~100% in the deep production pipeline).
	// NOTE: this->Synchronize() early-returns when this->devices is empty / !loaded (a no-op in some call contexts),
	// so we sync UNCONDITIONALLY and MGPU-aware. TODO(M1b): replace with an async per-stream wait so the ladder's
	// many EvalRotateBatch calls don't each stall the pipeline.
	{
		static bool once = false;
		if (!once) {
			once = true;
			fprintf(stderr, "[s11-shbatch] EvalRotateBatch sync: devices=%zu loaded=%d\n", this->devices.size(), (int)this->loaded);
		}
		int cur = 0;
		cudaGetDevice(&cur);
		if (!this->devices.empty()) {
			for (const auto& d : this->devices) {
				cudaSetDevice(d);
				cudaDeviceSynchronize();
			}
			cudaSetDevice(cur);
		} else {
			cudaDeviceSynchronize();
		}
	}

	// Working copies of the inputs: modup() mutates c1 (adds digit limbs) in place, so operate on registered
	// deep-copies and never disturb the caller's ciphertexts.
	std::vector<std::shared_ptr<FIDESlib::CKKS::Ciphertext>> gwork(K);
	std::vector<Ciphertext<DCRTPoly>> work(K);
	for (int c = 0; c < K; ++c) {
		this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(inputs[c]));
		work[c] = std::make_shared<CiphertextImpl<DCRTPoly>>(*inputs[c]);
		// [s11-shbatch] The batched KS primitive requires NoiseScaleDeg==1 (like the conv batch path, which
		// rescales to nsd=1 before LTdotProductPtBatch). Production inputs (post-BG under FLEXIBLEAUTO) arrive at
		// nsd=2 -> the batch kernel produces garbage/-nan while single EvalRotate tolerates nsd. Rescaling here is
		// value-identical: the consumer (nmexp_pre's pmul) rescales to nsd=1 anyway, and rescale commutes with rotate.
		while (work[c]->GetNoiseScaleDeg() > 1)
			this->RescaleInPlace(work[c]);
		gwork[c] = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(work[c]->gpu));
		// NB: modup is deferred until AFTER the outputs are copied from work[c] — copying a modup'd ct would give
		// the OUTPUT a digit-limb / SetModUp starting state (-> -nan). See the output loop below.
	}
	const int lvl = gwork[0]->getLevel();

	// One shared rotation ksk per index (raw step; the primitive applies automorph_index_precomp internally).
	std::vector<FIDESlib::CKKS::RNSPoly*> ksk_a, ksk_b;
	ksk_a.reserve(n);
	ksk_b.reserve(n);
	for (int j = 0; j < n; ++j) {
		int actual_index;
		auto& ksk = (*context_gpu).GetRotationKey(indexes[j], gwork[0]->keyID, gwork[0]->slots, actual_index);
		ksk_a.push_back(&ksk.a);
		ksk_b.push_back(&ksk.b);
	}

	// Outputs: fresh registered cts, prepped to the input level with special limbs (the primitive writes
	// mod-up results but does not allocate special limbs — the caller must, per the validated protocol).
	std::vector<std::shared_ptr<FIDESlib::CKKS::Ciphertext>> gout((size_t)K * n);
	for (int c = 0; c < K; ++c) {
		for (int j = 0; j < n; ++j) {
			const size_t o = (size_t)c * n + j;
			// [s11-shbatch] Build the output from the RESCALED work copy (nsd==1, at `lvl`), NOT the raw input
			// (nsd may be 2, level higher). Copying the raw input gave the output nsd=2 metadata while the kernel
			// wrote nsd=1 data -> the rotate+moddown landed one level too low vs sequential EvalRotate, breaking
			// the downstream boot/level choreography. Matching the work copy's (level,nsd) keeps the trajectory identical.
			results[o] = std::make_shared<CiphertextImpl<DCRTPoly>>(*work[c]);
			gout[o]	   = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(results[o]->gpu));
			gout[o]->growToLevel(lvl);
			gout[o]->dropToLevel(lvl, true);
			gout[o]->c0.generateSpecialLimbs(false, false);
			gout[o]->c1.generateSpecialLimbs(false, false);
		}
	}

	// Now that the (clean, un-modup'd) outputs are copied, modup each input's c1 for the batched KS.
	for (int c = 0; c < K; ++c)
		gwork[c]->c1.modup();

	// Interleaved [c0,c1] pointer arrays. stride = number of input cts (kernel indexes cts by threadIdx.z).
	std::vector<FIDESlib::CKKS::RNSPoly*> in_ptrs, out_ptrs;
	in_ptrs.reserve((size_t)2 * K);
	out_ptrs.reserve((size_t)2 * K * n);
	for (int c = 0; c < K; ++c) {
		in_ptrs.push_back(&gwork[c]->c0);
		in_ptrs.push_back(&gwork[c]->c1);
	}
	for (size_t o = 0; o < (size_t)K * n; ++o) {
		out_ptrs.push_back(&gout[o]->c0);
		out_ptrs.push_back(&gout[o]->c1);
	}

	std::vector<int> idx(indexes.begin(), indexes.end());
	FIDESlib::CKKS::RNSPoly::fusedHoistedRotateBatch(out_ptrs, in_ptrs, ksk_a, ksk_b, idx, /*stride=*/K, 1.0, false);

	for (size_t o = 0; o < (size_t)K * n; ++o)
		gout[o]->modDown(false);

	return results;
}

std::shared_ptr<void> CryptoContextImpl<DCRTPoly>::EvalFastRotationPrecompute(const Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl  = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		return context->EvalFastRotationPrecompute(ctImpl);
	}

	// GPU path not needed.

	return nullptr;
}

#include <core/math/hal/bigintdyn/ubintdyn.h>

Ciphertext<DCRTPoly>
CryptoContextImpl<DCRTPoly>::EvalFastRotation(const Ciphertext<DCRTPoly>& ct, const int32_t index, const uint32_t m, const std::shared_ptr<void>& precomp) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl  = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto casted	  = std::static_pointer_cast<std::vector<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>>(precomp);
		Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		result->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(context->EvalFastRotation(ctImpl, index, m, casted));
		return result;
	}

	// GPU path. Inefficient for only one rotation.

	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	auto ct_gpu					= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));
	res_gpu->copy(*ct_gpu);
	res_gpu->rotate((int)index, true);

	return result;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalFastRotationExt(const Ciphertext<DCRTPoly>& ct, const int32_t index, const std::shared_ptr<void>& digits, bool addFirst) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl  = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto casted	  = std::static_pointer_cast<std::vector<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>>(digits);
		Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		result->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(context->EvalFastRotationExt(ctImpl, index, casted, addFirst));
		return result;
	}

	// GPU path. Inefficient for only one rotation.

	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	auto ct_gpu					= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));
	// ct_gpu->rotate((int)index, false);
	res_gpu->copy(*ct_gpu);
	res_gpu->rotate((int)index, false);

	return result;
}

std::vector<Ciphertext<DCRTPoly>>
CryptoContextImpl<DCRTPoly>::EvalFastRotation(const Ciphertext<DCRTPoly>& ct, const std::vector<int32_t>& indices, const uint32_t m, const std::shared_ptr<void>& precomp) {
	FIDESlib::CudaNvtxRange r("API");

	std::vector<Ciphertext<DCRTPoly>> results;

	// Fall back to CPU.
	if (this->devices.empty()) {
		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl  = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto casted	  = std::static_pointer_cast<std::vector<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>>(precomp);

		for (const auto& index : indices) {
			Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
			result->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(context->EvalFastRotation(ctImpl, index, m, casted));
			results.push_back(result);
		}
		return results;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));

	auto ct_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));

	// Create result ciphertexts.
	std::vector<FIDESlib::CKKS::Ciphertext*> results_gpu;
	std::vector<int32_t> indices_real;
	for (int indice : indices) {
		Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);

		if (indice != 0) {
			indices_real.push_back(indice);
			auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
			results_gpu.push_back(res_gpu.get());
		}
		results.push_back(result);
	}

	ct_gpu->rotate_hoisted(indices_real, results_gpu, false);
	return results;
}

std::vector<Ciphertext<DCRTPoly>>
CryptoContextImpl<DCRTPoly>::EvalFastRotationExt(const Ciphertext<DCRTPoly>& ct, const std::vector<int32_t>& indices, const std::shared_ptr<void>& digits, bool addFirst) {
	FIDESlib::CudaNvtxRange r("API");

	std::vector<Ciphertext<DCRTPoly>> results;

	// Fall back to CPU.
	if (this->devices.empty()) {
		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl  = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto casted	  = std::static_pointer_cast<std::vector<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>>(digits);

		for (const auto& index : indices) {
			Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
			result->cpu = std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(context->EvalFastRotationExt(ctImpl, index, casted, addFirst));
			results.push_back(result);
		}
		return results;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));

	auto ct_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));

	std::vector<FIDESlib::CKKS::Ciphertext*> results_gpu;
	std::vector<int32_t> indices_real;
	for (int indice : indices) {
		Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);

		if (indice != 0) {
			indices_real.push_back(indice);
			auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
			results_gpu.push_back(res_gpu.get());
		}
		results.push_back(result);
	}

	ct_gpu->rotate_hoisted(indices_real, results_gpu, true);
	return results;
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalChebyshevSeries(const Ciphertext<DCRTPoly>& ct, std::vector<double>& coeffs, double a, double b) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context				= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl				= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto ct						= context->EvalChebyshevSeries(ctImpl, coeffs, a, b);
		Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		result->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return result;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	FIDESlib::CKKS::evalChebyshevSeries(*res_gpu, coeffs, a, b);

	return result;
}

void CryptoContextImpl<DCRTPoly>::EvalChebyshevSeriesInPlace(Ciphertext<DCRTPoly>& ct, std::vector<double>& coeffs, double a, double b) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct);
		auto& ctImpl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
		auto res	 = context->EvalChebyshevSeries(ctImpl, coeffs, a, b);
		ct->cpu		 = std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(res);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ct);

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));
	FIDESlib::CKKS::evalChebyshevSeries(*res_gpu, coeffs, a, b);
}

std::vector<double> CryptoContextImpl<DCRTPoly>::GetChebyshevCoefficients(std::function<double(double)>& func, double a, double b, size_t degree) {
	FIDESlib::CudaNvtxRange r("API");
	return FIDESlib::CKKS::get_chebyshev_coefficients(func, a, b, degree);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::Rescale(const Ciphertext<DCRTPoly>& ciphertext) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context				= std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl				= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ciphertext->cpu);
		auto ct						= context->Rescale(ctImpl);
		Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		result->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return result;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ciphertext));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ciphertext);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));
	res_gpu->rescale();

	return result;
}

void CryptoContextImpl<DCRTPoly>::RescaleInPlace(Ciphertext<DCRTPoly>& ciphertext) {
	FIDESlib::CudaNvtxRange r("API");

	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ciphertext);
		auto& ctImpl	= std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ciphertext->cpu);
		auto ct			= context->Rescale(ctImpl);
		ciphertext->cpu = std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return;
	}

	// GPU path.
	this->LoadCiphertext(ciphertext);

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ciphertext->gpu));
	res_gpu->rescale();
}

void CryptoContextImpl<DCRTPoly>::SetLevel(Ciphertext<DCRTPoly>& ct, size_t level) {
	FIDESlib::CudaNvtxRange r("API");
	ct->SetLevel(level);
}

// [RESTORED GPU BOOTSTRAP 2026-06-24] was OpenFHE CPU fallback (~7s/boot); now real FIDESlib GPU kernel (~60ms)
Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::EvalBootstrap(const Ciphertext<DCRTPoly>& ciphertext, uint32_t numIterations, uint32_t precision, bool prescaled) {
	FIDESlib::CudaNvtxRange r("API");

	auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
	// Fall back to CPU.
	if (this->devices.empty()) {

		auto& ctImpl				= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ciphertext->cpu);
		auto ct						= context->EvalBootstrap(ctImpl, numIterations, precision);
		Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		result->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		return result;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ciphertext));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ciphertext);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));

	FIDESlib::CKKS::Bootstrap(*res_gpu, res_gpu->slots, prescaled);

	return result;
}

// [RESTORED GPU BOOTSTRAP 2026-06-24] was OpenFHE CPU fallback (~7s/boot); now real FIDESlib GPU kernel (~60ms)
void CryptoContextImpl<DCRTPoly>::EvalBootstrapInPlace(Ciphertext<DCRTPoly>& ciphertext,
  uint32_t numIterations,
  uint32_t precision,
  bool prescaled,
  uint32_t slots,
  bool tileSparseInput) {
	FIDESlib::CudaNvtxRange r("API");
	auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);

	// Fall back to CPU.
	if (this->devices.empty()) {
		if (slots != 0) {
			OPENFHE_THROW("Reduced-slot EvalBootstrapInPlace is implemented only by the FIDESlib GPU path");
		}

		auto& ctImpl				= std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ciphertext->cpu);
		auto ct						= context->EvalBootstrap(ctImpl, numIterations, precision);
		Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		result->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(ct);
		ciphertext					= result;
		return;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ciphertext));

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ciphertext->gpu));

	const int fullSlots = res_gpu->slots;
	if (slots != 0 && static_cast<int>(slots) < fullSlots) {
		if (!tileSparseInput || slots == 0 || fullSlots % static_cast<int>(slots) != 0 ||
		    (slots & (slots - 1)) != 0) {
			OPENFHE_THROW("Reduced-slot bootstrap requires a power-of-two divisor and tileSparseInput=true");
		}

		// A full-slot ciphertext whose upper slots were merely masked to zero is
		// not a sparse CKKS ciphertext.  Broadcast constructs the periodic slot
		// representation produced by a genuine slots-wide encoding and changes
		// the internal slot tag before Bootstrap consumes the sparse precompute.
		auto& precomp = res_gpu->cc.GetBootPrecomputation(static_cast<int>(slots));
		FIDESlib::CKKS::Broadcast(*res_gpu,
		  precomp.accumulate_bStep,
		  static_cast<int>(slots),
		  fullSlots);
		if (res_gpu->slots != static_cast<int>(slots)) {
			OPENFHE_THROW("Sparse-input broadcast did not produce the requested slot representation");
		}
		FIDESlib::CKKS::Bootstrap(*res_gpu, static_cast<int>(slots), prescaled);

		// The sparse bootstrap already restores the periodic full-width values;
		// downstream WhiteMamba transforms use the original full-slot context.
		res_gpu->slots = fullSlots;
		return;
	}

	FIDESlib::CKKS::Bootstrap(*res_gpu, fullSlots, prescaled);
}

Ciphertext<DCRTPoly> CryptoContextImpl<DCRTPoly>::AccumulateSum(const Ciphertext<DCRTPoly>& ct, int slots, int stride) {
	FIDESlib::CudaNvtxRange r("API");

	if (this->devices.empty()) {
		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		auto& ctImpl  = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);

		lbcrypto::Ciphertext<lbcrypto::DCRTPoly> result_ct = std::make_shared<lbcrypto::CiphertextImpl<lbcrypto::DCRTPoly>>(ctImpl);

		for (int i = 0; i < log2(slots); i++) {
			int rot_idx = stride * (1 << i);
			auto tmp	= context->EvalRotate(result_ct, rot_idx);
			context->EvalAddInPlace(result_ct, tmp);
		}

		Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(this->self_reference.lock());
		result->cpu					= std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(result_ct);
		return result;
	}

	// GPU path.
	this->LoadCiphertext(const_cast<Ciphertext<DCRTPoly>&>(ct));

	Ciphertext<DCRTPoly> result = std::make_shared<CiphertextImpl<DCRTPoly>>(*ct);
	auto res_gpu				= std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(result->gpu));

	FIDESlib::CKKS::Accumulate(*res_gpu, 4, stride, slots);

	return result;
}

void CryptoContextImpl<DCRTPoly>::AccumulateSumInPlace(Ciphertext<DCRTPoly>& ct, int slots, int stride) {
	FIDESlib::CudaNvtxRange r("API");

	if (this->devices.empty()) {
		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct);
		auto& ctImpl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);

		for (int i = 0; i < log2(slots); i++) {
			int rot_idx = stride * (1 << i);
			auto tmp	= context->EvalRotate(ctImpl, rot_idx);
			context->EvalAddInPlace(ctImpl, tmp);
		}

		return;
	}

	// GPU path.
	this->LoadCiphertext(ct);

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));

	FIDESlib::CKKS::Accumulate(*res_gpu, 4, stride, slots);
}

void CryptoContextImpl<DCRTPoly>::AccumulateSumInPlace(Ciphertext<DCRTPoly>& ct, int slots, int stride, int start) {

	if (this->devices.empty()) {
		auto& context = std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(this->cpu);
		EnsureMutableCpuCiphertext(ct);
		auto& ctImpl = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);

		for (int s = start; s < slots; s <<= 1) {
			int rot_idx = stride * s;
			auto tmp	= context->EvalRotate(ctImpl, rot_idx);
			context->EvalAddInPlace(ctImpl, tmp);
		}

		return;
	}

	// GPU path.
	this->LoadCiphertext(ct);

	auto res_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));

	FIDESlib::CKKS::Accumulate(*res_gpu, 4, stride, slots, start);
}

// [s13-hoist-share] Opaque per-input baby-rotation cache. When a caller runs several ConvolutionTransformInPlace
// calls that share the SAME input ciphertext but different weight diagonals (in_proj: B/C/dt share hn_rep, x/g share
// hn_rep2), it can hand the same handle to all of them: the first call populates the input hoist, the rest reuse it.
namespace {
struct ConvHoistCache {
	std::vector<FIDESlib::CKKS::Ciphertext> fr;
	bool ext = false;
};
} // namespace

void CryptoContextImpl<DCRTPoly>::ConvolutionTransformInPlace(Ciphertext<DCRTPoly>& ct,
  int gStep,
  int bStep,
  const std::vector<Plaintext>& pts,
  const std::vector<int>& indexes,
  int stride,
  int rowSize,
  std::shared_ptr<void>* sharedHoist) {
	FIDESlib::CudaNvtxRange r("API");

	if (this->devices.empty()) {
		OPENFHE_THROW("Not implemented for CPU path");
	}

	// GPU path.
	this->LoadCiphertext(ct);
	auto ct_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));
	std::vector<FIDESlib::CKKS::Plaintext*> pts_gpu;
	pts_gpu.reserve(pts.size());
	for (const auto& pt : pts) {
		this->LoadPlaintext(const_cast<Plaintext&>(pt));
		auto pt_gpu = std::static_pointer_cast<FIDESlib::CKKS::Plaintext>(this->GetDevicePlaintext(pt->gpu));
		pts_gpu.push_back(pt_gpu.get());
	}

	if (rowSize == 0) {
		rowSize = bStep * gStep;
	}

	// [s13-hoist-share] resolve the optional shared-hoist handle into fr/ext pointers for ConvolutionTransform.
	std::vector<FIDESlib::CKKS::Ciphertext>* frPtr = nullptr;
	bool* extPtr										 = nullptr;
	if (sharedHoist != nullptr) {
		if (!*sharedHoist)
			*sharedHoist = std::make_shared<ConvHoistCache>();
		auto cache = std::static_pointer_cast<ConvHoistCache>(*sharedHoist);
		frPtr	   = &cache->fr;
		extPtr	   = &cache->ext;
	}

	FIDESlib::CKKS::ConvolutionTransform(*ct_gpu, rowSize, bStep, pts_gpu, stride, indexes, gStep, frPtr, extPtr);
}

void CryptoContextImpl<DCRTPoly>::ConvolutionTransformBatchInPlace(std::vector<Ciphertext<DCRTPoly>>& cts,
  int gStep,
  int bStep,
  const std::vector<Plaintext>& pts,
  const std::vector<int>& indexes,
  int stride,
  int rowSize,
  std::vector<std::shared_ptr<void>>* sharedHoists) {
	FIDESlib::CudaNvtxRange r("API.ConvTokenBatch");

	if (cts.empty())
		return;
	if (this->devices.empty())
		OPENFHE_THROW("Not implemented for CPU path");
	if (sharedHoists != nullptr && sharedHoists->size() != cts.size())
		OPENFHE_THROW("ConvolutionTransformBatchInPlace hoist count must match ciphertext count");

	std::vector<std::shared_ptr<FIDESlib::CKKS::Ciphertext>> ctOwners;
	std::vector<FIDESlib::CKKS::Ciphertext*> ctPtrs;
	ctOwners.reserve(cts.size());
	ctPtrs.reserve(cts.size());
	for (auto& ct : cts) {
		this->LoadCiphertext(ct);
		auto gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));
		ctPtrs.push_back(gpu.get());
		ctOwners.push_back(std::move(gpu));
	}

	std::vector<FIDESlib::CKKS::Plaintext*> pts_gpu;
	pts_gpu.reserve(pts.size());
	for (const auto& pt : pts) {
		this->LoadPlaintext(const_cast<Plaintext&>(pt));
		auto pt_gpu = std::static_pointer_cast<FIDESlib::CKKS::Plaintext>(this->GetDevicePlaintext(pt->gpu));
		pts_gpu.push_back(pt_gpu.get());
	}
	if (rowSize == 0)
		rowSize = bStep * gStep;

	std::vector<std::vector<FIDESlib::CKKS::Ciphertext>*> frPtrs;
	std::vector<bool*> extPtrs;
	if (sharedHoists != nullptr) {
		frPtrs.reserve(cts.size());
		extPtrs.reserve(cts.size());
		for (auto& handle : *sharedHoists) {
			if (!handle)
				handle = std::make_shared<ConvHoistCache>();
			auto cache = std::static_pointer_cast<ConvHoistCache>(handle);
			frPtrs.push_back(&cache->fr);
			extPtrs.push_back(&cache->ext);
		}
	}

	FIDESlib::CKKS::ConvolutionTransformBatch(ctPtrs, rowSize, bStep, pts_gpu, stride, indexes, gStep, frPtrs, extPtrs);
}

// [lever1] Streamed ConvolutionTransform: diagonals are loaded/evicted per INTERNAL_GSTEP block (the
// FIDESlib kernel calls loadBlock before reading a block and evictBlock after) so peak on-device diagonal
// residency is bStep*8 instead of bStep*gStep. Bit-exact w.r.t. ConvolutionTransformInPlace.
void CryptoContextImpl<DCRTPoly>::ConvolutionTransformStreamedInPlace(Ciphertext<DCRTPoly>& ct,
  int gStep,
  int bStep,
  const std::vector<Plaintext>& pts,
  const std::vector<int>& indexes,
  int stride,
  int rowSize) {
	FIDESlib::CudaNvtxRange r("API");

	if (this->devices.empty()) {
		OPENFHE_THROW("Not implemented for CPU path");
	}

	this->LoadCiphertext(ct);
	auto ct_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));

	if (rowSize == 0) {
		rowSize = bStep * gStep;
	}

	std::vector<FIDESlib::CKKS::Plaintext*> pts_gpu(rowSize, nullptr); // filled lazily per block

	auto loadBlock = [&](int first, int n) {
		for (int k = 0; k < n; ++k) {
			const Plaintext& pt = pts[first + k];
			this->LoadPlaintext(const_cast<Plaintext&>(pt));
			pts_gpu[first + k] = std::static_pointer_cast<FIDESlib::CKKS::Plaintext>(this->GetDevicePlaintext(pt->gpu)).get();
		}
	};
	auto evictBlock = [&](int first, int n) {
		for (int k = 0; k < n; ++k) {
			const Plaintext& pt = pts[first + k];
			if (pt->loaded) {
				this->EvictDevicePlaintext(pt->gpu);
				pt->loaded = false;
				pt->gpu	   = 0;
			}
			pts_gpu[first + k] = nullptr;
		}
	};

	FIDESlib::CKKS::ConvolutionTransformStreamed(*ct_gpu, rowSize, bStep, pts_gpu, stride, indexes, static_cast<uint32_t>(gStep), loadBlock, evictBlock);
}

void CryptoContextImpl<DCRTPoly>::SpecialConvolutionTransformInPlace(Ciphertext<DCRTPoly>& ct,
  int gStep,
  int bStep,
  const std::vector<Plaintext>& pts,
  Plaintext& mask,
  const std::vector<int>& indexes,
  int stride,
  int maskRotationStride,
  int rowSize) {
	FIDESlib::CudaNvtxRange r("API");

	if (this->devices.empty()) {
		OPENFHE_THROW("Not implemented for CPU path");
	}

	// GPU path.
	this->LoadCiphertext(ct);
	auto ct_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));
	std::vector<FIDESlib::CKKS::Plaintext*> pts_gpu;
	pts_gpu.reserve(pts.size());
	for (const auto& pt : pts) {
		this->LoadPlaintext(const_cast<Plaintext&>(pt));
		auto pt_gpu = std::static_pointer_cast<FIDESlib::CKKS::Plaintext>(this->GetDevicePlaintext(pt->gpu));
		pts_gpu.push_back(pt_gpu.get());
	}

	// Load mask
	this->LoadPlaintext(mask);
	auto mask_gpu = std::static_pointer_cast<FIDESlib::CKKS::Plaintext>(this->GetDevicePlaintext(mask->gpu));

	if (rowSize == 0) {
		rowSize = bStep * gStep;
	}

	FIDESlib::CKKS::SpecialConvolutionTransform(*ct_gpu, rowSize, bStep, pts_gpu, *mask_gpu, stride, maskRotationStride, indexes, gStep);
}

// ---- Copy helpers ----

uint32_t CryptoContextImpl<DCRTPoly>::CopyDeviceCiphertext(const CiphertextImpl<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");
	if (!ct.loaded) {
		OPENFHE_THROW("Ciphertext not loaded to any device");
	}

	auto& context_gpu = std::any_cast<FIDESlib::CKKS::Context&>(this->gpu);
	auto ct_gpu		  = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct.gpu));
	auto new_ct		  = std::make_shared<FIDESlib::CKKS::Ciphertext>(context_gpu);
	new_ct->copy(*ct_gpu);
	uint32_t handle = this->RegisterDeviceCiphertext(std::move(new_ct));
	return handle;
}

// ---- Map Handling ----

// [ph2-diag] registry accounting (gated print via fideslib_registry_stats; counters always cheap)
static std::atomic<long> g_reg_ct{0}, g_reg_pt{0};
extern "C" void fideslib_registry_stats(){ fprintf(stderr,"  [REGSTAT] device_cts=%ld device_pts=%ld\n",(long)g_reg_ct,(long)g_reg_pt); }
uint32_t CryptoContextImpl<DCRTPoly>::RegisterDevicePlaintext(std::shared_ptr<void>&& p) {
	FIDESlib::CudaNvtxRange r("API");
	if (this->devices.empty()) {
		OPENFHE_THROW("No devices available to register plaintext");
	}
	// device_plaintexts_mutex->lock();
	uint32_t handle = next_gpu_handle++;
	device_plaintexts.emplace(handle, std::move(p));
	++g_reg_pt;
	// device_plaintexts_mutex->unlock();
	return handle;
}

uint32_t CryptoContextImpl<DCRTPoly>::RegisterDeviceCiphertext(std::shared_ptr<void>&& c) {
	FIDESlib::CudaNvtxRange r("API");
	if (this->devices.empty()) {
		OPENFHE_THROW("No devices available to register ciphertext");
	}
	// device_ciphertexts_mutex->lock();
	uint32_t handle = next_gpu_handle++;
	device_ciphertexts.emplace(handle, std::move(c));
	++g_reg_ct;
	// device_ciphertexts_mutex->unlock();
	return handle;
}

std::shared_ptr<void>& CryptoContextImpl<DCRTPoly>::GetDevicePlaintext(uint32_t handle) {
	FIDESlib::CudaNvtxRange r("API");
	// device_plaintexts_mutex->lock_shared();
	auto& it = device_plaintexts.at(handle);
	// device_plaintexts_mutex->unlock_shared();
	return it;
}

std::shared_ptr<void>& CryptoContextImpl<DCRTPoly>::GetDeviceCiphertext(uint32_t handle) {
	FIDESlib::CudaNvtxRange r("API");
	// device_ciphertexts_mutex->lock_shared();
	auto& it = device_ciphertexts.at(handle);
	// device_ciphertexts_mutex->unlock_shared();
	return it;
}

bool CryptoContextImpl<DCRTPoly>::EvictDevicePlaintext(uint32_t handle) {
	FIDESlib::CudaNvtxRange r("API");
	// device_plaintexts_mutex->lock();
	auto result = device_plaintexts.erase(handle) > 0;
	if(result)--g_reg_pt;
	// device_plaintexts_mutex->unlock();
	return result;
}

void CryptoContextImpl<DCRTPoly>::CompactDeviceCiphertext(Ciphertext<DCRTPoly>& ct) {
	FIDESlib::CudaNvtxRange r("API");
	if (this->devices.empty() || !ct->loaded)
		return;
	auto ct_gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(this->GetDeviceCiphertext(ct->gpu));
	ct_gpu->compact();
}

bool CryptoContextImpl<DCRTPoly>::EvictDeviceCiphertext(uint32_t handle) {
	FIDESlib::CudaNvtxRange r("API");
	// device_ciphertexts_mutex->lock();
	auto result = device_ciphertexts.erase(handle) > 0;
	if(result)--g_reg_ct;
	// device_ciphertexts_mutex->unlock();
	return result;
}

void CryptoContextImpl<DCRTPoly>::Synchronize() const {
	FIDESlib::CudaNvtxRange r("API");
	if (this->devices.empty() || !this->loaded) {
		return;
	}
	for (const auto& device : this->devices) {
		cudaSetDevice(device);
		cudaDeviceSynchronize();
		CudaCheckErrorModNoSync;
	}
}

std::vector<int> CryptoContextImpl<DCRTPoly>::GetConvolutionTransformRotationIndices(int rowSize, int bStep, int stride, uint32_t gStep) {
	FIDESlib::CudaNvtxRange r("API");
	return FIDESlib::CKKS::GetConvolutionTransformRotationIndices(rowSize, bStep, stride, gStep);
}

} // namespace fideslib
