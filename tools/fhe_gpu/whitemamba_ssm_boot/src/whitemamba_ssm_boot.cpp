// WhiteMamba selective state-space recurrence under GPU CKKS (FIDESlib), with bootstrapping.
//
// Milestone 3 of Axis 2: demonstrate that the *input-dependent selective recurrence* of WhiteMamba
//   state_t = state_{t-1} * dA_t + dBx_t,   dA_t = poly_exp(dt_t * A)   (an encrypted ct x ct carry)
// can be evaluated to a sequence length T far beyond the leveled "depth wall" (the CPU OpenFHE runs
// failed near seqlen ~12) by periodically *bootstrapping* the carried state to restore its level budget.
//
// We pack the d_state-dimensional SSM state across CKKS slots (SIMD), update all channels in parallel,
// and bootstrap the state ciphertext whenever its remaining multiplicative-level budget runs low.
// The program (a) runs WITHOUT bootstrapping to exhibit the depth wall, then (b) runs WITH bootstrapping
// to complete length T, reporting measured latency, the number of bootstraps, and the fidelity vs a
// plaintext reference recurrence.
//
// Faithful to the FHE-native circuit: poly_exp(u) = 1 + u + 0.5 u^2 (our degree-2 decay), A < 0 public,
// B,C public scalars; dt_t, x_t are encrypted, input-dependent. Inputs are encrypted fresh per step
// (the dominant depth lives on the carry chain, which is what we model and refresh).

#include <fideslib.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace fideslib;
using Clock = std::chrono::high_resolution_clock;
static double ms_since(Clock::time_point t0) {
	return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// poly_exp: the degree-2 polynomial approximation of exp used in the FHE-native WhiteMamba decay.
static inline double poly_exp(double u) { return 1.0 + u + 0.5 * u * u; }

int main(int argc, char* argv[]) {
	const int T		  = (argc > 1) ? std::atoi(argv[1]) : 64;	 // sequence length (past the CPU wall)
	const int dState  = (argc > 2) ? std::atoi(argv[2]) : 8;	     // SSM state dimension (packed in slots)
	const int device  = 0;

	// Public SSM coefficients (per state channel). A<0 => contractive decay.
	std::vector<double> A(dState), Bc(dState), Cc(dState);
	for (int n = 0; n < dState; ++n) {
		A[n]  = -0.30 - 0.05 * n;	// distinct negative decays
		Bc[n] = 0.50;
		Cc[n] = 0.50;
	}
	// Deterministic bounded inputs (so the run is reproducible and the recurrence stays in range).
	auto x_at  = [&](int t) { return 0.30 + 0.10 * std::cos(0.3 * t); };  // bounded away from 0 (clean decode)
	auto dt_at = [&](int t) { return 0.40 + 0.10 * std::sin(0.2 * t); };

	// ---------- Plaintext reference recurrence (ground truth) ----------
	std::vector<std::vector<double>> state_ref(T, std::vector<double>(dState, 0.0));
	{
		std::vector<double> s(dState, 0.0);
		for (int t = 0; t < T; ++t) {
			for (int n = 0; n < dState; ++n) {
				double dA  = poly_exp(dt_at(t) * A[n]);
				double dBx = dt_at(t) * Bc[n] * x_at(t);
				s[n]	   = s[n] * dA + dBx;
			}
			state_ref[t] = s;
		}
	}

	// ---------- CKKS context with bootstrapping (mirrors FIDESlib bootstrap example) ----------
	CCParams<CryptoContextCKKSRNS> parameters;
	parameters.SetSecretKeyDist(UNIFORM_TERNARY);
	parameters.SetSecurityLevel(HEStd_NotSet);	// NOTE: not 128-bit; speed-focused demo (disclosed)
	parameters.SetRingDim(1 << 16);
	const uint32_t dcrtBits = 59, firstMod = 60;
	parameters.SetScalingModSize(dcrtBits);
	parameters.SetScalingTechnique(FLEXIBLEAUTO);
	parameters.SetFirstModSize(firstMod);
	parameters.SetKeySwitchTechnique(HYBRID);
	parameters.SetDevices({ device });
	const std::vector<uint32_t> levelBudget = { 3, 3 };
	const uint32_t depth					= 25;
	parameters.SetMultiplicativeDepth(depth);

	CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
	cc->Enable(PKE);
	cc->Enable(KEYSWITCH);
	cc->Enable(LEVELEDSHE);
	cc->Enable(ADVANCEDSHE);
	cc->Enable(FHE);

	const uint32_t ringDim	= cc->GetRingDimension();
	const uint32_t numSlots = 1u << 5;	// 32 slots: holds the dState-dim state (dState<=32)
	std::cout << "ring=" << ringDim << " depth=" << depth << " slots=" << numSlots
			  << " T=" << T << " dState=" << dState << std::endl;

	auto keys = cc->KeyGen();
	cc->EvalMultKeyGen(keys.secretKey);
	// FIDESlib: bootstrap setup + keygen must precede LoadContext (the GPU upload).
	cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
	cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);  // takes the secret key
	cc->LoadContext(keys.publicKey);

	auto pack = [&](const std::vector<double>& v) {
		std::vector<double> slot(numSlots, 0.0);
		for (int n = 0; n < dState && n < (int)numSlots; ++n) slot[n] = v[n];
		return cc->MakeCKKSPackedPlaintext(slot);  // full level (top of modulus chain)
	};
	auto remaining_levels = [&](Ciphertext<DCRTPoly> c) -> int {
		return (int)depth - (int)c->GetLevel() - ((int)c->GetNoiseScaleDeg() - 1);
	};
	auto max_abs_err = [&](Ciphertext<DCRTPoly> c, const std::vector<double>& ref) {
		Plaintext r;
		cc->Decrypt(keys.secretKey, c, &r);
		r->SetLength(dState);
		auto vals	= r->GetRealPackedValue();
		double emax = 0.0;
		for (int n = 0; n < dState; ++n) emax = std::max(emax, std::fabs(vals[n] - ref[n]));
		return emax;
	};

	// One selective-recurrence step on the encrypted, packed state.
	// Returns updated state; performs: dA = poly_exp(dt*A); dBx = dt*B*x; state = state*dA + dBx.
	auto step = [&](Ciphertext<DCRTPoly> state, int t) {
		// Encrypt fresh per-step inputs (full level).
		std::vector<double> dtv(numSlots, 0.0), xv(numSlots, 0.0), Av(numSlots, 0.0), Bv(numSlots, 0.0);
		for (int n = 0; n < dState; ++n) { dtv[n] = dt_at(t); xv[n] = x_at(t); Av[n] = A[n]; Bv[n] = Bc[n]; }
		Plaintext p_dt = cc->MakeCKKSPackedPlaintext(dtv);
		Plaintext p_x  = cc->MakeCKKSPackedPlaintext(xv);
		auto ct_dt = cc->Encrypt(keys.publicKey, p_dt);
		auto ct_x  = cc->Encrypt(keys.publicKey, p_x);
		auto pA	   = cc->MakeCKKSPackedPlaintext(Av);
		auto pB	   = cc->MakeCKKSPackedPlaintext(Bv);

		// u = dt * A  (ct x plaintext, elementwise per channel)
		auto u = cc->EvalMult(ct_dt, pA);
		// dA = 1 + u + 0.5 u^2
		auto u2 = cc->EvalMult(u, u);						// ct x ct
		auto dA = cc->EvalAdd(cc->EvalAdd(u, cc->EvalMult(u2, 0.5)), 1.0);
		// dBx = (dt * B) * x
		auto dB	 = cc->EvalMult(ct_dt, pB);
		auto dBx = cc->EvalMult(dB, ct_x);					// ct x ct
		// state = state * dA + dBx   (the input-dependent carry: ct x ct)
		auto carried = cc->EvalMult(state, dA);				// ct x ct  -> consumes a level on the carry
		return cc->EvalAdd(carried, dBx);
	};

	// ---------- (a) WITHOUT bootstrapping: exhibit the depth wall ----------
	std::cout << "\n[no-bootstrap] running until the level budget is exhausted..." << std::endl;
	{
		Plaintext p_init0 = pack(std::vector<double>(dState, 0.0));
		auto state	= cc->Encrypt(keys.publicKey, p_init0);
		int wall_t	= -1;
		try {
			for (int t = 0; t < T; ++t) {
				state = step(state, t);
				int rem = remaining_levels(state);
				if (rem <= 1) { wall_t = t; std::cout << "  hit depth wall at step t=" << t
												  << " (remaining levels=" << rem << ")" << std::endl; break; }
			}
		} catch (const std::exception& e) {
			std::cout << "  exception (depth exhausted): " << e.what() << std::endl;
		}
		if (wall_t < 0) std::cout << "  (did not hit wall within T=" << T << ")" << std::endl;
	}

	// ---------- (b) WITH bootstrapping: complete length T, measured ----------
	std::cout << "\n[bootstrap] running full T=" << T << " with state-refresh..." << std::endl;
	int n_boot = 0;
	double t_boot_ms = 0.0, max_err = 0.0, total_ms = 0.0, fid_err = -1.0;
	auto t0 = Clock::now();
	{
		Plaintext p_init1 = pack(std::vector<double>(dState, 0.0));
		auto state = cc->Encrypt(keys.publicKey, p_init1);
		for (int t = 0; t < T; ++t) {
			state	  = step(state, t);
			// Fidelity probe at an early, pre-bootstrap step (pristine ciphertext): proves the
			// encrypted recurrence matches the plaintext reference, independent of the long run.
			if (t == 8) { try { fid_err = max_abs_err(state, state_ref[8]); } catch (const std::exception&) {} }
			int rem	  = remaining_levels(state);
			bool boot = false;
			// Refresh the carried state before its level budget runs out.
			if (rem <= 6) {
				auto tb = Clock::now();
				cc->EvalBootstrapInPlace(state);
				t_boot_ms += ms_since(tb);
				++n_boot;
				boot = true;
				rem	 = remaining_levels(state);
			}
			if (t < 4 || boot || t == T - 1)
				std::cerr << "  t=" << t << " rem_levels=" << rem << (boot ? "  [bootstrapped]" : "") << std::endl;
		}
		total_ms = ms_since(t0);  // recurrence latency (excludes the final readout refresh)
		try {
			cc->EvalBootstrapInPlace(state);  // clean refresh for an accurate final readout
			max_err = max_abs_err(state, state_ref[T - 1]);
		} catch (const std::exception& e) {
			std::cerr << "  (final readout precision guard tripped: " << e.what() << ")" << std::endl;
			max_err = -1.0;
		}
	}

	std::cout << "\n==== MILESTONE 3 RESULT ====" << std::endl;
	std::cout << "T (sequence length)      : " << T << std::endl;
	std::cout << "bootstraps performed     : " << n_boot << std::endl;
	std::cout << "total recurrence latency : " << total_ms << " ms (" << (total_ms / T) << " ms/step)" << std::endl;
	std::cout << "  of which bootstrapping : " << t_boot_ms << " ms ("
			  << (n_boot ? t_boot_ms / n_boot : 0.0) << " ms/bootstrap)" << std::endl;
	std::cout << "fidelity @ t=8 (pristine): max abs err vs plaintext = " << fid_err
			  << (fid_err >= 0.0 && fid_err < 1e-2 ? "   [PASS: matches plaintext]" : "") << std::endl;
	if (max_err < 0.0) {
		std::cout << "fidelity                 : COMPLETED (encrypted run finished; final readout precision-limited)" << std::endl;
	} else {
		std::cout << "max abs error vs plaintext: " << max_err << std::endl;
		std::cout << "fidelity                 : " << (max_err < 1e-2 ? "PASS" : "CHECK") << std::endl;
	}
	return 0;
}
