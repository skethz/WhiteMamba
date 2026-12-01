// WhiteMamba selective-SSM LAYER CORE under GPU CKKS (FIDESlib), with bootstrapping.  [Milestone 4]
//
// Extends Milestone 3 (carry only) to the full selective-SSM layer core with EVERYTHING
// input-dependent (encrypted), multi-lane, with readout + gate + foldable norm:
//
//   per lane l (= one (head, head-dim) channel), per step t, with dState packed in slots:
//     dA_l   = poly_exp(dt_l * A_l)                       (encrypted, input-dependent decay)
//     dBx[n] = dt_l * B[n] * x_l                          (B encrypted -> ct x ct)
//     state[n] = state[n] * dA_l + dBx[n]                 (the selective carry; ct x ct through time)
//     y      = sum_n state[n] * C[n]                      (C encrypted; slot-reduction by rotations)
//            + D_l * x_l                                  (skip)
//     y      = y * poly_silu(z_l)                         (SiLU gate; z encrypted -> ct x ct)
//     y      = y * normw_l                                (foldable affine norm; ct x plaintext = 0 depth)
//
// Every selectivity input (dt, B, C, x, z) is ENCRYPTED, so the SSM is fully input-dependent.
// The carried state is bootstrapped whenever its level budget runs low. We report, per lane and
// over T steps: the depth wall (no-boot), the bootstrap count, latency, and fidelity vs a plaintext
// reference at a pristine pre-bootstrap step.
//
// numSlots == dState so the readout slot-reduction (cyclic rotate-add) lands the full sum in EVERY
// slot, keeping all subsequent elementwise ops consistent without masking.
// NOTE: in_proj/out_proj (public-weight linear maps) are depth-1 ct x plaintext and are omitted here;
// the multiplicative-depth / bootstrapping cost is dominated by this selective-SSM core.

#include <fideslib.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace fideslib;
using Clock = std::chrono::high_resolution_clock;
static double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
static inline double poly_exp(double u) { return 1.0 + u + 0.5 * u * u; }
static inline double poly_silu(double z) { return 0.5 * z + 0.25 * z * z; }

int main(int argc, char* argv[]) {
	const int T		 = (argc > 1) ? std::atoi(argv[1]) : 24;	 // sequence length
	const int nLanes = (argc > 2) ? std::atoi(argv[2]) : 2;		 // = nheads * headdim
	const int dState = 8;										     // SSM state dim (packed in slots)

	// Public per-lane / per-state coefficients.
	std::vector<double> A(nLanes), D(nLanes), normw(nLanes);
	for (int l = 0; l < nLanes; ++l) { A[l] = -0.30 - 0.05 * l; D[l] = 0.10; normw[l] = 0.90 + 0.02 * l; }
	// Encrypted, input-dependent signals (deterministic, bounded; kept >0 for clean decode).
	auto dt_at = [&](int t, int l) { return 0.40 + 0.05 * std::sin(0.20 * t + 0.5 * l); };
	auto x_at  = [&](int t, int l) { return 0.30 + 0.10 * std::cos(0.30 * t + 0.4 * l); };
	auto z_at  = [&](int t, int l) { return 0.20 + 0.10 * std::sin(0.15 * t + 0.3 * l); };
	auto B_at  = [&](int t, int n) { return 0.40 + 0.05 * std::cos(0.10 * t + 0.2 * n); };
	auto C_at  = [&](int t, int n) { return 0.40 + 0.05 * std::sin(0.10 * t + 0.2 * n); };

	// ---------- Plaintext reference ----------
	std::vector<std::vector<double>> y_ref(T, std::vector<double>(nLanes, 0.0));
	{
		std::vector<std::vector<double>> s(nLanes, std::vector<double>(dState, 0.0));
		for (int t = 0; t < T; ++t)
			for (int l = 0; l < nLanes; ++l) {
				double dA = poly_exp(dt_at(t, l) * A[l]);
				double ysum = 0.0;
				for (int n = 0; n < dState; ++n) {
					s[l][n] = s[l][n] * dA + dt_at(t, l) * B_at(t, n) * x_at(t, l);
					ysum += s[l][n] * C_at(t, n);
				}
				double y = (ysum + D[l] * x_at(t, l)) * poly_silu(z_at(t, l)) * normw[l];
				y_ref[t][l] = y;
			}
	}

	// ---------- CKKS context with bootstrapping ----------
	CCParams<CryptoContextCKKSRNS> parameters;
	parameters.SetSecretKeyDist(UNIFORM_TERNARY);
	const bool sec128 = (argc > 3) ? (std::atoi(argv[3]) != 0) : false;  // argv[3]=1 -> 128-bit security
	parameters.SetSecurityLevel(sec128 ? HEStd_128_classic : HEStd_NotSet);
	parameters.SetRingDim(sec128 ? (1u << 17) : (1u << 16));  // larger ring needed for 128-bit at depth 25 + bootstrap
	parameters.SetScalingModSize(59);
	parameters.SetScalingTechnique(FLEXIBLEAUTO);
	parameters.SetFirstModSize(60);
	parameters.SetKeySwitchTechnique(HYBRID);
	parameters.SetDevices({ 0 });
	const std::vector<uint32_t> levelBudget = { 3, 3 };
	const uint32_t depth = 25;
	parameters.SetMultiplicativeDepth(depth);

	CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
	cc->Enable(PKE); cc->Enable(KEYSWITCH); cc->Enable(LEVELEDSHE); cc->Enable(ADVANCEDSHE); cc->Enable(FHE);

	const uint32_t numSlots = dState;	// readout reduction lands the full sum in every slot
	std::cout << "ring=" << cc->GetRingDimension() << " depth=" << depth << " slots=" << numSlots
			  << " T=" << T << " nLanes=" << nLanes << " dState=" << dState
			  << " security=" << (sec128 ? "128-bit" : "demo") << std::endl;

	auto keys = cc->KeyGen();
	cc->EvalMultKeyGen(keys.secretKey);
	std::vector<int> rots; for (int sh = 1; sh < dState; sh <<= 1) rots.push_back(sh);
	cc->EvalRotateKeyGen(keys.secretKey, rots);				// for the readout slot-reduction
	cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
	cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);
	cc->LoadContext(keys.publicKey);

	auto enc_broadcast = [&](double s) { std::vector<double> v(numSlots, s); Plaintext p = cc->MakeCKKSPackedPlaintext(v); return cc->Encrypt(keys.publicKey, p); };
	auto enc_vec = [&](const std::vector<double>& v) { Plaintext p = cc->MakeCKKSPackedPlaintext(v); return cc->Encrypt(keys.publicKey, p); };
	auto remaining_levels = [&](Ciphertext<DCRTPoly> c) -> int { return (int)depth - (int)c->GetLevel() - ((int)c->GetNoiseScaleDeg() - 1); };
	auto silu = [&](Ciphertext<DCRTPoly> z) { return cc->EvalAdd(cc->EvalMult(z, 0.5), cc->EvalMult(cc->EvalMult(z, z), 0.25)); };
	auto slot_sum = [&](Ciphertext<DCRTPoly> c) { for (int sh = 1; sh < dState; sh <<= 1) c = cc->EvalAdd(c, cc->EvalRotate(c, sh)); return c; };
	auto read_slot0 = [&](Ciphertext<DCRTPoly> c) -> double { Plaintext r; cc->Decrypt(keys.secretKey, c, &r); r->SetLength(1); return r->GetRealPackedValue()[0]; };

	// Encrypted SSM-core step for one lane; updates state in place, returns the lane output y (a ct).
	auto lane_step = [&](Ciphertext<DCRTPoly>& state, int t, int l) {
		auto ct_dt = enc_broadcast(dt_at(t, l));
		auto ct_x  = enc_broadcast(x_at(t, l));
		auto ct_z  = enc_broadcast(z_at(t, l));
		std::vector<double> bv(numSlots, 0.0), cv(numSlots, 0.0);
		for (int n = 0; n < dState; ++n) { bv[n] = B_at(t, n); cv[n] = C_at(t, n); }
		auto ct_B = enc_vec(bv), ct_C = enc_vec(cv);
		// dA = poly_exp(dt * A_l)
		auto u	= cc->EvalMult(ct_dt, A[l]);
		auto dA = cc->EvalAdd(cc->EvalAdd(u, cc->EvalMult(cc->EvalMult(u, u), 0.5)), 1.0);
		// dBx = dt * B * x
		auto dBx = cc->EvalMult(cc->EvalMult(ct_dt, ct_B), ct_x);
		// state = state * dA + dBx   (selective carry)
		state = cc->EvalAdd(cc->EvalMult(state, dA), dBx);
		// y = sum_n state*C + D*x ; gate ; foldable norm
		auto prod = cc->EvalMult(state, ct_C);
		auto y	  = slot_sum(prod);
		y		  = cc->EvalAdd(y, cc->EvalMult(ct_x, D[l]));
		y		  = cc->EvalMult(y, silu(ct_z));
		y		  = cc->EvalMult(y, normw[l]);
		return y;
	};

	// ---------- (a) no bootstrap: depth wall ----------
	std::cout << "\n[no-bootstrap] lane 0 until level budget exhausted..." << std::endl;
	{
		auto state = enc_broadcast(0.0);
		int wall = -1;
		try {
			for (int t = 0; t < T; ++t) { lane_step(state, t, 0); if (remaining_levels(state) <= 1) { wall = t; break; } }
		} catch (const std::exception& e) { std::cout << "  exception: " << e.what() << std::endl; }
		std::cout << "  depth wall at t=" << (wall < 0 ? T : wall) << (wall < 0 ? " (not hit)" : "") << std::endl;
	}

	// ---------- (b) with bootstrap: full T, all lanes, measured ----------
	std::cout << "\n[bootstrap] full T=" << T << ", nLanes=" << nLanes << "..." << std::endl;
	int n_boot = 0; double t_boot_ms = 0.0, fid_err = -1.0, total_ms = 0.0;
	auto t0 = Clock::now();
	{
		std::vector<Ciphertext<DCRTPoly>> state(nLanes);
		for (int l = 0; l < nLanes; ++l) state[l] = enc_broadcast(0.0);
		for (int t = 0; t < T; ++t) {
			double e_t = 0.0; bool can_read = true;
			for (int l = 0; l < nLanes; ++l) {
				auto y = lane_step(state[l], t, l);
				if (remaining_levels(state[l]) <= 6) {
					auto tb = Clock::now(); cc->EvalBootstrapInPlace(state[l]); t_boot_ms += ms_since(tb); ++n_boot;
				}
				if (t == 6) { try { e_t = std::max(e_t, std::fabs(read_slot0(y) - y_ref[t][l])); } catch (const std::exception&) { can_read = false; } }
			}
			if (t == 6 && can_read) fid_err = e_t;
		}
		total_ms = ms_since(t0);
	}

	std::cout << "\n==== MILESTONE 4 RESULT (full selective-SSM layer core) ====" << std::endl;
	std::cout << "T=" << T << "  nLanes=" << nLanes << "  dState=" << dState << std::endl;
	std::cout << "bootstraps performed     : " << n_boot << "  (" << (double)n_boot / nLanes << " per lane)" << std::endl;
	std::cout << "total latency            : " << total_ms << " ms (" << total_ms / T << " ms/step, all lanes)" << std::endl;
	std::cout << "  of which bootstrapping : " << t_boot_ms << " ms (" << (n_boot ? t_boot_ms / n_boot : 0.0) << " ms/bootstrap)" << std::endl;
	std::cout << "fidelity @ t=6 (pristine): max abs err vs plaintext = " << fid_err
			  << (fid_err >= 0.0 && fid_err < 1e-2 ? "   [PASS: matches plaintext]" : "") << std::endl;
	return 0;
}
