// COMPLETE WhiteMamba (FHEMamba2) block under GPU CKKS (FIDESlib), with bootstrapping.  [Milestone 5b]
//
// Mirrors mamba_ssm/fhe/plaintext_reference.py FHEMamba2.forward_encrypted EXACTLY (scalarwise: every
// value is its own ciphertext, public-weight matmuls are explicit ct x plaintext sums), and adds
// bootstrapping of the carried SSM state. Pipeline per timestep t, input u_t (d_model):
//   in_proj:  zxbcdt = Win u_t                         (ct x plaintext)
//   conv:     xBC = depthwise_causal_conv(zxbcdt[xbc])  (ct x plaintext, d_conv taps)
//   silu:     xBC = poly_silu(xBC)
//   split:    x, B, C = xBC ;  dt = poly_softplus(zxbcdt[dt] + dt_bias)
//   ssm:      state[h,p,n] = state[h,p,n]*poly_exp(dt[h]*A[h]) + dt[h]*B[n]*x[h,p]   (selective carry, ct x ct)
//             y[h,p] = sum_n state[h,p,n]*C[n] + D[h]*x[h,p]
//   gate+nrm: y_inner[h*hd+p] = y[h,p] * poly_silu(z[h*hd+p]) * norm_w        (gate ct x ct; norm ct x pt, 0 depth)
//   out_proj: out = Wout y_inner                        (ct x plaintext)
// The carried state ciphertexts are bootstrapped when their level budget runs low. Fidelity is checked
// at a pristine pre-bootstrap step against an identically-computed plaintext reference.

#include <fideslib.hpp>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>
using namespace fideslib;
using Clock = std::chrono::high_resolution_clock;
static double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
static inline double p_exp(double u) { return 1.0 + u + 0.5 * u * u; }
static inline double p_silu(double z) { return 0.5 * z + 0.25 * z * z; }
static inline double p_softplus(double v) { return 0.6931471805599453 + 0.5 * v + 0.125 * v * v; }

int main(int argc, char* argv[]) {
	const int T		  = (argc > 1) ? std::atoi(argv[1]) : 12;
	const bool sec128 = (argc > 2) ? (std::atoi(argv[2]) != 0) : false;

	// ---- tiny but complete config ----
	const int d_model = 2, d_inner = 4, headdim = 2, nheads = 2, d_state = 2, ngroups = 1, d_conv = 2;
	const int d_ssm = d_inner;								// 4
	const int conv_dim = d_ssm + 2 * ngroups * d_state;		// 8
	const int d_in_proj = 2 * d_inner + 2 * ngroups * d_state + nheads;	// 14
	const int z_off = 0, xbc_off = d_ssm, dt_off = 2 * d_ssm + 2 * ngroups * d_state;  // 0,4,12

	// ---- public weights (deterministic, small for a stable contractive recurrence) ----
	std::vector<std::vector<double>> Win(d_in_proj, std::vector<double>(d_model));
	for (int o = 0; o < d_in_proj; ++o) for (int i = 0; i < d_model; ++i) Win[o][i] = 0.15 * std::sin(1.3 * o + 0.7 * i + 1.0);
	std::vector<std::vector<double>> convW(conv_dim, std::vector<double>(d_conv));
	for (int c = 0; c < conv_dim; ++c) { convW[c][0] = 0.30; convW[c][1] = 0.60; }
	std::vector<double> dt_bias(nheads), A(nheads), D(nheads), norm_w(d_ssm);
	for (int h = 0; h < nheads; ++h) { dt_bias[h] = 0.10; A[h] = -0.30 - 0.10 * h; D[h] = 0.10; }
	for (int i = 0; i < d_ssm; ++i) norm_w[i] = 0.90 + 0.02 * i;
	std::vector<std::vector<double>> Wout(d_model, std::vector<double>(d_inner));
	for (int o = 0; o < d_model; ++o) for (int i = 0; i < d_inner; ++i) Wout[o][i] = 0.15 * std::cos(1.1 * o + 0.5 * i + 0.3);
	auto u_at = [&](int t, int i) { return 0.30 + 0.10 * std::sin(0.20 * t + 0.5 * i); };

	// ---- plaintext reference (identical index logic) ----
	std::vector<std::vector<double>> out_ref(T, std::vector<double>(d_model, 0.0));
	{
		std::vector<double> st(nheads * headdim * d_state, 0.0), prevXBCraw(conv_dim, 0.0);
		for (int t = 0; t < T; ++t) {
			std::vector<double> z(d_in_proj, 0.0);
			for (int o = 0; o < d_in_proj; ++o) { double a = 0; for (int i = 0; i < d_model; ++i) a += Win[o][i] * u_at(t, i); z[o] = a; }
			std::vector<double> xbc(conv_dim);
			for (int c = 0; c < conv_dim; ++c) {
				double raw = z[xbc_off + c];
				double cv = convW[c][0] * (t > 0 ? prevXBCraw[c] : 0.0) + convW[c][1] * raw;
				xbc[c] = p_silu(cv); prevXBCraw[c] = raw;
			}
			std::vector<double> dt(nheads), dA(nheads);
			for (int h = 0; h < nheads; ++h) { dt[h] = p_softplus(z[dt_off + h] + dt_bias[h]); dA[h] = p_exp(dt[h] * A[h]); }
			std::vector<double> yinner(d_ssm);
			for (int h = 0; h < nheads; ++h) for (int p = 0; p < headdim; ++p) {
				double xhp = xbc[h * headdim + p], yhp = 0.0;
				for (int n = 0; n < d_state; ++n) {
					double b = xbc[d_ssm + n], c = xbc[d_ssm + ngroups * d_state + n];
					int k = (h * headdim + p) * d_state + n;
					st[k] = st[k] * dA[h] + dt[h] * b * xhp;
					yhp += st[k] * c;
				}
				yhp += D[h] * xhp;
				int idx = h * headdim + p;
				yinner[idx] = yhp * p_silu(z[z_off + idx]) * norm_w[idx];
			}
			for (int o = 0; o < d_model; ++o) { double a = 0; for (int i = 0; i < d_inner; ++i) a += Wout[o][i] * yinner[i]; out_ref[t][o] = a; }
		}
	}

	// ---- CKKS context ----
	CCParams<CryptoContextCKKSRNS> parameters;
	parameters.SetSecretKeyDist(UNIFORM_TERNARY);
	parameters.SetSecurityLevel(sec128 ? HEStd_128_classic : HEStd_NotSet);
	parameters.SetRingDim(sec128 ? (1u << 17) : (1u << 16));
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
	const uint32_t numSlots = 8;
	std::cout << "ring=" << cc->GetRingDimension() << " depth=" << depth << " T=" << T
			  << " security=" << (sec128 ? "128-bit" : "demo") << "  (complete FHEMamba2 block)" << std::endl;
	auto keys = cc->KeyGen();
	cc->EvalMultKeyGen(keys.secretKey);
	cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
	cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);
	cc->LoadContext(keys.publicKey);

	auto enc = [&](double s) { std::vector<double> v(numSlots, s); Plaintext p = cc->MakeCKKSPackedPlaintext(v); return cc->Encrypt(keys.publicKey, p); };
	auto rem = [&](Ciphertext<DCRTPoly> c) -> int { return (int)depth - (int)c->GetLevel() - ((int)c->GetNoiseScaleDeg() - 1); };
	auto silu = [&](Ciphertext<DCRTPoly> z) { return cc->EvalAdd(cc->EvalMult(z, 0.5), cc->EvalMult(cc->EvalMult(z, z), 0.25)); };
	auto softplus = [&](Ciphertext<DCRTPoly> v) { return cc->EvalAdd(cc->EvalAdd(cc->EvalMult(v, 0.5), cc->EvalMult(cc->EvalMult(v, v), 0.125)), 0.6931471805599453); };
	auto pexp = [&](Ciphertext<DCRTPoly> u) { return cc->EvalAdd(cc->EvalAdd(u, cc->EvalMult(cc->EvalMult(u, u), 0.5)), 1.0); };
	auto lin = [&](std::vector<Ciphertext<DCRTPoly>>& ins, const std::vector<double>& w) {
		Ciphertext<DCRTPoly> acc; bool first = true;
		for (size_t i = 0; i < w.size(); ++i) { auto t = cc->EvalMult(ins[i], w[i]); acc = first ? t : cc->EvalAdd(acc, t); first = false; }
		return acc;
	};
	auto read0 = [&](Ciphertext<DCRTPoly> c) -> double { Plaintext r; cc->Decrypt(keys.secretKey, c, &r); r->SetLength(1); return r->GetRealPackedValue()[0]; };

	int n_boot = 0; double t_boot_ms = 0.0, fid_err = -1.0, total_ms = 0.0;
	auto t0 = Clock::now();
	std::vector<Ciphertext<DCRTPoly>> st(nheads * headdim * d_state);
	for (auto& s : st) s = enc(0.0);
	std::vector<Ciphertext<DCRTPoly>> prevXBCraw(conv_dim);
	bool have_prev = false;
	const int fid_t = 4;
	for (int t = 0; t < T; ++t) {
		std::vector<Ciphertext<DCRTPoly>> u(d_model);
		for (int i = 0; i < d_model; ++i) u[i] = enc(u_at(t, i));
		// in_proj
		std::vector<Ciphertext<DCRTPoly>> z(d_in_proj);
		for (int o = 0; o < d_in_proj; ++o) z[o] = lin(u, Win[o]);
		// conv + silu on xBC
		std::vector<Ciphertext<DCRTPoly>> xbc(conv_dim), curRaw(conv_dim);
		for (int c = 0; c < conv_dim; ++c) {
			curRaw[c] = z[xbc_off + c];
			auto cv = cc->EvalMult(curRaw[c], convW[c][1]);
			if (have_prev) cv = cc->EvalAdd(cv, cc->EvalMult(prevXBCraw[c], convW[c][0]));
			xbc[c] = silu(cv);
		}
		prevXBCraw = curRaw; have_prev = true;
		// dt, dA
		std::vector<Ciphertext<DCRTPoly>> dt(nheads), dA(nheads);
		for (int h = 0; h < nheads; ++h) { dt[h] = softplus(cc->EvalAdd(z[dt_off + h], dt_bias[h])); dA[h] = pexp(cc->EvalMult(dt[h], A[h])); }
		// ssm + gate + norm
		std::vector<Ciphertext<DCRTPoly>> yinner(d_ssm);
		for (int h = 0; h < nheads; ++h) for (int p = 0; p < headdim; ++p) {
			auto xhp = xbc[h * headdim + p];
			Ciphertext<DCRTPoly> yhp; bool first = true;
			for (int n = 0; n < d_state; ++n) {
				auto b = xbc[d_ssm + n], c = xbc[d_ssm + ngroups * d_state + n];
				int k = (h * headdim + p) * d_state + n;
				auto dBx = cc->EvalMult(cc->EvalMult(dt[h], b), xhp);
				st[k] = cc->EvalAdd(cc->EvalMult(st[k], dA[h]), dBx);
				auto term = cc->EvalMult(st[k], c);
				yhp = first ? term : cc->EvalAdd(yhp, term); first = false;
			}
			yhp = cc->EvalAdd(yhp, cc->EvalMult(xhp, D[h]));
			int idx = h * headdim + p;
			yhp = cc->EvalMult(yhp, silu(z[z_off + idx]));
			yinner[idx] = cc->EvalMult(yhp, norm_w[idx]);
		}
		// out_proj
		std::vector<Ciphertext<DCRTPoly>> out(d_model);
		for (int o = 0; o < d_model; ++o) out[o] = lin(yinner, Wout[o]);
		// fidelity at a pristine step
		if (t == fid_t) { try { double e = 0; for (int o = 0; o < d_model; ++o) e = std::max(e, std::fabs(read0(out[o]) - out_ref[t][o])); fid_err = e; } catch (const std::exception&) {} }
		// bootstrap carried state when low
		for (auto& s : st) if (rem(s) <= 6) { auto tb = Clock::now(); cc->EvalBootstrapInPlace(s); t_boot_ms += ms_since(tb); ++n_boot; }
	}
	total_ms = ms_since(t0);

	std::cout << "\n==== MILESTONE 5b RESULT (complete FHEMamba2 block) ====" << std::endl;
	std::cout << "T=" << T << "  d_model=" << d_model << " d_inner=" << d_inner << " nheads=" << nheads << " d_state=" << d_state
			  << "  security=" << (sec128 ? "128-bit" : "demo") << std::endl;
	std::cout << "ops/step: in_proj(" << d_in_proj << "x" << d_model << ") + conv + SSM + gate/norm + out_proj(" << d_model << "x" << d_inner << ")" << std::endl;
	std::cout << "bootstraps performed     : " << n_boot << std::endl;
	std::cout << "total latency            : " << total_ms << " ms (" << total_ms / T << " ms/step)" << std::endl;
	std::cout << "  of which bootstrapping : " << t_boot_ms << " ms" << std::endl;
	std::cout << "fidelity @ t=" << fid_t << " (pristine): max abs err vs plaintext = " << fid_err
			  << (fid_err >= 0.0 && fid_err < 1e-2 ? "   [PASS: matches plaintext]" : "") << std::endl;
	return 0;
}
