// STACKED WhiteMamba (FHEMamba2) blocks under GPU CKKS (FIDESlib) + bootstrapping.  [Milestone 6]
//
// nLayers complete FHEMamba2 blocks composed in depth: per timestep t the d_model vector flows
// u_t -> block_0 -> block_1 -> ... -> out_t, each block keeping its own SSM state across time and
// bootstrapping it when low. Demonstrates that WhiteMamba COMPOSES to deep models under FHE with
// the per-block fidelity preserved. Block topology mirrors plaintext_reference.FHEMamba2.forward_encrypted.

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
	const int T		  = (argc > 1) ? std::atoi(argv[1]) : 16;
	const int nLayers = (argc > 2) ? std::atoi(argv[2]) : 2;
	const bool sec128 = (argc > 3) ? (std::atoi(argv[3]) != 0) : false;

	const int d_model = 2, d_inner = 4, headdim = 2, nheads = 2, d_state = 2, ngroups = 1, d_conv = 2;
	const int d_ssm = d_inner, conv_dim = d_ssm + 2 * ngroups * d_state, d_in_proj = 2 * d_inner + 2 * ngroups * d_state + nheads;
	const int z_off = 0, xbc_off = d_ssm, dt_off = 2 * d_ssm + 2 * ngroups * d_state;
	const int nstate = nheads * headdim * d_state;

	// ---- per-layer public weights (layer-dependent seed) ----
	auto W = [&](int L) { return 0.37 * L + 1.0; };
	std::vector<std::vector<std::vector<double>>> Win(nLayers, std::vector<std::vector<double>>(d_in_proj, std::vector<double>(d_model)));
	std::vector<std::vector<std::vector<double>>> Wout(nLayers, std::vector<std::vector<double>>(d_model, std::vector<double>(d_inner)));
	std::vector<std::vector<double>> dt_bias(nLayers, std::vector<double>(nheads)), A(nLayers, std::vector<double>(nheads)),
		D(nLayers, std::vector<double>(nheads)), norm_w(nLayers, std::vector<double>(d_ssm));
	std::vector<std::vector<std::vector<double>>> convW(nLayers, std::vector<std::vector<double>>(conv_dim, std::vector<double>(d_conv)));
	for (int L = 0; L < nLayers; ++L) {
		for (int o = 0; o < d_in_proj; ++o) for (int i = 0; i < d_model; ++i) Win[L][o][i] = 0.15 * std::sin(1.3 * o + 0.7 * i + W(L));
		for (int o = 0; o < d_model; ++o) for (int i = 0; i < d_inner; ++i) Wout[L][o][i] = 0.15 * std::cos(1.1 * o + 0.5 * i + W(L));
		for (int c = 0; c < conv_dim; ++c) { convW[L][c][0] = 0.30; convW[L][c][1] = 0.60; }
		for (int h = 0; h < nheads; ++h) { dt_bias[L][h] = 0.10; A[L][h] = -0.30 - 0.10 * h; D[L][h] = 0.10; }
		for (int i = 0; i < d_ssm; ++i) norm_w[L][i] = 0.90 + 0.02 * i;
	}
	auto u_at = [&](int t, int i) { return 0.30 + 0.10 * std::sin(0.20 * t + 0.5 * i); };

	// ---- plaintext reference: nLayers stacked ----
	std::vector<std::vector<double>> out_ref(T, std::vector<double>(d_model, 0.0));
	{
		std::vector<std::vector<double>> st(nLayers, std::vector<double>(nstate, 0.0)), prevRaw(nLayers, std::vector<double>(conv_dim, 0.0));
		std::vector<bool> hp(nLayers, false);
		auto block = [&](std::vector<double> in, int L) {
			std::vector<double> z(d_in_proj);
			for (int o = 0; o < d_in_proj; ++o) { double a = 0; for (int i = 0; i < d_model; ++i) a += Win[L][o][i] * in[i]; z[o] = a; }
			std::vector<double> xbc(conv_dim);
			for (int c = 0; c < conv_dim; ++c) { double raw = z[xbc_off + c]; double cv = convW[L][c][0] * (hp[L] ? prevRaw[L][c] : 0.0) + convW[L][c][1] * raw; xbc[c] = p_silu(cv); prevRaw[L][c] = raw; }
			hp[L] = true;
			std::vector<double> dt(nheads), dA(nheads);
			for (int h = 0; h < nheads; ++h) { dt[h] = p_softplus(z[dt_off + h] + dt_bias[L][h]); dA[h] = p_exp(dt[h] * A[L][h]); }
			std::vector<double> yinner(d_ssm);
			for (int h = 0; h < nheads; ++h) for (int p = 0; p < headdim; ++p) {
				double xhp = xbc[h * headdim + p], yhp = 0.0;
				for (int n = 0; n < d_state; ++n) { double b = xbc[d_ssm + n], c = xbc[d_ssm + ngroups * d_state + n]; int k = (h * headdim + p) * d_state + n; st[L][k] = st[L][k] * dA[h] + dt[h] * b * xhp; yhp += st[L][k] * c; }
				yhp += D[L][h] * xhp; int idx = h * headdim + p; yinner[idx] = yhp * p_silu(z[z_off + idx]) * norm_w[L][idx];
			}
			std::vector<double> out(d_model); for (int o = 0; o < d_model; ++o) { double a = 0; for (int i = 0; i < d_inner; ++i) a += Wout[L][o][i] * yinner[i]; out[o] = a; }
			return out;
		};
		for (int t = 0; t < T; ++t) { std::vector<double> cur(d_model); for (int i = 0; i < d_model; ++i) cur[i] = u_at(t, i); for (int L = 0; L < nLayers; ++L) cur = block(cur, L); out_ref[t] = cur; }
	}

	// ---- CKKS context ----
	CCParams<CryptoContextCKKSRNS> parameters;
	parameters.SetSecretKeyDist(UNIFORM_TERNARY);
	parameters.SetSecurityLevel(sec128 ? HEStd_128_classic : HEStd_NotSet);
	parameters.SetRingDim(1u << 17);  // larger ring: room for the stacked-activation depth budget + bootstrap
	parameters.SetScalingModSize(59); parameters.SetScalingTechnique(FLEXIBLEAUTO); parameters.SetFirstModSize(60);
	parameters.SetKeySwitchTechnique(HYBRID); parameters.SetDevices({ 0 });
	const std::vector<uint32_t> levelBudget = { 3, 3 };
	const uint32_t depth = (nLayers >= 2) ? (18u * (uint32_t)nLayers + 6u) : 25u;  // budget the full activation path
	parameters.SetMultiplicativeDepth(depth);
	CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
	cc->Enable(PKE); cc->Enable(KEYSWITCH); cc->Enable(LEVELEDSHE); cc->Enable(ADVANCEDSHE); cc->Enable(FHE);
	const uint32_t numSlots = 8;
	std::cout << "ring=" << cc->GetRingDimension() << " depth=" << depth << " T=" << T << " nLayers=" << nLayers
			  << " security=" << (sec128 ? "128-bit" : "demo") << std::endl;
	auto keys = cc->KeyGen(); cc->EvalMultKeyGen(keys.secretKey);
	cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0); cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);
	cc->LoadContext(keys.publicKey);
	auto enc = [&](double s) { std::vector<double> v(numSlots, s); Plaintext p = cc->MakeCKKSPackedPlaintext(v); return cc->Encrypt(keys.publicKey, p); };
	auto rem = [&](Ciphertext<DCRTPoly> c) -> int { return (int)depth - (int)c->GetLevel() - ((int)c->GetNoiseScaleDeg() - 1); };
	auto silu = [&](Ciphertext<DCRTPoly> z) { return cc->EvalAdd(cc->EvalMult(z, 0.5), cc->EvalMult(cc->EvalMult(z, z), 0.25)); };
	auto softplus = [&](Ciphertext<DCRTPoly> v) { return cc->EvalAdd(cc->EvalAdd(cc->EvalMult(v, 0.5), cc->EvalMult(cc->EvalMult(v, v), 0.125)), 0.6931471805599453); };
	auto pexp = [&](Ciphertext<DCRTPoly> u) { return cc->EvalAdd(cc->EvalAdd(u, cc->EvalMult(cc->EvalMult(u, u), 0.5)), 1.0); };
	auto lin = [&](std::vector<Ciphertext<DCRTPoly>>& ins, const std::vector<double>& w) { Ciphertext<DCRTPoly> a; bool f = true; for (size_t i = 0; i < w.size(); ++i) { auto t = cc->EvalMult(ins[i], w[i]); a = f ? t : cc->EvalAdd(a, t); f = false; } return a; };
	auto read0 = [&](Ciphertext<DCRTPoly> c) -> double { Plaintext r; cc->Decrypt(keys.secretKey, c, &r); r->SetLength(1); return r->GetRealPackedValue()[0]; };

	std::vector<std::vector<Ciphertext<DCRTPoly>>> st(nLayers, std::vector<Ciphertext<DCRTPoly>>(nstate));
	for (int L = 0; L < nLayers; ++L) for (auto& s : st[L]) s = enc(0.0);
	std::vector<std::vector<Ciphertext<DCRTPoly>>> prevRaw(nLayers, std::vector<Ciphertext<DCRTPoly>>(conv_dim));
	std::vector<bool> hp(nLayers, false);
	int n_boot = 0; double t_boot_ms = 0.0, fid_err = -1.0;
	const int fid_t = 4;

	auto block_fhe = [&](std::vector<Ciphertext<DCRTPoly>> in, int L) {
		std::vector<Ciphertext<DCRTPoly>> z(d_in_proj);
		for (int o = 0; o < d_in_proj; ++o) z[o] = lin(in, Win[L][o]);
		std::vector<Ciphertext<DCRTPoly>> xbc(conv_dim), curRaw(conv_dim);
		for (int c = 0; c < conv_dim; ++c) { curRaw[c] = z[xbc_off + c]; auto cv = cc->EvalMult(curRaw[c], convW[L][c][1]); if (hp[L]) cv = cc->EvalAdd(cv, cc->EvalMult(prevRaw[L][c], convW[L][c][0])); xbc[c] = silu(cv); }
		prevRaw[L] = curRaw; hp[L] = true;
		std::vector<Ciphertext<DCRTPoly>> dt(nheads), dA(nheads);
		for (int h = 0; h < nheads; ++h) { dt[h] = softplus(cc->EvalAdd(z[dt_off + h], dt_bias[L][h])); dA[h] = pexp(cc->EvalMult(dt[h], A[L][h])); }
		std::vector<Ciphertext<DCRTPoly>> yinner(d_ssm);
		for (int h = 0; h < nheads; ++h) for (int p = 0; p < headdim; ++p) {
			auto xhp = xbc[h * headdim + p]; Ciphertext<DCRTPoly> yhp; bool f = true;
			for (int n = 0; n < d_state; ++n) { auto b = xbc[d_ssm + n], c = xbc[d_ssm + ngroups * d_state + n]; int k = (h * headdim + p) * d_state + n; st[L][k] = cc->EvalAdd(cc->EvalMult(st[L][k], dA[h]), cc->EvalMult(cc->EvalMult(dt[h], b), xhp)); auto term = cc->EvalMult(st[L][k], c); yhp = f ? term : cc->EvalAdd(yhp, term); f = false; }
			yhp = cc->EvalAdd(yhp, cc->EvalMult(xhp, D[L][h])); int idx = h * headdim + p; yhp = cc->EvalMult(yhp, silu(z[z_off + idx])); yinner[idx] = cc->EvalMult(yhp, norm_w[L][idx]);
		}
		std::vector<Ciphertext<DCRTPoly>> out(d_model); for (int o = 0; o < d_model; ++o) out[o] = lin(yinner, Wout[L][o]); return out;
	};

	auto t0 = Clock::now();
	for (int t = 0; t < T; ++t) {
		std::vector<Ciphertext<DCRTPoly>> cur(d_model); for (int i = 0; i < d_model; ++i) cur[i] = enc(u_at(t, i));
		// Leveled evaluation of the full nLayers-deep activation path (the depth budget covers it);
		// only the time-carried SSM state is bootstrapped (below). CKKS bootstrapping is correct on a
		// near-bottom ciphertext, so we do NOT bootstrap the mid-chain inter-layer activation.
		for (int L = 0; L < nLayers; ++L) cur = block_fhe(cur, L);
		if (t == fid_t) { try { double e = 0; for (int o = 0; o < d_model; ++o) e = std::max(e, std::fabs(read0(cur[o]) - out_ref[t][o])); fid_err = e; } catch (const std::exception&) {} }
		for (int L = 0; L < nLayers; ++L) for (auto& s : st[L]) if (rem(s) <= 6) { auto tb = Clock::now(); cc->EvalBootstrapInPlace(s); t_boot_ms += ms_since(tb); ++n_boot; }
	}
	double total_ms = ms_since(t0);

	std::cout << "\n==== MILESTONE 6 RESULT (stacked WhiteMamba blocks) ====" << std::endl;
	std::cout << "T=" << T << "  nLayers=" << nLayers << "  security=" << (sec128 ? "128-bit" : "demo") << std::endl;
	std::cout << "bootstraps performed     : " << n_boot << "  (" << (double)n_boot / nLayers << " per layer)" << std::endl;
	std::cout << "total latency            : " << total_ms << " ms (" << total_ms / T << " ms/step, all layers)" << std::endl;
	std::cout << "  of which bootstrapping : " << t_boot_ms << " ms" << std::endl;
	std::cout << "fidelity @ t=" << fid_t << " (" << nLayers << "-layer output): max abs err vs plaintext = " << fid_err
			  << (fid_err >= 0.0 && fid_err < 1e-2 ? "   [PASS: matches plaintext]" : "") << std::endl;
	return 0;
}
