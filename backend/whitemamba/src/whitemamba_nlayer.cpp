// WhiteMamba FAITHFUL circuit-C N-layer mamba2-130m backbone under FHE (full width, ORIGINAL weights).
// === Track A Phase 2 Step 2 ===
// Replaces the deg-2 milestone nonlinearities + global deg-63 norm with the plaintext-validated FAITHFUL circuit C:
//   - deg-48 Chebyshev SiLU/softplus (input clamp +/-16 via a poly clamp, output clamp), bounded contractive
//     decay exp on [-30,0.5] (A_MAX=16, dA in (0,1]).
//   - per-(layer,site) RELATIVE-error rsqrt RMSNorm, 49 sites loaded from circuitC_rsqrt.txt:
//       48 poly sites (per-site center c_j + guard band [lo,hi] + cheby coeffs; clamp r=s/c into band).
//       1 hard site g0 (layer-0 gated norm) = band-clamped deg-21 cheby SEED + 4 Newton iters
//         y <- 0.5*y*(3 - s*y^2) on the TRUE (UNCLAMPED) s (17 levels). Do NOT clamp s in the NR refinement.
//   - head = final norm_f as the b24 RMSNorm site (circuit C uses RMSNorm at norm_f, not a foldable affine).
// Weights: student_circuitC.bin (ORIGINAL mamba2-130m, A_MAX=16, cpp tensor order). rsqrt: circuitC_rsqrt.txt.
// The in-program PLAINTEXT reference uses the SAME ops as the FHE path -> "encrypted ~= plaintext-C" certifies
// the CKKS noise; "plaintext-C == circuit C" (token 187) certifies faithfulness.
//
// === #24 ENCODE-ONCE AMORTIZATION (G1 force-multiplier) ===
// The public plaintext weight DIAGONALS (conv matmul pts) + small mask/weight vectors (pmul) are IDENTICAL
// across forwards, and the per-op CKKS LEVEL trajectory is data-independent (boots trigger on `rem`, a pure
// function of level/nsd; fresh-encrypted inputs all start at the same level) -> they can be encoded ONCE and
// REUSED. Two PERSISTENT host-side caches, keyed by LAYER (weights differ per layer) and survive across reps:
//   - PMC_L[L][pmi]        : pmul plaintexts, indexed by per-(layer) call position pmi (resets per token).
//   - CONV_PTS_C[L][site]  : conv_matmul weight-diagonal pts, indexed by per-(layer) conv site (0..5).
// Forward 1 (cold) ENCODES + STORES (the one-time ~1219s). Forward 2+ (warm) REUSE -> 0 encode. The CPU
// encoding stays host-resident (host has ~1TB RAM); only the GPU copy is streamed in (auto-loaded by
// EvalMult/ConvolutionTransform) and EVICTED after each use, so GPU memory stays bounded (the 65GB diagonals
// never all co-reside on-device). This amortizes the encode-bound forward: G1 cert + scaling are repeated-forward.
// args: whitemamba_nlayer Ts depth ndeg nrange NL [NREP]
//   NREP>1 OR Ts>1 -> AMORTIZE: run multiple forwards/tokens in ONE process, encode-once, reuse.
//   (ndeg/nrange now only fallback for missing sites)
#include <fideslib.hpp>
extern "C" int cudaMemGetInfo(size_t* free, size_t* total); // CUDA runtime (cudart already linked)
extern "C" int cudaSetDevice(int); extern "C" int cudaGetDevice(int*); extern "C" int cudaGetDeviceCount(int*); // [mgpu] per-GPU HBM probe
extern "C" int cudaProfilerStart(); extern "C" int cudaProfilerStop(); // [s18-profile] default-off Nsight capture range
extern "C" void fideslib_alloc_stats(); // [g0-diag] per-GPU allocator accounting
extern "C" void fideslib_registry_stats(); // [ph2-diag] api registry sizes
extern "C" void fideslib_leak_dump(); // [leaktrace] unfreed-block stack histogram
extern "C" void fideslib_leak_mark(); // [leaktrace] reset tracker (epoch mark)
#include <cstring>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

// CudaUtils.cuh also includes CUDA driver headers that are intentionally not
// part of this app target's include path.  These are the two existing NVTX
// wrapper declarations exported by fideslib.a; keeping the declaration here
// avoids changing the production target's CUDA include/link configuration.
namespace FIDESlib {
enum NVTX_CATEGORIES { NONE, LIFETIME, FUNCTION };
void CudaNvtxStart(const std::string msg,NVTX_CATEGORIES cat=FUNCTION,int val=0);
void CudaNvtxStop(const std::string msg="",NVTX_CATEGORIES cat=FUNCTION);
}
using namespace fideslib;

// [s21-module-prof] A disabled range performs no NVTX call and does not build
// its label.  The profiling runner enables these ranges only for the separately
// captured Table-I continuation, so ordinary execution has only a predictable
// false branch at each coarse operator boundary and no CUDA synchronization.
struct WMNvtxRange {
  bool active=false;
  std::string name;
  WMNvtxRange(bool enable,const char*label,int payload=0):active(enable){
    if(active){name=label;FIDESlib::CudaNvtxStart(name,FIDESlib::FUNCTION,payload);}
  }
  WMNvtxRange(const WMNvtxRange&)=delete;
  WMNvtxRange&operator=(const WMNvtxRange&)=delete;
  void stop(){if(active){FIDESlib::CudaNvtxStop(name,FIDESlib::FUNCTION);active=false;}}
  ~WMNvtxRange(){stop();}
};

static uint32_t next_pow2(uint32_t x){uint32_t p=1;while(p<x)p<<=1;return p;}
// Chebyshev coeffs in the OpenFHE/"c0/2" convention (EvalChebyshevSeries-compatible). chebEval mirrors it.
static std::vector<double> chebCoeffs(std::function<double(double)> f,double a,double b,int deg){
  int N=deg+1;std::vector<double> c(deg+1,0.0);
  for(int k=0;k<=deg;++k){double s=0;for(int j=0;j<N;++j){double th=M_PI*(j+0.5)/N;double xj=std::cos(th);double sj=0.5*(b-a)*xj+0.5*(a+b);s+=f(sj)*std::cos(k*th);}c[k]=(2.0/N)*s;}
  return c;}
static double chebEval(const std::vector<double>&c,double x,double a,double b){
  double u=(2.0*x-a-b)/(b-a),b1=0,b2=0; for(int k=(int)c.size()-1;k>=1;--k){double t=2.0*u*b1-b2+c[k];b2=b1;b1=t;} return u*b1-b2+0.5*c[0];}
// Imported (numpy chebvander) coeffs: series value = sum_k c[k] T_k(t) (c[0] NOT halved). Eval via Clenshaw.
static double chebEvalImp(const std::vector<double>&c,double x,double a,double b){
  double u=(2.0*x-a-b)/(b-a),b0=0,b1=0; for(int k=(int)c.size()-1;k>=1;--k){double t=c[k]+2.0*u*b0-b1;b1=b0;b0=t;} return c[0]+u*b0-b1;}
// To call EvalChebyshevSeries (c0/2 convention) with imported coeffs, double c[0]:
static std::vector<double> impToOFHE(const std::vector<double>&c){std::vector<double> r=c; if(!r.empty())r[0]*=2.0; return r;}

// Per-site rsqrt fit record (loaded from circuitC_rsqrt.txt).
struct SiteFit{ double center,lo,hi; int deg,newton; std::vector<double> c; std::vector<double> c_ofhe; };
#include <unistd.h> // [wavefront] access()/usleep() for ct-file handshakes

int main(int argc,char*argv[]){ setvbuf(stdout,NULL,_IONBF,0);
  setbuf(stdout,NULL);
  int dm=768; if(const char*e=getenv("WM_DM"))dm=std::atoi(e);
  const int hd=64,ds=128,dc=4,Vp=50288;
  const int di=2*dm,nh=di/hd,DIP=2*di+2*ds+nh,cdim=di+2*ds; // derived (Mamba-2: expand=2, headdim=64, ngroups=1)
  const int Ts=(argc>1)?std::atoi(argv[1]):1;
  const uint32_t depth=(argc>2)?std::atoi(argv[2]):44;
  const int ndeg=(argc>3)?std::atoi(argv[3]):31; const double nrange=(argc>4)?std::atof(argv[4]):16.0; // fallback only
  const int NL=(argc>5)?std::atoi(argv[5]):24;
  const int NREP=(argc>6)?std::atoi(argv[6]):1;
  int L_lo=0,L_hi=NL; if(const char*lb=getenv("WM_LBLOCK")){int a=0,b=0;if(sscanf(lb,"%d:%d",&a,&b)==2&&a>=0&&b<=NL&&a<b){L_lo=a;L_hi=b;printf("[wavefront] LBLOCK layers [%d,%d)\n",L_lo,L_hi);}} // [wavefront] pipeline-stage layer block
  int TC=Ts; if(const char*e=getenv("WM_CHUNK")){int v=std::atoi(e); if(v>0&&v<Ts)TC=v;} const int NCH=(Ts+TC-1)/TC; // [wavefront] chunked emission: run the layer block Tc tokens at a time so downstream stages start early; TC=Ts (default) = the monolithic pass
  if(TC<Ts)printf("[wavefront] CHUNK Tc=%d (%d chunks)\n",TC,NCH);
  // [s18] Sylph Table-I protocol mode.  Run one process with Ts=P+1 and
  // WM_CHUNK=P: chunk 0 is the P-token prefill, chunk 1 is a single online
  // continuation.  The existing per-layer stateP/conv-history arrays persist
  // across chunks, so decode consumes the encrypted state produced by prefill.
  // Phase-local timers below report the two workloads separately.
  int WMTABLE1P=0;if(const char*e=getenv("WM_TABLE1_PREFILL"))WMTABLE1P=std::atoi(e);
  const bool WMTABLE1=WMTABLE1P>0;
  if(WMTABLE1&&(Ts!=WMTABLE1P+1||TC<=0||WMTABLE1P%TC!=0||NCH!=WMTABLE1P/TC+1)){
    fprintf(stderr,"WM_TABLE1_PREFILL=%d requires Ts=%d and a WM_CHUNK divisor of the prefill (got Ts=%d TC=%d NCH=%d)\n",WMTABLE1P,WMTABLE1P+1,Ts,TC,NCH);return 2;}
  const bool WMTABLE1EVICT=WMTABLE1&&(!getenv("WM_TABLE1_EVICT")||std::atoi(getenv("WM_TABLE1_EVICT"))!=0);
  const bool WMTABLE1CUDAPROF=WMTABLE1&&getenv("WM_TABLE1_CUDAPROF")!=nullptr;
  const bool WMTABLE1MODNVTX=WMTABLE1CUDAPROF&&getenv("WM_TABLE1_MODULE_NVTX")!=nullptr&&std::atoi(getenv("WM_TABLE1_MODULE_NVTX"))!=0;
  if(WMTABLE1)printf("[table1] prefill=%d decode=1 stateful=1 phase_evict=%d cuda_profile_decode=%d module_nvtx=%d\n",WMTABLE1P,(int)WMTABLE1EVICT,(int)WMTABLE1CUDAPROF,(int)WMTABLE1MODNVTX);
  // [wavefront] FIDESlib exposes an async race under the CHUNKED schedule (interleaved layers, small conv
  // batches): the failing configs decode-guard-fail deterministically (C1a/C1b ≡ F1/F2) yet pass with ANY
  // device sync inside the per-token out_proj window (G2/G3 2/2+7/7), while per-(chunk,layer) boundary syncs
  // do NOT fix it (G1 0/7) — i.e., an in-flight-kernel vs free/evict race within the token loop, masked by
  // fine-grained sync. Unchunked schedules never hit it (D1/D2/R0/B6 clean). Mitigation: token-level syncs
  // DEFAULT-ON in chunk mode (cost ~3 syncs/token-layer ≪ compute); WM_CHUNKSYNC=0 disables for A/B.
  const int WMCHUNKSYNC=getenv("WM_CHUNKSYNC")?std::atoi(getenv("WM_CHUNKSYNC")):(TC<Ts?1:0);
  const int NLIN_DEG=getenv("WM_NLIN_DEG")?std::atoi(getenv("WM_NLIN_DEG")):48;                 // deg-48 faithful nonlinearities
  const double A_MAX=16.0;               // circuit C original quality setting
  printf("MAIN START [circuit C] NL=%d Ts=%d depth=%d nlin_deg=%d A_MAX=%.0f\n",NL,Ts,(int)depth,NLIN_DEG,A_MAX);

  // ---- weights: ORIGINAL mamba2-130m in cpp order (emb, lmh, norm_f.weight, norm_f.bias, per-layer) ----
  const char*_binp=getenv("WM_BIN");FILE*f=fopen(_binp?_binp:"/scratch/hongse/FHE_LLM/whitemamba_weights/student_circuitC.bin","rb"); if(!f){printf("FOPEN FAIL (student_circuitC.bin)\n");return 1;}
  fseek(f,0,SEEK_END);long N=ftell(f)/4;fseek(f,0,SEEK_SET);
  std::vector<float> W(N); if(fread(W.data(),4,N,f)!=(size_t)N){printf("rd err\n");return 1;} fclose(f);
  printf("W loaded N=%ld\n",N);
  long off=0; auto T=[&](long c)->const float*{const float*p=&W[off];off+=c;return p;};
  const float* emb=T((long)Vp*dm); const float* lmh=T((long)Vp*dm); const float* nfw=T(dm),*nfb=T(dm); // emb, lm_head, norm_f.weight, norm_f.bias (b24 RMSNorm)
  std::vector<const float*> nw(NL),nb(NL),gw(NL),dtb(NL),Alog(NL),Dv(NL),inp(NL),cw(NL),cb(NL),outp(NL);
  for(int L=0;L<NL;++L){nw[L]=T(dm);nb[L]=T(dm);gw[L]=T(di);dtb[L]=T(nh);Alog[L]=T(nh);Dv[L]=T(nh);inp[L]=T((long)DIP*dm);cw[L]=T((long)cdim*dc);cb[L]=T((long)cdim);outp[L]=T((long)dm*di);}
  printf("weights for %d layers loaded\n",NL);

  // ---- per-site rsqrt (circuitC_rsqrt.txt) ----
  std::map<std::string,SiteFit> SF;
  {const char*_rsp=getenv("WM_RSQRT");FILE*g=fopen(_rsp?_rsp:"/scratch/hongse/FHE_LLM/whitemamba_weights/circuitC_rsqrt.txt","r"); if(!g){printf("FOPEN FAIL (circuitC_rsqrt.txt)\n");return 1;}
   char tag[64]; int nsites=0,seqlen=0,degnl=0; if(fscanf(g,"%63s %d",tag,&nsites)!=2){printf("rsqrt hdr err\n");return 1;}
   // header: NSITES <n> SEQLEN <sl> DEG_NONLIN <d>
   fscanf(g,"%63s %d %63s %d",tag,&seqlen,tag,&degnl);
   for(int i=0;i<nsites;++i){char site[64]; double cen,lo,hi; int deg,nr,nc;
     if(fscanf(g,"%63s %63s %lf %lf %lf %d %d %d",tag,site,&cen,&lo,&hi,&deg,&nr,&nc)!=8){printf("rsqrt site %d hdr err\n",i);return 1;}
     SiteFit sf; sf.center=cen;sf.lo=lo;sf.hi=hi;sf.deg=deg;sf.newton=getenv("WM_NRCAP")?std::min(nr,std::atoi(getenv("WM_NRCAP"))):nr; sf.c.resize(nc);
     for(int k=0;k<nc;++k){if(fscanf(g,"%lf",&sf.c[k])!=1){printf("rsqrt site %s coeff %d err\n",site,k);return 1;}}
     sf.c_ofhe=impToOFHE(sf.c); SF[std::string(site)]=sf;}
   fclose(g); printf("rsqrt loaded: %d sites (seqlen=%d deg_nonlin=%d). g0: deg=%d newton=%d center=%.4f band=[%.4g,%.4g]\n",
     nsites,seqlen,degnl,SF["g0"].deg,SF["g0"].newton,SF["g0"].center,SF["g0"].lo,SF["g0"].hi);}
  auto siteB=[&](int L){return SF.at(L<NL?("b"+std::to_string(L)):("b"+std::to_string(NL)));}; // input norm site
  auto siteG=[&](int L){return SF.at("g"+std::to_string(L));};                            // gated norm site
  // plaintext per-site rsqrt apply (mirrors persite_rsqrt_C._rsqrt_apply: clamp r to band for poly seed; NR on TRUE s)
  auto rinv_pt=[&](const SiteFit&sf,double s){ double r=s/sf.center; double rc=std::min(std::max(r,sf.lo),sf.hi);
    double y=chebEvalImp(sf.c,rc,sf.lo,sf.hi)/std::sqrt(sf.center);
    for(int k=0;k<sf.newton;++k) y=0.5*y*(3.0 - s*y*y); /* TRUE s (NOT clamped) */ return y; };

  // ---- faithful nonlinearities (deg-48 cheby + clamp), plaintext ----
  // SiLU: clip(silu(clip(x,+-16)),-0.5,16.5). softplus: clip(softplus(clip(x,+-16)),0,16.5). exp: clip(exp(clip(u,-30,0.5)),0,2).
  auto silu_t=[&](double x){return x/(1.0+std::exp(-x));};
  auto soft_t=[&](double x){return std::log1p(std::exp(x));};
  // Match training make_cheb: fit over a MARGIN-widened range [lo-0.05*span, hi+0.05*span] and clamp the
  // cheby INPUT to that widened range (NOT exactly +-16). This reproduces circuit C's exact nonlinearities.
  const double MARG=0.05;
  const double siHi=getenv("WM_SICL")?std::atof(getenv("WM_SICL")):16.0,siLo=-siHi,siA=siLo-MARG*(siHi-siLo),siB=siHi+MARG*(siHi-siLo);            // [-17.6,17.6]
  const double spHi=getenv("WM_SICL")?std::atof(getenv("WM_SICL")):16.0,spLo=-spHi,spA=spLo-MARG*(spHi-spLo),spB=spHi+MARG*(spHi-spLo);            // [-17.6,17.6]
  const double expLo=getenv("WM_EXPLO")?std::atof(getenv("WM_EXPLO")):-30.0,expHi=0.5,expA=expLo-MARG*(expHi-expLo),expB=expHi+MARG*(expHi-expLo); // [-31.525,2.025]
  auto siCo=chebCoeffs([&](double x){return silu_t(x);},siA,siB,NLIN_DEG);
  auto spCo=chebCoeffs([&](double x){return soft_t(x);},spA,spB,NLIN_DEG);
  auto expCo=chebCoeffs([&](double u){return std::exp(u);},expA,expB,NLIN_DEG);
  auto p_silu=[&](double x){double xc=std::min(std::max(x,siA),siB);double y=chebEval(siCo,xc,siA,siB);return std::min(std::max(y,-0.5),16.5);};
  auto p_soft=[&](double x){double xc=std::min(std::max(x,spA),spB);double y=chebEval(spCo,xc,spA,spB);return std::min(std::max(y,0.0),16.5);};
  auto p_exp =[&](double u){double uc=std::min(std::max(u,expA),expB);double y=chebEval(expCo,uc,expA,expB);return std::min(std::max(y,0.0),2.0);};
  // FHE input-clamp: clip(x,+-M) ~ M*g(x/M), g=clip(.,-1,1) via deg-Dc cheby over [-R,R]. Inputs |x|<=~64 (silu)
  // / [-90,2] (exp) stay within M*[-R,R]. Cheap saturating clamp that prevents EvalChebyshevSeries blow-up.
  const int CL_DEG=getenv("WM_CLDEG")?std::atoi(getenv("WM_CLDEG")):31; const double CL_R=4.2; /* [s12] clamp cheby degree; deg-31 clip is likely overkill for a saturation -> fidelity-neutral depth lever */
  auto clCo=chebCoeffs([&](double u){return std::min(std::max(u,-1.0),1.0);},-CL_R,CL_R,CL_DEG); auto clCo_o=impToOFHE(chebCoeffs([&](double u){return std::min(std::max(u,-1.0),1.0);},-CL_R,CL_R,CL_DEG));
  (void)clCo_o;

  int toks[256]={10,200,3000,42,5,6,7,8}; if(const char*tk=getenv("WM_TOKS")){int i=0,v=0;bool any=false;for(const char*p=tk;;++p){if(*p>='0'&&*p<='9'){v=v*10+(*p-'0');any=true;}else{if(any&&i<256)toks[i++]=v;v=0;any=false;if(*p==0)break;}}printf("WM_TOKS override: %d toks, first8: ",i);for(int q=0;q<8&&q<i;++q)printf("%d ",toks[q]);printf("\n");}
  // ============================== PLAINTEXT circuit-C reference (NL layers) ==============================
  std::vector<std::vector<double>> H(Ts,std::vector<double>(dm)), Href(Ts,std::vector<double>(dm));
  for(int t=0;t<Ts;++t)for(int i=0;i<dm;++i)H[t][i]=emb[(long)toks[t]*dm+i];
  std::vector<std::vector<double>> es_in(NL,std::vector<double>(Ts,0.0)),es_gn(NL,std::vector<double>(Ts,0.0)); std::vector<double> maxpre(NL,0.0); double g_minuu=0.0,g_maxsilu=0.0,g_maxsg0=0.0;
  std::vector<std::vector<double>> es_y(NL,std::vector<double>(Ts,0.0)),es_gz(NL,std::vector<double>(Ts,0.0)),es_dtv(NL,std::vector<double>(Ts,0.0)); // [sboot] plaintext-known boot scales: pre-gate y, gate pre-act z, softplus dtv (defect-#2 fix: GATEC/DTC boots were UNSCALED on large-magnitude cts)
  std::vector<std::vector<std::vector<double>>> Href_L(NL,std::vector<std::vector<double>>(Ts,std::vector<double>(dm,0.0)));
  // RMSNorm with per-site rsqrt: s=mean(x^2); y = x*rinv_pt(site,s)*w + b
  auto rms_site=[&](const std::vector<double>&x,const float*w,const float*b,const SiteFit&sf,double&es){
    double s=0;for(double v:x)s+=v*v; es=s/x.size(); double r=rinv_pt(sf,es);
    std::vector<double> y(x.size());for(size_t i=0;i<x.size();++i)y[i]=x[i]*r*(w?w[i]:1.0)+(b?b[i]:0.0);return y;};
  std::vector<std::vector<double>> Hn_pt(NL,std::vector<double>(dm,0.0)),Yn_pt(NL,std::vector<double>(di,0.0)); // L,t=0 input-norm + gated-norm outputs (intermediate CKKS certification of the per-site rsqrt)
  std::vector<std::vector<double>> Pre_pt(NL,std::vector<double>(di,0.0)),Out_pt(NL,std::vector<double>(dm,0.0)); // #31 diag: L,t=0 pre-gated-norm (post-scan,gated) + out_proj output (residual increment)
  { std::vector<std::vector<double>> hcur(Ts,std::vector<double>(dm));
    for(int t=0;t<Ts;++t)hcur[t]=H[t];
    for(int L=0;L<NL;++L){
      std::vector<std::vector<double>> st(nh,std::vector<double>(hd*ds,0.0));
      std::vector<std::vector<double>> px(dc-1,std::vector<double>(cdim,0.0));
      for(int t=0;t<Ts;++t){
        double e; auto hn=rms_site(hcur[t],nw[L],nb[L],siteB(L),e); es_in[L][t]=e; if(t==0)Hn_pt[L]=hn;
        std::vector<double> z(DIP); for(int o=0;o<DIP;++o){double a=0;const float*r=inp[L]+(long)o*dm;for(int i=0;i<dm;++i)a+=r[i]*hn[i];z[o]=a;}
        {double s=0;for(int l=0;l<di;++l)s+=z[l]*z[l];es_gz[L][t]=s/di;} // [sboot] gate pre-activation scale
        std::vector<double> xb(cdim); for(int c=0;c<cdim;++c){double acc=cb[L][c];for(int k=0;k<dc-1;++k)acc+=cw[L][(long)c*dc+k]*px[k][c];acc+=cw[L][(long)c*dc+dc-1]*z[di+c];xb[c]=p_silu(acc);}
        for(int k=0;k<dc-2;++k)px[k]=px[k+1]; for(int c=0;c<cdim;++c)px[dc-2][c]=z[di+c];
        std::vector<double> dt(nh),dA(nh); for(int h=0;h<nh;++h){dt[h]=p_soft(z[(2*di+2*ds)+h]+dtb[L][h]);double Ah=-std::min(std::exp((double)Alog[L][h]),A_MAX);double uu=dt[h]*Ah;if(uu<g_minuu)g_minuu=uu;dA[h]=p_exp(uu);}
        {double s=0;for(int h=0;h<nh;++h)s+=dt[h]*dt[h];es_dtv[L][t]=s/nh;} // [sboot] softplus-output scale
        std::vector<double> y(di); for(int h=0;h<nh;++h)for(int p=0;p<hd;++p){int l=h*hd+p;double xhp=xb[l],ys=0;for(int n=0;n<ds;++n){double&s=st[h][p*ds+n];s=s*dA[h]+dt[h]*xb[di+n]*xhp;ys+=s*xb[di+ds+n];}y[l]=ys+Dv[L][h]*xhp;}
        {double s=0;for(int l=0;l<di;++l)s+=y[l]*y[l];es_y[L][t]=s/di;} // [sboot] pre-gate y scale
        std::vector<double> pre(di); for(int l=0;l<di;++l){double sv=p_silu(z[l]);if(std::fabs(z[l])>g_maxsilu)g_maxsilu=std::fabs(z[l]);pre[l]=y[l]*sv;}
        double eg; auto yn=rms_site(pre,gw[L],nullptr,siteG(L),eg); es_gn[L][t]=eg; if(t==0){Yn_pt[L]=yn;Pre_pt[L]=pre;} if(eg>g_maxsg0&&L==0)g_maxsg0=eg; for(double v:pre){double a=std::fabs(v);if(a>maxpre[L])maxpre[L]=a;}
        std::vector<double> out(dm); for(int o=0;o<dm;++o){double a=0;const float*r=outp[L]+(long)o*di;for(int l=0;l<di;++l)a+=r[l]*yn[l];out[o]=a;} if(t==0)Out_pt[L]=out;
        for(int o=0;o<dm;++o)hcur[t][o]+=out[o];
      }
      for(int t=0;t<Ts;++t)Href_L[L][t]=hcur[t];
    }
    for(int t=0;t<Ts;++t)Href[t]=hcur[t];
  }
  printf("PLAINTEXT circuit-C ref done. es_in[0]=%.4f es_in[%d]=%.4f es_gn[0]=%.4f es_gn[%d]=%.4f Href[0][0]=%.4f |Href0|max=%.2f minuu=%.2f maxsilu=%.2f es_gn0=%.4f\n",
         es_in[0][0],NL-1,es_in[NL-1][0],es_gn[0][0],NL-1,es_gn[NL-1][0],Href[0][0],[&]{double m=0;for(double v:Href[0])m=std::max(m,std::fabs(v));return m;}(),g_minuu,g_maxsilu,es_gn[0][0]);
  for(int L=0;L<NL;++L){ // [t1diag] per-token site stats vs fit bands: r=es/center flagged when in the outer 2% of [lo,hi] or outside
    auto band=[&](const SiteFit&sf,double es){double r=es/sf.center;double m=0.02*(sf.hi-sf.lo);const char*fl=(r<sf.lo||r>sf.hi)?"OUT":((r<sf.lo+m||r>sf.hi-m)?"EDGE":"in");return std::pair<double,const char*>(r,fl);};
    printf("  [ESBAND L%d]",L); for(int t=0;t<Ts;++t){auto bi=band(siteB(L),es_in[L][t]);auto bg=band(siteG(L),es_gn[L][t]);printf(" t%d: rB=%.3g(%s) rG=%.3g(%s)",t,bi.first,bi.second,bg.first,bg.second);} printf("\n"); }
  // head = b24 RMSNorm(norm_f) + lm_head + argmax (circuit C). top-2 for margin.
  for(int t=0;t<Ts;++t){double es;auto hh=rms_site(Href[t],nfw,nfb,siteB(NL),es);int b1=0,b2=0;double v1=-1e30,v2=-1e30;for(int vv=0;vv<Vp;++vv){double a=0;const float*rr=lmh+(long)vv*dm;for(int o=0;o<dm;++o)a+=(double)rr[o]*hh[o];if(a>v1){v2=v1;b2=b1;v1=a;b1=vv;}else if(a>v2){v2=a;b2=vv;}}printf("  [plaintext-ref EARLY] t=%d top1=%d logit=%.3f margin=%.4f (circuit-C TRUE student=187)\n",t,b1,v1,v1-v2);}

  // ============================== CKKS full width, 12 shards, with bootstrap ==============================
  CCParams<CryptoContextCKKSRNS> pa; pa.SetSecretKeyDist(UNIFORM_TERNARY);pa.SetSecurityLevel(HEStd_NotSet);pa.SetRingDim(1u<<16);
  // #31 lever (multiply/rescale precision): levelBudget {4,4} AND the late-rinv clamp were both measured no-ops
  // on the L20-23 cliff -> the ~3%/layer noise FLOOR is NOT bootstrap-limited, it is RESCALE/multiply-precision-
  // limited (each deg-48 cheby + matmul rescale loses ~scalingModSize bits). The direct lever is a LARGER
  // scaling modulus: more mantissa bits per level -> lower per-multiply round-off -> lower floor everywhere
  // (model-preserving, just more precision). Trade: +bits in the modulus chain (depth=44 still fits ring 2^16).
  int smod=59; if(const char*sm=getenv("WM_SMOD"))smod=std::atoi(sm);
  int fmod=60; if(const char*fm=getenv("WM_FMOD"))fmod=std::atoi(fm);
  printf("#31 scalingModSize=%d firstModSize=%d\n",smod,fmod);
  std::vector<int> wm_devices={0}; if(const char*dv=getenv("WM_DEVICES")){wm_devices.clear();int v=0;bool any=false;for(const char*p=dv;;++p){if(*p>='0'&&*p<='9'){v=v*10+(*p-'0');any=true;}else{if(any){wm_devices.push_back(v);v=0;any=false;}if(*p==0)break;}}if(wm_devices.empty())wm_devices={0};}
  printf("#mgpu devices=%zu (",wm_devices.size());for(int d:wm_devices)printf("%d ",d);printf(")\n");
  pa.SetScalingModSize(smod);pa.SetScalingTechnique(FLEXIBLEAUTO);pa.SetFirstModSize(fmod);pa.SetKeySwitchTechnique(HYBRID);pa.SetDevices(std::move(wm_devices));
  if(const char*dn=getenv("WM_DNUM")){int v=std::atoi(dn); if(v>0){pa.SetNumLargeDigits((uint32_t)v);printf("#dnum WM_DNUM=%d (hybrid KS digits; default = OpenFHE auto)\n",v);}} // [dnum] KS digit sweep: K=ceil((L+1)/dnum) special primes; trades modup width vs digit count; keys/boots resize accordingly
  const uint32_t numSlots=16384; pa.SetBatchSize(numSlots); pa.SetMultiplicativeDepth(depth);
  int lanesPerShard=numSlots/ds, nShards=(di+lanesPerShard-1)/lanesPerShard;     // 128, 12
  CryptoContext<DCRTPoly> cc=GenCryptoContext(pa); cc->Enable(PKE);cc->Enable(KEYSWITCH);cc->Enable(LEVELEDSHE);cc->Enable(ADVANCEDSHE);cc->Enable(FHE);
  const int dinP=(int)next_pow2(dm), laneP=(int)next_pow2(di);
  // [s17] Real block packing is bounded by the physical CKKS slot count.  At
  // Basis-B width (dm=4096, di=8192), x|g exactly fills all 16384 slots, so a
  // third dt (or dA) block is impossible.  Reject impossible recipes before
  // the expensive key/bootstrap setup instead of corrupting the host heap
  // while constructing an out-of-range mask.
  if(getenv("WM_XG_PACK")&&laneP+di>(int)numSlots){
    fprintf(stderr,"WM_XG_PACK needs %d slots for x|g, but batch size is %u\n",laneP+di,numSlots);return 1;
  }
  if(getenv("WM_XGDT_PACK")&&2*laneP+di>(int)numSlots){
    fprintf(stderr,"WM_XGDT_PACK needs %d slots for x|g|dt, but batch size is %u (disable it at Basis-B width)\n",2*laneP+di,numSlots);return 1;
  }
  if(getenv("WM_XCDTA_PREBOOT")&&2*laneP+di>(int)numSlots){
    fprintf(stderr,"WM_XCDTA_PREBOOT needs %d slots for x|dt|dA, but batch size is %u (disable it at Basis-B width)\n",2*laneP+di,numSlots);return 1;
  }
  if(getenv("WM_XCDT_PREBOOT")&&(int)numSlots/2+di>(int)numSlots){
    fprintf(stderr,"WM_XCDT_PREBOOT needs %d slots for x|dt, but batch size is %u\n",(int)numSlots/2+di,numSlots);return 1;
  }
  if(getenv("WM_PDA_PREBOOT")&&(int)numSlots/2+di>(int)numSlots){
    fprintf(stderr,"WM_PDA_PREBOOT needs %d slots for P|dA, but batch size is %u\n",(int)numSlots/2+di,numSlots);return 1;
  }
  auto bsgsB=[](int P){int b=1;while(b*b<P)b<<=1;return b;};
  auto keys=cc->KeyGen();
  if(const char*kd=getenv("WM_KEYDIR")){ std::string d(kd); // [wavefront] all stage processes share ONE sk/pk (eval/rot/boot keys re-derived locally from the same sk — any valid ksk works)
    if(getenv("WM_KEYSAVE")){
      fideslib::Serial::SerializeToFile(d+"/sk.bin",keys.secretKey,fideslib::SerType::BINARY);
      fideslib::Serial::SerializeToFile(d+"/pk.bin",keys.publicKey,fideslib::SerType::BINARY);
      FILE*m=fopen((d+"/keys.done").c_str(),"w");fclose(m); printf("[wavefront] sk/pk saved to %s\n",kd);
    } else {
      while(access((d+"/keys.done").c_str(),F_OK)!=0)usleep(200000);
      if(!fideslib::Serial::DeserializeFromFile(d+"/sk.bin",keys.secretKey,fideslib::SerType::BINARY)||
         !fideslib::Serial::DeserializeFromFile(d+"/pk.bin",keys.publicKey,fideslib::SerType::BINARY)){printf("[wavefront] key load FAILED\n");return 1;}
      printf("[wavefront] sk/pk loaded from %s\n",kd);
    } }
  cc->EvalMultKeyGen(keys.secretKey);
  std::set<int> rs; for(uint32_t sh=1;sh<numSlots;sh<<=1){rs.insert((int)sh);rs.insert(-(int)sh);}
  for(int P:{dinP,laneP}){int b=bsgsB(P),g=(P+b-1)/b;for(int l=1;l<b;++l)rs.insert(l);for(int j=1;j<g;++j)rs.insert(j*b);}
  for(int P:{dinP,laneP}){int b=bsgsB(P),g=(P+b-1)/b;for(int i=0;i<b;++i)rs.insert(i);auto ci=cc->GetConvolutionTransformRotationIndices(P,b,b,(uint32_t)g);for(int r:ci)rs.insert(r);}
  static const bool WMNMAJ_KEYS=getenv("WM_NMAJ")!=nullptr; // [nmaj-keys] under NMAJ the stage-1 spread, old-gather packing and headspread key families are DEAD -> skip generation (~2.5-4 GB @8B; fit margin)
  if(!WMNMAJ_KEYS)for(int r=0;(1<<r)<lanesPerShard;++r){int a=(1<<r)*(ds-1);if(a<(int)numSlots)rs.insert(a);} // old gather packing rounds
  for(int sh=0;sh<nShards;++sh){int ls=sh*lanesPerShard;if(ls>0)rs.insert(-ls);}
  for(int sh=1;sh<nShards;++sh)rs.insert(sh*lanesPerShard); if(!WMNMAJ_KEYS)for(int k=0;k<7;++k)rs.insert(-127*(1<<k)); // blockexp stage-1
  if(getenv("WM_PXC")&&!WMNMAJ_KEYS){int kb=0;while((1<<kb)<nh)++kb;for(int k=0;k<kb;++k)rs.insert(-(hd-1)*(1<<k));} // [pxc] headspread strides (dead under NMAJ)
  int nativeSparseSlots=getenv("WM_NATIVE_SPARSEBOOT")?std::atoi(getenv("WM_NATIVE_SPARSEBOOT")):0;
  if(nativeSparseSlots>0){
    if(nativeSparseSlots>=(int)numSlots||(numSlots%(uint32_t)nativeSparseSlots)!=0||
       (nativeSparseSlots&(nativeSparseSlots-1))!=0){
      fprintf(stderr,"WM_NATIVE_SPARSEBOOT must be a power-of-two divisor smaller than %u\n",numSlots);return 1;
    }
    // FIDESlib Broadcast tiles the live sparse prefix with rotations of the
    // form k*slots and 1-k*slots.  Bootstrap key generation does not include
    // this representation-conversion family, so register it explicitly before
    // LoadContext.  (For the 8192->16384 case, 1-8192 is the one extra key.)
    const int tileCopies=(int)numSlots/nativeSparseSlots;
    for(int k=1;k<=tileCopies;++k){
      if(k*nativeSparseSlots<(int)numSlots)rs.insert(k*nativeSparseSlots);
      rs.insert(1-k*nativeSparseSlots);
    }
  }
  std::vector<int> rv(rs.begin(),rs.end()); cc->EvalRotateKeyGen(keys.secretKey,rv);
  if(getenv("WM_COMPLEX_PAIRBOOT")||getenv("WM_COMPLEX_LINPAIR")){cc->EvalConjugateKeyGen(keys.secretKey);printf("#s17 diagnostic conjugation key enabled\n");}
  // #31 lever-1 MEASURED no-op: levelBudget {4,4} gave L23 rel 12.2% vs {3,3} 11.9% (no gain) — per-boot LT
  // round-off is NOT the bottleneck. Reverted to the validated {3,3} (reclaims 2 levels for the rinv clamp below).
  std::vector<uint32_t> levelBudget={3,3};
  if(const char*lb=getenv("WM_LB")){int a=0,b=0;if(sscanf(lb,"%d,%d",&a,&b)==2&&a>0&&b>0){levelBudget={(uint32_t)a,(uint32_t)b};}}
  printf("#31 bootstrap levelBudget={%u,%u}\n",levelBudget[0],levelBudget[1]);
  cc->EvalBootstrapSetup(levelBudget,{0,0},numSlots,0); cc->EvalBootstrapKeyGen(keys.secretKey,numSlots);
  if(nativeSparseSlots>0){
    cc->EvalBootstrapSetup(levelBudget,{0,0},(uint32_t)nativeSparseSlots,0);
    cc->EvalBootstrapKeyGen(keys.secretKey,(uint32_t)nativeSparseSlots);
    printf("#s17 native sparse bootstrap setup slots=%d (full=%u)\n",nativeSparseSlots,numSlots);
  }
  cc->LoadContext(keys.publicKey);
  printf("keys+bootstrap ready (rot keys=%zu)\n",rv.size());
  auto rem=[&](Ciphertext<DCRTPoly> c){return (int)depth-(int)c->GetLevel()-((int)c->GetNoiseScaleDeg()-1);};
  double T_enc=0,T_mul=0,T_rot=0,T_boot=0; long C_enc=0; double T_mm=0,T_mm_enc=0;
  auto NOW=[](){return std::chrono::steady_clock::now();};
  auto EL=[&](std::chrono::steady_clock::time_point a){return std::chrono::duration<double>(std::chrono::steady_clock::now()-a).count();};
  int n_boot=0;
  static const bool SCANPROF=getenv("WM_SCANPROF")!=nullptr; // [tier1-verify] sync-marked per-shard scan phase split; default off => no sync, arithmetic-identical
  double T_ph_nlinhead=0,T_ph_nlinchan=0,T_ph_recur=0;
  double T_ph_bcsilu=0,T_ph_shprep=0,T_ph_readout=0,T_ph_gather=0,T_ph_gnorm=0; // [tokprof] remaining token-loop segments
  auto PHs=[&](){ if(SCANPROF)cc->Synchronize(); return NOW(); };
  auto PHm=[&](double&acc,std::chrono::steady_clock::time_point t0){ if(SCANPROF){cc->Synchronize();acc+=EL(t0);} };
  int WM_STATEBOOT=10; if(const char*sb=getenv("WM_STATEBOOT"))WM_STATEBOOT=std::atoi(sb); // [wall-probe] carried-state boot threshold (default 10); higher = refresh state noise more often
  auto HBMUSED=[](){size_t fr=0,tt=0;cudaMemGetInfo(&fr,&tt);return (double)(tt-fr)/1e9;};
  static const bool BOOT_DBG=getenv("WM_BOOTDBG")!=nullptr;
  static const bool KEEPGPU=getenv("WM_KEEPGPU")!=nullptr; // lever#1: keep plaintext diagonals GPU-resident in warm (skip H2D re-stream)
  static const bool WM_BATCH=getenv("WM_BATCH")!=nullptr; // diagonal-outer batch: out_proj over Ts tokens (one diagonal build, applied to all Ts)
  static const bool BATCH_DBG=getenv("WM_BATCHDBG")!=nullptr; // partition conv_matmul_batched compute: rescale/build/apply/evict + HBM (curL==1 only)
  static const bool STREAM_CONV=getenv("FIDESLIB_STREAM_CONV")!=nullptr; // [lever1] per-giant-step diagonal streaming -> on-device residency bStep*8 (8B fit); bit-exact
  static const int STREAM_CONV_MIN_P=[](){const char*e=getenv("FIDESLIB_STREAM_CONV_MIN_P");return e?std::max(0,std::atoi(e)):0;}(); // [s17] stream only transforms at/above this period; 8192 targets Basis-B out_proj while retaining in_proj hoists
  static const bool HOIST_SHARE=getenv("WM_HOIST_SHARE")!=nullptr; // [s13-hoist-share] in_proj: B/C/dt share hn_rep hoist, x/g share hn_rep2 hoist -> 5 input modups+baby-rotation-sets/token -> 2; default OFF
  static const int CONV_TOKEN_BATCH=[](){const char*e=getenv("FIDESLIB_CONV_TOKEN_BATCH");if(!e)return 0;int n=std::atoi(e);if(n==0)return 0;return n==1?4:std::max(2,n);}(); // [s17] fuse LT dot-product launches across bounded token groups; 1 selects safe width 4
  static const bool WMXGPACK=getenv("WM_XG_PACK")!=nullptr; // [s17] batched path: emit x|g in disjoint laneP-sized slot blocks with one PCMM, then mask+half-rotate
  static const bool WMXGPREBOOT=getenv("WM_XG_PREBOOT")!=nullptr; // [s17] ordinary full-slot refresh of packed real x|g before split: two branch refreshes -> one
  static const bool WMXGDTPACK=getenv("WM_XGDT_PACK")!=nullptr; // [s17] extend x|g packing with lane-broadcast dt in a third real slot block: one PCMM+refresh for all three
  static const bool WMXGSHAREDP=getenv("WM_XG_SHARED_P")!=nullptr; // [s17] x|g (optionally |dt) uses the input's dinP period, sharing B|C's exact input hoist instead of padding to output laneP
  static const bool WMBCPACK=getenv("WM_BC_PACK")!=nullptr; // [s17] same-token real packing: B/C in lower/upper 64 lanes of each n-major block through projection+conv+silu
  static const bool WMBCDTPACK=getenv("WM_BCDT_PACK")!=nullptr; // [s17] overlay dt at B/C sentinel lanes, recover by adjacent-lane difference: B|C + dt PCMMs -> one
  static const bool WMXCDTPREBOOT=getenv("WM_XCDT_PREBOOT")!=nullptr; // [s17] same-token real packing: refresh compact x_c/dtv in the two slot halves, then split
  static const bool WMXCDTAPREBOOT=getenv("WM_XCDTA_PREBOOT")!=nullptr; // [s17] refresh compact x_c/dtv/dA in three laneP-spaced real blocks once all three outputs coexist
  static const bool WMPDAPREBOOT=getenv("WM_PDA_PREBOOT")!=nullptr; // [s17] Basis-B-safe two-half refresh: after P=x_c*dtv exists, refresh compact P|dA together
  static const bool WMPAIRBOOT=getenv("WM_PAIRBOOT")!=nullptr; // [s17] Ts-batched path: pair two lower-half token cts, full-bootstrap once, split; no sparse-slot re-tagging
  static const bool WMCOMPLEXPAIR=getenv("WM_COMPLEX_PAIRBOOT")!=nullptr; // [s17] real/imag pair: z=.5a+.5ib; split by conjugation, exact and level-neutral
  static const int WMPAIRMAX=getenv("WM_PAIR_MAX_PER_CALL")?std::max(0,std::atoi(getenv("WM_PAIR_MAX_PER_CALL"))):3; // >3 consecutive complex pairs in one batch-wide call poison pair 4 on GH200
  static const bool WMCOMPLEXLINPAIR=getenv("WM_COMPLEX_LINPAIR")!=nullptr; // [s17] pair adjacent tokens through real-weight batched linear transforms, then conjugate-split
  static const bool WMCOMPLEXLINNOHOIST=getenv("WM_COMPLEX_LINPAIR_NOHOIST")!=nullptr; // [s17 diagnostic] do not reuse a hoist across freshly repacked pair handles
  static const double WMBCPAIRSCALE=[](){const char*e=getenv("WM_BC_PAIR_SCALE");return e?std::max(std::atof(e),1e-9):16.0;}(); // [s17] normalize same-token B/C pair into the certified bootstrap range
  static const bool WMPAIRDTC=getenv("WM_PAIR_DTC")!=nullptr; // [s17] keep dt token pairs packed through softplus+dA, then split once
  static const bool WMTERMINALBOOT=getenv("WM_TERMINAL_BOOT")!=nullptr; // [s17] one final-layer residual refresh; restores direct-decrypt margin after repeated pair splits
  static const bool MGDBG=getenv("WM_MGDBG")!=nullptr; // [mgpu] per-GPU HBM diagnostics (localize g0 imbalance)
  static const bool REMDBG=getenv("WM_REMDBG")!=nullptr; // [depth] rem-trace at boot guards (find underflow)
  auto HBM_MG=[&](const char*lab){ if(!MGDBG)return; int cur=0;cudaGetDevice(&cur); int ndev=0;cudaGetDeviceCount(&ndev); for(int d=0;d<ndev&&d<2;++d){size_t fr=0,tt=0;cudaSetDevice(d);cudaMemGetInfo(&fr,&tt);printf("  [MGDBG %s] g%d=%.1fGB\n",lab,d,(double)(tt-fr)/1e9);} cudaSetDevice(cur); fflush(stdout); fideslib_alloc_stats(); fideslib_registry_stats(); if(getenv("WM_LEAKDUMP")){ if(strstr(lab,"ph1 L1 t3"))fideslib_leak_mark(); if(strstr(lab,"post-outproj L1"))fideslib_leak_dump(); } fflush(stderr); };
  auto BOOT=[&](Ciphertext<DCRTPoly>&c){if(REMDBG)printf("  [RT BOOT-in rem=%d lvl=%u]\n",rem(c),(unsigned)c->GetLevel()); auto _tb=NOW();while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c);
    double hb0=BOOT_DBG?HBMUSED():0.0; auto _ti=NOW();
    cc->EvalBootstrapInPlace(c);
    double ti=EL(_ti); double hb1=BOOT_DBG?HBMUSED():0.0;
    while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c);++n_boot;T_boot+=EL(_tb);
    if(BOOT_DBG&&n_boot<=16)printf("  [BOOT #%d] wall=%.3fs boot=%.3fs rem=%d HBMused %.1f->%.1f GB\n",n_boot,EL(_tb),ti,rem(c),hb0,hb1);};
  auto BOOTS=[&](Ciphertext<DCRTPoly>&c,double s){c=cc->EvalMult(c,1.0/s);BOOT(c);c=cc->EvalMult(c,s);};
  // boot-guard: the deg-48 nonlins (clamp16 ~6 + cheby ~6 = ~12 levels) exceed what's left after the matmuls;
  // a FIDESlib bootstrap recovers ~13-14 usable levels, so boot the input when it has descended below `thr`.
  // Bootstrapping is only valid near the BOTTOM of the chain (rem low) -> thr<=~14 keeps it a valid refresh.
  auto BG=[&](Ciphertext<DCRTPoly> c,int thr){if(REMDBG)printf("  [RT BG thr=%d rem=%d lvl=%u]\n",thr,rem(c),(unsigned)c->GetLevel()); if(rem(c)<=thr)BOOT(c);return c;};
  // [wlvl] level-minimized weight mults: descend the conv INPUT to rem=WM_WLVL before the diagonal
  // encode/mult so the ~P plaintext diagonals are encoded + multiplied at FEWER LIMBS (cost ∝ limbs).
  // Descent = scalar 1.0-mult + rescale per level: value-identical AND keeps FLEXIBLEAUTO scale
  // tracking intact (api SetLevel/dropToLevel drops towers WITHOUT scale adjustment -> value bias).
  static const int WMWLVL=getenv("WM_WLVL")?std::atoi(getenv("WM_WLVL")):0; // 0 = off; else target rem floor
  static const int WMSLVL=getenv("WM_SLVL")?std::atoi(getenv("WM_SLVL")):0; // [slvl] scan-side floor for B_c/C_c (>=15 keeps ym above the BG(12) boot); cuts readout/gather limb cost
  auto WFLOORT=[&](Ciphertext<DCRTPoly> c,int fl){ if(fl<=0)return c;
    while(rem(c)>fl){ c=cc->EvalMult(c,1.0); while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c); }
    if(REMDBG)printf("  [RT WFLOOR out rem=%d lvl=%u]\n",rem(c),(unsigned)c->GetLevel());
    return c; };
  auto WFLOOR=[&](Ciphertext<DCRTPoly> c){ return WFLOORT(c,WMWLVL); };
  // robust decrypt: after many boots the residual cipher is noisy/large -> OpenFHE's Decode approx-error
  // guard trips. Refresh a CLONE via scale-before-boot (scale ~ |ref|max) to a clean high level, then decrypt.
  // Decrypt: refresh a CLONE to a clean HIGH level via scale-before-boot (scale ~ sqrt(mean-square) so the
  // bootstrap input is O(1), like the proven in-flow BOOTS), then rescale + decrypt. Booting from a clean
  // near-bottom state + O(1) magnitude keeps OpenFHE's Decode relative-error guard satisfied even after
  // many circuit boots. (The milestone deg-2 plain rescale+decrypt trips here because deg-48+g0-NR per-op
  // error is larger; the refresh restores precision.)
  // RESILIENT: a fragile near-bottom decrypt (rem ~15) can still trip OpenFHE's Decode approx-error guard
  // run-to-run; a DIAGNOSTIC decrypt must never `terminate` the whole forward. Catch and return EMPTY -> the
  // caller reports "decrypt-failed (probe)" and continues. (The load-bearing certification = the layer-end /
  // final residual decrypt at higher rem ~22, which is robust; only the intermediate g0 yn-probe is at the edge.)
  auto DECVEC=[&](Ciphertext<DCRTPoly> c,double refscale)->std::vector<double>{ try{
    auto hh=c->Clone();while(hh->GetNoiseScaleDeg()>1)cc->RescaleInPlace(hh);
    double s=std::max(refscale,1e-6); hh=cc->EvalMult(hh,1.0/s); while(hh->GetNoiseScaleDeg()>1)cc->RescaleInPlace(hh);
    cc->EvalBootstrapInPlace(hh); while(hh->GetNoiseScaleDeg()>1)cc->RescaleInPlace(hh);
    Plaintext r;cc->Decrypt(keys.secretKey,hh,&r);r->SetLength(numSlots);auto v=r->GetRealPackedValue();
    for(auto&x:v)x*=s; return v; } catch(...){ return std::vector<double>(); } };
  auto DECVEC_DIRECT=[&](Ciphertext<DCRTPoly> c)->std::vector<double>{ try{ // [len-fix] direct decrypt (NO bootstrap) for high-rem hcur -> avoids the diagnostic EvalBootstrap ~8/run limit; precise at rem>>0 (cf DPROBE)
    auto hh=c->Clone(); while(hh->GetNoiseScaleDeg()>1)cc->RescaleInPlace(hh);
    Plaintext r; cc->Decrypt(keys.secretKey,hh,&r); r->SetLength(numSlots); return r->GetRealPackedValue();
  } catch(const std::exception&e){
    printf("    [DECVEC_DIRECT EXC: %s | lvl=%u scaleDeg=%u]\n",e.what(),(unsigned)c->GetLevel(),(unsigned)c->GetNoiseScaleDeg()); return std::vector<double>(); }
    catch(...){ printf("    [DECVEC_DIRECT unknown exc | lvl=%u]\n",(unsigned)c->GetLevel()); return std::vector<double>(); } };
  static const bool BOOTMAG=getenv("WM_BOOTMAG")!=nullptr; // [bootmag] decrypt-probe boot-input magnitudes at the GATEC/DTC/gnorm boot sites (diagnostic only)
  auto BMAG=[&](Ciphertext<DCRTPoly> c,const char*site,int Lc,int tc){ if(!BOOTMAG)return; auto v=DECVEC_DIRECT(c);
    if(v.empty()){printf("  [BOOTMAG %s L%d t%d] decrypt-FAILED rem=%d\n",site,Lc,tc,rem(c));return;}
    double mx=0,s=0; for(double x:v){double a=std::fabs(x);if(a>mx)mx=a;s+=x*x;}
    printf("  [BOOTMAG %s L%d t%d] max=%.3g rms=%.3g rem=%d\n",site,Lc,tc,mx,std::sqrt(s/v.size()),rem(c)); };
  // intermediate probe: rescale+decrypt a (cleaner, higher-rem) ciphertext slot-vector and report rel-err vs
  // its plaintext reference -> directly certifies the per-site rsqrt (b-sites) + g0 NR under CKKS.
  auto DPROBE=[&](Ciphertext<DCRTPoly> c,const std::vector<double>&ref,int dimn,const char*lab){
    auto hh=c->Clone(); while(hh->GetNoiseScaleDeg()>1)cc->RescaleInPlace(hh);
    Plaintext r; bool ok=true; std::vector<double> v;
    try{ cc->Decrypt(keys.secretKey,hh,&r); r->SetLength(numSlots); v=r->GetRealPackedValue(); }
    catch(...){ ok=false; }
    if(!ok){ // fall back to scale-before-boot refresh (now resilient: returns empty on failure)
      double mx=0;for(int i=0;i<dimn;++i)mx=std::max(mx,std::fabs(ref[i])); v=DECVEC(c,mx); }
    if(v.empty()){ printf("  [PROBE %s] decrypt-failed (diagnostic only, near-bottom rem=%d at the Decode edge; certification = layer-end residual decrypt) -- CONTINUING\n",lab,rem(c)); return; }
    double e=0,mx=0; for(int i=0;i<dimn;++i){e=std::max(e,std::fabs(v[i]-ref[i]));mx=std::max(mx,std::fabs(ref[i]));}
    printf("  [PROBE %s] rel=%.4g max|d|=%.4g |ref|max=%.3f rem=%d (FHE[0:3]=%.4f,%.4f,%.4f ref=%.4f,%.4f,%.4f)\n",
           lab,e/mx,e,mx,rem(c),v[0],v[1],v[2],ref[0],ref[1],ref[2]); };
  // #31 DIAGNOSTIC probe: ALWAYS scale-before-boot (DECVEC) so it is robust at deep near-bottom rem; reports
  // rel-err of an internal ciphertext vs its plaintext-C reference. Used at L>=20 to localize the noise source.
  auto DDIAG=[&](Ciphertext<DCRTPoly> c,const std::vector<double>&ref,int dimn,const char*lab){
    double mx=0;for(int i=0;i<dimn;++i)mx=std::max(mx,std::fabs(ref[i])); auto v=DECVEC(c,std::max(mx,1e-6));
    if(v.empty()){printf("  [DIAG %s] decrypt-failed rem=%d\n",lab,rem(c));return;}
    double e=0; for(int i=0;i<dimn;++i)e=std::max(e,std::fabs(v[i]-ref[i]));
    printf("  [DIAG %s] rel=%.4g max|d|=%.4g |ref|max=%.3f rem=%d\n",lab,(mx>0?e/mx:0),e,mx,rem(c)); };
  auto pt=[&](const std::vector<double>&v){return cc->MakeCKKSPackedPlaintext(v,1,0,nullptr,numSlots);};(void)pt;
  auto enc=[&](const std::vector<double>&v){std::vector<double> w(numSlots,0.0);for(size_t i=0;i<v.size()&&i<numSlots;++i)w[i]=v[i];Plaintext p=cc->MakeCKKSPackedPlaintext(w,1,0,nullptr,numSlots);return cc->Encrypt(keys.publicKey,p);};
  // ---- #24 ENCODE-ONCE host caches (PERSIST across reps; indexed by LAYER, then by call position) ----
  // curL = the layer currently executing (set in the layer loop). pmul/conv_matmul write into PMC_L[curL]/
  // CONV_PTS_C[curL] on the FIRST encode (cold), reuse thereafter (warm). The CPU encoding stays host-resident;
  // only the GPU copy is auto-loaded by EvalMult/ConvolutionTransform then EVICTED -> GPU memory stays bounded.
  std::vector<std::vector<Plaintext>> PMC_L(NL+1);              // pmul plaintexts per layer (NL backbone + b24 head unused here)
  std::vector<std::vector<std::vector<Plaintext>>> CONV_PTS_C(NL+1); // conv pts per (layer, site)
  std::vector<std::vector<uint32_t>> PMC_LVL(NL+1);             // [pmlvl] encode LEVEL of each cached pmul plaintext (the #24 premise assumed t-invariant levels)
  std::vector<std::vector<uint32_t>> CONV_LVL(NL+1);            // [pmlvl] encode level per conv site
  long C_pmlvl_mm=0,C_convlvl_mm=0;                             // [pmlvl] level-mismatch counters (poisoned cached-pt mults when WM_PMLVL off)
  static const bool WMPMLVL=getenv("WM_PMLVL")!=nullptr;        // [pmlvl] level-aware caches: on level mismatch encode FRESH at the ct's true level (defect-#2 fix: rem-guarded boots fire t-variantly -> t-varying ct levels -> cached t=0-level plaintext mults are garbage)
  size_t pmi=0; bool USECACHE=false; int curL=0;
  static const bool WMCOMPACT=getenv("WM_COMPACT")!=nullptr;
  static const bool WMGATEC=getenv("WM_GATEC")!=nullptr;
  static const bool WMXC=getenv("WM_XC")!=nullptr;
  static const bool WMDTC=getenv("WM_DTC")!=nullptr;
  static const bool WMPXC=getenv("WM_PXC")!=nullptr;
  static const bool WMSBOOT=getenv("WM_SBOOT")!=nullptr; // [sboot] defect-#2 fix: magnitude-scale the GATEC yg/g_full boots + DTC dtv boot (BOOTS pattern, cf es_gn at the gated-norm) — unscaled boots of large real-text cts pulled the decode wall t~8 -> t~1-3. default OFF
  static const bool WMNMAJ=getenv("WM_NMAJ")!=nullptr; // [nmaj] n-major shard layout (slot=n*128+li): per-shard marshal = rotate+mask+replicate (no stage-1), gather = 1 rotation; see docs/superpowers/2026-07-04-shard-layout-paper-design.md. REQUIRES XC+DTC+PXC+GATEC. default OFF
  static const bool WMEAGER=getenv("WM_EAGER")!=nullptr; // [eager] release batched arrays at last use (bit-exact lifetime change; peak-HBM reduction for Ts=128@8B) // [pxc] expand the compact PRODUCT dtv*x_c + dA (2 blockexp/shard, replaces 1 blockexp+4 headbcast); D-term moved past gather. REQUIRES WM_XC+WM_DTC. default OFF // [dtc] dt softplus+exp in COMPACT head layout (12->1 per token; expand dtv/dA per shard); exact same values, default OFF // [xc] x-channel conv+silu in COMPACT layout (12->1 convch+silu; expand the RESULT); exact same values, default OFF // [gatec] gate-silu in COMPACT layout after gather (12->1 silu, no g blockexp); exact same values, default OFF // [compact] strip regenerable scratch on stored cts (bit-exact; default OFF)
  auto COMPACT=[&](Ciphertext<DCRTPoly>&c){ if(WMCOMPACT) cc->CompactDeviceCiphertext(c); };
  static const bool WMINPLACE=getenv("WM_INPLACE")!=nullptr; // [inplace] adopt in-place api ops in the hot ladders/recurrence: skips the per-op result-ct deep copy (per-limb pool alloc + event pair + copy kernel). Value-identical op stream (same kernels, same operand order); first ladder iteration stays out-of-place so caller-owned inputs are never mutated (aliasing-safe). default OFF
  static const bool WMINPLACE2=getenv("WM_INPLACE2")!=nullptr; // [s14 inplace2] extend in-place to the blockexp/gather residual add-of-temporaries (block_reduce already WMINPLACE). Both operands are fresh temporaries -> reusing the first's buffer is aliasing-safe + bit-exact (same kernels/order). default OFF
  static const bool WMSHBATCH=getenv("WM_SHBATCH")!=nullptr; // [shbatch] batch the 64-shard rotation ladders into one EvalRotateBatch kernel (÷ api ops, ×64 grids -> raise the 19%-util wall). M1a = nmexp stage-1 rotate hoisted+batched (pmi-safe, no interchange). REQUIRES WM_NMAJ. default OFF. See docs/superpowers/2026-07-09-session11-shardbatch-design.md
  static const bool WMNATIVE_SPARSE_ALL=getenv("WM_NATIVE_SPARSEBOOT_SCOPE")&&std::strcmp(getenv("WM_NATIVE_SPARSEBOOT_SCOPE"),"all")==0;
  // [ybg] boot-cadence knobs for the per-shard readout guards (8B census 2026-07-08: thr=14 class = 73% of
  // 992 boots; the per-shard y/ym refreshes fire as the carried state's level descends, x64 shards at 8B,
  // while under GATEC the deep gate-silu moved POST-gather where gnorm's BOOTS already refreshes ONCE).
  // Defaults = historical thresholds (bit-identical); negative thr = guard never fires (BG is a no-op).
  static const int WMYBG =getenv("WM_YBG") ?std::atoi(getenv("WM_YBG")) :14; // per-shard y  refresh thr (pre-gate readout)
  static const int WMYMBG=getenv("WM_YMBG")?std::atoi(getenv("WM_YMBG")):12; // per-shard ym refresh thr (gather entry)
  if(WMNMAJ&&!(WMXC&&WMDTC&&WMPXC&&WMGATEC)){fprintf(stderr,"WM_NMAJ requires WM_XC+WM_DTC+WM_PXC+WM_GATEC\n");return 1;}
  if(WMXGPACK&&!WM_BATCH){fprintf(stderr,"WM_XG_PACK is currently implemented only for the WM_BATCH/Ts=128 path\n");return 1;}
  if(WMXGPREBOOT&&!WMXGPACK){fprintf(stderr,"WM_XG_PREBOOT requires WM_XG_PACK\n");return 1;}
  if(WMXGPREBOOT&&WMPAIRBOOT){fprintf(stderr,"WM_XG_PREBOOT and WM_PAIRBOOT are mutually exclusive\n");return 1;}
  if(WMXGDTPACK&&!(WMXGPACK&&WMXGPREBOOT&&WM_BATCH&&WMNMAJ)){fprintf(stderr,"WM_XGDT_PACK requires WM_XG_PACK+WM_XG_PREBOOT+WM_BATCH+WM_NMAJ\n");return 1;}
  if(WMXGDTPACK&&WMBCDTPACK){fprintf(stderr,"WM_XGDT_PACK and WM_BCDT_PACK are mutually exclusive\n");return 1;}
  if(WMXGSHAREDP&&!WMXGPACK){fprintf(stderr,"WM_XG_SHARED_P requires WM_XG_PACK\n");return 1;}
  if(WMBCDTPACK&&!(WMBCPACK&&WM_BATCH&&WMNMAJ)){fprintf(stderr,"WM_BCDT_PACK requires WM_BC_PACK+WM_BATCH+WM_NMAJ\n");return 1;}
  if(WMBCDTPACK&&WMPAIRBOOT){fprintf(stderr,"WM_BCDT_PACK and WM_PAIRBOOT are mutually exclusive\n");return 1;}
  if(WMXCDTPREBOOT&&!(WMXC&&WMDTC&&WMNMAJ)){fprintf(stderr,"WM_XCDT_PREBOOT requires WM_XC+WM_DTC+WM_NMAJ\n");return 1;}
  if(WMXCDTPREBOOT&&WMSBOOT){fprintf(stderr,"WM_XCDT_PREBOOT currently requires unscaled branch bootstraps (WM_SBOOT off)\n");return 1;}
  if(WMXCDTAPREBOOT&&!(WMXC&&WMDTC&&WMNMAJ)){fprintf(stderr,"WM_XCDTA_PREBOOT requires WM_XC+WM_DTC+WM_NMAJ\n");return 1;}
  if(WMXCDTAPREBOOT&&(WMSBOOT||WMXCDTPREBOOT)){fprintf(stderr,"WM_XCDTA_PREBOOT requires WM_SBOOT and WM_XCDT_PREBOOT off\n");return 1;}
  if(WMPDAPREBOOT&&!(WMPXC&&WMDTC&&WMNMAJ)){fprintf(stderr,"WM_PDA_PREBOOT requires WM_PXC+WM_DTC+WM_NMAJ\n");return 1;}
  if(WMPDAPREBOOT&&(WMSBOOT||WMXCDTAPREBOOT||WMXCDTPREBOOT)){fprintf(stderr,"WM_PDA_PREBOOT requires WM_SBOOT, WM_XCDTA_PREBOOT, and WM_XCDT_PREBOOT off\n");return 1;}
  if(WMPAIRBOOT&&!WM_BATCH){fprintf(stderr,"WM_PAIRBOOT requires WM_BATCH\n");return 1;}
  if(WMCOMPLEXPAIR&&!WMPAIRBOOT){fprintf(stderr,"WM_COMPLEX_PAIRBOOT requires WM_PAIRBOOT\n");return 1;}
  if(WMCOMPLEXLINPAIR&&!WM_BATCH){fprintf(stderr,"WM_COMPLEX_LINPAIR requires WM_BATCH\n");return 1;}
  if(WMPAIRDTC&&!(WMPAIRBOOT&&WM_BATCH&&WMNMAJ&&WMDTC)){fprintf(stderr,"WM_PAIR_DTC requires WM_PAIRBOOT+WM_BATCH+WM_NMAJ+WM_DTC\n");return 1;}
  if(CONV_TOKEN_BATCH&&!WM_BATCH){fprintf(stderr,"FIDESLIB_CONV_TOKEN_BATCH requires WM_BATCH\n");return 1;}
  if(CONV_TOKEN_BATCH&&STREAM_CONV){fprintf(stderr,"FIDESLIB_CONV_TOKEN_BATCH and FIDESLIB_STREAM_CONV are mutually exclusive\n");return 1;}
  if(CONV_TOKEN_BATCH&&WMCOMPLEXLINPAIR){fprintf(stderr,"FIDESLIB_CONV_TOKEN_BATCH and WM_COMPLEX_LINPAIR are mutually exclusive\n");return 1;}
  const char* envc=getenv("WM_CONV"); bool USE_CONV=(envc==nullptr)||(std::atoi(envc)!=0);
  int CONV_SITE=0; long C_convsite=0,C_linpair=0; int curT=0;
  auto pmul=[&](Ciphertext<DCRTPoly> c,const std::vector<double>&v){while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c);
    std::vector<Plaintext>& PMC=PMC_L[curL]; std::vector<uint32_t>& PML=PMC_LVL[curL]; Plaintext p; bool fresh_nocache=false;
    uint32_t clv=(uint32_t)c->GetLevel();
    if(USECACHE&&pmi<PMC.size()){ // WARM: reuse host-resident encoding IF the ct arrives at the encode level
      if(pmi<PML.size()&&PML[pmi]==clv)p=PMC[pmi];
      else{++C_pmlvl_mm; if(WMPMLVL)fresh_nocache=true; else p=PMC[pmi];} } // legacy (WM_PMLVL off): keep the old poisoned reuse for A/B
    if(!p){auto _te=NOW();p=cc->MakeCKKSPackedPlaintext(v,1,clv,nullptr,numSlots);T_enc+=EL(_te);++C_enc;
      if(USECACHE&&!fresh_nocache){if(pmi>=PMC.size()){PMC.resize(pmi+1);PML.resize(pmi+1);}PMC[pmi]=p;if(pmi>=PML.size())PML.resize(pmi+1);PML[pmi]=clv;}}
    ++pmi; auto _tm=NOW();auto r=cc->EvalMult(c,p);T_mul+=EL(_tm);
    // [keeppmul] host-gap lever (2026-07-09): the per-pmul evict->next-token re-upload cycle costs ~1.3 ms
    // serial ctor per pt per token (nvtx: api layer = 420 us/call avg, 3.66M calls). Masks are small
    // (~GBs total resident) unlike conv diagonals (~200 GB) -> keep pmul pts GPU-resident in warm passes.
    static const bool KEEPPMUL=getenv("WM_KEEPPMUL")!=nullptr;
    if(USECACHE&&!KEEPGPU&&!KEEPPMUL&&p->loaded){cc->EvictDevicePlaintext(p->gpu);p->loaded=false;p->gpu=0;} return r;};
  auto padd=[&](Ciphertext<DCRTPoly> c,const std::vector<double>&v){Plaintext p=cc->MakeCKKSPackedPlaintext(v,c->GetNoiseScaleDeg(),(uint32_t)c->GetLevel(),nullptr,numSlots);return cc->EvalAdd(c,p);};
  // [s17] Corrected reduced-slot bootstrap experiment.  Unlike the failed s15
  // re-tag/fold spike, the API tiles the masked live prefix into the periodic
  // representation of a genuine sparse CKKS encoding before bootstrapping.
  // Default scope is the gnorm_out probe; SCOPE=all enables only the eight
  // independently-certified 50%-occupied sites from the s15 census.
  std::map<std::pair<int,uint32_t>,Plaintext> sparseMaskPts;
  auto useSparse=[&](const char*site){return nativeSparseSlots>0&&(WMNATIVE_SPARSE_ALL||std::strcmp(site,"gnorm_out")==0);};
  auto SBOOT=[&](Ciphertext<DCRTPoly>&c,int w,const char*site){
    if(REMDBG)printf("  [RT SBOOT-in site=%s w=%d rem=%d lvl=%u]\n",site,w,rem(c),(unsigned)c->GetLevel());
    while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c);
    auto key=std::make_pair(w,(uint32_t)c->GetLevel()); auto it=sparseMaskPts.find(key);
    if(it==sparseMaskPts.end()){
      std::vector<double> mk(numSlots,0.0);for(int i=0;i<w;++i)mk[i]=1.0;
      auto p=cc->MakeCKKSPackedPlaintext(mk,1,(uint32_t)c->GetLevel(),nullptr,numSlots);
      it=sparseMaskPts.emplace(key,p).first;
    }
    c=cc->EvalMult(c,it->second);while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c);
    auto _tb=NOW();auto _ti=NOW();double hb0=BOOT_DBG?HBMUSED():0.0;
    cc->EvalBootstrapInPlace(c,1,0,false,(uint32_t)w,true);
    double ti=EL(_ti);double hb1=BOOT_DBG?HBMUSED():0.0;
    while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c);++n_boot;T_boot+=EL(_tb);
    if(BOOT_DBG)printf("  [SBOOT #%d site=%s w=%d] boot=%.3fs rem=%d HBMused %.1f->%.1f GB\n",n_boot,site,w,ti,rem(c),hb0,hb1);
  };
  auto BGS=[&](Ciphertext<DCRTPoly> c,int thr,const char*site){if(rem(c)<=thr){if(useSparse(site))SBOOT(c,nativeSparseSlots,site);else BOOT(c);}return c;};
  auto SBOOTS=[&](Ciphertext<DCRTPoly>&c,double s,const char*site){c=cc->EvalMult(c,1.0/s);SBOOT(c,nativeSparseSlots,site);c=cc->EvalMult(c,s);};
  // Pairing is a sound full-slot SIMD operation: a lives in the lower half,
  // rotate(b,-N/4) moves b to the upper half, and the ordinary 16384-slot
  // bootstrap refreshes both token lanes together.  Dedicated masks avoid
  // perturbing the per-token pmul-cache call sequence.
  std::map<std::pair<int,uint32_t>,Plaintext> pairHalfMaskPts;
  auto PAIR_SITE=[&](const char*site){
    const char*s=getenv("WM_PAIRBOOT_SCOPE");if(!s||std::strcmp(s,"all")==0)return true;
    const char*leaf=std::strrchr(site,'_');leaf=leaf?leaf+1:site;
    std::string csv=","+std::string(s)+",";return csv.find(","+std::string(leaf)+",")!=std::string::npos;
  };
  auto PAIR_MASK=[&](Ciphertext<DCRTPoly> c,bool upper){
    while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c);
    auto key=std::make_pair(upper?1:0,(uint32_t)c->GetLevel());auto it=pairHalfMaskPts.find(key);
    if(it==pairHalfMaskPts.end()){
      std::vector<double> mk(numSlots,0.0);int a=upper?(int)numSlots/2:0,b=upper?(int)numSlots:(int)numSlots/2;
      for(int i=a;i<b;++i)mk[i]=1.0;
      it=pairHalfMaskPts.emplace(key,cc->MakeCKKSPackedPlaintext(mk,1,(uint32_t)c->GetLevel(),nullptr,numSlots)).first;
    }
    auto _tm=NOW();auto r=cc->EvalMult(c,it->second);while(r->GetNoiseScaleDeg()>1)cc->RescaleInPlace(r);T_mul+=EL(_tm);return r;
  };
  auto PAIR_TWO=[&](Ciphertext<DCRTPoly>&a,Ciphertext<DCRTPoly>&b){
    if(WMCOMPLEXPAIR){
      const bool pairProbe=getenv("WM_PAIR_PROBE")!=nullptr;
      std::vector<double> pairA0,pairB0;if(pairProbe){pairA0=DECVEC_DIRECT(a);pairB0=DECVEC_DIRECT(b);}
      while(a->GetNoiseScaleDeg()>1)cc->RescaleInPlace(a);while(b->GetNoiseScaleDeg()>1)cc->RescaleInPlace(b);
      // For the CKKS embedding generated by powers of five, X^(N/2)=+i
      // in every selected slot and X^(3N/2)=-i.  Thus no approximate
      // plaintext mask and no rescale are needed:
      //   z=.5a+.5ib; a=z+conj(z); b=-i(z-conj(z)).
      auto ar=cc->EvalMult(a,0.5);auto br=cc->EvalMult(b,0.5);
      auto bi=cc->EvalMultMonomial(br,2*(int)numSlots);auto packed=cc->EvalAdd(ar,bi);BOOT(packed);
      auto cj=cc->EvalConjugate(packed);a=cc->EvalAdd(packed,cj);
      auto idiff=cc->EvalSub(packed,cj);b=cc->EvalMultMonomial(idiff,6*(int)numSlots);
      // `packed`, `cj`, and `idiff` own buffers consumed asynchronously by
      // the split.  A large Ts batch can recycle one pair's storage while a
      // later pair is being queued; retire the split before these owners die.
      cc->Synchronize();
      if(pairProbe){
        auto pairA1=DECVEC_DIRECT(a),pairB1=DECVEC_DIRECT(b);double ea=0,eb=0,ma=0,mb=0;
        if(!pairA0.empty()&&!pairA1.empty())for(size_t i=0;i<std::min(pairA0.size(),pairA1.size());++i){ea=std::max(ea,std::fabs(pairA1[i]-pairA0[i]));ma=std::max(ma,std::fabs(pairA0[i]));}
        if(!pairB0.empty()&&!pairB1.empty())for(size_t i=0;i<std::min(pairB0.size(),pairB1.size());++i){eb=std::max(eb,std::fabs(pairB1[i]-pairB0[i]));mb=std::max(mb,std::fabs(pairB0[i]));}
        printf("  [PAIR_PROBE L%d t%d] A max=%.4g err=%.4g rel=%.4g | B max=%.4g err=%.4g rel=%.4g\n",curL,curT,ma,ea,ea/std::max(ma,1e-12),mb,eb,eb/std::max(mb,1e-12));
      }
    }else{
      auto _tr=NOW();auto up=cc->EvalRotate(b,-(int)numSlots/2);T_rot+=EL(_tr);
      auto packed=cc->EvalAdd(a,up);BOOT(packed);
      a=PAIR_MASK(packed,false);auto hi=PAIR_MASK(packed,true);_tr=NOW();b=cc->EvalRotate(hi,(int)numSlots/2);T_rot+=EL(_tr);
    }
  };
  auto PAIR_BG=[&](std::vector<Ciphertext<DCRTPoly>>&v,int thr,const char*site){
    if(!WMPAIRBOOT||!PAIR_SITE(site))return;
    std::vector<int> need;for(int i=0;i<(int)v.size();++i)if(v[i]&&rem(v[i])<=thr)need.push_back(i);
    int pairs=0,singles=0;size_t q=0;
    while(q<need.size()){int ia=need[q];
      if(q+1<need.size()&&(!WMCOMPLEXPAIR||pairs<WMPAIRMAX)){int ib=need[q+1];PAIR_TWO(v[ia],v[ib]);++pairs;q+=2;}
      else{BOOT(v[ia]);++singles;++q;}
    }
    // `packed`/`hi` are loop-local owners while FIDESlib operations are
    // asynchronous.  With >=3 pairs, destroying them before all split/rotate
    // consumers retire can free a live GPU buffer (observed as an illegal
    // access at the 7-token gnorm_out gate).  Close the lifetime explicitly.
    if(pairs>0)cc->Synchronize();
    if(!need.empty())printf("  [PAIRBOOT%s site=%s] candidates=%zu pairs=%d singles=%d physical_boots=%d\n",WMCOMPLEXPAIR?"-COMPLEX":"",site,need.size(),pairs,singles,pairs+singles);
  };
  auto PAIR_BGS=[&](std::vector<Ciphertext<DCRTPoly>>&v,int thr,const char*site,const std::vector<double>&scales){
    if(!WMPAIRBOOT||!PAIR_SITE(site))return;
    if(scales.size()!=v.size()){fprintf(stderr,"PAIR_BGS scale count mismatch at %s\n",site);std::abort();}
    std::vector<int> need;for(int i=0;i<(int)v.size();++i)if(v[i]&&rem(v[i])<=thr)need.push_back(i);
    int pairs=0,singles=0;size_t q=0;
    while(q<need.size()){int ia=need[q];double sa=std::max(scales[ia],1e-9);
      if(q+1<need.size()&&(!WMCOMPLEXPAIR||pairs<WMPAIRMAX)){int ib=need[q+1];double sb=std::max(scales[ib],1e-9);
        v[ia]=cc->EvalMult(v[ia],1.0/sa);v[ib]=cc->EvalMult(v[ib],1.0/sb);PAIR_TWO(v[ia],v[ib]);
        v[ia]=cc->EvalMult(v[ia],sa);v[ib]=cc->EvalMult(v[ib],sb);++pairs;q+=2;
      }else{BOOTS(v[ia],sa);++singles;++q;}
    }
    if(pairs>0)cc->Synchronize();
    if(!need.empty())printf("  [PAIRBOOTS%s site=%s] candidates=%zu pairs=%d singles=%d physical_boots=%d\n",WMCOMPLEXPAIR?"-COMPLEX":"",site,need.size(),pairs,singles,pairs+singles);
  };
  // ---- FHE faithful nonlinearities ----
  // clamp16(x) ~ clip(x,+-16): 16 * cheby_clip(x/16). cheby over [-CL_R,CL_R], coeffs in c0/2 convention.
  // clampTo(x,A,B) ~ clip(x,A,B): map to [-1,1] via mid/half, clip via cheby, map back. Boot-guards input.
  auto clampTo=[&](Ciphertext<DCRTPoly> x,double A,double B){int _cbg=getenv("WM_CLAMP_BG")?std::atoi(getenv("WM_CLAMP_BG")):14; x=BG(x,_cbg);double mid=0.5*(A+B),half=0.5*(B-A);
    auto u=cc->EvalMult(cc->EvalAdd(x,-mid),1.0/half);auto g=cc->EvalChebyshevSeries(u,clCo,-CL_R,CL_R);return cc->EvalAdd(cc->EvalMult(g,half),mid);};
  // deg-48 SiLU: clamp input to [siA,siB] then circuit-C cheby on [siA,siB] (chain ~12 levels; clampTo boot-guards).
  auto silu=[&](Ciphertext<DCRTPoly> z){auto zc=clampTo(z,siA,siB);return cc->EvalChebyshevSeries(zc,siCo,siA,siB);};
  auto block_reduce=[&](Ciphertext<DCRTPoly> c){int st=WMNMAJ?(int)(numSlots/ds):1;bool f1=true;for(int s=st;s<st*ds;s<<=1){auto t=cc->EvalRotate(c,s);if(WMINPLACE&&!f1)cc->EvalAddInPlace(c,t);else c=cc->EvalAdd(c,t);f1=false;}return c;};
  auto replicate=[&](Ciphertext<DCRTPoly> c,int per){bool f1=true;for(int sp=per;sp<(int)numSlots;sp<<=1){auto t=cc->EvalRotate(c,-sp);if(WMINPLACE&&!f1)cc->EvalAddInPlace(c,t);else c=cc->EvalAdd(c,t);f1=false;}return c;};
  auto matmul=[&](Ciphertext<DCRTPoly> u_rep,int din,int P,std::function<int(int)> row,std::function<double(int,int)> Wf){
    int b=bsgsB(P),g=(P+b-1)/b,Nn=(int)numSlots; std::vector<Ciphertext<DCRTPoly>> baby(b); baby[0]=u_rep; for(int l=1;l<b;++l){auto _tr=NOW();baby[l]=cc->EvalRotate(u_rep,l);T_rot+=EL(_tr);}
    Ciphertext<DCRTPoly> acc;bool first=true;
    for(int j=0;j<g;++j){int jb=j*b;Ciphertext<DCRTPoly> in;bool fi=true;
      for(int l=0;l<b;++l){int d=jb+l;if(d>=P)break;std::vector<double> dg(Nn,0.0);for(int m=0;m<Nn;++m){int kk=((m-jb)%Nn+Nn)%Nn;int i=(m+l)%P;if(i<din)dg[m]=Wf(row(kk),i);}
        auto tm=pmul(baby[l],dg);in=fi?tm:cc->EvalAdd(in,tm);fi=false;}
      Ciphertext<DCRTPoly> ri; if(jb==0)ri=in; else{auto _tr=NOW();ri=cc->EvalRotate(in,jb);T_rot+=EL(_tr);} acc=first?ri:cc->EvalAdd(acc,ri);first=false;}
    return acc;};
  auto conv_matmul=[&](Ciphertext<DCRTPoly> u_rep,int din,int P,std::function<int(int)> row,std::function<double(int,int)> Wf,std::shared_ptr<void>* sh=nullptr){ // [s13-hoist-share] sh = shared single-input hoist cache (non-batch path)
    int b=bsgsB(P),g=(P+b-1)/b,Nn=(int)numSlots; const int OFF=b*g;
    const bool streamThis=STREAM_CONV&&P>=STREAM_CONV_MIN_P;
    while(u_rep->GetNoiseScaleDeg()>1)cc->RescaleInPlace(u_rep);
    int site=CONV_SITE++;
    std::vector<std::vector<Plaintext>>& siteV=CONV_PTS_C[curL];   // #24 persistent per-(layer) conv cache
    if((int)siteV.size()<=site)siteV.resize(site+1);
    std::vector<Plaintext>& pts=siteV[site];
    std::vector<uint32_t>& siteL=CONV_LVL[curL]; if((int)siteL.size()<=site)siteL.resize(site+1,~0u); // [pmlvl]
    if(!pts.empty()&&siteL[site]!=(uint32_t)u_rep->GetLevel()){++C_convlvl_mm; if(WMPMLVL)pts.clear();} // [pmlvl] rebuild at the TRUE level
    if(pts.empty()){ pts.assign(b*g,Plaintext()); siteL[site]=(uint32_t)u_rep->GetLevel(); auto _te=NOW();   // COLD: encode the weight diagonals ONCE
      for(int Jt=0;Jt<g;++Jt){int jb=Jt*b;
        for(int it=0;it<b;++it){int d=jb+it; std::vector<double> dg(Nn,0.0);
          if(d<P){for(int m=0;m<Nn;++m){int kk=((m-jb)%Nn+Nn)%Nn;int i=(m+it)%P;if(i<din)dg[m]=Wf(row(kk),i);}}
          int slot=((g-Jt)%g)*b+it; const std::vector<double>* src=&dg; std::vector<double> dgs;
          if(Jt==0){dgs.assign(Nn,0.0);for(int m=0;m<Nn;++m)dgs[m]=dg[((m-OFF)%Nn+Nn)%Nn];src=&dgs;}
          pts[slot]=cc->MakeCKKSPackedPlaintext(*src,1,(uint32_t)u_rep->GetLevel(),nullptr,numSlots);}}
      T_enc+=EL(_te); C_enc+=b*g; C_convsite++;
    }
    std::vector<int> indexes(b); for(int i=0;i<b;++i)indexes[i]=i;
    // The streamed transform owns lazy block loading.  Preloading the complete
    // table here defeats its HBM bound and can OOM before the first streamed
    // block is entered (notably the Basis-B P=8192 out-projection).
    if(!streamThis)cc->LoadPlaintextsBatch(pts); // [loader-r2b] parallel raw extraction + parallel device ctor (serial registration)
    static const bool PRELOAD=getenv("WM_PRELOAD")!=nullptr; // [loader-r4] overlap: build the NEXT site's device pts during this site's applies
    if(!streamThis&&PRELOAD&&USECACHE){int nx=site+1;auto&sv=CONV_PTS_C[curL];if((int)sv.size()>nx&&!sv[nx].empty())cc->PrefetchPlaintextsDeviceAsync(sv[nx]);}
    auto ctB=u_rep->Clone(); auto _tm=NOW();
    if(streamThis) cc->ConvolutionTransformStreamedInPlace(ctB,g,b,pts,indexes,/*stride*/b,/*rowSize*/P);
    else           cc->ConvolutionTransformInPlace(ctB,g,b,pts,indexes,/*stride*/b,/*rowSize*/P,sh);
    T_mul+=EL(_tm);
    // HOST-STREAM: evict the GPU copy (keeps device memory bounded). When AMORTIZING (USECACHE) KEEP the
    // host-resident CPU encoding (pts persists in CONV_PTS_C[curL]) so the next forward REUSES it -> 0 warm
    // encode. When NOT amortizing (single Ts=1/NREP=1 run) FREE the CPU encoding too (original behavior) so a
    // single forward doesn't retain all 144 sites' diagonals in host RAM.
    if(!(USECACHE&&KEEPGPU)){for(auto&p:pts)if(p&&p->loaded){cc->EvictDevicePlaintext(p->gpu);p->loaded=false;p->gpu=0;}}
    if(!USECACHE)pts.clear();
    if(curT==0)HBM_MG(("conv L"+std::to_string(curL)+" site"+std::to_string(site)).c_str());
    return ctB;};
  // diagonal-outer batched conv: encode the weight diagonals ONCE -- REUSING the per-(layer,site) host encode
  // cache CONV_PTS_C (same as conv_matmul) so warm forwards pay 0 encode AND hit the raw-cache -- then apply the
  // GPU-resident diagonal to each of the B inputs WITHOUT evicting between (build-once / apply-B = the
  // diagonal-outer amortization), then evict. NO boot here: the B inputs share the data-independent level
  // trajectory (the #24 premise) so they are already mutually level-aligned; the caller boot-guards exactly as
  // the non-batched path does (out_proj: yn boot at L475; in_proj: hn enters at high rem). Boot-aligning here
  // would be a NO-OP for out_proj and INVALID for in_proj (booting a high-rem cipher is not a valid refresh).
  auto conv_matmul_batched=[&](int site,std::vector<Ciphertext<DCRTPoly>> ins,int din,int P,std::function<int(int)> row,std::function<double(int,int)> Wf,std::vector<std::shared_ptr<void>>* sh=nullptr){ // [s13-hoist-share] sh (per-token) = shared input-hoist cache across same-input sites
    int b=bsgsB(P),g=(P+b-1)/b,Nn=(int)numSlots; const int OFF=b*g;
    const bool streamThis=STREAM_CONV&&P>=STREAM_CONV_MIN_P;
    bool BD=BATCH_DBG&&(curL==1); auto _tpre=NOW();
    for(auto&c:ins)while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c);  // nsd->1 (matches conv_matmul); inputs already level-aligned
    double t_pre=0; if(BD){cc->Synchronize();t_pre=EL(_tpre);}
    std::vector<std::vector<Plaintext>>& siteV=CONV_PTS_C[curL];          // #24 persistent per-(layer) conv cache (shared site-index space with conv_matmul)
    if((int)siteV.size()<=site)siteV.resize(site+1);
    std::vector<Plaintext>& pts=siteV[site];
    std::vector<uint32_t>& siteL=CONV_LVL[curL]; if((int)siteL.size()<=site)siteL.resize(site+1,~0u); // [pmlvl]
    for(size_t ii=1;ii<ins.size();++ii)if(ins[ii]->GetLevel()!=ins[0]->GetLevel())++C_convlvl_mm;      // [pmlvl] intra-batch level skew (counted; would need per-level pts)
    if(!pts.empty()&&siteL[site]!=(uint32_t)ins[0]->GetLevel()){++C_convlvl_mm; if(WMPMLVL)pts.clear();} // [pmlvl] rebuild at the TRUE level
    if(pts.empty()){ pts.assign(b*g,Plaintext()); siteL[site]=(uint32_t)ins[0]->GetLevel(); auto _te=NOW();         // COLD: encode the weight diagonals ONCE (then host-resident -> warm reuse + raw-cache)
      for(int Jt=0;Jt<g;++Jt){int jb=Jt*b;
        for(int it=0;it<b;++it){int d=jb+it; std::vector<double> dg(Nn,0.0);
          if(d<P){for(int m=0;m<Nn;++m){int kk=((m-jb)%Nn+Nn)%Nn;int i=(m+it)%P;if(i<din)dg[m]=Wf(row(kk),i);}}
          int slot=((g-Jt)%g)*b+it; const std::vector<double>* src=&dg; std::vector<double> dgs;
          if(Jt==0){dgs.assign(Nn,0.0);for(int m=0;m<Nn;++m)dgs[m]=dg[((m-OFF)%Nn+Nn)%Nn];src=&dgs;}
          pts[slot]=cc->MakeCKKSPackedPlaintext(*src,1,(uint32_t)ins[0]->GetLevel(),nullptr,numSlots);}}
      T_enc+=EL(_te); C_enc+=b*g; C_convsite++;
    }
    std::vector<int> indexes(b); for(int i=0;i<b;++i)indexes[i]=i;
    // ConvolutionTransformStreamedInPlace loads and evicts one internal giant-
    // step block at a time; do not materialize the full diagonal table first.
    if(!streamThis)cc->LoadPlaintextsBatch(pts); // [loader-r2b] parallel raw extraction + parallel device ctor (serial registration)
    static const bool PRELOAD=getenv("WM_PRELOAD")!=nullptr; // [loader-r4] overlap: build the NEXT site's device pts during this site's applies
    if(!streamThis&&PRELOAD&&USECACHE){int nx=site+1;if((int)siteV.size()>nx&&!siteV[nx].empty())cc->PrefetchPlaintextsDeviceAsync(siteV[nx]);}
    // A real-weight linear transform acts independently on the real and
    // imaginary components.  Pack adjacent token inputs as .5*a+.5*i*b,
    // apply the transform once, then recover both real outputs by conjugation.
    // This halves the token-axis PCMM/hoist work without changing the model or
    // retaining more than one bounded sub-batch of ciphertexts.
    std::vector<Ciphertext<DCRTPoly>> linearIns;
    std::vector<size_t> linearFirst;
    std::vector<unsigned char> linearWidth;
    std::vector<std::shared_ptr<void>> linearHoists;
    linearIns.reserve(ins.size());linearFirst.reserve(ins.size());linearWidth.reserve(ins.size());if(sh)linearHoists.reserve(ins.size());
    auto _tm=NOW();int complexLinearPairs=0;
    const bool pairWholeEvenBatch=WMCOMPLEXLINPAIR&&((ins.size()&1u)==0); // mixed pair+singleton calls poison the odd hoist/output; Ts=128 chunks are even
    for(size_t ti=0;ti<ins.size();){
      bool takePair=pairWholeEvenBatch&&ti+1<ins.size()&&ins[ti]->GetLevel()==ins[ti+1]->GetLevel()&&ins[ti]->GetNoiseScaleDeg()==ins[ti+1]->GetNoiseScaleDeg();
      linearFirst.push_back(ti);linearWidth.push_back(takePair?2:1);
      if(takePair){
        auto ar=cc->EvalMult(ins[ti],0.5);auto br=cc->EvalMult(ins[ti+1],0.5);
        auto bi=cc->EvalMultMonomial(br,2*(int)numSlots);linearIns.push_back(cc->EvalAdd(ar,bi));cc->Synchronize();++complexLinearPairs; // packed output must retire before ar/br/bi owners die
      }else linearIns.push_back(ins[ti]);
      if(sh)linearHoists.push_back((*sh)[ti]);
      ti+=takePair?2:1;
    }
    std::vector<Ciphertext<DCRTPoly>> linearOuts; linearOuts.reserve(linearIns.size());
    double t_build=0,t_apply=0,hb_pre=BD?HBMUSED():0.0,hb_build=0; bool firstc=true;
    if(CONV_TOKEN_BATCH>0&&linearIns.size()>1){
      for(size_t base=0;base<linearIns.size();base+=(size_t)CONV_TOKEN_BATCH){auto _tc=NOW();size_t end=std::min(linearIns.size(),base+(size_t)CONV_TOKEN_BATCH);
        std::vector<Ciphertext<DCRTPoly>> group;group.reserve(end-base);std::vector<std::shared_ptr<void>> groupHoists;if(sh&&!WMCOMPLEXLINNOHOIST)groupHoists.reserve(end-base);
        for(size_t ti=base;ti<end;++ti){group.push_back(linearIns[ti]->Clone());if(sh&&!WMCOMPLEXLINNOHOIST)groupHoists.push_back(linearHoists[ti]);}
        cc->ConvolutionTransformBatchInPlace(group,g,b,pts,indexes,b,P,(sh&&!WMCOMPLEXLINNOHOIST)?&groupHoists:nullptr);
        if(sh&&!WMCOMPLEXLINNOHOIST)for(size_t ti=base;ti<end;++ti)linearHoists[ti]=groupHoists[ti-base];
        for(auto&ctB:group)linearOuts.push_back(ctB);
        if(BD){cc->Synchronize();double dtc=EL(_tc);if(firstc){t_build=dtc;hb_build=HBMUSED();}else t_apply+=dtc;}firstc=false;
      }
    }else{
      for(size_t ti=0;ti<linearIns.size();++ti){auto&in=linearIns[ti];auto _tc=NOW(); auto ctB=in->Clone();
        std::shared_ptr<void>* h=(sh&&!streamThis&&!WMCOMPLEXLINNOHOIST)?&linearHoists[ti]:nullptr; // [s13-hoist-share] per-token/pair: 1st site populates, later same-input sites reuse
        if(streamThis) cc->ConvolutionTransformStreamedInPlace(ctB,g,b,pts,indexes,b,P); else cc->ConvolutionTransformInPlace(ctB,g,b,pts,indexes,b,P,h); linearOuts.push_back(ctB);
        if(BD){cc->Synchronize();double dtc=EL(_tc);if(firstc){t_build=dtc;hb_build=HBMUSED();}else t_apply+=dtc;} firstc=false;
      }
    }
    if(sh)for(size_t i=0;i<linearHoists.size();++i)(*sh)[linearFirst[i]]=linearHoists[i];
    std::vector<Ciphertext<DCRTPoly>> outs;outs.reserve(ins.size());
    for(size_t i=0;i<linearOuts.size();++i){
      auto z=linearOuts[i];
      if(linearWidth[i]==2){
        auto cj=cc->EvalConjugate(z);auto a=cc->EvalAdd(z,cj);auto idiff=cc->EvalSub(z,cj);
        auto bct=cc->EvalMultMonomial(idiff,6*(int)numSlots);cc->Synchronize();outs.push_back(a);outs.push_back(bct);
      }else outs.push_back(z);
    }
    if(complexLinearPairs>0){C_linpair+=complexLinearPairs;cc->Synchronize();if(BD)printf("    [COMPLEX-LINPAIR site=%d] inputs=%zu pairs=%d physical_LTs=%zu\n",site,ins.size(),complexLinearPairs,linearIns.size());}
    T_mul+=EL(_tm);
    // build-once / apply-B done -> evict the GPU diagonal copy (keep host pts when amortizing so the next forward reuses).
    auto _tev=NOW();
    if(!(USECACHE&&KEEPGPU)){for(auto&p:pts)if(p&&p->loaded){cc->EvictDevicePlaintext(p->gpu);p->loaded=false;p->gpu=0;}}
    double t_evict=0,hb_evict=0; if(BD){cc->Synchronize();t_evict=EL(_tev);hb_evict=HBMUSED();}
    if(!USECACHE)pts.clear();
    if(BD)printf("    [BATCHDBG site=%d P=%d nin=%zu tokenbatch=%d] pre=%.2fs first=%.2fs rest=%.2fs evict=%.2fs | HBM pre=%.1f afterfirst=%.1f afterevict=%.1f GB\n",
      site,P,ins.size(),CONV_TOKEN_BATCH,t_pre,t_build,t_apply,t_evict,hb_pre,hb_build,hb_evict);
    return outs;};
  auto matmulD=[&](Ciphertext<DCRTPoly> u_rep,int din,int P,std::function<int(int)> row,std::function<double(int,int)> Wf,std::shared_ptr<void>* sh=nullptr){ // [s13-hoist-share] sh forwarded to conv_matmul
    double e0=T_enc; int _site=CONV_SITE; auto _ts=NOW(); auto r=USE_CONV ? conv_matmul(u_rep,din,P,row,Wf,sh) : matmul(u_rep,din,P,row,Wf); cc->Synchronize(); double _el=EL(_ts); T_mm+=_el; double _ee=T_enc-e0; T_mm_enc+=_ee; if(curL==1&&curT==Ts-1)printf("  [matmul site=%d P=%d] compute=%.2fs\n",_site,P,_el-_ee); return r;};
  auto gather=[&](Ciphertext<DCRTPoly> ym,int ls,int count){Ciphertext<DCRTPoly> c=ym;for(int r=0;(1<<r)<count;++r){int grp=(1<<r)*ds,amt=(1<<r)*(ds-1);std::vector<double> om(numSlots,0.0),em(numSlots,0.0);for(int p=0;p<(int)numSlots;++p){if(((p/grp)&1)==1)om[p]=1.0;else em[p]=1.0;}auto o=pmul(c,om),e=pmul(c,em);if(WMINPLACE2){auto rr=cc->EvalRotate(o,amt);cc->EvalAddInPlace(e,rr);c=e;}else c=cc->EvalAdd(e,cc->EvalRotate(o,amt));}
    std::vector<double> keep(numSlots,0.0);for(int i=0;i<count;++i)keep[i]=1.0;c=pmul(c,keep);
    if(ls>0)c=cc->EvalRotate(c,-ls);return c;};
  // ---- PER-SITE rsqrt under CKKS: poly seed (clamp r to band) + g0 Newton on TRUE s ----
  // ss_mean = mean(pre^2) packed in every slot. Returns rinv packed; matches rinv_pt.
  auto persite_rinv=[&](Ciphertext<DCRTPoly> ss_mean,const SiteFit&sf,bool clamp_late=false){
    double cen=sf.center,lo=sf.lo,hi=sf.hi; bool g0=(sf.newton>0);
    double mid=0.5*(lo+hi),half=0.5*(hi-lo);                            // CENTER the cheby range: FIDESlib
    // EvalChebyshevSeries gives garbage for a nonzero (a+b)/2 offset (the known cheby-offset bug). The numpy
    // coeffs over [lo,hi] are IDENTICAL over the symmetric [-half,half] when the input is shifted by -mid
    // (the Chebyshev mapped variable t is invariant), so feed (rc-mid) over [-half,half].
    auto r=cc->EvalMult(ss_mean,1.0/cen);
    // #31 lever (THE amplification fix, TARGETED): clamp r to [lo,hi] before the seed cheby. The plaintext-C
    // rinv_pt ALWAYS clamps; the FHE path SKIPS it for non-g0 sites, feeding an UNCLAMPED r into
    // EvalChebyshevSeries. At late layers (L20-23) the carried noise makes mean(yg^2) swing, so r drifts
    // OUTSIDE [-half,half] -> the cheby seed EXTRAPOLATES (~rho^deg) = the 3.5x blowup the diag localized at
    // `yn` (yg 16% -> yn 56% @L20). FIX = clamp r, capping the extrapolation. CAVEAT (measured NL=2): the
    // cheby-CLIP has ~1-3% in-band RIPPLE, so clamping CLEAN/early sites HURTS (b0 probe 1e-12 -> 3%). So we
    // engage it ONLY where it pays: the LATE gated-norm (clamp_late), where the 16% input noise dwarfs the
    // ripple but the extrapolation is catastrophic. g0 keeps its own unconditional clamp. Env WM_RCLAMP=0 off.
    const char* rcenv=getenv("WM_RCLAMP"); bool RCLAMP=(rcenv==nullptr)||(std::atoi(rcenv)!=0);
    // [t1fix] WM_G0CLAMP=0 disables the g0 pre-seed band-clamp: in-band the exact plaintext clamp is the
    // IDENTITY, so the FHE deg-31 clip cheby's ripple (1-3% of half~41.6 => +-1.2 ABSOLUTE in r) is pure
    // added error that obliterates small-rG tokens (es_gn<<center) -> the historical t>=1 argmax DIFFERs.
    const char* g0env=getenv("WM_G0CLAMP"); bool G0CLAMP=(g0env==nullptr)||(std::atoi(g0env)!=0);
    Ciphertext<DCRTPoly> rsh; // rc - mid, centered for the seed cheby
    if((g0&&G0CLAMP) || (RCLAMP && clamp_late)){
      r=BG(r,14);                                                      // fresh interval for the deep clamp+seed chain
      auto rcn=cc->EvalMult(cc->EvalAdd(r,-mid),1.0/half);             // (r-mid)/half in ~[-1,1] in-band
      auto rcl=cc->EvalChebyshevSeries(rcn,clCo,-CL_R,CL_R);           // clip to [-1,1] (in-band r ~unchanged, modulo ripple)
      rsh=cc->EvalMult(rcl,half);                                      // clamped (r-mid), centered
    } else rsh=cc->EvalAdd(r,-mid);
    rsh=BG(rsh,14);                                                    // boot before the seed cheby (g0: 2nd interval)
    std::vector<double> cofhe=sf.c_ofhe;                               // EvalChebyshevSeries wants non-const ref
    auto p=cc->EvalChebyshevSeries(rsh,cofhe,-half,half);              // cheby seed over CENTERED range (=p(r))
    auto y=cc->EvalMult(p,1.0/std::sqrt(cen));                         // y ~ 1/sqrt(s)
    // g0 Newton-on-TRUE-s (do NOT clamp s here). 17 levels -> span bootstraps: boot at the START of each iter
    // (needs ~3 levels) AND keep ss_mean fresh enough to multiply. ss_mean is consumed at its own level.
    for(int k=0;k<sf.newton;++k){
      y=BG(y,5);                                                       // each NR iter needs ~3 levels; refresh if low
      auto y2=cc->EvalSquare(y); auto sy2=cc->EvalMult(y2,ss_mean);    // s*y^2 (TRUE s)
      auto t=cc->EvalAdd(cc->EvalMult(sy2,-1.0),3.0);                  // 3 - s*y^2
      y=cc->EvalMult(cc->EvalMult(y,t),0.5);                           // 0.5*y*(3 - s*y^2)
    }
    return y;};
  // [s17] Adjacent-token gated-norm schedule.  The recurrent scan has already
  // consumed token t before this runs, while gated RMSNorm/out_proj do not feed
  // the next token's scan state.  Processing two saved yg ciphertexts in
  // lockstep therefore preserves model dependencies and exposes every rsqrt
  // refresh boundary to PAIR_BG.  The caller drains each pair immediately, so
  // Ts=128 retains only two pending ciphertexts instead of a batch-sized HBM
  // queue.
  auto persite_rinv_pairbatch=[&](std::vector<Ciphertext<DCRTPoly>> ss_mean,const SiteFit&sf,bool clamp_late=false){
    double cen=sf.center,lo=sf.lo,hi=sf.hi; bool g0=(sf.newton>0);
    double mid=0.5*(lo+hi),half=0.5*(hi-lo);
    const char* rcenv=getenv("WM_RCLAMP"); bool RCLAMP=(rcenv==nullptr)||(std::atoi(rcenv)!=0);
    const char* g0env=getenv("WM_G0CLAMP"); bool G0CLAMP=(g0env==nullptr)||(std::atoi(g0env)!=0);
    std::vector<Ciphertext<DCRTPoly>> r(ss_mean.size()),rsh(ss_mean.size()),y(ss_mean.size());
    for(size_t i=0;i<ss_mean.size();++i)r[i]=cc->EvalMult(ss_mean[i],1.0/cen);
    if((g0&&G0CLAMP)||(RCLAMP&&clamp_late)){
      PAIR_BG(r,14,"rinv_clamp");
      for(size_t i=0;i<r.size();++i){
        auto rcn=cc->EvalMult(cc->EvalAdd(r[i],-mid),1.0/half);
        auto rcl=cc->EvalChebyshevSeries(rcn,clCo,-CL_R,CL_R);
        rsh[i]=cc->EvalMult(rcl,half);
      }
    }else for(size_t i=0;i<r.size();++i)rsh[i]=cc->EvalAdd(r[i],-mid);
    PAIR_BG(rsh,14,"rinv_seed");
    std::vector<double> cofhe=sf.c_ofhe;
    for(size_t i=0;i<rsh.size();++i){
      auto p=cc->EvalChebyshevSeries(rsh[i],cofhe,-half,half);
      y[i]=cc->EvalMult(p,1.0/std::sqrt(cen));
    }
    for(int k=0;k<sf.newton;++k){
      PAIR_BG(y,5,"rinv_nr");
      for(size_t i=0;i<y.size();++i){
        auto y2=cc->EvalSquare(y[i]);auto sy2=cc->EvalMult(y2,ss_mean[i]);
        auto tt=cc->EvalAdd(cc->EvalMult(sy2,-1.0),3.0);
        y[i]=cc->EvalMult(cc->EvalMult(y[i],tt),0.5);
      }
    }
    return y;};
  // s = mean(x^2) packed in all slots over `dimn` channels.
  auto mean_sq=[&](Ciphertext<DCRTPoly> x,int dimn){auto x2=cc->EvalSquare(x);auto ssum=x2;bool f1=true;for(uint32_t sh=1;sh<numSlots;sh<<=1){auto t=cc->EvalRotate(ssum,(int)sh);if(WMINPLACE&&!f1)cc->EvalAddInPlace(ssum,t);else ssum=cc->EvalAdd(ssum,t);f1=false;}return cc->EvalMult(ssum,1.0/(double)dimn);};
  auto blockexp=[&](Ciphertext<DCRTPoly> cf,int sh){ Ciphertext<DCRTPoly> c=(sh==0)?cf:cc->EvalRotate(cf,sh*lanesPerShard); std::vector<double> m0(numSlots,0.0); for(int i=0;i<lanesPerShard;++i)m0[i]=1.0; c=pmul(c,m0); for(int k=6;k>=0;--k){int shift=127*(1<<k); std::vector<double> mk(numSlots,0.0); for(int p=0;p<(int)numSlots;++p) if(p&(1<<k)) mk[p]=1.0; auto hi=pmul(c,mk); if(WMINPLACE2){auto sub=cc->EvalSub(c,hi);auto rr=cc->EvalRotate(hi,-shift);cc->EvalAddInPlace(sub,rr);c=sub;}else c=cc->EvalAdd(cc->EvalSub(c,hi),cc->EvalRotate(hi,-shift));} for(int s=1;s<ds;s<<=1){if(WMINPLACE2){auto rr=cc->EvalRotate(c,-s);cc->EvalAddInPlace(c,rr);}else c=cc->EvalAdd(c,cc->EvalRotate(c,-s));} if(rem(c)<=20)BOOT(c); return c; };
  auto headspread=[&](Ciphertext<DCRTPoly> cf){ // [pxc] slot h (h<nh) -> lane layout: slots [h*hd,(h+1)*hd) all = cf[h]
    std::vector<double> m0(numSlots,0.0); for(int i=0;i<nh;++i)m0[i]=1.0; auto c=pmul(cf,m0);
    int kb=0; while((1<<kb)<nh)++kb;
    for(int k=kb-1;k>=0;--k){int shift=(hd-1)*(1<<k); std::vector<double> mk(numSlots,0.0); for(int p=0;p<(int)numSlots;++p) if(p&(1<<k)) mk[p]=1.0; auto hi=pmul(c,mk); c=cc->EvalAdd(cc->EvalSub(c,hi),cc->EvalRotate(hi,-shift));}
    for(int st=1;st<hd;st<<=1)c=cc->EvalAdd(c,cc->EvalRotate(c,-st));
    if(rem(c)<=22)BOOT(c); return c; };
  auto headbcast=[&](Ciphertext<DCRTPoly> df,int head){ auto c=(head==0)?df:cc->EvalRotate(df,head); std::vector<double> m(numSlots,0.0); m[0]=1.0; c=pmul(c,m); return replicate(c,1); };
  // [shbatch] the sh-independent tail of nmexp (mask + n-replication ladder + boot); operates on a ct already
  // rotated by sh*lanesPerShard. Shared by nmexp (per-shard rotate) and the WM_SHBATCH path (rotate pre-batched).
  // The pmul (mask) stays here so its pmi call-position sequence is identical whether or not the rotate is hoisted.
  auto nmexp_pre=[&](Ciphertext<DCRTPoly> c){
    std::vector<double> m0(numSlots,0.0); for(int i=0;i<lanesPerShard;++i)m0[i]=1.0; c=pmul(c,m0);
    bool f1=true; for(int s=lanesPerShard;s<(int)numSlots;s<<=1){auto t=cc->EvalRotate(c,-s);if(WMINPLACE&&!f1)cc->EvalAddInPlace(c,t);else c=cc->EvalAdd(c,t);f1=false;}
    if(rem(c)<=4)BOOT(c); return c; };
  auto nmexp=[&](Ciphertext<DCRTPoly> cf,int sh){ // [nmaj] E' extraction: compact lane ct -> n-major expanded (slot n*128+li = cf[sh*128+li]).
    // rotate-then-mask (fixed cacheable mask, hoistable rotation), then maskless n-replication. 1 masked pmul + 8 rotations + 1 level (vs blockexp 8/15/8).
    Ciphertext<DCRTPoly> c=(sh==0)?cf:cc->EvalRotate(cf,sh*lanesPerShard);
    return nmexp_pre(c); };
  auto laneRow=[&](int sh,int k){return sh*lanesPerShard + k/ds;};
  auto headOf=[&](int lane){return lane/hd;};

  auto z0=enc(std::vector<double>(numSlots,0.0));
  USECACHE=((Ts>1)||(NREP>1))&&!getenv("WM_NOPMC"); // [nopmc] diagnostic: disable the #24 encode cache (fresh encode at the ct's TRUE level every pmul/conv) — tests the cached-plaintext LEVEL-MISMATCH theory of defect #2 (t-varying boot placement puts cts at different levels across tokens; cache was encoded at t=0's levels)
  double cold_wall=0, cold_enc=0; bool have_cold=false;     // #24 for the cold-vs-warm amortization report
  for(int rep=0;rep<NREP;++rep){
  pmi=0; T_enc=T_mul=T_rot=T_boot=0; C_enc=0;C_convsite=C_linpair=0; T_mm=T_mm_enc=0;
  auto _rt0=std::chrono::steady_clock::now();
  std::vector<Ciphertext<DCRTPoly>> hcur(Ts);
  // [wavefront] per-layer scan state persists ACROSS chunks (recurrence state + conv histories), so chunking is
  // value-identical to the monolithic pass (same per-token op/boot trajectories). Freed after the layer's LAST
  // chunk, so at TC=Ts (one chunk) lifetimes are identical to the pre-chunk code.
  std::vector<std::vector<Ciphertext<DCRTPoly>>> stateP(NL),pxBP(NL),pxCP(NL),pxBCP(NL),pxXcP(NL);
  std::vector<std::vector<std::vector<Ciphertext<DCRTPoly>>>> pxXP(NL);
  std::vector<size_t> pmiScanP(NL,(size_t)-1);
  std::chrono::steady_clock::time_point _phase_rt0;
  double _phase_enc0=0,_phase_mul0=0,_phase_rot0=0,_phase_boot0=0,_phase_mm0=0,_phase_mmenc0=0;
  long _phase_cenc0=0,_phase_conv0=0;int _phase_nboot0=0;
  for(int ch=0;ch<NCH;++ch){ const int Tlo=ch*TC, Thi=std::min(Ts,Tlo+TC), Tn=Thi-Tlo;
  const bool WMNVTXACTIVE=WMTABLE1MODNVTX&&Tlo==WMTABLE1P; // decode chunk only; prefill and ordinary runs are untouched
  if(WMTABLE1&&(Tlo==0||Tlo==WMTABLE1P)){
    if(WMTABLE1CUDAPROF&&Tlo==WMTABLE1P){cc->Synchronize();int _prc=cudaProfilerStart();printf("[table1-profiler] cudaProfilerStart rc=%d (decode only)\n",_prc);}
    _phase_rt0=std::chrono::steady_clock::now();_phase_enc0=T_enc;_phase_mul0=T_mul;_phase_rot0=T_rot;_phase_boot0=T_boot;_phase_mm0=T_mm;_phase_mmenc0=T_mm_enc;
    _phase_cenc0=C_enc;_phase_conv0=C_convsite;_phase_nboot0=n_boot;}
  if(L_lo>0&&getenv("WM_CT_IN")){ std::string d=getenv("WM_CT_IN"); // [wavefront] ingest the previous stage's residual-stream cts
    for(int t=Tlo;t<Thi;++t){ std::string f=d+"/h_t"+std::to_string(t)+".bin";
      while(access((f+".done").c_str(),F_OK)!=0)usleep(200000);
      if(!fideslib::Serial::DeserializeFromFile(f,hcur[t],cc,fideslib::SerType::BINARY)){printf("[wavefront] CT_IN failed t=%d\n",t);return 1;} }
    printf("[wavefront] cts %d..%d ingested from %s\n",Tlo,Thi-1,d.c_str());
  } else for(int t=Tlo;t<Thi;++t)hcur[t]=enc(std::vector<double>(H[t].begin(),H[t].end()));

  for(int L=L_lo;L<L_hi;++L){
    WMNvtxRange wm_nvtx_layer(WMNVTXACTIVE,"WM_LAYER",L);
    curL=L;                              // #24 select this layer's persistent encode caches (PMC_L[L]/CONV_PTS_C[L])
    if(stateP[L].empty()){ stateP[L].resize(nShards); for(int sh=0;sh<nShards;++sh)stateP[L][sh]=enc(std::vector<double>(numSlots,0.0));
      if(WMBCPACK)pxBCP[L].assign(dc-1,z0);else{pxBP[L].assign(dc-1,z0);pxCP[L].assign(dc-1,z0);} pxXcP[L].assign(dc-1,z0); pxXP[L].assign(nShards,std::vector<Ciphertext<DCRTPoly>>(dc-1,z0)); }
    auto&state=stateP[L]; auto&pxB=pxBP[L]; auto&pxC=pxCP[L];auto&pxBC=pxBCP[L]; auto&pxXc=pxXcP[L]; auto&pxX=pxXP[L]; // [xc] compact x-conv history
    std::vector<Ciphertext<DCRTPoly>> yn_store(Tn);
    const bool pairGnormBatch=WMCOMPLEXPAIR&&WMPAIRBOOT&&WM_BATCH&&PAIR_SITE("gnbatch");
    std::vector<Ciphertext<DCRTPoly>> yg_pair_pending(pairGnormBatch?2:0);
    std::vector<size_t> pmi_gnorm_pending(pairGnormBatch?2:0,0);
    std::vector<int> tok_gnorm_pending(pairGnormBatch?2:0,-1);
    const bool deferHcurPair=WMPAIRBOOT&&WM_BATCH&&PAIR_SITE("input_hcur");
    const bool deferHnPair=WMPAIRBOOT&&WM_BATCH&&PAIR_SITE("input_hn");
    const bool deferYnPair=WMPAIRBOOT&&WM_BATCH&&PAIR_SITE("gnorm_out");
    const bool pairInternalBC=WMCOMPLEXPAIR&&WMPAIRBOOT&&PAIR_SITE("bc");
    const bool pairInternalXcDtv=WMCOMPLEXPAIR&&WMPAIRBOOT&&!WMSBOOT&&PAIR_SITE("xcdt");
    std::vector<double> hcurScales(Tn,1.0);
    for(int t=Tlo;t<Thi;++t){const std::vector<double>&hin=(L==0)?H[t]:Href_L[L-1][t];double s=0;for(int o=0;o<dm;++o)s+=hin[o]*hin[o];hcurScales[t-Tlo]=std::sqrt(s/dm+1e-9);}
    if(deferHcurPair){std::vector<Ciphertext<DCRTPoly>> hc;hc.reserve(Tn);for(int t=Tlo;t<Thi;++t)hc.push_back(hcur[t]);PAIR_BGS(hc,28,"input_hcur",hcurScales);for(int t=Tlo;t<Thi;++t)hcur[t]=hc[t-Tlo];}
    // ---- input norm (shared lambda: identical ops/pmi sequence whether per-token or batched) ----
    auto Rn=[&](int k){return WMNMAJ?(k/lanesPerShard):(k%ds);};   // [nmaj] B/C emitted n-major-broadcast: slot n*128+li = B[n]
    auto idR=[&](int k){return k;};
    auto Rdt=[&](int k){return WMNMAJ?(k/hd):k;};                  // [nmaj] dt emitted lane-broadcast: slot l = dt[head(l)] (rows>=nh have 0 weight)
    auto input_norm=[&](int t)->Ciphertext<DCRTPoly>{
      WMNvtxRange wm_nvtx_op(WMNVTXACTIVE,"WM_OP:input_rmsnorm");
      if(L<=2&&t==0)printf("L%d t%d: PRE-boot rem(hcur)=%d\n",L,t,rem(hcur[t]));
      // refresh the CARRIED residual stream in place; scale ~ sqrt(mean-square) so the boot input is O(1).
      { double sc=hcurScales[t-Tlo]; if(!deferHcurPair&&rem(hcur[t])<=28)BOOTS(hcur[t],sc); }
      auto h=hcur[t];
      if(L<=2&&t==0)printf("L%d t%d: layer-start rem(h)=%d\n",L,t,rem(h));
      auto ssum=mean_sq(h,dm);
      auto rin=persite_rinv(ssum,siteB(L));
      std::vector<double> nwv(numSlots,0.0),nbv(numSlots,0.0); for(int i=0;i<dm;++i){nwv[i]=nw[L][i];nbv[i]=nb[L][i];}
      auto hn=padd(pmul(cc->EvalMult(h,rin),nwv),nbv);
      if(L<=2&&t==0)DPROBE(hn,Hn_pt[L],dm,(std::string("b")+std::to_string(L)+" input-norm rsqrt").c_str()); // certify b-site rsqrt under CKKS
      if(L>=20&&t==0)DDIAG(hn,Hn_pt[L],dm,(std::string("L")+std::to_string(L)+" hn (after input-norm)").c_str()); // #31 diag
      if(!deferHnPair&&rem(hn)<=30)BOOT(hn);
      if(L<=1&&t==0)printf("L%d: inputnorm(b%d) done rem(hn)=%d\n",L,L,rem(hn));
      return hn;};
    // in_proj weight closures (shared by per-token matmulD and the diagonal-outer batched helper)
    auto B_Wf =[&](int n,int i){return (double)inp[L][(long)(2*di+n)*dm+i];};
    auto C_Wf =[&](int n,int i){return (double)inp[L][(long)(2*di+ds+n)*dm+i];};
    auto BC_Wf=[&](int k,int i){int n=k/lanesPerShard,li=k%lanesPerShard;return li<lanesPerShard/2?B_Wf(n,i):C_Wf(n,i);};
    auto x_Wf =[&](int o,int i){return o<di ? (double)inp[L][(long)(di+o)*dm+i] : 0.0;};
    auto g_Wf =[&](int o,int i){return o<di ? (double)inp[L][(long)o*dm+i] : 0.0;};
    auto dt_Wf=[&](int o,int i){return o<nh ? (double)inp[L][(long)((2*di+2*ds)+o)*dm+i] : 0.0;};
    auto BCDT_Wf=[&](int k,int i){
      double v=BC_Wf(k,i);int h=k/hd;
      // Slot h*hd is the first lane of head h.  Add dt[h] only at that
      // sentinel; the adjacent B/C lane holds the identical base value, so
      // their encrypted difference recovers dt exactly after the PCMM.
      if(h<nh&&k==h*hd)v+=dt_Wf(h,i);
      return v;
    };
    auto xg_Wf=[&](int o,int i){
      if(o<di)return (double)inp[L][(long)(di+o)*dm+i];
      if(o>=laneP&&o<laneP+di)return (double)inp[L][(long)(o-laneP)*dm+i];
      if(WMXGDTPACK&&o>=2*laneP&&o<2*laneP+di)return dt_Wf((o-2*laneP)/hd,i);
      return 0.0;
    };
    // per-token in_proj outputs (filled by phase-2 batching when WM_BATCH; else computed in the loop; chunk-local, index t-Tlo)
    std::vector<Ciphertext<DCRTPoly>> B_t_s(Tn),C_t_s(Tn),BC_t_s(Tn),x_full_s(Tn),g_full_s(Tn),xg_full_s(Tn),dt_full_s(Tn);
    std::vector<Ciphertext<DCRTPoly>> dtv_pair_s(Tn),dA_pair_s(Tn);std::vector<unsigned char> dt_pair_ready(Tn,0);
    std::vector<double> xgLo,xgHi,xcdtaLive,pdaLive;
    if(WMXGPACK){xgLo.assign(numSlots,0.0);xgHi.assign(numSlots,0.0);for(int i=0;i<di;++i){xgLo[i]=1.0;xgHi[laneP+i]=1.0;}}
    if(WMXCDTAPREBOOT){xcdtaLive.assign(numSlots,0.0);for(int i=0;i<di;++i)xcdtaLive[i]=1.0;}
    if(WMPDAPREBOOT){pdaLive.assign(numSlots,0.0);for(int i=0;i<di;++i)pdaLive[i]=1.0;}
    std::vector<double> bcLo,bcHi,bcdtSentinel,bcBRep,bcCRep;if(WMBCPACK){
      bcLo.assign(numSlots,0.0);bcHi.assign(numSlots,0.0);for(int k=0;k<(int)numSlots;++k)((k%lanesPerShard)<lanesPerShard/2?bcLo:bcHi)[k]=1.0;
      if(WMBCDTPACK){
        bcdtSentinel.assign(numSlots,0.0);for(int h=0;h<nh;++h)bcdtSentinel[h*hd]=1.0;
        bcBRep.assign(numSlots,0.0);bcCRep.assign(numSlots,0.0);for(int n=0;n<ds;++n){bcBRep[n*lanesPerShard+1]=1.0;bcCRep[n*lanesPerShard+lanesPerShard/2+1]=1.0;}
      }
    }
    const bool pairPreSplitXG=WMPAIRBOOT&&WMXGPACK&&(PAIR_SITE("insilu_x")||PAIR_SITE("insilu_g"));
    auto unpackBCDT=[&](Ciphertext<DCRTPoly> c){
      auto _tr=NOW();auto next=cc->EvalRotate(c,1);T_rot+=EL(_tr);
      auto d=pmul(cc->EvalSub(c,next),bcdtSentinel);
      for(int s=1;s<hd;s<<=1){_tr=NOW();auto r=cc->EvalRotate(d,-s);T_rot+=EL(_tr);if(WMINPLACE)cc->EvalAddInPlace(d,r);else d=cc->EvalAdd(d,r);}
      return d;
    };
    if(WM_BATCH){   // PHASE 1: per-token input norm -> hn_rep/hn_rep2 ; PHASE 2: batched (diagonal-outer) in_proj (sites 0..4)
      std::vector<Ciphertext<DCRTPoly>> hnrep(Tn),hnrep2(Tn);
      std::vector<Ciphertext<DCRTPoly>> hnraw(Tn);
      for(int t=Tlo;t<Thi;++t){pmi=0;curT=t;hnraw[t-Tlo]=input_norm(t);if(pmiScanP[L]==(size_t)-1)pmiScanP[L]=pmi;}
      if(deferHnPair)PAIR_BG(hnraw,30,"input_hn");
      WMNvtxRange wm_nvtx_inproj(WMNVTXACTIVE,"WM_OP:in_projection");
      for(int t=Tlo;t<Thi;++t){auto&hn=hnraw[t-Tlo];hnrep[t-Tlo]=WFLOOR(replicate(hn,dinP));
        if(WMXGSHAREDP)hnrep2[t-Tlo]=hnrep[t-Tlo];else hnrep2[t-Tlo]=WFLOOR(replicate(hn,laneP));
        COMPACT(hnrep[t-Tlo]);if(!WMXGSHAREDP)COMPACT(hnrep2[t-Tlo]);if((t&3)==3)HBM_MG(("ph1 L"+std::to_string(L)+" t"+std::to_string(t)).c_str());}
      auto BIN=[&](int site,const char*nm,std::vector<Ciphertext<DCRTPoly>>&ins,int din,int P,std::function<int(int)> row,std::function<double(int,int)> Wf,std::vector<std::shared_ptr<void>>* sh)->std::vector<Ciphertext<DCRTPoly>>{
        double e0=T_enc; auto _ts=NOW(); auto r=conv_matmul_batched(site,ins,din,P,row,Wf,sh); cc->Synchronize(); double el=EL(_ts);
        if(L==1)printf("  [batched in_proj site=%d %s Ts=%d] %.2fs (enc=%.2fs compute=%.2fs)\n",site,nm,(int)ins.size(),el,T_enc-e0,el-(T_enc-e0)); return r;};
      if(!HOIST_SHARE){ // baseline path (production default): one full-Tn diagonal-outer call per site
        if(WMBCPACK)BC_t_s=BIN(0,WMBCDTPACK?"B|C+dt":"B|C",hnrep,dm,dinP,idR,WMBCDTPACK?std::function<double(int,int)>(BCDT_Wf):std::function<double(int,int)>(BC_Wf),nullptr);
        else{B_t_s=BIN(0,"B_t",hnrep,dm,dinP,Rn,B_Wf,nullptr);C_t_s=BIN(1,"C_t",hnrep,dm,dinP,Rn,C_Wf,nullptr);}
        if(WMXGPACK)xg_full_s=BIN(2,WMXGDTPACK?"x|g|dt":"x|g",WMXGSHAREDP?hnrep:hnrep2,dm,WMXGSHAREDP?dinP:laneP,idR,xg_Wf,nullptr);
        else{x_full_s=BIN(2,"x",hnrep2,dm,laneP,idR,x_Wf,nullptr);g_full_s=BIN(3,"g",hnrep2,dm,laneP,idR,g_Wf,nullptr);}
        if(!(WMBCDTPACK||WMXGDTPACK))dt_full_s=BIN(4,"dt",hnrep, dm,dinP,Rdt,dt_Wf, nullptr);
      } else {
        // [s13-hoist-share] Share the input baby-rotation hoist across same-input sites (B/C/dt share hn_rep, x/g
        // share hn_rep2) -> 5 input modups+baby-rotation-sets/token -> 2. The 5->2 reduction is INDEPENDENT of how
        // many tokens are held at once, so process tokens in sub-batches of HS to BOUND the extra hoist residency
        // (holding all Tn tokens' hoists across the 5 sites OOMs at Ts=128). Weights stay host+device cached across
        // sub-batches (CONV_PTS_C + KEEPGPU), so sub-batching costs no extra weight load.
        int HS = getenv("WM_HOIST_SB") ? atoi(getenv("WM_HOIST_SB")) : 4; // small: bounds hoist HBM; 5->2 reduction is HS-independent
        if(HS<=0||HS>Tn) HS=Tn;
        for(int base=0; base<Tn; base+=HS){ int hn_=std::min(HS,Tn-base);
          std::vector<Ciphertext<DCRTPoly>> sIn(hnrep.begin()+base,hnrep.begin()+base+hn_);
          std::vector<Ciphertext<DCRTPoly>> sIn2(hnrep2.begin()+base,hnrep2.begin()+base+hn_);
          // hn_rep group (B/C/dt) runs+frees BEFORE the hn_rep2 group (x/g) builds, so peak extra hoist residency
          // is max(frHn,frHn2) not their sum (the Ts=128 HBM headroom is tight -- baseline sits near 183GB/GPU).
          std::vector<std::shared_ptr<void>> frHn(hn_,nullptr);
          std::vector<Ciphertext<DCRTPoly>> rB,rC,rBC,rxg;
          if(WMBCPACK)rBC=BIN(0,WMBCDTPACK?"B|C+dt":"B|C",sIn,dm,dinP,idR,WMBCDTPACK?std::function<double(int,int)>(BCDT_Wf):std::function<double(int,int)>(BC_Wf),&frHn);
          else{rB=BIN(0,"B_t",sIn,dm,dinP,Rn,B_Wf,&frHn);rC=BIN(1,"C_t",sIn,dm,dinP,Rn,C_Wf,&frHn);}
          std::vector<Ciphertext<DCRTPoly>> rdt;if(!(WMBCDTPACK||WMXGDTPACK))rdt=BIN(4,"dt", sIn, dm,dinP,Rdt,dt_Wf, &frHn);
          if(WMXGPACK&&WMXGSHAREDP)rxg=BIN(2,WMXGDTPACK?"x|g|dt":"x|g",sIn,dm,dinP,idR,xg_Wf,&frHn);
          frHn.clear(); frHn.shrink_to_fit(); // free hn_rep hoists before allocating hn_rep2 hoists
          std::vector<Ciphertext<DCRTPoly>> rx,rg;
          if(!WMXGSHAREDP){std::vector<std::shared_ptr<void>> frHn2(hn_,nullptr);
            if(WMXGPACK)rxg=BIN(2,WMXGDTPACK?"x|g|dt":"x|g",sIn2,dm,laneP,idR,xg_Wf,&frHn2);
            else{rx=BIN(2,"x",sIn2,dm,laneP,idR,x_Wf,&frHn2);rg=BIN(3,"g",sIn2,dm,laneP,idR,g_Wf,&frHn2);}}
          for(int k=0;k<hn_;++k){if(WMBCPACK)BC_t_s[base+k]=rBC[k];else{B_t_s[base+k]=rB[k];C_t_s[base+k]=rC[k];}if(!(WMBCDTPACK||WMXGDTPACK))dt_full_s[base+k]=rdt[k];if(WMXGPACK)xg_full_s[base+k]=rxg[k];else{x_full_s[base+k]=rx[k];g_full_s[base+k]=rg[k];}}
        }
      }
      wm_nvtx_inproj.stop();
      if(WMEAGER)for(int t=0;t<Tn;++t){hnrep[t].reset();hnrep2[t].reset();}
      HBM_MG(("post-inproj L"+std::to_string(L)).c_str());
      if(WMPAIRBOOT){
        // Materialize x/g for the whole token batch before the sequential scan
        // so the three shared-input refresh sites can bootstrap token pairs.
        // Projection outputs are logically zero above their compact live width.
        if(pairPreSplitXG)for(int k=0;k<Tn;++k){
          pmi=pmiScanP[L];auto xg=xg_full_s[k];x_full_s[k]=pmul(xg,xgLo);g_full_s[k]=cc->EvalRotate(pmul(xg,xgHi),laneP);
        }
        // x/g/dt refreshes are paired just before their two tokens enter the
        // recurrent scan.  Keeping a whole Ts batch of low-level split outputs
        // live lets later FIDESlib allocations recycle early pairs; the
        // two-token window is both HBM-bounded and dependency preserving.
        if(WMPAIRDTC&&PAIR_SITE("insilu_dt")){
          // The dt branch is token-independent until the recurrence consumes
          // dtv/dA.  Keep adjacent tokens in the two slot halves through the
          // complete softplus -> A*dt -> exp chain, sharing every polynomial
          // and full-slot refresh.  Split only the two final consumers.
          std::vector<double> dtbcPair(numSlots,0.0),AvcPair(numSlots,0.0);
          for(int half0:{0,(int)numSlots/2})for(int l=0;l<di;++l){
            dtbcPair[half0+l]=dtb[L][l/hd];
            AvcPair[half0+l]=-std::min(std::exp((double)Alog[L][l/hd]),A_MAX);
          }
          int pc=0;for(int k=0;k+1<Tn;k+=2){
            auto up=cc->EvalRotate(dt_full_s[k+1],-(int)numSlots/2);auto dtp=cc->EvalAdd(dt_full_s[k],up);
            dtp=BGS(dtp,14,"insilu_dt_pair");auto dtc0=padd(dtp,dtbcPair);
            auto dtcl=clampTo(dtc0,spA,spB);auto dtvp=cc->EvalChebyshevSeries(dtcl,spCo,spA,spB);
            if(rem(dtvp)<=12){if(WMSBOOT)BOOTS(dtvp,std::sqrt(std::max(std::max(es_dtv[L][Tlo+k],es_dtv[L][Tlo+k+1]),1e-9)));else BOOT(dtvp);}
            while(dtvp->GetNoiseScaleDeg()>1)cc->RescaleInPlace(dtvp);auto avp=cc->MakeCKKSPackedPlaintext(AvcPair,1,(uint32_t)dtvp->GetLevel(),nullptr,numSlots);
            auto _pdtm=NOW();auto uup=cc->EvalMult(dtvp,avp);T_mul+=EL(_pdtm);if(rem(uup)<=15)BOOTS(uup,30.0);
            auto uuc=clampTo(uup,expA,expB);double expMid=0.5*(expA+expB),expHalf=0.5*(expB-expA);
            auto dAp=cc->EvalChebyshevSeries(cc->EvalAdd(uuc,-expMid),expCo,-expHalf,expHalf);dAp=BGS(dAp,8,"dA_exp_pair");
            dtv_pair_s[k]=PAIR_MASK(dtvp,false);auto dh=PAIR_MASK(dtvp,true);dtv_pair_s[k+1]=cc->EvalRotate(dh,(int)numSlots/2);
            dA_pair_s[k]=PAIR_MASK(dAp,false);auto ah=PAIR_MASK(dAp,true);dA_pair_s[k+1]=cc->EvalRotate(ah,(int)numSlots/2);
            dt_pair_ready[k]=dt_pair_ready[k+1]=1;++pc;
          }
          printf("  [PAIR_DTC] token_pairs=%d paired_tokens=%d odd_fallback=%d\n",pc,2*pc,Tn-2*pc);
        }
      }
    }
    for(int t=Tlo;t<Thi;++t){
      WMNvtxRange wm_nvtx_inproj_unpack(WMNVTXACTIVE&&WM_BATCH,"WM_OP:in_projection");
      if(WM_BATCH&&WMPAIRBOOT&&(((t-Tlo)&1)==0)){
        int first=t-Tlo,count=std::min(2,Thi-t);
        auto pairWindow=[&](std::vector<Ciphertext<DCRTPoly>>&all,int thr,const char*site){
          if(first>=(int)all.size()||!all[first])return;
          std::vector<Ciphertext<DCRTPoly>> w;w.reserve(count);for(int q=0;q<count;++q)w.push_back(all[first+q]);
          PAIR_BG(w,thr,site);for(int q=0;q<count;++q)all[first+q]=w[q];
        };
        pairWindow(x_full_s,18,"insilu_x");pairWindow(g_full_s,18,"insilu_g");
        if(!WMPAIRDTC)pairWindow(dt_full_s,14,"insilu_dt");
      }
      Ciphertext<DCRTPoly> B_t,C_t,BC_t,x_full,g_full,dt_full;
      if(WM_BATCH){ pmi=pmiScanP[L]; CONV_SITE=5; curT=t;   // in_proj precomputed (sites 0..4); out_proj batched (site 5)
        if(WMBCPACK)BC_t=BC_t_s[t-Tlo];else{B_t=B_t_s[t-Tlo];C_t=C_t_s[t-Tlo];}
        if(WMBCDTPACK)dt_full=unpackBCDT(BC_t);else if(!WMXGDTPACK)dt_full=dt_full_s[t-Tlo];
        if(pairPreSplitXG){pmi+=2;x_full=x_full_s[t-Tlo];g_full=g_full_s[t-Tlo];}
        else if(WMXGPACK){auto xg=xg_full_s[t-Tlo];if(WMXGPREBOOT)xg=BGS(xg,18,WMXGDTPACK?"insilu_xgdt":"insilu_xg");auto _tr=NOW();
          if(WMXGDTPACK){
            // The three live blocks are spaced laneP apart and each consumer
            // reads only [0,di).  A pure rotation places exactly one block in
            // that prefix while the other two wrap into disjoint high slots,
            // so no plaintext split mask (and no lost CKKS level) is needed.
            x_full=xg;g_full=cc->EvalRotate(xg,laneP);dt_full=cc->EvalRotate(xg,2*laneP);T_rot+=EL(_tr);
          }else{x_full=pmul(xg,xgLo);g_full=cc->EvalRotate(pmul(xg,xgHi),laneP);T_rot+=EL(_tr);}}
        else{x_full=x_full_s[t-Tlo];g_full=g_full_s[t-Tlo];}
        if(WMEAGER){
          if(WMBCPACK)BC_t_s[t-Tlo].reset();else{B_t_s[t-Tlo].reset();C_t_s[t-Tlo].reset();}if(!(WMBCDTPACK||WMXGDTPACK))dt_full_s[t-Tlo].reset();
          if(WMXGPACK){xg_full_s[t-Tlo].reset();if(pairPreSplitXG){x_full_s[t-Tlo].reset();g_full_s[t-Tlo].reset();}}
          else{x_full_s[t-Tlo].reset();g_full_s[t-Tlo].reset();}
        }
      } else { pmi=0; CONV_SITE=0; curT=t;
        auto hn=input_norm(t); WMNvtxRange wm_nvtx_inproj_token(WMNVTXACTIVE,"WM_OP:in_projection"); auto hn_rep=WFLOOR(replicate(hn,dinP));
        std::shared_ptr<void> hHn, hHn2; auto* SHn=HOIST_SHARE?&hHn:nullptr; auto* SHn2=HOIST_SHARE?&hHn2:nullptr; // [s13-hoist-share] per-token single-input hoist caches (B/C/dt share hn_rep, x/g share hn_rep2)
        if(WMBCPACK)BC_t=matmulD(hn_rep,dm,dinP,idR,BC_Wf,SHn);
        else{B_t=matmulD(hn_rep,dm,dinP,Rn,B_Wf,SHn);C_t=matmulD(hn_rep,dm,dinP,Rn,C_Wf,SHn);}
        auto hn_rep2=WFLOOR(replicate(hn,laneP));
        x_full=matmulD(hn_rep2,dm,laneP,idR,x_Wf,SHn2);
        g_full=matmulD(hn_rep2,dm,laneP,idR,g_Wf,SHn2);
        dt_full=matmulD(hn_rep,dm,dinP,Rdt,dt_Wf,SHn);
      }
      wm_nvtx_inproj_unpack.stop();
      auto convch=[&](Ciphertext<DCRTPoly> cur, Ciphertext<DCRTPoly>&s1,Ciphertext<DCRTPoly>&s2,Ciphertext<DCRTPoly>&s3, std::function<double(int,int,int)> cwf, std::function<double(int,int)> cbf){
        std::vector<double> w3(numSlots,0),w2(numSlots,0),w1(numSlots,0),w0(numSlots,0),bb(numSlots,0);
        for(int li=0;li<lanesPerShard;++li)for(int n=0;n<ds;++n){int k=WMNMAJ?(n*lanesPerShard+li):(li*ds+n);w0[k]=cwf(li,n,0);w1[k]=cwf(li,n,1);w2[k]=cwf(li,n,2);w3[k]=cwf(li,n,3);bb[k]=cbf(li,n);}
        auto acc=cc->EvalAdd(pmul(cur,w3),pmul(s3,w2)); if(WMINPLACE){auto t1=pmul(s2,w1);cc->EvalAddInPlace(acc,t1);auto t0=pmul(s1,w0);cc->EvalAddInPlace(acc,t0);} else {acc=cc->EvalAdd(acc,pmul(s2,w1)); acc=cc->EvalAdd(acc,pmul(s1,w0));} acc=padd(acc,bb);
        return silu(acc);};
      WMNvtxRange wm_nvtx_conv_bc(WMNVTXACTIVE,"WM_OP:causal_conv1d");
      auto _tbc=PHs();Ciphertext<DCRTPoly>B_c,C_c;
      if(WMBCPACK){auto BC_c=convch(BC_t,pxBC[0],pxBC[1],pxBC[2],
          [&](int li,int n,int k){return li<lanesPerShard/2?(double)cw[L][(long)(di+n)*dc+k]:(double)cw[L][(long)(di+ds+n)*dc+k];},
          [&](int li,int n){return li<lanesPerShard/2?(double)cb[L][di+n]:(double)cb[L][di+ds+n];});
        // Both real branches are still disjoint slots of one ciphertext, so
        // refresh once before the split.  This is ordinary full-slot CKKS
        // bootstrapping (no cross-token or real/imag packing) and replaces the
        // two identical post-split B/C refreshes below.
        BC_c=BG(BC_c,20);
        if(WMBCDTPACK){
          // Sentinel lanes carried B/C+dt through the projection and causal
          // conv, so rebuild each broadcast from an adjacent clean B/C lane.
          // Start at li=1 (B) / li=65 (C), move each representative to li=0,
          // then fill its 128-lane n-major block with a rotation ladder.
          B_c=pmul(BC_c,bcBRep);C_c=pmul(BC_c,bcCRep);auto _tr=NOW();
          B_c=cc->EvalRotate(B_c,1);C_c=cc->EvalRotate(cc->EvalRotate(C_c,1),lanesPerShard/2);T_rot+=EL(_tr);
          for(int s=1;s<lanesPerShard;s<<=1){_tr=NOW();auto br=cc->EvalRotate(B_c,-s),cr=cc->EvalRotate(C_c,-s);T_rot+=EL(_tr);if(WMINPLACE){cc->EvalAddInPlace(B_c,br);cc->EvalAddInPlace(C_c,cr);}else{B_c=cc->EvalAdd(B_c,br);C_c=cc->EvalAdd(C_c,cr);}}
        }else{
          auto blo=pmul(BC_c,bcLo),chi=pmul(BC_c,bcHi);auto _tr=NOW();B_c=cc->EvalAdd(blo,cc->EvalRotate(blo,-lanesPerShard/2));C_c=cc->EvalAdd(chi,cc->EvalRotate(chi,lanesPerShard/2));T_rot+=EL(_tr);
        }
        pxBC[0]=pxBC[1];pxBC[1]=pxBC[2];pxBC[2]=BC_t;
      }else{
        B_c=convch(B_t,pxB[0],pxB[1],pxB[2],[&](int li,int n,int k){return (double)cw[L][(long)(di+n)*dc+k];},[&](int li,int n){return (double)cb[L][di+n];});
        C_c=convch(C_t,pxC[0],pxC[1],pxC[2],[&](int li,int n,int k){return (double)cw[L][(long)(di+ds+n)*dc+k];},[&](int li,int n){return (double)cb[L][di+ds+n];});
        pxB[0]=pxB[1];pxB[1]=pxB[2];pxB[2]=B_t;pxC[0]=pxC[1];pxC[1]=pxC[2];pxC[2]=C_t;
      }
      if(!WMBCPACK){
        if(pairInternalBC){std::vector<Ciphertext<DCRTPoly>> bcPair={B_c,C_c};std::vector<double> bcSc={WMBCPAIRSCALE,WMBCPAIRSCALE};PAIR_BGS(bcPair,20,"bc",bcSc);B_c=bcPair[0];C_c=bcPair[1];}
        else{B_c=BG(B_c,20);C_c=BG(C_c,20);}
      } // refreshed B/C are reused in all 12 shards -> keep HIGH so per-shard dBx/prod don't underflow
      if(WMSLVL>0){ B_c=WFLOORT(B_c,WMSLVL); C_c=WFLOORT(C_c,WMSLVL); } // [slvl] prod/dBx align to the LOWER operand -> readout+gather run at ~floor limbs
      // boot the SHARED scan inputs ONCE before the 12-shard loop (reused per shard): blockexp eats ~8 levels,
      // convch silu ~12 -> in layers 1+ (which start lower than L0's full 44) these underflow without a fresh
      // interval here. x_full/g_full feed blockexp; B_c/C_c are already post-silu (rem ~13).
      if(!WMXGPREBOOT&&!(WMPAIRBOOT&&PAIR_SITE("insilu_x")))x_full=BGS(x_full,18,"insilu_x");
      if(!WMXGPREBOOT&&!(WMPAIRBOOT&&PAIR_SITE("insilu_g")))g_full=BGS(g_full,18,"insilu_g");
      const bool dtPairReady=WMPAIRDTC&&dt_pair_ready[t-Tlo];
      if(!WMXGDTPACK&&!(dtPairReady||(!WMPAIRDTC&&WMPAIRBOOT&&PAIR_SITE("insilu_dt"))))dt_full=BGS(dt_full,14,"insilu_dt");
      PHm(T_ph_bcsilu,_tbc);
      wm_nvtx_conv_bc.stop();
      WMNvtxRange wm_nvtx_conv_x(WMNVTXACTIVE&&WMXC,"WM_OP:causal_conv1d");
      Ciphertext<DCRTPoly> x_c_cmp;bool xcdtPacked=false; // [xc] compact per-lane causal conv + silu (weights lane-only => elementwise in di-layout)
      if(WMXC){ auto _txcc=PHs();
        std::vector<double> w3v(numSlots,0),w2v(numSlots,0),w1v(numSlots,0),w0v(numSlots,0),bbv(numSlots,0);
        for(int l=0;l<di;++l){w0v[l]=cw[L][(long)l*dc+0];w1v[l]=cw[L][(long)l*dc+1];w2v[l]=cw[L][(long)l*dc+2];w3v[l]=cw[L][(long)l*dc+3];bbv[l]=cb[L][l];}
        auto acc=cc->EvalAdd(pmul(x_full,w3v),pmul(pxXc[2],w2v)); if(WMINPLACE){auto t1=pmul(pxXc[1],w1v);cc->EvalAddInPlace(acc,t1);auto t0=pmul(pxXc[0],w0v);cc->EvalAddInPlace(acc,t0);} else {acc=cc->EvalAdd(acc,pmul(pxXc[1],w1v)); acc=cc->EvalAdd(acc,pmul(pxXc[0],w0v));} acc=padd(acc,bbv);
        x_c_cmp=silu(acc);pxXc[0]=pxXc[1];pxXc[1]=pxXc[2];pxXc[2]=x_full;if(!(pairInternalXcDtv||WMXCDTPREBOOT||WMXCDTAPREBOOT))x_c_cmp=BGS(x_c_cmp,12,"xc_silu");PHm(T_ph_nlinchan,_txcc); }
      wm_nvtx_conv_x.stop();
      WMNvtxRange wm_nvtx_scan(WMNVTXACTIVE,"WM_OP:selective_scan");
      WMNvtxRange wm_nvtx_delta(WMNVTXACTIVE,"WM_SUBOP:delta_decay");
      Ciphertext<DCRTPoly> dtv_cmp,dA_cmp; // [dtc] compact head-layout dt nonlins (dt_full slots 0..nh-1; slots>=nh unread garbage)
      if(WMDTC){ auto _tdtc=PHs();
        if(dtPairReady){dtv_cmp=dtv_pair_s[t-Tlo];dA_cmp=dA_pair_s[t-Tlo];++pmi;}
        else{
          std::vector<double> dtbc(numSlots,0.0); if(WMNMAJ){for(int l=0;l<di;++l)dtbc[l]=dtb[L][l/hd];} else for(int h=0;h<nh;++h)dtbc[h]=dtb[L][h];
          auto dtc0=padd(dt_full,dtbc);
          auto dt_cl=clampTo(dtc0,spA,spB); dtv_cmp=cc->EvalChebyshevSeries(dt_cl,spCo,spA,spB);
          BMAG(dtv_cmp,"dtc-dtv",L,t);
          if(!(pairInternalXcDtv||WMXCDTPREBOOT||WMXCDTAPREBOOT)&&rem(dtv_cmp)<=12){double sc=std::sqrt(std::max(es_dtv[L][t],1e-9));if(useSparse("dt_softplus")){if(WMSBOOT)SBOOTS(dtv_cmp,sc,"dt_softplus");else SBOOT(dtv_cmp,nativeSparseSlots,"dt_softplus");}else if(WMSBOOT)BOOTS(dtv_cmp,sc);else BOOT(dtv_cmp);} // [sboot] scaled refresh (dtv in [0,16.5], not O(1))
          if(pairInternalXcDtv){std::vector<Ciphertext<DCRTPoly>> xdPair={x_c_cmp,dtv_cmp};PAIR_BG(xdPair,12,"xcdt");x_c_cmp=xdPair[0];dtv_cmp=xdPair[1];}
          std::vector<double> Avc(numSlots,0.0); if(WMNMAJ){for(int l=0;l<di;++l)Avc[l]=-std::min(std::exp((double)Alog[L][l/hd]),A_MAX);} else for(int h=0;h<nh;++h)Avc[h]=-std::min(std::exp((double)Alog[L][h]),A_MAX);
          auto uu=pmul(dtv_cmp,Avc); if(rem(uu)<=15)BOOTS(uu,30.0);
          auto uuc=clampTo(uu,expA,expB); double expMid=0.5*(expA+expB),expHalf=0.5*(expB-expA);
          dA_cmp=cc->EvalChebyshevSeries(cc->EvalAdd(uuc,-expMid),expCo,-expHalf,expHalf);if(!(WMXCDTAPREBOOT||WMPDAPREBOOT))dA_cmp=BGS(dA_cmp,8,"dA_exp");
        }PHm(T_ph_nlinhead,_tdtc); }
      if(WMXCDTAPREBOOT){
        // The exp chain has already consumed dtv, so x_c, dtv, and dA now
        // coexist and have no remaining cross-dependencies.  Mask their live
        // prefixes, align them at the lowest remaining level, and place them
        // in three laneP-spaced real blocks.  One ordinary bootstrap refreshes
        // all three.  Rotations expose each live prefix without a split mask,
        // preserving the refreshed level for the recurrence consumers.
        auto xl=pmul(x_c_cmp,xcdtaLive),dl=pmul(dtv_cmp,xcdtaLive),al=pmul(dA_cmp,xcdtaLive);
        int rf=std::min(rem(xl),std::min(rem(dl),rem(al)));xl=WFLOORT(xl,rf);dl=WFLOORT(dl,rf);al=WFLOORT(al,rf);
        auto _tr=NOW();auto db=cc->EvalRotate(dl,-laneP),ab=cc->EvalRotate(al,-2*laneP);T_rot+=EL(_tr);
        auto packed=cc->EvalAdd(cc->EvalAdd(xl,db),ab);packed=BGS(packed,12,"xcdta_real");
        x_c_cmp=packed;_tr=NOW();dtv_cmp=cc->EvalRotate(packed,laneP);dA_cmp=cc->EvalRotate(packed,2*laneP);T_rot+=EL(_tr);
      }
      if(WMXCDTPREBOOT&&(rem(x_c_cmp)<=12||rem(dtv_cmp)<=12)){
        // x_c and dtv are independent real vectors for the same token and are
        // live only in the lower slot half under NMAJ.  Their polynomial
        // extensions are nonzero outside the live prefix (softplus(0)!=0), so
        // mask both halves explicitly before packing.  One ordinary full-slot
        // bootstrap then replaces the two branch refreshes; no token data or
        // complex component is shared.  Keep the packed value through its two
        // consumers: p*rotate_half(p) yields x_c*dtv in the lower half, while
        // the existing D-vector plaintext multiply selects x_c directly.
        // Avoiding a post-bootstrap split also avoids spending the saved level
        // at P_cmp's next guard.
        auto xl=PAIR_MASK(x_c_cmp,false),dl=PAIR_MASK(dtv_cmp,false);
        int rf=std::min(rem(xl),rem(dl));xl=WFLOORT(xl,rf);dl=WFLOORT(dl,rf);
        auto _tr=NOW();auto dhi=cc->EvalRotate(dl,-(int)numSlots/2);T_rot+=EL(_tr);
        auto packed=cc->EvalAdd(xl,dhi);packed=BGS(packed,12,"xcdt_real");
        x_c_cmp=packed;xcdtPacked=true;
      }
      Ciphertext<DCRTPoly> P_cmp; // [pxc] lane-layout product dtv*x_c, expanded per shard by ONE low-level blockexp (dA stays on the cheap headbcast path)
      if(WMPXC){ auto _tpx=PHs();
        if(xcdtPacked){auto _tr=NOW();auto mate=cc->EvalRotate(x_c_cmp,(int)numSlots/2);T_rot+=EL(_tr);P_cmp=cc->EvalMult(x_c_cmp,mate);}
        else{auto dtv_lane=WMNMAJ?dtv_cmp:headspread(dtv_cmp);P_cmp=cc->EvalMult(dtv_lane,x_c_cmp);} // [nmaj] site-4 already emitted lane-broadcast dt -> no headspread
        if(!WMPDAPREBOOT)P_cmp=BG(P_cmp,8); PHm(T_ph_shprep,_tpx); }
      if(WMPDAPREBOOT){
        // P and dA have no cross-dependency once P=x_c*dtv is formed, and
        // both consumers read only their compact [0,di) prefix.  At Basis-B
        // di=numSlots/2, so the two vectors exactly fill one ciphertext.  A
        // single ordinary bootstrap replaces their two independent refreshes;
        // rotations expose each prefix without spending a post-boot mask level.
        auto pl=pmul(P_cmp,pdaLive),al=pmul(dA_cmp,pdaLive);
        int rf=std::min(rem(pl),rem(al));pl=WFLOORT(pl,rf);al=WFLOORT(al,rf);
        auto _tr=NOW();auto ahi=cc->EvalRotate(al,-(int)numSlots/2);T_rot+=EL(_tr);
        auto packed=cc->EvalAdd(pl,ahi);packed=BGS(packed,8,"pda_real");
        P_cmp=packed;_tr=NOW();dA_cmp=cc->EvalRotate(packed,(int)numSlots/2);T_rot+=EL(_tr);
      }
      wm_nvtx_delta.stop();
      WMNvtxRange wm_nvtx_state(WMNVTXACTIVE,"WM_SUBOP:state_update_readout");
      std::vector<double> mLo(numSlots,0.0),mHi(numSlots,0.0); for(int p=0;p<(int)numSlots;++p){if(p<(int)numSlots/2)mLo[p]=1.0;else mHi[p]=1.0;}
      Ciphertext<DCRTPoly> yg; bool ygf=true;
      if(L==1&&t==0)printf("L1 scan-pre: x_full rem=%d g_full=%d B_c=%d C_c=%d\n",rem(x_full),rem(g_full),rem(B_c),rem(C_c));
      // [shbatch] M1a: hoist the per-shard nmexp stage-1 rotations out of the loop into ONE batched kernel each
      // (K=1 input x 63 indices sh*lanesPerShard). Rotations don't touch pmi, so the pmi/pmul-cache sequence is
      // byte-identical to the per-shard path; only the mask+replicate tail runs in-loop (unchanged order).
      std::vector<Ciphertext<DCRTPoly>> Prot_sb, dArot_sb;
      if(WMSHBATCH&&WMNMAJ){ std::vector<int32_t> shidx; for(int sh=1;sh<nShards;++sh)shidx.push_back(sh*lanesPerShard);
        if(WMPXC) Prot_sb =cc->EvalRotateBatch({P_cmp}, shidx);   // Prot_sb[sh-1] = rotate(P_cmp, sh*lanesPerShard)
        if(WMDTC) dArot_sb=cc->EvalRotateBatch({dA_cmp},shidx);
        if(getenv("WM_SHB_PROBE")&&WMPXC&&L==1&&t==0){ // [shbatch-probe] batch-rotate vs sequential on the REAL P_cmp (both rescaled to nsd=1 so DECVEC works)
          auto seq=cc->EvalRotate(P_cmp,lanesPerShard); while(seq->GetNoiseScaleDeg()>1)cc->RescaleInPlace(seq);
          auto b0=Prot_sb[0]; while(b0->GetNoiseScaleDeg()>1)cc->RescaleInPlace(b0);
          auto vb=DECVEC(b0,100.0),vs=DECVEC(seq,100.0);
          double e=-1; if(!vb.empty()&&!vs.empty()){e=0;for(int i=0;i<(int)numSlots&&i<(int)vb.size();++i)e=std::max(e,std::fabs(vb[i]-vs[i]));}
          printf("[SHB_PROBE] L1t0 batch-vs-seq err=%.4g (batch=%s seq=%s) P_cmp lvl=%d nsd=%d | Prot_sb[0] lvl=%d nsd=%d | nShards=%d\n",
            e, vb.empty()?"NAN":"ok", vs.empty()?"NAN":"ok",(int)P_cmp->GetLevel(),(int)P_cmp->GetNoiseScaleDeg(),(int)Prot_sb[0]->GetLevel(),(int)Prot_sb[0]->GetNoiseScaleDeg(),nShards); } }
      for(int sh=0;sh<nShards;++sh){ int ls=sh*lanesPerShard;
        auto Rlane=[&,sh](int k){return laneRow(sh,k);}; auto Rhead=[&,sh](int k){return headOf(sh*lanesPerShard+k/ds);};(void)Rlane;(void)Rhead;
        auto _tsp=PHs(); Ciphertext<DCRTPoly> x_sp; if(!WMXC) x_sp=blockexp(x_full,sh); if(L==1&&t==0&&sh==0&&!WMXC)printf("L1sh0: x_sp rem=%d\n",rem(x_sp));
        Ciphertext<DCRTPoly> g_sp; if(!WMGATEC) g_sp=blockexp(g_full,sh);
        Ciphertext<DCRTPoly> dtv,P_sp;
        if(WMPXC){ auto _tde=PHs(); P_sp=WMNMAJ?(WMSHBATCH?nmexp_pre(sh==0?P_cmp:Prot_sb[sh-1]):nmexp(P_cmp,sh)):blockexp(P_cmp,sh); PHm(T_ph_shprep,_tde); PHm(T_ph_shprep,_tsp); }
        else if(WMDTC){ auto _tde=PHs(); dtv=cc->EvalAdd(pmul(headbcast(dtv_cmp,sh*2),mLo),pmul(headbcast(dtv_cmp,sh*2+1),mHi)); PHm(T_ph_shprep,_tde); PHm(T_ph_shprep,_tsp); }
        else {
        auto dt_sp=cc->EvalAdd(pmul(headbcast(dt_full,sh*2),mLo),pmul(headbcast(dt_full,sh*2+1),mHi));
        std::vector<double> dtbv(numSlots,0.0); for(int li=0;li<lanesPerShard;++li){int lane=ls+li;int head=lane/hd;for(int n=0;n<ds;++n)dtbv[li*ds+n]=dtb[L][head];}
        dt_sp=padd(dt_sp,dtbv); PHm(T_ph_shprep,_tsp);
        // deg-48 softplus: clamp input to [spA,spB], circuit-C cheby on [spA,spB]
        auto _tnh1=PHs(); auto dt_clamped=clampTo(dt_sp,spA,spB); dtv=cc->EvalChebyshevSeries(dt_clamped,spCo,spA,spB); dtv=BG(dtv,12); PHm(T_ph_nlinhead,_tnh1); } // softplus deep -> output low; refresh (reused in dBx + uu)
        Ciphertext<DCRTPoly> x_c;
        if(WMPXC){ /* x_c expansion not needed: dBx uses P_sp; D-term moved past gather */ }
        else if(WMXC){ auto _txe=PHs(); x_c=blockexp(x_c_cmp,sh); PHm(T_ph_shprep,_txe); }
        else { WMNvtxRange wm_nvtx_conv_shard(WMNVTXACTIVE,"WM_OP:causal_conv1d"); auto _txc=PHs(); x_c=convch(x_sp,pxX[sh][0],pxX[sh][1],pxX[sh][2],[&](int li,int n,int k){int lane=ls+li;return (double)cw[L][(long)lane*dc+k];},[&](int li,int n){int lane=ls+li;return (double)cb[L][lane];}); pxX[sh][0]=pxX[sh][1];pxX[sh][1]=pxX[sh][2];pxX[sh][2]=x_sp; x_c=BG(x_c,12); PHm(T_ph_nlinchan,_txc); }
        std::vector<double> Av(numSlots,0.0),Dvv(numSlots,0.0); for(int li=0;li<lanesPerShard;++li){int lane=ls+li;int head=lane/hd;double A=-std::min(std::exp((double)Alog[L][head]),A_MAX);for(int n=0;n<ds;++n){Av[li*ds+n]=A;Dvv[li*ds+n]=Dv[L][head];}}
        Ciphertext<DCRTPoly> dA;
        if(WMDTC){ auto _tae=PHs(); dA=WMNMAJ?(WMSHBATCH?nmexp_pre(sh==0?dA_cmp:dArot_sb[sh-1]):nmexp(dA_cmp,sh)):cc->EvalAdd(pmul(headbcast(dA_cmp,sh*2),mLo),pmul(headbcast(dA_cmp,sh*2+1),mHi)); PHm(T_ph_shprep,_tae); }
        else {
        auto _tnh2=PHs(); auto uu=pmul(dtv,Av); if(rem(uu)<=15)BOOTS(uu,30.0); // exp chain (clamp ~6 + cheby ~6) needs ~12; boot uu first (scaled, |uu| up to ~62)
        auto uuc=clampTo(uu,expA,expB);
        double expMid=0.5*(expA+expB),expHalf=0.5*(expB-expA); // center the exp range (FIDESlib offset bug)
        dA=cc->EvalChebyshevSeries(cc->EvalAdd(uuc,-expMid),expCo,-expHalf,expHalf); dA=BG(dA,8); PHm(T_ph_nlinhead,_tnh2); }
        auto _trc=PHs(); Ciphertext<DCRTPoly> dBx; if(WMPXC&&WMINPLACE){cc->EvalMultInPlace(P_sp,B_c);dBx=P_sp;} else dBx= WMPXC ? cc->EvalMult(P_sp,B_c) : cc->EvalMult(cc->EvalMult(dtv,B_c),x_c);
        if(WMINPLACE){cc->EvalMultInPlace(state[sh],dA);cc->EvalAddInPlace(state[sh],dBx);} else state[sh]=cc->EvalAdd(cc->EvalMult(state[sh],dA),dBx);
        if(rem(state[sh])<=WM_STATEBOOT)BOOT(state[sh]); PHm(T_ph_recur,_trc); // refresh carried state before readout (deg-48 ate the budget)
        auto _tro=PHs(); auto prod=cc->EvalMult(state[sh],C_c); auto y=block_reduce(prod); if(!WMPXC)y=cc->EvalAdd(y,pmul(x_c,Dvv)); y=BG(y,WMYBG); PHm(T_ph_readout,_tro); // refresh before the deep gate-silu (obsolete under GATEC — gate-silu is post-gather; see [ybg])
        if(!WMGATEC){ auto _tgs=PHs(); y=cc->EvalMult(y,silu(g_sp)); PHm(T_ph_nlinchan,_tgs); }
        auto _tga=PHs(); std::vector<double> ml(numSlots,0.0); for(int li=0;li<lanesPerShard;++li)ml[WMNMAJ?li:(li*ds)]=1.0; auto ym=pmul(y,ml); ym=BG(ym,WMYMBG); // [nmaj] lane sums land CONTIGUOUS at [0,128) -> keep-mask is contiguous; ym must enter the gather with headroom (NMAJ gather = 1 rotation => thr~3 suffices level-wise; see [ybg])
        if(L<=1&&sh==0&&t==0)printf("L%d sh0 rem(ym)=%d\n",L,rem(ym));
        auto gg=WMNMAJ?((ls>0)?cc->EvalRotate(ym,-ls):ym):gather(ym,ls,lanesPerShard); if(ygf)yg=gg; else if(WMINPLACE)cc->EvalAddInPlace(yg,gg); else yg=cc->EvalAdd(yg,gg); ygf=false; PHm(T_ph_gather,_tga); // [nmaj] gather = ONE rotation (no packing rounds)
      }
      wm_nvtx_state.stop();
      // ---- gated RMSNorm (per-site g{L}; g0 = NR-on-true-s) ----
      // NOTE: do NOT pre-scale yg by 1/sqrt(es_gn) here — persite_rinv handles the TRUE s. Bring yg near bottom for the deep g0 rsqrt.
      if(WMPXC){ auto _tdv=PHs(); std::vector<double> Dvl(numSlots,0.0); for(int l=0;l<di;++l)Dvl[l]=Dv[L][l/hd]; yg=cc->EvalAdd(yg,pmul(x_c_cmp,Dvl)); PHm(T_ph_readout,_tdv); } // [pxc] D-term commutes past the linear gather
      wm_nvtx_scan.stop();
      WMNvtxRange wm_nvtx_gate(WMNVTXACTIVE,"WM_OP:gate_silu");
      if(WMGATEC){ auto _tgs=PHs();
        BMAG(g_full,"gatec-g",L,t);
        if(rem(g_full)<=16){ if(WMSBOOT)BOOTS(g_full,std::sqrt(std::max(es_gz[L][t],1e-9))); else BOOT(g_full); }   // [sboot] |g| up to ~17 on real text
        auto gsil=silu(g_full);
        BMAG(yg,"gatec-yg",L,t);
        if(rem(yg)<=3){ if(WMSBOOT)BOOTS(yg,std::sqrt(std::max(es_y[L][t],1e-9))); else BOOT(yg); }                 // [sboot] pre-gate y is LARGE on real text (es_y-scaled; the prime defect-#2 site)
        yg=cc->EvalMult(yg,gsil); PHm(T_ph_nlinchan,_tgs); }
      wm_nvtx_gate.stop();
      WMNvtxRange wm_nvtx_gnorm(WMNVTXACTIVE,"WM_OP:gated_rmsnorm");
      if(pairGnormBatch){
        // Gated norm is outside the recurrent dependency: hold one yg, scan
        // the next token, then drain the adjacent pair through the same
        // arithmetic with pair-refresh boundaries.  The odd tail is a normal
        // single bootstrap fallback.
        int ps=(t-Tlo)&1; yg_pair_pending[ps]=yg;pmi_gnorm_pending[ps]=pmi;tok_gnorm_pending[ps]=t;
        bool drain=(ps==1)||(t+1==Thi);
        if(drain){int pc=ps+1;auto _tgnp=PHs();
          std::vector<Ciphertext<DCRTPoly>> ygv(pc),gsv(pc),rinv_v,ynv(pc);
          std::vector<double> gsc(pc);
          for(int q=0;q<pc;++q){int tq=tok_gnorm_pending[q];ygv[q]=yg_pair_pending[q];gsc[q]=std::sqrt(std::max(es_gn[L][tq],1e-9));BMAG(ygv[q],"gnorm-yg-pair",L,tq);}
          PAIR_BGS(ygv,20,"gnorm_in",gsc);
          for(int q=0;q<pc;++q)gsv[q]=mean_sq(ygv[q],di);
          int clamp_from=99;if(const char*cf=getenv("WM_CLAMP_FROM"))clamp_from=std::atoi(cf);
          rinv_v=persite_rinv_pairbatch(gsv,siteG(L),L>=clamp_from);
          const bool pairYn=PAIR_SITE("gnorm_out");
          for(int q=0;q<pc;++q){int tq=tok_gnorm_pending[q];pmi=pmi_gnorm_pending[q];auto core=cc->EvalMult(ygv[q],rinv_v[q]);
            if(pairYn)ynv[q]=core;else{std::vector<double> gwv(numSlots,0.0);for(int l=0;l<di;++l)gwv[l]=gw[L][l];ynv[q]=pmul(core,gwv);}
          }
          if(pairYn){PAIR_BG(ynv,12,"gnorm_out");for(int q=0;q<pc;++q){pmi=pmi_gnorm_pending[q];std::vector<double> gwv(numSlots,0.0);for(int l=0;l<di;++l)gwv[l]=gw[L][l];ynv[q]=pmul(ynv[q],gwv);}}
          for(int q=0;q<pc;++q){int tq=tok_gnorm_pending[q];
            if(L<=2&&tq==0)DPROBE(ynv[q],Yn_pt[L],di,(std::string("g")+std::to_string(L)+(L==0?" gated-norm NR-on-true-s (THE g0 test)":" gated-norm rsqrt")).c_str());
            if(L>=20&&tq==0)DDIAG(ynv[q],Yn_pt[L],di,(std::string("L")+std::to_string(L)+" yn (after gated-norm)").c_str());
          }
          if(!pairYn)for(auto&yy:ynv)if(rem(yy)<=12)BOOT(yy);
          for(int q=0;q<pc;++q){int tq=tok_gnorm_pending[q];yn_store[tq-Tlo]=ynv[q];COMPACT(yn_store[tq-Tlo]);
            if(WMCHUNKSYNC==1)cc->Synchronize();yg_pair_pending[q].reset();tok_gnorm_pending[q]=-1;
            if(L<=1&&tq==0)printf("L%d gatednorm-pair(g%d) done rem(yn)=%d boots=%d\n",L,L,rem(yn_store[tq-Tlo]),n_boot);
          }
          PHm(T_ph_gnorm,_tgnp);
        }
        if((t&7)==7)HBM_MG(("scan L"+std::to_string(L)+" t"+std::to_string(t)).c_str());
        if(L<=1&&t==Tlo+1)printf("L%d done (paired gnorm)\n",L);
        wm_nvtx_gnorm.stop();
        continue;
      }
      auto _tgn=PHs();BMAG(yg,"gnorm-yg",L,t);if(rem(yg)<=20){double sc=std::sqrt(std::max(es_gn[L][t],1e-9));if(useSparse("gnorm"))SBOOTS(yg,sc,"gnorm");else BOOTS(yg,sc);}
      if(L<=1&&t==0)printf("L%d gated-norm(g%d) start rem(yg)=%d\n",L,L,rem(yg));
      if(L>=20&&t==0)DDIAG(yg,Pre_pt[L],di,(std::string("L")+std::to_string(L)+" yg (pre-gated-norm, post-scan+gate)").c_str()); // #31 diag: SSM-scan+gate noise
      auto gs=mean_sq(yg,di);
      // #31: the late-layer rinv band-clamp was MEASURED a net negative (L23 margin 0.62 vs 0.70 baseline) — the
      // gated-norm amplification is in-band rinv noise-SENSITIVITY, not out-of-band extrapolation, so the clip
      // only added ripple+levels. DEFAULT OFF (clamp_from=99). Env WM_CLAMP_FROM re-enables for A/B.
      int clamp_from=99; if(const char*cf=getenv("WM_CLAMP_FROM"))clamp_from=std::atoi(cf);
      auto grin=persite_rinv(gs,siteG(L),L>=clamp_from); std::vector<double> gwv(numSlots,0.0); for(int l=0;l<di;++l)gwv[l]=gw[L][l]; auto yn=pmul(cc->EvalMult(yg,grin),gwv);
      PHm(T_ph_gnorm,_tgn);
      if(L<=1&&t==0)printf("L%d gatednorm(g%d) done rem(yn)=%d boots=%d\n",L,L,rem(yn),n_boot);
      if(L<=2&&t==0)DPROBE(yn,Yn_pt[L],di,(std::string("g")+std::to_string(L)+(L==0?" gated-norm NR-on-true-s (THE g0 test)":" gated-norm rsqrt")).c_str()); // certify g0 NR (L0) / g-site rsqrt under CKKS
      if(L>=20&&t==0)DDIAG(yn,Yn_pt[L],di,(std::string("L")+std::to_string(L)+" yn (after gated-norm)").c_str()); // #31 diag: gated-norm rsqrt amplification
      if(!deferYnPair&&rem(yn)<=12){if(useSparse("gnorm_out"))SBOOT(yn,nativeSparseSlots,"gnorm_out");else BOOT(yn);}
      wm_nvtx_gnorm.stop();
      // ---- out_proj (di->dm) + residual ----
      if(!WM_BATCH){
        WMNvtxRange wm_nvtx_outproj(WMNVTXACTIVE,"WM_OP:out_projection");
        auto yn_rep=replicate(yn,laneP);
        auto out=matmulD(yn_rep,di,laneP,[&](int k){return k;},[&](int o,int l){return o<dm ? (double)outp[L][(long)o*di+l] : 0.0;});
        std::vector<double> hm(numSlots,0.0); for(int i=0;i<dm;++i)hm[i]=1.0; out=pmul(out,hm);
        wm_nvtx_outproj.stop();
        if(L>=20&&t==0)DDIAG(out,Out_pt[L],dm,(std::string("L")+std::to_string(L)+" out (residual increment)").c_str()); // #31 diag: out_proj output
        WMNvtxRange wm_nvtx_residual(WMNVTXACTIVE,"WM_OP:residual_add");
        if(WMINPLACE)cc->EvalAddInPlace(hcur[t],out); else hcur[t]=cc->EvalAdd(hcur[t],out); COMPACT(hcur[t]);
      } else { yn_store[t-Tlo]=yn; COMPACT(yn_store[t-Tlo]);
        if(WMCHUNKSYNC==1)cc->Synchronize();
        if(getenv("WM_CHUNKDBG"))printf("  [CHUNKDBG L%d ch%d t%d] yn_store rem=%d nsd=%d lvl=%d\n",L,ch,t,rem(yn),(int)yn->GetNoiseScaleDeg(),(int)yn->GetLevel()); }
      if((t&7)==7)HBM_MG(("scan L"+std::to_string(L)+" t"+std::to_string(t)).c_str());
      if(L<=1&&t==0)printf("L%d done\n",L);
    }
    if(WM_BATCH){   // diagonal-outer out_proj: ONE diagonal build applied to the chunk's tokens (site 5; in_proj sites 0..4)
      WMNvtxRange wm_nvtx_outproj(WMNVTXACTIVE,"WM_OP:out_projection");
      if(getenv("WM_FORCE_OUT_BOOT")){for(auto&yn:yn_store)BOOT(yn);} // [s17 diagnostic] equal per-token output refresh for clean fidelity A/B gates
      else if(deferYnPair)PAIR_BG(yn_store,12,"gnorm_out");
      std::vector<Ciphertext<DCRTPoly>> yreps; for(int t=Tlo;t<Thi;++t){yreps.push_back(replicate(yn_store[t-Tlo],laneP)); if(WMEAGER)yn_store[t-Tlo].reset();}
      double e0=T_enc; auto _tbo=NOW();
      auto outs=conv_matmul_batched(5,yreps,di,laneP,[&](int k){return k;},[&](int o,int l){return o<dm ? (double)outp[L][(long)o*di+l] : 0.0;});
      std::vector<double> hm(numSlots,0.0); for(int i=0;i<dm;++i)hm[i]=1.0;
      static const bool CHUNKDBG=getenv("WM_CHUNKDBG")!=nullptr; // [wavefront] localize the chunk corruption: probe the out_proj increment + carried hcur BEFORE the residual add
      for(int t=Tlo;t<Thi;++t){auto out=pmul(outs[t-Tlo],hm);
        if(WMCHUNKSYNC==1)cc->Synchronize();
        wm_nvtx_outproj.stop(); // Table-I decode has exactly one token in this chunk
        if(CHUNKDBG){ const std::vector<double>& hprev=(L==0)?H[t]:Href_L[L-1][t];
          std::vector<double> pinc(dm); double mxi=0,mxh=0; for(int o=0;o<dm;++o){pinc[o]=Href_L[L][t][o]-hprev[o];mxi=std::max(mxi,std::fabs(pinc[o]));mxh=std::max(mxh,std::fabs(hprev[o]));}
          auto vo=DECVEC(out,mxi); auto vh=DECVEC(hcur[t],mxh);
          double eo=-1,eh=-1; if(!vo.empty()){eo=0;for(int o=0;o<dm;++o)eo=std::max(eo,std::fabs(vo[o]-pinc[o]));}
          if(!vh.empty()){eh=0;for(int o=0;o<dm;++o)eh=std::max(eh,std::fabs(vh[o]-hprev[o]));}
          printf("  [CHUNKDBG L%d ch%d t%d] out: rem=%d nsd=%d err=%.4g (|inc|max=%.2f%s) | hcur-pre-add: rem=%d nsd=%d err=%.4g (%s)\n",
            L,ch,t,rem(out),(int)out->GetNoiseScaleDeg(),eo,mxi,vo.empty()?" DECRYPT-FAIL":"",rem(hcur[t]),(int)hcur[t]->GetNoiseScaleDeg(),eh,vh.empty()?"DECRYPT-FAIL":"ok"); }
        WMNvtxRange wm_nvtx_residual(WMNVTXACTIVE,"WM_OP:residual_add");
        if(WMINPLACE)cc->EvalAddInPlace(hcur[t],out); else hcur[t]=cc->EvalAdd(hcur[t],out); COMPACT(hcur[t]);
        if(WMTERMINALBOOT&&L==NL-1){double s=0;for(int o=0;o<dm;++o)s+=Href_L[L][t][o]*Href_L[L][t][o];BOOTS(hcur[t],std::sqrt(s/dm+1e-9));}
        if(WMCHUNKSYNC==1)cc->Synchronize();
        if(CHUNKDBG){ double mxp=0;for(int o=0;o<dm;++o)mxp=std::max(mxp,std::fabs(Href_L[L][t][o])); auto vp=DECVEC(hcur[t],mxp);
          double ep=-1; if(!vp.empty()){ep=0;for(int o=0;o<dm;++o)ep=std::max(ep,std::fabs(vp[o]-Href_L[L][t][o]));}
          printf("  [CHUNKDBG L%d ch%d t%d] hcur-post-add rem=%d err=%.4g (%s)\n",L,ch,t,rem(hcur[t]),ep,vp.empty()?"DECRYPT-FAIL":"ok"); }}
      if(L==1)printf("  [batched out_proj site=5 Ts=%d] %.2fs (enc=%.2fs compute=%.2fs, diagonal-outer)\n",Tn,EL(_tbo),T_enc-e0,EL(_tbo)-(T_enc-e0));
      HBM_MG(("post-outproj L"+std::to_string(L)).c_str());
    }
    // #24 MEMORY BOUND for multi-token (Ts>1) amortization: the layer loop is OUTER, so once layer L's whole
    // token loop is done, no future work needs layer L's encode cache -> FREE it (peak host RAM = ONE layer's
    // diagonals ~200GB, not all 24 layers ~2.4TB which would OOM the 1TB host). In NREP mode (forward-outer)
    // the caches MUST persist across reps to amortize, so we keep them (only feasible for small NL).
    if(USECACHE && NREP==1 && Ts>1 && (ch==NCH-1||WMTABLE1EVICT)){ PMC_L[L].clear(); PMC_L[L].shrink_to_fit();
      for(auto&v:CONV_PTS_C[L])v.clear(); CONV_PTS_C[L].clear(); CONV_PTS_C[L].shrink_to_fit(); }
    if(ch==NCH-1){ stateP[L].clear(); stateP[L].shrink_to_fit(); pxBP[L].clear(); pxCP[L].clear(); pxBCP[L].clear(); pxXcP[L].clear(); pxXP[L].clear(); } // release the layer's scan state after its LAST chunk
    if(WMCHUNKSYNC>=1)cc->Synchronize(); // [wavefront] per-(chunk,layer) boundary sync
    if(Tlo==0){ int rh=rem(hcur[0]); double mx=0;for(int o=0;o<dm;++o)mx=std::max(mx,std::fabs(Href_L[L][0][o])); auto v=DECVEC(hcur[0],mx);
      if(v.empty())printf("  [layer %d] decrypt-failed (rem=%d boots=%d) -- CONTINUING\n",L,rh,n_boot);
      else{double e=0;for(int o=0;o<dm;++o)e=std::max(e,std::fabs(v[o]-Href_L[L][0][o]));
        printf("  [layer %d] err=%.4g rel=%.4g |h|max=%.2f rem=%d boots=%d\n",L,e,e/mx,mx,rh,n_boot);}
      if(Thi>1){double mx1=0;for(int o=0;o<dm;++o)mx1=std::max(mx1,std::fabs(Href_L[L][1][o]));auto v1=DECVEC(hcur[1],mx1);if(v1.empty())printf("  [layer %d t=1] decrypt-failed -- CONTINUING\n",L);else{double e1=0;for(int o=0;o<dm;++o)e1=std::max(e1,std::fabs(v1[o]-Href_L[L][1][o]));printf("  [layer %d t=1] err=%.4g rel=%.4g |h|max=%.2f\n",L,e1,e1/mx1,mx1);}} }
  }
  if(L_hi<NL){ if(const char*od=getenv("WM_CT_OUT")){ std::string d=od; // [wavefront] emit this chunk's residual-stream cts as soon as the block finishes them
      for(int t=Tlo;t<Thi;++t){ std::string f=d+"/h_t"+std::to_string(t)+".bin";
        if(!fideslib::Serial::SerializeToFile(f,hcur[t],cc,keys.publicKey,fideslib::SerType::BINARY)){printf("[wavefront] CT_OUT failed t=%d\n",t);return 1;}
        FILE*m=fopen((f+".done").c_str(),"w");fclose(m); }
      printf("[wavefront] cts %d..%d emitted to %s\n",Tlo,Thi-1,d.c_str()); } }
  if(WMTABLE1&&(Thi==WMTABLE1P||Thi==Ts)){
    cc->Synchronize();auto _phase_rt1=std::chrono::steady_clock::now();
    if(WMTABLE1CUDAPROF&&Thi==Ts){int _prc=cudaProfilerStop();printf("[table1-profiler] cudaProfilerStop rc=%d (decode only)\n",_prc);}
    double _phase_wall=std::chrono::duration<double>(_phase_rt1-_phase_rt0).count();
    const char*_phase_name=(Tlo<WMTABLE1P)?"prefill":"decode";
    int _phase_tokens=(Thi==WMTABLE1P)?WMTABLE1P:1;
    printf("=== TABLE1 PHASE %s [tokens=%d NL=%d] wall=%.3fs | encode=%.3fs(n=%ld) mult=%.3fs rot=%.3fs boot=%.3fs(%d) | MATMUL total=%.3fs enc=%.3fs compute=%.3fs | convsites=%ld stateful=%d ===\n",
      _phase_name,_phase_tokens,NL,_phase_wall,T_enc-_phase_enc0,C_enc-_phase_cenc0,T_mul-_phase_mul0,T_rot-_phase_rot0,T_boot-_phase_boot0,n_boot-_phase_nboot0,
      T_mm-_phase_mm0,T_mm_enc-_phase_mmenc0,(T_mm-_phase_mm0)-(T_mm_enc-_phase_mmenc0),C_convsite-_phase_conv0,(int)(Tlo>=WMTABLE1P));
  }
  } // [wavefront] chunk loop
  printf("  [PMLVL] cache level-mismatches this rep: pmul=%ld conv=%ld (%s)\n",C_pmlvl_mm,C_convlvl_mm,WMPMLVL?"FRESH-ENCODED at true level":"LEGACY poisoned reuse"); C_pmlvl_mm=0;C_convlvl_mm=0;
  if(getenv("WM_LEAKDUMP")){printf("[LEAKDUMP-FINAL after layer loop]\n");fflush(stdout);fideslib_leak_dump();}
  double fid=-1.0;
  if(L_hi==NL)for(int t=0;t<Ts;++t){
    double mxref=0; for(int o=0;o<dm;++o)mxref=std::max(mxref,std::fabs(Href[t][o]));
    auto v=DECVEC_DIRECT(hcur[t]); if(v.empty())v=DECVEC(hcur[t],mxref); // [len-fix] direct decrypt first (high rem); boot-decrypt fallback for near-bottom
    if(v.empty()){ printf("  t=%d: FINAL decrypt-failed (rem=%d) -- cannot compute token match for this token\n",t,rem(hcur[t])); continue; }
    double e=0; for(int o=0;o<dm;++o)e=std::max(e,std::fabs(v[o]-Href[t][o])); if(e>fid)fid=e;
    printf("  t=%d: max abs err=%.4g  rel=%.4g  (h0=%.4f ref=%.4f, |ref|max=%.2f)\n",t,e,e/mxref,v[0],Href[t][0],mxref);
    // head = b24 RMSNorm + lm_head + argmax. (plaintext head on decrypted backbone, exactly circuit C.)
    auto headtop=[&](const double*h){double s=0;for(int o=0;o<dm;++o)s+=h[o]*h[o];double es=s/dm;double rr=rinv_pt(siteB(NL),es);std::vector<double> hn(dm);for(int o=0;o<dm;++o)hn[o]=(h[o]*rr*(double)nfw[o]+(double)nfb[o]);int b1=0,b2=0;double v1=-1e30,v2=-1e30;for(int vv=0;vv<Vp;++vv){double a=0;const float*rrr=lmh+(long)vv*dm;for(int o=0;o<dm;++o)a+=(double)rrr[o]*hn[o];if(a>v1){v2=v1;b2=b1;v1=a;b1=vv;}else if(a>v2){v2=a;b2=vv;}}printf(" top1=%d logit=%.3f (margin to top2=%.4f)\n",b1,v1,v1-v2);return b1;};
    std::vector<double> venc(v.begin(),v.begin()+dm);
    printf("  [FHE]      "); int te=headtop(venc.data());
    printf("  [plaintext]"); int tp=headtop(Href[t].data());
    printf("  >> next-token: FHE=%d  plaintext=%d  -> %s\n",te,tp,te==tp?"MATCH (faithful circuit C preserved)":"DIFFER");
  }
  printf("FAITHFUL circuit-C %d-layer FHE backbone: max abs err = %.4g  boots=%d\n",NL,fid,n_boot);
  auto _rt1=std::chrono::steady_clock::now();
  double wall=std::chrono::duration<double>(_rt1-_rt0).count();
  const char* phase=(USECACHE&&NREP>1&&rep==0)?"COLD(encode-once)":((USECACHE&&NREP>1)?"WARM(amortized)":(USECACHE?"AMORTIZED(Ts-tokens)":"single"));
  printf("=== PASS %d [%s|%s] wall=%.1fs | encode=%.1fs(n=%ld) mult=%.1fs rot=%.1fs boot=%.1fs(%d) | MATMUL: total=%.1fs enc=%.1fs compute=%.1fs | convsites=%ld linpairs=%ld ===\n",rep,USE_CONV?"CONV":"BSGS",phase,wall,T_enc,C_enc,T_mul,T_rot,T_boot,n_boot,T_mm,T_mm_enc,T_mm-T_mm_enc,C_convsite,C_linpair);
  // ---- #24 AMORTIZATION REPORT ----
  // Encode is incurred ONLY on the cold work (NREP rep0, or Ts>1 token-0 of each layer); warm work reuses the
  // host-resident encoding -> 0 encode. compute = wall - encode (the irreducible mult/boot/rot).
  double T_comp=wall-T_enc;
  if(USECACHE && Ts>1){
    // multi-token in one forward: ONE-TIME encode T_enc amortized over Ts tokens. Warm-per-token = compute/Ts.
    double warm_per=T_comp/Ts, cold_per=warm_per+T_enc; double sp=(warm_per>0)?cold_per/warm_per:0;
    printf("=== AMORTIZE [Ts=%d tokens, 1 process]: one-time encode=%.1fs | per-token: COLD(token0,+encode)=%.1fs  WARM(amortized,reuse)=%.1fs -> SPEEDUP %.2fx | warm breakdown: mult=%.1fs boot=%.1fs encode~0 (host-resident pts reused, GPU-streamed) ===\n",
      Ts,T_enc,cold_per,warm_per,sp,T_mul/Ts,T_boot/Ts);
  }
  if(SCANPROF){ double s=T_ph_nlinhead+T_ph_nlinchan+T_ph_recur+T_ph_bcsilu+T_ph_shprep+T_ph_readout+T_ph_gather+T_ph_gnorm; double dn=(double)((Ts*NL)>0?(Ts*NL):1); double ss=(s>0?s:1);
    printf("=== SCANPROF [Ts=%d NL=%d nShards=%d] per-shard scan phases (sync-marked; total over fwd | per-token-per-layer | %% of timed):\n",Ts,NL,nShards);
    printf("    nlin_head (dtv+dA  per-head, COMPACTABLE) = %7.1fs | %.3fs | %2.0f%%\n",T_ph_nlinhead,T_ph_nlinhead/dn,100*T_ph_nlinhead/ss);
    printf("    nlin_chan (x_c+gate silu, per-channel)    = %7.1fs | %.3fs | %2.0f%%\n",T_ph_nlinchan,T_ph_nlinchan/dn,100*T_ph_nlinchan/ss);
    printf("    recurrence(state*dA+dBx, SEQUENTIAL)      = %7.1fs | %.3fs | %2.0f%%\n",T_ph_recur,T_ph_recur/dn,100*T_ph_recur/ss);
    printf("    bc_silu  (B_c/C_c convch+silu, per-tok)   = %7.1fs | %.3fs\n",T_ph_bcsilu,T_ph_bcsilu/dn);
    printf("    shprep   (blockexp x2 + dt bcast, per-sh) = %7.1fs | %.3fs\n",T_ph_shprep,T_ph_shprep/dn);
    printf("    readout  (state*C + reduce + D, per-sh)   = %7.1fs | %.3fs\n",T_ph_readout,T_ph_readout/dn);
    printf("    gather   (ym mask+BG+gather, per-sh)      = %7.1fs | %.3fs\n",T_ph_gather,T_ph_gather/dn);
    printf("    gnorm    (gated RMSNorm rinv, per-tok)    = %7.1fs | %.3fs\n",T_ph_gnorm,T_ph_gnorm/dn);
    printf("    [timed sum=%.1fs | warm mult total T_mul=%.1fs | boot total T_boot=%.1fs(%d)] ===\n",s,T_mul,T_boot,n_boot);
  }
  if(USECACHE&&NREP>1&&rep==0){cold_wall=wall;cold_enc=T_enc;have_cold=true;}
  else if(USECACHE&&NREP>1&&have_cold){double sp=(wall>0)?cold_wall/wall:0; long pmtot=0;for(auto&v:PMC_L)pmtot+=v.size();long cvtot=0;for(auto&sv:CONV_PTS_C)for(auto&v:sv)cvtot+=v.size();
    printf("=== AMORTIZE [forward %d, encode-once across forwards]: WARM wall=%.1fs (encode=%.1fs, n=%ld) vs COLD wall=%.1fs (encode=%.1fs) -> SPEEDUP %.2fx | cached plaintexts: pmul=%ld conv=%ld (host-resident, GPU-streamed) ===\n",rep,wall,T_enc,C_enc,cold_wall,cold_enc,sp,pmtot,cvtot);}
  }
  return 0;
}
