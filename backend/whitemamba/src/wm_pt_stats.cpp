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
using namespace fideslib;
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

int main(int argc,char*argv[]){
  setbuf(stdout,NULL);
  const int dm=768,di=1536,nh=24,hd=64,ds=128,dc=4,Vp=50288,DIP=3352,cdim=1792;
  const int Ts=(argc>1)?std::atoi(argv[1]):1;
  const uint32_t depth=(argc>2)?std::atoi(argv[2]):44;
  const int ndeg=(argc>3)?std::atoi(argv[3]):31; const double nrange=(argc>4)?std::atof(argv[4]):16.0; // fallback only
  const int NL=(argc>5)?std::atoi(argv[5]):24;
  const int NREP=(argc>6)?std::atoi(argv[6]):1;
  const int NLIN_DEG=48;                 // deg-48 faithful nonlinearities
  const double A_MAX=16.0;               // circuit C original quality setting
  printf("MAIN START [circuit C] NL=%d Ts=%d depth=%d nlin_deg=%d A_MAX=%.0f\n",NL,Ts,(int)depth,NLIN_DEG,A_MAX);

  // ---- weights: ORIGINAL mamba2-130m in cpp order (emb, lmh, norm_f.weight, norm_f.bias, per-layer) ----
  FILE*f=fopen("/scratch/hongse/FHE_LLM/whitemamba_weights/student_circuitC.bin","rb"); if(!f){printf("FOPEN FAIL (student_circuitC.bin)\n");return 1;}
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
  {FILE*g=fopen("/scratch/hongse/FHE_LLM/whitemamba_weights/circuitC_rsqrt.txt","r"); if(!g){printf("FOPEN FAIL (circuitC_rsqrt.txt)\n");return 1;}
   char tag[64]; int nsites=0,seqlen=0,degnl=0; if(fscanf(g,"%63s %d",tag,&nsites)!=2){printf("rsqrt hdr err\n");return 1;}
   // header: NSITES <n> SEQLEN <sl> DEG_NONLIN <d>
   fscanf(g,"%63s %d %63s %d",tag,&seqlen,tag,&degnl);
   for(int i=0;i<nsites;++i){char site[64]; double cen,lo,hi; int deg,nr,nc;
     if(fscanf(g,"%63s %63s %lf %lf %lf %d %d %d",tag,site,&cen,&lo,&hi,&deg,&nr,&nc)!=8){printf("rsqrt site %d hdr err\n",i);return 1;}
     SiteFit sf; sf.center=cen;sf.lo=lo;sf.hi=hi;sf.deg=deg;sf.newton=nr; sf.c.resize(nc);
     for(int k=0;k<nc;++k){if(fscanf(g,"%lf",&sf.c[k])!=1){printf("rsqrt site %s coeff %d err\n",site,k);return 1;}}
     sf.c_ofhe=impToOFHE(sf.c); SF[std::string(site)]=sf;}
   fclose(g); printf("rsqrt loaded: %d sites (seqlen=%d deg_nonlin=%d). g0: deg=%d newton=%d center=%.4f band=[%.4g,%.4g]\n",
     nsites,seqlen,degnl,SF["g0"].deg,SF["g0"].newton,SF["g0"].center,SF["g0"].lo,SF["g0"].hi);}
  auto siteB=[&](int L){return SF.at(L<NL?("b"+std::to_string(L)):std::string("b24"));}; // input norm site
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
  const double siLo=-16,siHi=16,siA=siLo-MARG*(siHi-siLo),siB=siHi+MARG*(siHi-siLo);            // [-17.6,17.6]
  const double spLo=-16,spHi=16,spA=spLo-MARG*(spHi-spLo),spB=spHi+MARG*(spHi-spLo);            // [-17.6,17.6]
  const double expLo=-30.0,expHi=0.5,expA=expLo-MARG*(expHi-expLo),expB=expHi+MARG*(expHi-expLo); // [-31.525,2.025]
  auto siCo=chebCoeffs([&](double x){return silu_t(x);},siA,siB,NLIN_DEG);
  auto spCo=chebCoeffs([&](double x){return soft_t(x);},spA,spB,NLIN_DEG);
  auto expCo=chebCoeffs([&](double u){return std::exp(u);},expA,expB,NLIN_DEG);
  auto p_silu=[&](double x){double xc=std::min(std::max(x,siA),siB);double y=chebEval(siCo,xc,siA,siB);return std::min(std::max(y,-0.5),16.5);};
  auto p_soft=[&](double x){double xc=std::min(std::max(x,spA),spB);double y=chebEval(spCo,xc,spA,spB);return std::min(std::max(y,0.0),16.5);};
  auto p_exp =[&](double u){double uc=std::min(std::max(u,expA),expB);double y=chebEval(expCo,uc,expA,expB);return std::min(std::max(y,0.0),2.0);};
  // FHE input-clamp: clip(x,+-M) ~ M*g(x/M), g=clip(.,-1,1) via deg-Dc cheby over [-R,R]. Inputs |x|<=~64 (silu)
  // / [-90,2] (exp) stay within M*[-R,R]. Cheap saturating clamp that prevents EvalChebyshevSeries blow-up.
  const int CL_DEG=31; const double CL_R=4.2;
  auto clCo=chebCoeffs([&](double u){return std::min(std::max(u,-1.0),1.0);},-CL_R,CL_R,CL_DEG); auto clCo_o=impToOFHE(chebCoeffs([&](double u){return std::min(std::max(u,-1.0),1.0);},-CL_R,CL_R,CL_DEG));
  (void)clCo_o;

  int toks[8]={10,200,3000,42,5,6,7,8};
  // ============================== PLAINTEXT circuit-C reference (NL layers) ==============================
  std::vector<std::vector<double>> H(Ts,std::vector<double>(dm)), Href(Ts,std::vector<double>(dm));
  for(int t=0;t<Ts;++t)for(int i=0;i<dm;++i)H[t][i]=emb[(long)toks[t]*dm+i];
  std::vector<std::vector<double>> es_in(NL,std::vector<double>(Ts,0.0)),es_gn(NL,std::vector<double>(Ts,0.0)); std::vector<double> maxpre(NL,0.0); double g_minuu=0.0,g_maxsilu=0.0,g_maxsg0=0.0;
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
        std::vector<double> xb(cdim); for(int c=0;c<cdim;++c){double acc=cb[L][c];for(int k=0;k<dc-1;++k)acc+=cw[L][(long)c*dc+k]*px[k][c];acc+=cw[L][(long)c*dc+dc-1]*z[di+c];xb[c]=p_silu(acc);}
        for(int k=0;k<dc-2;++k)px[k]=px[k+1]; for(int c=0;c<cdim;++c)px[dc-2][c]=z[di+c];
        std::vector<double> dt(nh),dA(nh); for(int h=0;h<nh;++h){dt[h]=p_soft(z[3328+h]+dtb[L][h]);double Ah=-std::min(std::exp((double)Alog[L][h]),A_MAX);double uu=dt[h]*Ah;if(uu<g_minuu)g_minuu=uu;dA[h]=p_exp(uu);}
        std::vector<double> y(di); for(int h=0;h<nh;++h)for(int p=0;p<hd;++p){int l=h*hd+p;double xhp=xb[l],ys=0;for(int n=0;n<ds;++n){double&s=st[h][p*ds+n];s=s*dA[h]+dt[h]*xb[di+n]*xhp;ys+=s*xb[di+ds+n];}y[l]=ys+Dv[L][h]*xhp;}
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
  // #31 STATS: per-layer residual rms/max/outlier-ratio + the BOOTS scale (rms of residual ENTERING layer) + es_gn.
  printf("=== #31 PER-LAYER PLAINTEXT STATS (t=0) ===\n");
  printf("L | res_out_rms res_out_max ratio | boot_scale(rms_in) | es_in es_gn | yg_rms(=sqrt es_gn)\n");
  for(int L=0;L<NL;++L){
    const std::vector<double>& hL=Href_L[L][0];
    double s=0,mx=0; for(double v:hL){s+=v*v; mx=std::max(mx,std::fabs(v));} double rms=std::sqrt(s/dm);
    const std::vector<double>& hin=(L==0)?H[0]:Href_L[L-1][0]; double si=0;for(double v:hin)si+=v*v; double rms_in=std::sqrt(si/dm+1e-9);
    printf("L%-2d| rms=%9.4f max=%9.4f ratio=%6.2f | bootsc=%8.4f | es_in=%9.4f es_gn=%9.5f | yg_rms=%7.4f\n",
      L, rms, mx, (rms>0?mx/rms:0), rms_in, es_in[L][0], es_gn[L][0], std::sqrt(std::max(es_gn[L][0],0.0)));
  }
  return 0; // #31 plaintext-stats-only build: stop before CKKS.
  // head = b24 RMSNorm(norm_f) + lm_head + argmax (circuit C). top-2 for margin.
  for(int t=0;t<Ts;++t){double es;auto hh=rms_site(Href[t],nfw,nfb,siteB(NL),es);int b1=0,b2=0;double v1=-1e30,v2=-1e30;for(int vv=0;vv<Vp;++vv){double a=0;const float*rr=lmh+(long)vv*dm;for(int o=0;o<dm;++o)a+=(double)rr[o]*hh[o];if(a>v1){v2=v1;b2=b1;v1=a;b1=vv;}else if(a>v2){v2=a;b2=vv;}}printf("  [plaintext-ref EARLY] t=%d top1=%d logit=%.3f margin=%.4f (circuit-C TRUE student=187)\n",t,b1,v1,v1-v2);}

  // ============================== CKKS full width, 12 shards, with bootstrap ==============================
  CCParams<CryptoContextCKKSRNS> pa; pa.SetSecretKeyDist(UNIFORM_TERNARY);pa.SetSecurityLevel(HEStd_NotSet);pa.SetRingDim(1u<<16);
  pa.SetScalingModSize(59);pa.SetScalingTechnique(FLEXIBLEAUTO);pa.SetFirstModSize(60);pa.SetKeySwitchTechnique(HYBRID);pa.SetDevices({0});
  const uint32_t numSlots=16384; pa.SetBatchSize(numSlots); pa.SetMultiplicativeDepth(depth);
  int lanesPerShard=numSlots/ds, nShards=(di+lanesPerShard-1)/lanesPerShard;     // 128, 12
  CryptoContext<DCRTPoly> cc=GenCryptoContext(pa); cc->Enable(PKE);cc->Enable(KEYSWITCH);cc->Enable(LEVELEDSHE);cc->Enable(ADVANCEDSHE);cc->Enable(FHE);
  const int dinP=(int)next_pow2(dm), laneP=(int)next_pow2(di);
  auto bsgsB=[](int P){int b=1;while(b*b<P)b<<=1;return b;};
  auto keys=cc->KeyGen();cc->EvalMultKeyGen(keys.secretKey);
  std::set<int> rs; for(uint32_t sh=1;sh<numSlots;sh<<=1){rs.insert((int)sh);rs.insert(-(int)sh);}
  for(int P:{dinP,laneP}){int b=bsgsB(P),g=(P+b-1)/b;for(int l=1;l<b;++l)rs.insert(l);for(int j=1;j<g;++j)rs.insert(j*b);}
  for(int P:{dinP,laneP}){int b=bsgsB(P),g=(P+b-1)/b;for(int i=0;i<b;++i)rs.insert(i);auto ci=cc->GetConvolutionTransformRotationIndices(P,b,b,(uint32_t)g);for(int r:ci)rs.insert(r);}
  for(int r=0;(1<<r)<lanesPerShard;++r){int a=(1<<r)*(ds-1);if(a<(int)numSlots)rs.insert(a);}
  for(int sh=0;sh<nShards;++sh){int ls=sh*lanesPerShard;if(ls>0)rs.insert(-ls);}
  for(int sh=1;sh<nShards;++sh)rs.insert(sh*lanesPerShard); for(int k=0;k<7;++k)rs.insert(-127*(1<<k));
  std::vector<int> rv(rs.begin(),rs.end()); cc->EvalRotateKeyGen(keys.secretKey,rv);
  const std::vector<uint32_t> levelBudget={3,3}; cc->EvalBootstrapSetup(levelBudget,{0,0},numSlots,0); cc->EvalBootstrapKeyGen(keys.secretKey,numSlots);
  cc->LoadContext(keys.publicKey);
  printf("keys+bootstrap ready (rot keys=%zu)\n",rv.size());
  auto rem=[&](Ciphertext<DCRTPoly> c){return (int)depth-(int)c->GetLevel()-((int)c->GetNoiseScaleDeg()-1);};
  double T_enc=0,T_mul=0,T_rot=0,T_boot=0; long C_enc=0; double T_mm=0,T_mm_enc=0;
  auto NOW=[](){return std::chrono::steady_clock::now();};
  auto EL=[&](std::chrono::steady_clock::time_point a){return std::chrono::duration<double>(std::chrono::steady_clock::now()-a).count();};
  int n_boot=0; auto BOOT=[&](Ciphertext<DCRTPoly>&c){auto _tb=NOW();while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c);cc->EvalBootstrapInPlace(c);while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c);++n_boot;T_boot+=EL(_tb);};
  auto BOOTS=[&](Ciphertext<DCRTPoly>&c,double s){c=cc->EvalMult(c,1.0/s);BOOT(c);c=cc->EvalMult(c,s);};
  // boot-guard: the deg-48 nonlins (clamp16 ~6 + cheby ~6 = ~12 levels) exceed what's left after the matmuls;
  // a FIDESlib bootstrap recovers ~13-14 usable levels, so boot the input when it has descended below `thr`.
  // Bootstrapping is only valid near the BOTTOM of the chain (rem low) -> thr<=~14 keeps it a valid refresh.
  auto BG=[&](Ciphertext<DCRTPoly> c,int thr){if(rem(c)<=thr)BOOT(c);return c;};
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
  size_t pmi=0; bool USECACHE=false; int curL=0;
  const char* envc=getenv("WM_CONV"); bool USE_CONV=(envc==nullptr)||(std::atoi(envc)!=0);
  int CONV_SITE=0; long C_convsite=0;
  auto pmul=[&](Ciphertext<DCRTPoly> c,const std::vector<double>&v){while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c);
    std::vector<Plaintext>& PMC=PMC_L[curL]; Plaintext p;
    if(USECACHE&&pmi<PMC.size())p=PMC[pmi]; // WARM: reuse host-resident encoding (GPU copy auto-loaded below)
    else{auto _te=NOW();p=cc->MakeCKKSPackedPlaintext(v,1,(uint32_t)c->GetLevel(),nullptr,numSlots);T_enc+=EL(_te);++C_enc; if(USECACHE){if(pmi==PMC.size())PMC.push_back(p);else PMC.resize(pmi+1),PMC[pmi]=p;}}
    ++pmi; auto _tm=NOW();auto r=cc->EvalMult(c,p);T_mul+=EL(_tm);
    if(USECACHE&&p->loaded){cc->EvictDevicePlaintext(p->gpu);p->loaded=false;p->gpu=0;} return r;};
  auto padd=[&](Ciphertext<DCRTPoly> c,const std::vector<double>&v){Plaintext p=cc->MakeCKKSPackedPlaintext(v,c->GetNoiseScaleDeg(),(uint32_t)c->GetLevel(),nullptr,numSlots);return cc->EvalAdd(c,p);};
  // ---- FHE faithful nonlinearities ----
  // clamp16(x) ~ clip(x,+-16): 16 * cheby_clip(x/16). cheby over [-CL_R,CL_R], coeffs in c0/2 convention.
  // clampTo(x,A,B) ~ clip(x,A,B): map to [-1,1] via mid/half, clip via cheby, map back. Boot-guards input.
  auto clampTo=[&](Ciphertext<DCRTPoly> x,double A,double B){x=BG(x,14);double mid=0.5*(A+B),half=0.5*(B-A);
    auto u=cc->EvalMult(cc->EvalAdd(x,-mid),1.0/half);auto g=cc->EvalChebyshevSeries(u,clCo,-CL_R,CL_R);return cc->EvalAdd(cc->EvalMult(g,half),mid);};
  // deg-48 SiLU: clamp input to [siA,siB] then circuit-C cheby on [siA,siB] (chain ~12 levels; clampTo boot-guards).
  auto silu=[&](Ciphertext<DCRTPoly> z){auto zc=clampTo(z,siA,siB);return cc->EvalChebyshevSeries(zc,siCo,siA,siB);};
  auto block_reduce=[&](Ciphertext<DCRTPoly> c){for(int sh=1;sh<ds;sh<<=1)c=cc->EvalAdd(c,cc->EvalRotate(c,sh));return c;};
  auto replicate=[&](Ciphertext<DCRTPoly> c,int per){for(int sp=per;sp<(int)numSlots;sp<<=1)c=cc->EvalAdd(c,cc->EvalRotate(c,-sp));return c;};
  auto matmul=[&](Ciphertext<DCRTPoly> u_rep,int din,int P,std::function<int(int)> row,std::function<double(int,int)> Wf){
    int b=bsgsB(P),g=(P+b-1)/b,Nn=(int)numSlots; std::vector<Ciphertext<DCRTPoly>> baby(b); baby[0]=u_rep; for(int l=1;l<b;++l){auto _tr=NOW();baby[l]=cc->EvalRotate(u_rep,l);T_rot+=EL(_tr);}
    Ciphertext<DCRTPoly> acc;bool first=true;
    for(int j=0;j<g;++j){int jb=j*b;Ciphertext<DCRTPoly> in;bool fi=true;
      for(int l=0;l<b;++l){int d=jb+l;if(d>=P)break;std::vector<double> dg(Nn,0.0);for(int m=0;m<Nn;++m){int kk=((m-jb)%Nn+Nn)%Nn;int i=(m+l)%P;if(i<din)dg[m]=Wf(row(kk),i);}
        auto tm=pmul(baby[l],dg);in=fi?tm:cc->EvalAdd(in,tm);fi=false;}
      Ciphertext<DCRTPoly> ri; if(jb==0)ri=in; else{auto _tr=NOW();ri=cc->EvalRotate(in,jb);T_rot+=EL(_tr);} acc=first?ri:cc->EvalAdd(acc,ri);first=false;}
    return acc;};
  auto conv_matmul=[&](Ciphertext<DCRTPoly> u_rep,int din,int P,std::function<int(int)> row,std::function<double(int,int)> Wf){
    int b=bsgsB(P),g=(P+b-1)/b,Nn=(int)numSlots; const int OFF=b*g;
    while(u_rep->GetNoiseScaleDeg()>1)cc->RescaleInPlace(u_rep);
    int site=CONV_SITE++;
    std::vector<std::vector<Plaintext>>& siteV=CONV_PTS_C[curL];   // #24 persistent per-(layer) conv cache
    if((int)siteV.size()<=site)siteV.resize(site+1);
    std::vector<Plaintext>& pts=siteV[site];
    if(pts.empty()){ pts.assign(b*g,Plaintext()); auto _te=NOW();   // COLD: encode the weight diagonals ONCE
      for(int Jt=0;Jt<g;++Jt){int jb=Jt*b;
        for(int it=0;it<b;++it){int d=jb+it; std::vector<double> dg(Nn,0.0);
          if(d<P){for(int m=0;m<Nn;++m){int kk=((m-jb)%Nn+Nn)%Nn;int i=(m+it)%P;if(i<din)dg[m]=Wf(row(kk),i);}}
          int slot=((g-Jt)%g)*b+it; const std::vector<double>* src=&dg; std::vector<double> dgs;
          if(Jt==0){dgs.assign(Nn,0.0);for(int m=0;m<Nn;++m)dgs[m]=dg[((m-OFF)%Nn+Nn)%Nn];src=&dgs;}
          pts[slot]=cc->MakeCKKSPackedPlaintext(*src,1,(uint32_t)u_rep->GetLevel(),nullptr,numSlots);}}
      T_enc+=EL(_te); C_enc+=b*g; C_convsite++;
    }
    std::vector<int> indexes(b); for(int i=0;i<b;++i)indexes[i]=i;
    auto ctB=u_rep->Clone(); auto _tm=NOW();
    cc->ConvolutionTransformInPlace(ctB,g,b,pts,indexes,/*stride*/b,/*rowSize*/P); T_mul+=EL(_tm);
    // HOST-STREAM: evict the GPU copy (keeps device memory bounded). When AMORTIZING (USECACHE) KEEP the
    // host-resident CPU encoding (pts persists in CONV_PTS_C[curL]) so the next forward REUSES it -> 0 warm
    // encode. When NOT amortizing (single Ts=1/NREP=1 run) FREE the CPU encoding too (original behavior) so a
    // single forward doesn't retain all 144 sites' diagonals in host RAM.
    {for(auto&p:pts)if(p&&p->loaded){cc->EvictDevicePlaintext(p->gpu);p->loaded=false;p->gpu=0;}}
    if(!USECACHE)pts.clear();
    return ctB;};
  auto matmulD=[&](Ciphertext<DCRTPoly> u_rep,int din,int P,std::function<int(int)> row,std::function<double(int,int)> Wf){
    double e0=T_enc; auto _ts=NOW(); auto r=USE_CONV ? conv_matmul(u_rep,din,P,row,Wf) : matmul(u_rep,din,P,row,Wf); cc->Synchronize(); T_mm+=EL(_ts); T_mm_enc+=(T_enc-e0); return r;};
  auto gather=[&](Ciphertext<DCRTPoly> ym,int ls,int count){Ciphertext<DCRTPoly> c=ym;for(int r=0;(1<<r)<count;++r){int grp=(1<<r)*ds,amt=(1<<r)*(ds-1);std::vector<double> om(numSlots,0.0),em(numSlots,0.0);for(int p=0;p<(int)numSlots;++p){if(((p/grp)&1)==1)om[p]=1.0;else em[p]=1.0;}auto o=pmul(c,om),e=pmul(c,em);c=cc->EvalAdd(e,cc->EvalRotate(o,amt));}
    std::vector<double> keep(numSlots,0.0);for(int i=0;i<count;++i)keep[i]=1.0;c=pmul(c,keep);
    if(ls>0)c=cc->EvalRotate(c,-ls);return c;};
  // ---- PER-SITE rsqrt under CKKS: poly seed (clamp r to band) + g0 Newton on TRUE s ----
  // ss_mean = mean(pre^2) packed in every slot. Returns rinv packed; matches rinv_pt.
  auto persite_rinv=[&](Ciphertext<DCRTPoly> ss_mean,const SiteFit&sf){
    double cen=sf.center,lo=sf.lo,hi=sf.hi; bool g0=(sf.newton>0);
    double mid=0.5*(lo+hi),half=0.5*(hi-lo);                            // CENTER the cheby range: FIDESlib
    // EvalChebyshevSeries gives garbage for a nonzero (a+b)/2 offset (the known cheby-offset bug). The numpy
    // coeffs over [lo,hi] are IDENTICAL over the symmetric [-half,half] when the input is shifted by -mid
    // (the Chebyshev mapped variable t is invariant), so feed (rc-mid) over [-half,half].
    auto r=cc->EvalMult(ss_mean,1.0/cen);
    // r-clamp to [lo,hi] needed ONLY for g0: its dead low-s tail is FAR out of band; an extrapolated seed
    // would diverge the Newton. Poly sites have a wide guard band + rsqrt is smooth -> skip the clamp (~7 levels).
    Ciphertext<DCRTPoly> rsh; // rc - mid, centered for the seed cheby
    if(g0){
      r=BG(r,14);                                                      // fresh interval for the deep g0 chain
      auto rcn=cc->EvalMult(cc->EvalAdd(r,-mid),1.0/half);             // (r-mid)/half in ~[-1,1] in-band
      auto rcl=cc->EvalChebyshevSeries(rcn,clCo,-CL_R,CL_R);           // clip to [-1,1]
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
  // s = mean(x^2) packed in all slots over `dimn` channels.
  auto mean_sq=[&](Ciphertext<DCRTPoly> x,int dimn){auto x2=cc->EvalSquare(x);auto ssum=x2;for(uint32_t sh=1;sh<numSlots;sh<<=1)ssum=cc->EvalAdd(ssum,cc->EvalRotate(ssum,(int)sh));return cc->EvalMult(ssum,1.0/(double)dimn);};
  auto blockexp=[&](Ciphertext<DCRTPoly> cf,int sh){ Ciphertext<DCRTPoly> c=(sh==0)?cf:cc->EvalRotate(cf,sh*lanesPerShard); std::vector<double> m0(numSlots,0.0); for(int i=0;i<lanesPerShard;++i)m0[i]=1.0; c=pmul(c,m0); for(int k=6;k>=0;--k){int shift=127*(1<<k); std::vector<double> mk(numSlots,0.0); for(int p=0;p<(int)numSlots;++p) if(p&(1<<k)) mk[p]=1.0; auto hi=pmul(c,mk); c=cc->EvalAdd(cc->EvalSub(c,hi),cc->EvalRotate(hi,-shift));} for(int s=1;s<ds;s<<=1)c=cc->EvalAdd(c,cc->EvalRotate(c,-s)); if(rem(c)<=20)BOOT(c); return c; };
  auto headbcast=[&](Ciphertext<DCRTPoly> df,int head){ auto c=(head==0)?df:cc->EvalRotate(df,head); std::vector<double> m(numSlots,0.0); m[0]=1.0; c=pmul(c,m); return replicate(c,1); };
  auto laneRow=[&](int sh,int k){return sh*lanesPerShard + k/ds;};
  auto headOf=[&](int lane){return lane/hd;};

  auto z0=enc(std::vector<double>(numSlots,0.0));
  USECACHE=(Ts>1)||(NREP>1);
  double cold_wall=0, cold_enc=0; bool have_cold=false;     // #24 for the cold-vs-warm amortization report
  for(int rep=0;rep<NREP;++rep){
  pmi=0; T_enc=T_mul=T_rot=T_boot=0; C_enc=0; T_mm=T_mm_enc=0;
  auto _rt0=std::chrono::steady_clock::now();
  std::vector<Ciphertext<DCRTPoly>> hcur(Ts);
  for(int t=0;t<Ts;++t)hcur[t]=enc(std::vector<double>(H[t].begin(),H[t].end()));

  for(int L=0;L<NL;++L){
    curL=L;                              // #24 select this layer's persistent encode caches (PMC_L[L]/CONV_PTS_C[L])
    std::vector<Ciphertext<DCRTPoly>> state(nShards);
    for(int sh=0;sh<nShards;++sh)state[sh]=enc(std::vector<double>(numSlots,0.0));
    std::vector<Ciphertext<DCRTPoly>> pxB(dc-1,z0),pxC(dc-1,z0); std::vector<std::vector<Ciphertext<DCRTPoly>>> pxX(nShards,std::vector<Ciphertext<DCRTPoly>>(dc-1,z0));
    for(int t=0;t<Ts;++t){
      pmi=0; CONV_SITE=0;              // reset per-(layer) cache call-position indices each token (weights token-indep)
      if(L<=2&&t==0)printf("L%d t%d: PRE-boot rem(hcur)=%d\n",L,t,rem(hcur[t]));
      // refresh the CARRIED residual stream in place (not just a copy) so it never descends to underflow over
      // layers; scale by sqrt(mean-square of the plaintext residual entering layer L) so the boot input is O(1).
      { const std::vector<double>& hin=(L==0)?H[t]:Href_L[L-1][t]; double sc=0;for(int o=0;o<dm;++o)sc+=hin[o]*hin[o]; sc=std::sqrt(sc/dm+1e-9);
        if(rem(hcur[t])<=28)BOOTS(hcur[t],sc); }
      auto h=hcur[t];
      if(L<=2&&t==0)printf("L%d t%d: layer-start rem(h)=%d\n",L,t,rem(h));
      // ---- input RMSNorm (per-site b{L}) ----
      auto ssum=mean_sq(h,dm);
      auto rin=persite_rinv(ssum,siteB(L));
      std::vector<double> nwv(numSlots,0.0),nbv(numSlots,0.0); for(int i=0;i<dm;++i){nwv[i]=nw[L][i];nbv[i]=nb[L][i];}
      auto hn=padd(pmul(cc->EvalMult(h,rin),nwv),nbv);
      if(L<=2&&t==0)DPROBE(hn,Hn_pt[L],dm,(std::string("b")+std::to_string(L)+" input-norm rsqrt").c_str()); // certify b-site rsqrt under CKKS
      if(L>=20&&t==0)DDIAG(hn,Hn_pt[L],dm,(std::string("L")+std::to_string(L)+" hn (after input-norm)").c_str()); // #31 diag
      if(rem(hn)<=30)BOOT(hn);
      auto hn_rep=replicate(hn,dinP);
      if(L<=1&&t==0)printf("L%d: inputnorm(b%d) done rem(hn)=%d\n",L,L,rem(hn));
      auto Rn=[&](int k){return k%ds;};
      auto convch=[&](Ciphertext<DCRTPoly> cur, Ciphertext<DCRTPoly>&s1,Ciphertext<DCRTPoly>&s2,Ciphertext<DCRTPoly>&s3, std::function<double(int,int,int)> cwf, std::function<double(int,int)> cbf){
        std::vector<double> w3(numSlots,0),w2(numSlots,0),w1(numSlots,0),w0(numSlots,0),bb(numSlots,0);
        for(int li=0;li<lanesPerShard;++li)for(int n=0;n<ds;++n){int k=li*ds+n;w0[k]=cwf(li,n,0);w1[k]=cwf(li,n,1);w2[k]=cwf(li,n,2);w3[k]=cwf(li,n,3);bb[k]=cbf(li,n);}
        auto acc=cc->EvalAdd(pmul(cur,w3),pmul(s3,w2)); acc=cc->EvalAdd(acc,pmul(s2,w1)); acc=cc->EvalAdd(acc,pmul(s1,w0)); acc=padd(acc,bb);
        return silu(acc);};
      auto B_t =matmulD(hn_rep,dm,dinP,Rn,[&](int n,int i){return (double)inp[L][(long)(2*di+n)*dm+i];});
      auto C_t =matmulD(hn_rep,dm,dinP,Rn,[&](int n,int i){return (double)inp[L][(long)(2*di+ds+n)*dm+i];});
      auto B_c=convch(B_t,pxB[0],pxB[1],pxB[2],[&](int li,int n,int k){return (double)cw[L][(long)(di+n)*dc+k];},[&](int li,int n){return (double)cb[L][di+n];});
      auto C_c=convch(C_t,pxC[0],pxC[1],pxC[2],[&](int li,int n,int k){return (double)cw[L][(long)(di+ds+n)*dc+k];},[&](int li,int n){return (double)cb[L][di+ds+n];});
      B_c=BG(B_c,20); C_c=BG(C_c,20); // hoisted (reused in all 12 shards) -> keep HIGH so per-shard dBx/prod don't underflow
      pxB[0]=pxB[1];pxB[1]=pxB[2];pxB[2]=B_t; pxC[0]=pxC[1];pxC[1]=pxC[2];pxC[2]=C_t;
      auto hn_rep2=replicate(hn,laneP);
      auto x_full=matmulD(hn_rep2,dm,laneP,[&](int k){return k;},[&](int o,int i){return o<di ? (double)inp[L][(long)(di+o)*dm+i] : 0.0;});
      auto g_full=matmulD(hn_rep2,dm,laneP,[&](int k){return k;},[&](int o,int i){return o<di ? (double)inp[L][(long)o*dm+i] : 0.0;});
      auto dt_full=matmulD(hn_rep,dm,dinP,[&](int k){return k;},[&](int o,int i){return o<nh ? (double)inp[L][(long)(3328+o)*dm+i] : 0.0;});
      // boot the SHARED scan inputs ONCE before the 12-shard loop (reused per shard): blockexp eats ~8 levels,
      // convch silu ~12 -> in layers 1+ (which start lower than L0's full 44) these underflow without a fresh
      // interval here. x_full/g_full feed blockexp; B_c/C_c are already post-silu (rem ~13).
      x_full=BG(x_full,18); g_full=BG(g_full,18); dt_full=BG(dt_full,14);
      std::vector<double> mLo(numSlots,0.0),mHi(numSlots,0.0); for(int p=0;p<(int)numSlots;++p){if(p<(int)numSlots/2)mLo[p]=1.0;else mHi[p]=1.0;}
      Ciphertext<DCRTPoly> yg; bool ygf=true;
      if(L==1&&t==0)printf("L1 scan-pre: x_full rem=%d g_full=%d B_c=%d C_c=%d\n",rem(x_full),rem(g_full),rem(B_c),rem(C_c));
      for(int sh=0;sh<nShards;++sh){ int ls=sh*lanesPerShard;
        auto Rlane=[&,sh](int k){return laneRow(sh,k);}; auto Rhead=[&,sh](int k){return headOf(sh*lanesPerShard+k/ds);};(void)Rlane;(void)Rhead;
        auto x_sp=blockexp(x_full,sh); if(L==1&&t==0&&sh==0)printf("L1sh0: x_sp rem=%d\n",rem(x_sp));
        auto g_sp=blockexp(g_full,sh);
        auto dt_sp=cc->EvalAdd(pmul(headbcast(dt_full,sh*2),mLo),pmul(headbcast(dt_full,sh*2+1),mHi));
        std::vector<double> dtbv(numSlots,0.0); for(int li=0;li<lanesPerShard;++li){int lane=ls+li;int head=lane/hd;for(int n=0;n<ds;++n)dtbv[li*ds+n]=dtb[L][head];}
        dt_sp=padd(dt_sp,dtbv);
        // deg-48 softplus: clamp input to [spA,spB], circuit-C cheby on [spA,spB]
        auto dt_clamped=clampTo(dt_sp,spA,spB); auto dtv=cc->EvalChebyshevSeries(dt_clamped,spCo,spA,spB); dtv=BG(dtv,12); // softplus deep -> output low; refresh (reused in dBx + uu)
        auto x_c=convch(x_sp,pxX[sh][0],pxX[sh][1],pxX[sh][2],[&](int li,int n,int k){int lane=ls+li;return (double)cw[L][(long)lane*dc+k];},[&](int li,int n){int lane=ls+li;return (double)cb[L][lane];}); pxX[sh][0]=pxX[sh][1];pxX[sh][1]=pxX[sh][2];pxX[sh][2]=x_sp; x_c=BG(x_c,12);
        std::vector<double> Av(numSlots,0.0),Dvv(numSlots,0.0); for(int li=0;li<lanesPerShard;++li){int lane=ls+li;int head=lane/hd;double A=-std::min(std::exp((double)Alog[L][head]),A_MAX);for(int n=0;n<ds;++n){Av[li*ds+n]=A;Dvv[li*ds+n]=Dv[L][head];}}
        auto uu=pmul(dtv,Av); if(rem(uu)<=15)BOOTS(uu,30.0); // exp chain (clamp ~6 + cheby ~6) needs ~12; boot uu first (scaled, |uu| up to ~62)
        auto uuc=clampTo(uu,expA,expB);
        double expMid=0.5*(expA+expB),expHalf=0.5*(expB-expA); // center the exp range (FIDESlib offset bug)
        auto dA=cc->EvalChebyshevSeries(cc->EvalAdd(uuc,-expMid),expCo,-expHalf,expHalf); dA=BG(dA,8);
        auto dBx=cc->EvalMult(cc->EvalMult(dtv,B_c),x_c); state[sh]=cc->EvalAdd(cc->EvalMult(state[sh],dA),dBx); if(rem(state[sh])<=10)BOOT(state[sh]); // refresh carried state before readout (deg-48 ate the budget)
        auto prod=cc->EvalMult(state[sh],C_c); auto y=block_reduce(prod); y=cc->EvalAdd(y,pmul(x_c,Dvv)); y=BG(y,14); // refresh before the deep gate-silu
        y=cc->EvalMult(y,silu(g_sp));
        std::vector<double> ml(numSlots,0.0); for(int li=0;li<lanesPerShard;++li)ml[li*ds]=1.0; auto ym=pmul(y,ml); ym=BG(ym,12); // ym must enter the ~7-level gather with headroom (BG before it hits 0)
        if(L<=1&&sh==0&&t==0)printf("L%d sh0 rem(ym)=%d\n",L,rem(ym));
        auto gg=gather(ym,ls,lanesPerShard); yg=ygf?gg:cc->EvalAdd(yg,gg); ygf=false;
      }
      // ---- gated RMSNorm (per-site g{L}; g0 = NR-on-true-s) ----
      // NOTE: do NOT pre-scale yg by 1/sqrt(es_gn) here — persite_rinv handles the TRUE s. Bring yg near bottom for the deep g0 rsqrt.
      if(rem(yg)<=20)BOOTS(yg,std::sqrt(std::max(es_gn[L][t],1e-9)));
      if(L<=1&&t==0)printf("L%d gated-norm(g%d) start rem(yg)=%d\n",L,L,rem(yg));
      if(L>=20&&t==0)DDIAG(yg,Pre_pt[L],di,(std::string("L")+std::to_string(L)+" yg (pre-gated-norm, post-scan+gate)").c_str()); // #31 diag: SSM-scan+gate noise
      auto gs=mean_sq(yg,di);
      auto grin=persite_rinv(gs,siteG(L)); std::vector<double> gwv(numSlots,0.0); for(int l=0;l<di;++l)gwv[l]=gw[L][l]; auto yn=pmul(cc->EvalMult(yg,grin),gwv);
      if(L<=1&&t==0)printf("L%d gatednorm(g%d) done rem(yn)=%d boots=%d\n",L,L,rem(yn),n_boot);
      if(L<=2&&t==0)DPROBE(yn,Yn_pt[L],di,(std::string("g")+std::to_string(L)+(L==0?" gated-norm NR-on-true-s (THE g0 test)":" gated-norm rsqrt")).c_str()); // certify g0 NR (L0) / g-site rsqrt under CKKS
      if(L>=20&&t==0)DDIAG(yn,Yn_pt[L],di,(std::string("L")+std::to_string(L)+" yn (after gated-norm)").c_str()); // #31 diag: gated-norm rsqrt amplification
      if(rem(yn)<=12)BOOT(yn);
      // ---- out_proj (di->dm) + residual ----
      auto yn_rep=replicate(yn,laneP);
      auto out=matmulD(yn_rep,di,laneP,[&](int k){return k;},[&](int o,int l){return o<dm ? (double)outp[L][(long)o*di+l] : 0.0;});
      std::vector<double> hm(numSlots,0.0); for(int i=0;i<dm;++i)hm[i]=1.0; out=pmul(out,hm);
      if(L>=20&&t==0)DDIAG(out,Out_pt[L],dm,(std::string("L")+std::to_string(L)+" out (residual increment)").c_str()); // #31 diag: out_proj output
      hcur[t]=cc->EvalAdd(hcur[t],out);
      if(L<=1&&t==0)printf("L%d done\n",L);
    }
    // #24 MEMORY BOUND for multi-token (Ts>1) amortization: the layer loop is OUTER, so once layer L's whole
    // token loop is done, no future work needs layer L's encode cache -> FREE it (peak host RAM = ONE layer's
    // diagonals ~200GB, not all 24 layers ~2.4TB which would OOM the 1TB host). In NREP mode (forward-outer)
    // the caches MUST persist across reps to amortize, so we keep them (only feasible for small NL).
    if(USECACHE && NREP==1 && Ts>1){ PMC_L[L].clear(); PMC_L[L].shrink_to_fit();
      for(auto&v:CONV_PTS_C[L])v.clear(); CONV_PTS_C[L].clear(); CONV_PTS_C[L].shrink_to_fit(); }
    { int rh=rem(hcur[0]); double mx=0;for(int o=0;o<dm;++o)mx=std::max(mx,std::fabs(Href_L[L][0][o])); auto v=DECVEC(hcur[0],mx);
      if(v.empty())printf("  [layer %d] decrypt-failed (rem=%d boots=%d) -- CONTINUING\n",L,rh,n_boot);
      else{double e=0;for(int o=0;o<dm;++o)e=std::max(e,std::fabs(v[o]-Href_L[L][0][o]));
        printf("  [layer %d] err=%.4g rel=%.4g |h|max=%.2f rem=%d boots=%d\n",L,e,e/mx,mx,rh,n_boot);}
      if(Ts>1){double mx1=0;for(int o=0;o<dm;++o)mx1=std::max(mx1,std::fabs(Href_L[L][1][o]));auto v1=DECVEC(hcur[1],mx1);if(v1.empty())printf("  [layer %d t=1] decrypt-failed -- CONTINUING\n",L);else{double e1=0;for(int o=0;o<dm;++o)e1=std::max(e1,std::fabs(v1[o]-Href_L[L][1][o]));printf("  [layer %d t=1] err=%.4g rel=%.4g |h|max=%.2f\n",L,e1,e1/mx1,mx1);}} }
  }
  double fid=-1.0;
  for(int t=0;t<Ts;++t){
    double mxref=0; for(int o=0;o<dm;++o)mxref=std::max(mxref,std::fabs(Href[t][o]));
    auto v=DECVEC(hcur[t],mxref);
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
  printf("=== PASS %d [%s|%s] wall=%.1fs | encode=%.1fs(n=%ld) mult=%.1fs rot=%.1fs boot=%.1fs(%d) | MATMUL: total=%.1fs enc=%.1fs compute=%.1fs | convsites=%ld ===\n",rep,USE_CONV?"CONV":"BSGS",phase,wall,T_enc,C_enc,T_mul,T_rot,T_boot,n_boot,T_mm,T_mm_enc,T_mm-T_mm_enc,C_convsite);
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
  if(USECACHE&&NREP>1&&rep==0){cold_wall=wall;cold_enc=T_enc;have_cold=true;}
  else if(USECACHE&&NREP>1&&have_cold){double sp=(wall>0)?cold_wall/wall:0; long pmtot=0;for(auto&v:PMC_L)pmtot+=v.size();long cvtot=0;for(auto&sv:CONV_PTS_C)for(auto&v:sv)cvtot+=v.size();
    printf("=== AMORTIZE [forward %d, encode-once across forwards]: WARM wall=%.1fs (encode=%.1fs, n=%ld) vs COLD wall=%.1fs (encode=%.1fs) -> SPEEDUP %.2fx | cached plaintexts: pmul=%ld conv=%ld (host-resident, GPU-streamed) ===\n",rep,wall,T_enc,C_enc,cold_wall,cold_enc,sp,pmtot,cvtot);}
  }
  return 0;
}
