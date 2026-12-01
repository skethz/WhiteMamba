// UNIT TEST: WhiteMamba BSGS matmul vs FIDESlib ConvolutionTransformInPlace.
// Isolates ONE projection (out_proj: di=1536 -> dm=768) on the SAME encrypted input
// + SAME plaintext weights, computed BOTH ways. Verifies max-abs-rel-err and times each.
// Build target: conv_unittest.  Run: CUDA_VISIBLE_DEVICES=1 ./build/conv_unittest
#include <fideslib.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <functional>
#include <random>
#include <set>
#include <vector>
using namespace fideslib;
static uint32_t next_pow2(uint32_t x){uint32_t p=1;while(p<x)p<<=1;return p;}

int main(int argc,char*argv[]){
  setbuf(stdout,NULL);
  const int dm=768, di=1536;
  // out_proj maps di->dm. WhiteMamba calls: matmul(yn_rep, din=di, P=laneP, row=identity, Wf=outp[o,l]).
  const int din=di, P=(int)next_pow2(di); // P = laneP = 2048
  const uint32_t numSlots=16384;
  const uint32_t depth=(argc>1)?std::atoi(argv[1]):20; // enough levels for one matmul + checks

  printf("UNITTEST out_proj di=%d dm=%d P=%d numSlots=%u depth=%u\n",di,dm,P,numSlots,depth);

  // ---- weights: real out_proj from layer 0 (load same student bin WhiteMamba uses) ----
  FILE*f=fopen("/scratch/hongse/FHE_LLM/whitemamba_weights/student_boundedA2.bin","rb");
  if(!f){printf("FOPEN FAIL\n");return 1;}
  fseek(f,0,SEEK_END);long Nw=ftell(f)/4;fseek(f,0,SEEK_SET);
  std::vector<float> W(Nw); if(fread(W.data(),4,Nw,f)!=(size_t)Nw){printf("rd err\n");return 1;} fclose(f);
  // replicate WhiteMamba's header parse to reach layer-0 out_proj pointer
  const int Vp=50288, nh=24, dc=4, DIP=3352, cdim=1792;
  long off=0; auto T=[&](long c)->const float*{const float*p=&W[off];off+=c;return p;};
  T((long)Vp*dm); T((long)Vp*dm); T(dm); T(dm); // emb, lm_head, norm_f w,b
  // layer 0 block
  T(dm);T(dm);T(di);T(nh);T(nh);T(nh);T((long)DIP*dm);T((long)cdim*dc);T(cdim);
  const float* outp = T((long)dm*di); // layer-0 out_proj  [dm x di], row-major: outp[o*di + l]
  printf("weights loaded (layer-0 out_proj at offset)\n");

  // out_proj weight callback EXACTLY as WhiteMamba uses it at L210:
  // matmul(yn_rep,di,laneP,[&](int k){return k;},[&](int o,int l){return o<dm ? (double)outp[(long)o*di+l] : 0.0;})
  auto rowf=[&](int k){return k;};
  auto Wf=[&](int o,int l)->double{return o<dm ? (double)outp[(long)o*di+l] : 0.0;};

  // ---- CKKS context (same params as WhiteMamba) ----
  CCParams<CryptoContextCKKSRNS> pa; pa.SetSecretKeyDist(UNIFORM_TERNARY);pa.SetSecurityLevel(HEStd_NotSet);pa.SetRingDim(1u<<16);
  pa.SetScalingModSize(59);pa.SetScalingTechnique(FLEXIBLEAUTO);pa.SetFirstModSize(60);pa.SetKeySwitchTechnique(HYBRID);pa.SetDevices({0});
  pa.SetBatchSize(numSlots); pa.SetMultiplicativeDepth(depth);
  CryptoContext<DCRTPoly> cc=GenCryptoContext(pa);
  cc->Enable(PKE);cc->Enable(KEYSWITCH);cc->Enable(LEVELEDSHE);cc->Enable(ADVANCEDSHE);cc->Enable(FHE);

  auto bsgsB=[](int Q){int b=1;while(b*b<Q)b<<=1;return b;};
  const int b=bsgsB(P), g=(P+b-1)/b;
  printf("BSGS: b(bStep)=%d g(gStep)=%d  (b*g=%d, P=%d)\n",b,g,b*g,P);

  auto keys=cc->KeyGen();cc->EvalMultKeyGen(keys.secretKey);

  // ---- rotation keys ----
  std::set<int> rs;
  // WhiteMamba's baby/giant set for this P:
  for(int l=1;l<b;++l)rs.insert(l);
  for(int j=1;j<g;++j)rs.insert(j*b);
  for(int l=1;l<b;++l)rs.insert(l-P); for(int j=1;j<g;++j)rs.insert(j*b-P);  // block-cyclic (batched)
  // replicate() needs negative power-of-two shifts to build yn_rep
  for(uint32_t sh=1;sh<numSlots;sh<<=1){rs.insert((int)sh);rs.insert(-(int)sh);}
  // ConvolutionTransform's own rotation indices (stride=b): baby steps {0..b-1} + giant decomposition
  auto convIdx=cc->GetConvolutionTransformRotationIndices(/*rowSize*/P,/*bStep*/b,/*stride*/b,/*gStep*/(uint32_t)g);
  for(int r:convIdx)rs.insert(r);
  // baby-step rotation amounts for ConvolutionTransform: indexes={0..b-1} AND {-(b-1)..0} (sweep both signs)
  for(int i=0;i<b;++i){rs.insert(i);rs.insert(-i);}
  std::vector<int> rv(rs.begin(),rs.end()); rv.erase(std::remove(rv.begin(),rv.end(),0),rv.end());
  cc->EvalRotateKeyGen(keys.secretKey,rv);
  cc->LoadContext(keys.publicKey);
  printf("keys ready (rot keys=%zu). conv rotation indices: ",rv.size());
  for(int r:convIdx)printf("%d ",r); printf("\n");

  auto NOW=[](){return std::chrono::steady_clock::now();};
  auto EL=[&](std::chrono::steady_clock::time_point a){return std::chrono::duration<double>(std::chrono::steady_clock::now()-a).count();};

  // ---- input: random vector of length din, replicated to width P (like WhiteMamba's replicate(yn,laneP)) ----
  std::mt19937 gen(12345); std::uniform_real_distribution<double> U(-1.0,1.0);
  std::vector<double> u(din); for(int i=0;i<din;++i)u[i]=U(gen);
  // build replicated plaintext input: slot m holds u[m % P] for m in [0,numSlots), but only first din lanes of each P-block are nonzero
  std::vector<double> uin(numSlots,0.0);
  for(uint32_t m=0;m<numSlots;++m){int i=(int)(m%P); uin[m]= (i<din)?u[i]:0.0;}
  Plaintext pin=cc->MakeCKKSPackedPlaintext(uin,1,0,nullptr,numSlots);
  auto u_rep=cc->Encrypt(keys.publicKey,pin);
  printf("input encrypted (replicated width P=%d)\n",P);

  // ---- plaintext reference: out[o] = sum_{i<din} Wf(row(o),i) * u[i],  o in [0,dm) ----
  std::vector<double> ref(dm,0.0);
  for(int o=0;o<dm;++o){double a=0; for(int i=0;i<din;++i)a+=Wf(rowf(o),i)*u[i]; ref[o]=a;}

  // ================= PATH A: WhiteMamba's exact BSGS matmul =================
  // (verbatim from whitemamba_nlayer.cpp L116-123, with timers)
  double TA_rot=0,TA_mul=0,TA_enc=0;
  auto pmulA=[&](Ciphertext<DCRTPoly> c,const std::vector<double>&v){
    while(c->GetNoiseScaleDeg()>1)cc->RescaleInPlace(c);
    auto _te=NOW();Plaintext p=cc->MakeCKKSPackedPlaintext(v,1,(uint32_t)c->GetLevel(),nullptr,numSlots);TA_enc+=EL(_te);
    auto _tm=NOW();auto r=cc->EvalMult(c,p);TA_mul+=EL(_tm);return r;};
  auto matmulA=[&](Ciphertext<DCRTPoly> ur,int dinn,int Pp,std::function<int(int)> row,std::function<double(int,int)> Wff){
    int bb=bsgsB(Pp),gg=(Pp+bb-1)/bb,Nn=(int)numSlots;
    std::vector<Ciphertext<DCRTPoly>> baby(bb); baby[0]=ur;
    for(int l=1;l<bb;++l){auto _tr=NOW();baby[l]=cc->EvalRotate(ur,l);TA_rot+=EL(_tr);}
    Ciphertext<DCRTPoly> acc;bool first=true;
    for(int j=0;j<gg;++j){int jb=j*bb;Ciphertext<DCRTPoly> in;bool fi=true;
      for(int l=0;l<bb;++l){int d=jb+l;if(d>=Pp)break;std::vector<double> dg(Nn,0.0);
        for(int m=0;m<Nn;++m){int kk=((m-jb)%Nn+Nn)%Nn;int i=(m+l)%Pp;if(i<dinn)dg[m]=Wff(row(kk),i);}
        auto tm=pmulA(baby[l],dg);in=fi?tm:cc->EvalAdd(in,tm);fi=false;}
      Ciphertext<DCRTPoly> ri; if(jb==0)ri=in; else{auto _tr=NOW();ri=cc->EvalRotate(in,jb);TA_rot+=EL(_tr);}
      acc=first?ri:cc->EvalAdd(acc,ri);first=false;}
    return acc;};
  auto tA=NOW();
  auto outA=matmulA(u_rep,din,P,rowf,Wf);
  cc->Synchronize();
  double wallA=EL(tA);

  // ================= PATH B: ConvolutionTransformInPlace =================
  // Build pts[d] for d=j*b+l : the SAME diagonal dg that PATH A multiplies against baby[l] in giant block j.
  // PATH A computes: acc = sum_j EvalRotate( sum_l pmul(baby[l], dg_{j,l}), j*b ).
  // ConvolutionTransformInPlace(ct, gStep=g, bStep=b, pts, indexes={0..b-1}, stride=b):
  //   does the equivalent hoisted BSGS where pts[j*b+l] pairs babystep indexes[l]=l with giantstep j*stride.
  // So pts[j*b+l] must equal dg_{j,l} (the WhiteMamba diagonal for babystep l, giantblock j).
  // CONVENTION (derived): engine ConvolutionTransform rotates giant-block J by stride*(gStep-J),
  // i.e. effective input-rotation of pts[b*J'+i'] is i' + stride*(gStep-J').  WhiteMamba's diagonal
  // d=b*Jt+it wants effective rotation d. With stride=b, indexes[i]=i: i'=it and b*(g-J')=b*Jt
  // => J' = (g - Jt) mod g.  The diagonal CONTENT dg_{Jt,it} is byte-identical; only the giant-block
  // SLOT is reversed mod g.  (g must be a multiple of INTERNAL_GSTEP=8 so all blocks are full; g=32 here.)
  auto dec=[&](Ciphertext<DCRTPoly> c){auto cc2=c;while(cc2->GetNoiseScaleDeg()>1)cc->RescaleInPlace(cc2);Plaintext r;cc->Decrypt(keys.secretKey,cc2,&r);r->SetLength(numSlots);return r->GetRealPackedValue();};
  auto vA=dec(outA);
  double mx=0,errA=0; for(int o=0;o<dm;++o){mx=std::max(mx,std::fabs(ref[o]));errA=std::max(errA,std::fabs(vA[o]-ref[o]));}
  printf("\nPATH A (WhiteMamba BSGS): max-abs-err vs ref=%.3e rel=%.3e  |ref|max=%.4f\n",errA,errA/mx,mx);
  printf("PATH A: wall=%.4fs (rot=%.4fs mul=%.4fs runtime-encode=%.4fs) encodes=%d\n",wallA,TA_rot,TA_mul,TA_enc,b*g);

  // ================= PATH B: ConvolutionTransformInPlace — convention sweep =================
  // engine ConvolutionTransform rotates giant-block J by stride*(gStep-J) (derived from src).
  // Sweep candidate (giant-block map, babystep sign) conventions; report A-vs-B for each.
  int Nn=(int)numSlots;
  // engine rotates giant-block slot J' by stride*(g-J'); placing intended block Jt at slot (g-Jt)%g
  // gives EXACT rotation stride*Jt for Jt>=1, but Jt=0 lands at slot 0 -> over-rotated by stride*g.
  // Since stride*g = b*g = P and u_rep is P-periodic, the only breakage is the weight's non-periodicity;
  // compensate by storing the Jt=0 block's dg content pre-shifted by -P (== -stride*g).
  const int OFF=b*g; // = stride*g = P
  // single correct convention (derived + the Jt=0 compensation):
  double bestrel=1e30; std::vector<double> bestvB; const char*bestname="slot=(g-Jt)%g idx=+i +Jt0comp"; double wallB_best=0, TB_enc_best=0;
  {
    double TB_enc=0; std::vector<Plaintext> pts(b*g);
    for(int Jt=0;Jt<g;++Jt){int jb=Jt*b;
      for(int it=0;it<b;++it){int d=jb+it;
        std::vector<double> dg(Nn,0.0);
        if(d<P){ for(int m=0;m<Nn;++m){int kk=((m-jb)%Nn+Nn)%Nn;int i=(m+it)%P;if(i<din)dg[m]=Wf(rowf(kk),i);} }
        int slot=((g-Jt)%g)*b+it;
        std::vector<double>* src=&dg; std::vector<double> dgs;
        if(Jt==0){ dgs.assign(Nn,0.0); for(int m=0;m<Nn;++m)dgs[m]=dg[((m-OFF)%Nn+Nn)%Nn]; src=&dgs; } // -P content shift
        auto _te=NOW(); pts[slot]=cc->MakeCKKSPackedPlaintext(*src,1,0,nullptr,numSlots); TB_enc+=EL(_te);
      }
    }
    std::vector<int> indexes(b); for(int i=0;i<b;++i)indexes[i]=i;
    // pre-load all pts to GPU (one-time upload; in the full forward this is paid once per layer) + WARMUP call
    for(auto&p:pts)cc->LoadPlaintext(p);
    { auto ctw=u_rep->Clone(); cc->ConvolutionTransformInPlace(ctw,g,b,pts,indexes,b,P); cc->Synchronize(); } // warm kernels
    auto ctB=u_rep->Clone();
    auto tB=NOW(); cc->ConvolutionTransformInPlace(ctB,g,b,pts,indexes,/*stride*/b,/*rowSize*/P); cc->Synchronize(); double wallB=EL(tB);
    auto vB=dec(ctB);
    // ===== HOIST TEST (lib-surgery validation): shared baby-set across 2 convs, SAME input, babyGroup=77 =====
    { cc->ResetConvBabyCache();
      auto h1=u_rep->Clone(); auto th1=NOW(); cc->ConvolutionTransformInPlace(h1,g,b,pts,indexes,b,P,77); cc->Synchronize(); double wh1=EL(th1);
      auto h2=u_rep->Clone(); auto th2=NOW(); cc->ConvolutionTransformInPlace(h2,g,b,pts,indexes,b,P,77); cc->Synchronize(); double wh2=EL(th2);
      auto vh1=dec(h1), vh2=dec(h2); double mh=0,eh1=0,eh2=0,e12=0;
      for(int o=0;o<dm;++o){mh=std::max(mh,std::fabs(ref[o]));eh1=std::max(eh1,std::fabs(vh1[o]-ref[o]));eh2=std::max(eh2,std::fabs(vh2[o]-ref[o]));e12=std::max(e12,std::fabs(vh1[o]-vh2[o]));}
      printf("\n==== HOIST (babyGroup=77): conv#1(build) rel=%.3e %.4fs | conv#2(reuse) rel=%.3e %.4fs | #1vs#2 rel=%.3e | per-call speedup %.2fx ====\n",eh1/mh,wh1,eh2/mh,wh2,e12/std::max(mh,1e-9),wh1/std::max(wh2,1e-9));
      printf("==== HOIST VERDICT: %s ====\n",(eh2/mh<1e-6 && e12/mh<1e-9)?"REUSE BIT-EXACT -> hoisting works":"REUSE MISMATCH");
      cc->ResetConvBabyCache(); }

    double errAB=0; for(int o=0;o<dm;++o)errAB=std::max(errAB,std::fabs(vA[o]-vB[o]));
    printf("  [conv %-30s] A-vs-B rel=%.3e  B[0]=%.5f (ref=%.5f)  wallB(warm,1call)=%.4fs encode-once=%.4fs\n",
           bestname,errAB/mx,vB[0],ref[0],wallB,TB_enc);
    bestrel=errAB/mx;bestvB=vB;wallB_best=wallB;TB_enc_best=TB_enc;

    // ---- STEADY-STATE timing: NITER warm calls of each path (reflects repeated forward calls) ----
    const int NITER=10;
    auto tBw=NOW(); for(int it=0;it<NITER;++it){auto c=u_rep->Clone(); cc->ConvolutionTransformInPlace(c,g,b,pts,indexes,b,P);} cc->Synchronize(); double perB=EL(tBw)/NITER;
    // PATH A warm: pre-encode the 2048 diagonals ONCE (USECACHE equivalent), then time only rot+mul over NITER calls.
    std::vector<Plaintext> Acache; Acache.reserve(b*g);
    for(int j=0;j<g;++j)for(int l=0;l<b;++l){int d=j*b+l;std::vector<double> dg(Nn,0.0);
      if(d<P)for(int m=0;m<Nn;++m){int kk=((m-j*b)%Nn+Nn)%Nn;int i=(m+l)%P;if(i<din)dg[m]=Wf(rowf(kk),i);}
      Acache.push_back(cc->MakeCKKSPackedPlaintext(dg,1,0,nullptr,numSlots)); }
    for(auto&p:Acache)cc->LoadPlaintext(p);
    auto matmulA_cached=[&](Ciphertext<DCRTPoly> ur){int bb=b,gg=g;
      std::vector<Ciphertext<DCRTPoly>> baby(bb); baby[0]=ur; for(int l=1;l<bb;++l)baby[l]=cc->EvalRotate(ur,l);
      Ciphertext<DCRTPoly> acc;bool first=true;
      for(int j=0;j<gg;++j){int jb=j*bb;Ciphertext<DCRTPoly> in;bool fi=true;
        for(int l=0;l<bb;++l){int d=jb+l;if(d>=P)break;auto pc=Acache[d];
          auto tm=cc->EvalMult(baby[l],pc);in=fi?tm:cc->EvalAdd(in,tm);fi=false;}
        Ciphertext<DCRTPoly> ri=(jb==0)?in:cc->EvalRotate(in,jb); acc=first?ri:cc->EvalAdd(acc,ri);first=false;}
      return acc;};
    { auto cw=matmulA_cached(u_rep); cc->Synchronize(); } // warm
    auto tAw=NOW(); for(int it=0;it<NITER;++it){auto c=matmulA_cached(u_rep);} cc->Synchronize(); double perA=EL(tAw)/NITER;
    printf("\n==== STEADY-STATE per-call (warm, pts cached, %d iters) ====\n",NITER);
    printf("PATH A (hand BSGS, pre-encoded): %.4fs/call\n",perA);
    printf("PATH B (ConvolutionTransform):   %.4fs/call\n",perB);
    printf("STEADY-STATE SPEEDUP: %.2fx\n",perA/std::max(perB,1e-9));
    // ===== BATCHING CHARACTERIZATION: B distinct inputs in B P-blocks, ONE conv, per-block contamination =====
    { int maxB=(int)(numSlots/P); const char*be=std::getenv("WM_BATCH"); int B=be?std::atoi(be):maxB; if(B>maxB)B=maxB; if(B<1)B=1;
      printf("\n==== BATCH TEST: B=%d distinct seqs packed in %d-slot blocks (maxB=%d, P=%d, din=%d) ====\n",B,P,maxB,P,din);
      std::vector<std::vector<double>> us(B,std::vector<double>(din));
      std::vector<double> uinB(numSlots,0.0);
      for(int bl=0;bl<B;++bl)for(int i=0;i<din;++i){us[bl][i]=U(gen); uinB[(long)bl*P+i]=us[bl][i];}
      Plaintext pB=cc->MakeCKKSPackedPlaintext(uinB,1,0,nullptr,numSlots); auto ub=cc->Encrypt(keys.publicKey,pB);
      auto cb=ub->Clone(); auto _tb=NOW(); cc->ConvolutionTransformInPlace(cb,g,b,pts,indexes,b,P); cc->Synchronize(); double wb=EL(_tb);
      auto vb=dec(cb); double worst=0;
      for(int bl=0;bl<B;++bl){ double mxb=0,errb=0;
        for(int o=0;o<dm;++o){ double r=0; for(int i=0;i<din;++i)r+=Wf(rowf(o),i)*us[bl][i]; mxb=std::max(mxb,std::fabs(r)); errb=std::max(errb,std::fabs(vb[(long)bl*P+o]-r)); }
        double rel=errb/std::max(mxb,1e-9); worst=std::max(worst,rel);
        printf("  block %d: per-block rel-err vs OWN ref=%.3e  |ref|max=%.4f\n",bl,rel,mxb); }
      printf("==== BATCH: worst-block rel=%.3e  one-conv wall=%.4fs for %d seqs (%.4fs/seq vs ~%.4fs standalone) ====\n",worst,wb,B,wb/B,wallB_best);
      printf("==== BATCH VERDICT: %s ====\n", worst<1e-3?"CLEAN (blocks independent -> batching works as-is)":"CONTAMINATED (need block-diagonal/masked diagonals)");
      // ---- CORRECT batched matmul: block-cyclic BSGS (each P-block independent, P-periodic in-block diagonals) ----
      { auto mkmask=[&](Ciphertext<DCRTPoly> c,bool low,int kk){std::vector<double> v(numSlots,0.0);for(uint32_t m=0;m<numSlots;++m){int bp=(int)(m%P);bool nowrap=(bp+kk<P);if(nowrap==low)v[m]=1.0;}Plaintext p=cc->MakeCKKSPackedPlaintext(v,c->GetNoiseScaleDeg(),(uint32_t)c->GetLevel(),nullptr,numSlots);return cc->EvalMult(c,p);};
        auto bcrot=[&](Ciphertext<DCRTPoly> c,int k)->Ciphertext<DCRTPoly>{int kk=((k%P)+P)%P; if(kk==0)return c; auto ra=cc->EvalRotate(c,kk); auto rb=cc->EvalRotate(c,kk-P); return cc->EvalAdd(mkmask(ra,true,kk),mkmask(rb,false,kk));};
        auto tBM=NOW();
        std::vector<Ciphertext<DCRTPoly>> babyb(b); babyb[0]=ub; for(int l=1;l<b;++l)babyb[l]=bcrot(ub,l);
        Ciphertext<DCRTPoly> accb; bool f0=true;
        for(int j=0;j<g;++j){int jb=j*b; Ciphertext<DCRTPoly> in; bool fi=true;
          for(int l=0;l<b;++l){int d=jb+l; if(d>=P)break;
            std::vector<double> dg(numSlots,0.0);
            for(uint32_t m=0;m<numSlots;++m){int bp=(int)(m%P);int kk=((bp-jb)%P+P)%P;int i=(bp+l)%P;if(i<din&&kk<dm)dg[m]=Wf(rowf(kk),i);}
            Plaintext pp=cc->MakeCKKSPackedPlaintext(dg,babyb[l]->GetNoiseScaleDeg(),(uint32_t)babyb[l]->GetLevel(),nullptr,numSlots);
            auto tm=cc->EvalMult(babyb[l],pp); in=fi?tm:cc->EvalAdd(in,tm); fi=false;}
          auto ri=bcrot(in,jb); accb=f0?ri:cc->EvalAdd(accb,ri); f0=false;}
        cc->Synchronize(); double wbm=EL(tBM);
        auto vbm=dec(accb); double worstm=0;
        for(int bl=0;bl<B;++bl){double mxb=0,errb=0;for(int o=0;o<dm;++o){double r=0;for(int i=0;i<din;++i)r+=Wf(rowf(o),i)*us[bl][i];mxb=std::max(mxb,std::fabs(r));errb=std::max(errb,std::fabs(vbm[(long)bl*P+o]-r));}worstm=std::max(worstm,errb/std::max(mxb,1e-9));}
        printf("==== BATCHED block-cyclic BSGS: worst-block rel=%.3e  wall=%.4fs for %d seqs = %.4fs/seq (vs conv %.4fs/seq, hand-BSGS %.4fs/seq) ====\n",worstm,wbm,B,wbm/B,wallB_best,perA);
        printf("==== BATCH-CORRECT VERDICT: %s ====\n", worstm<1e-3?"CLEAN -> correct batching mechanism PROVEN":"still off -> indexing needs fix"); } }

  }
  double errB=0; for(int o=0;o<dm;++o)errB=std::max(errB,std::fabs(bestvB[o]-ref[o]));
  printf("\n==== BEST CONVENTION: %s ====\n",bestname);
  printf("A-vs-B rel=%.3e   B-vs-ref rel=%.3e\n",bestrel,errB/mx);
  printf("==== TIMING (best conv) ====\n");
  printf("PATH A compute (excl runtime-encode)=%.4fs ; PATH B compute=%.4fs -> SPEEDUP %.2fx\n",
         wallA-TA_enc, wallB_best, (wallA-TA_enc)/std::max(wallB_best,1e-9));
  printf("PATH A full wall (incl runtime-encode)=%.4fs vs PATH B compute=%.4fs -> SPEEDUP %.2fx\n",
         wallA, wallB_best, wallA/std::max(wallB_best,1e-9));
  printf("(PATH B encode-once=%.4fs amortizes across all tokens; PATH A re-encodes every token)\n",TB_enc_best);
  bool pass=(bestrel<1e-6);
  printf("\n%s  (best A-vs-B rel %.2e %s 1e-6)\n",pass?"UNIT TEST PASS":"UNIT TEST FAIL",bestrel,pass?"<":">=");
  return pass?0:2;
}
