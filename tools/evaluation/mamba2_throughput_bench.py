"""
Mamba-2 plaintext throughput benchmark: 370m, 780m, 1.3b, 2.7b
GPU1 (GH200), bfloat16, fallback-conv (causal_conv1d disabled) + Triton SSD scan path.

Method: same as 130m baseline (~20 ms/token):
  - causal_conv1d_fn / causal_conv1d_update patched to None at module level
  - use_mem_eff_path=False on every Mamba2 mixer (forces PyTorch conv1d fallback + Triton SSD scan)
  - DECODE: InferenceParams-based autoregressive single-token, 16 warmup + 128 timed steps
  - PREFILL: forward pass (no InferenceParams), seqlen 128 and 2048, 4 warmup + 20 timed steps
"""
import time
import gc
import torch
import mamba_ssm.modules.mamba2 as _m2mod

# ── disable causal_conv1d at module level ──────────────────────────────────────
_m2mod.causal_conv1d_fn = None
_m2mod.causal_conv1d_update = None

from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.utils.generation import InferenceParams
from transformers import AutoTokenizer

DEVICE = "cuda"
DTYPE = torch.bfloat16
TOKENIZER_NAME = "EleutherAI/gpt-neox-20b"
SIZES = ["370m", "780m", "1.3b", "2.7b"]
DECODE_WARMUP = 16
DECODE_STEPS  = 128
PREFILL_SEQLENS = [128, 2048]
PREFILL_WARMUP = 4
PREFILL_STEPS  = 20

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

results = {}

for size in SIZES:
    model_name = f"state-spaces/mamba2-{size}"
    print(f"\n{'='*60}", flush=True)
    print(f"Loading {model_name} ...", flush=True)
    model = MambaLMHeadModel.from_pretrained(model_name, device=DEVICE, dtype=DTYPE)
    model.eval()

    # ── patch every Mamba2 mixer: use_mem_eff_path=False ──────────────────────
    patched = 0
    for module in model.modules():
        if type(module).__name__ == "Mamba2":
            module.use_mem_eff_path = False
            patched += 1

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params={n_params/1e6:.1f}M  patched {patched} Mamba2 mixers", flush=True)

    # ── DECODE latency ─────────────────────────────────────────────────────────
    # Build InferenceParams for single-token decode
    # First run a short prefill (seqlen=1) to seed the cache, then step autoregressively
    max_decode_len = DECODE_WARMUP + DECODE_STEPS + 10
    batch_size = 1

    input_ids = torch.randint(100, 50000, (batch_size, 1), device=DEVICE, dtype=torch.long)
    inference_params = InferenceParams(
        max_seqlen=max_decode_len,
        max_batch_size=batch_size,
    )

    # Seed the SSM state with one prefill token (seqlen_offset=0)
    with torch.no_grad():
        _ = model(input_ids, inference_params=inference_params)
    inference_params.seqlen_offset = 1

    # Warmup decode steps
    cur_token = torch.randint(100, 50000, (batch_size, 1), device=DEVICE, dtype=torch.long)
    with torch.no_grad():
        for _ in range(DECODE_WARMUP):
            logits = model(cur_token, inference_params=inference_params).logits
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur_token = next_tok
            inference_params.seqlen_offset += 1
    torch.cuda.synchronize()

    # Timed decode steps
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(DECODE_STEPS):
            logits = model(cur_token, inference_params=inference_params).logits
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur_token = next_tok
            inference_params.seqlen_offset += 1
    torch.cuda.synchronize()
    decode_elapsed = time.perf_counter() - t0

    decode_ms_per_tok = decode_elapsed / DECODE_STEPS * 1000.0
    decode_tok_s = DECODE_STEPS / decode_elapsed

    print(f"  DECODE: {decode_ms_per_tok:.2f} ms/token  ({decode_tok_s:.1f} tok/s)", flush=True)

    # ── PREFILL throughput ─────────────────────────────────────────────────────
    prefill_results = {}
    for seqlen in PREFILL_SEQLENS:
        inp = torch.randint(100, 50000, (batch_size, seqlen), device=DEVICE, dtype=torch.long)

        # warmup
        with torch.no_grad():
            for _ in range(PREFILL_WARMUP):
                _ = model(inp)
        torch.cuda.synchronize()

        # timed
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(PREFILL_STEPS):
                _ = model(inp)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        tps = (batch_size * seqlen * PREFILL_STEPS) / elapsed
        prefill_results[seqlen] = tps
        print(f"  PREFILL seqlen={seqlen}: {tps:,.0f} tok/s", flush=True)

    results[size] = dict(
        model=model_name,
        n_params=n_params,
        decode_ms_per_tok=decode_ms_per_tok,
        decode_tok_s=decode_tok_s,
        prefill_128=prefill_results[128],
        prefill_2048=prefill_results[2048],
    )

    del model, inference_params
    torch.cuda.empty_cache()
    gc.collect()

# ── Final table ─────────────────────────────────────────────────────────────
print("\n" + "="*80, flush=True)
print("MAMBA-2 PLAINTEXT THROUGHPUT — GH200 GPU1, bfloat16, fallback-conv + Triton SSD", flush=True)
print(f"{'Scale':<8} {'Params':>10} {'Decode ms/tok':>14} {'Decode tok/s':>13} {'Prefill@128 tok/s':>18} {'Prefill@2048 tok/s':>19}", flush=True)
print("-"*84, flush=True)
for size, r in results.items():
    print(f"{size:<8} {r['n_params']/1e6:>9.0f}M {r['decode_ms_per_tok']:>14.2f} {r['decode_tok_s']:>13.1f} {r['prefill_128']:>18,.0f} {r['prefill_2048']:>19,.0f}", flush=True)
print("="*84, flush=True)
print("\nNote: causal_conv1d disabled (v1.0.0 incompatible with mamba_ssm 2.3.0);", flush=True)
print("      PyTorch conv1d fallback + Triton SSD scan path (matches 130m baseline).", flush=True)
print("      These are the plaintext denominators for the FHE/plaintext ratio.", flush=True)
