"""Run lm-eval-harness on WhiteMamba (baseline / FHE-faithful) and print key metrics.

  python tools/run_lm_eval_wm.py --mode exact    --tasks lambada_openai --limit 200
  python tools/run_lm_eval_wm.py --mode fhe_exact --tasks lambada_openai --limit 200
  python tools/run_lm_eval_wm.py --mode fhe_poly  --tasks lambada_openai --limit 200 --deg 5
"""
import argparse
import json
import sys

sys.path.insert(0, "tools")
import lm_eval_whitemamba  # noqa: F401  (registers "whitemamba")
import lm_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["exact", "fhe_exact", "fhe_poly", "converted"])
    ap.add_argument("--ckpt", default=None, help="converted checkpoint dir (mode=converted)")
    ap.add_argument("--pretrained", default="state-spaces/mamba2-130m")
    ap.add_argument("--tasks", default="lambada_openai")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bs", default="8")
    ap.add_argument("--deg", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    margs = f"pretrained={a.pretrained},mode={a.mode},deg={a.deg}"
    if a.ckpt:
        margs += f",ckpt={a.ckpt}"
    res = lm_eval.simple_evaluate(
        model="whitemamba", model_args=margs, tasks=a.tasks.split(","),
        limit=a.limit, batch_size=a.bs, device=a.device,
    )
    print("=== RESULTS mode=%s ===" % a.mode, flush=True)
    for task, m in res["results"].items():
        nums = {k: round(v, 4) for k, v in m.items() if isinstance(v, (int, float))}
        print(task, nums, flush=True)
    if a.out:
        json.dump(res["results"], open(a.out, "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
