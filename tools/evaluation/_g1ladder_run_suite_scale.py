"""Run the zero-shot suite (Original vs circuit C) for an arbitrary mamba2 scale.

NEW FILE — reuses the existing wm_persite_eval wrapper + run_suite_persite logic verbatim;
the only addition is importing _g1ladder_wm_model_override first so the persite path's
build_student loads the model named in WM_MODEL and the g0-class sites use NR (deg-21 seed + 4).

  WM_MODEL=state-spaces/mamba2-370m python _g1ladder_run_suite_scale.py \
      --mode exact|persite --tasks lambada_openai,piqa,... --limit 1000 --out X.json
"""
import argparse, json, os, sys
sys.path.insert(0, "tools")
sys.path.insert(0, ".")
import _piqa_fix  # noqa: F401  route piqa to parquet revision
import _g1ladder_wm_model_override  # noqa: F401  WM_MODEL + NR-default override (import FIRST)
import wm_persite_eval  # noqa: F401  registers whitemamba_persite (uses overridden build_student)
import lm_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["exact", "persite"])
    ap.add_argument("--pretrained", default=os.environ.get("WM_MODEL", "state-spaces/mamba2-130m"))
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--bs", default="16")
    ap.add_argument("--deg", type=int, default=48)
    ap.add_argument("--rs-max-deg", type=int, default=63)
    ap.add_argument("--g0-exact", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    margs = (f"pretrained={a.pretrained},mode={a.mode},deg={a.deg},"
             f"rs_max_deg={a.rs_max_deg},g0_exact={a.g0_exact}")
    res = lm_eval.simple_evaluate(
        model="whitemamba_persite", model_args=margs, tasks=a.tasks.split(","),
        limit=a.limit, batch_size=a.bs, device=a.device,
    )
    print(f"=== RESULTS model={a.pretrained} mode={a.mode} limit={a.limit} ===", flush=True)
    for task, m in res["results"].items():
        nums = {k: round(v, 4) for k, v in m.items() if isinstance(v, (int, float))}
        print(task, nums, flush=True)
    if a.out:
        json.dump(res["results"], open(a.out, "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
