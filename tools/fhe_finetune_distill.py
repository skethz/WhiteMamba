#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from mamba_ssm.fhe.pretrained import load_fhe_mamba_from_pretrained
from mamba_ssm.fhe.training import PlaintextTrainingConfig, fit_plaintext_student
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plaintext fine-tune and/or distill an FHEMamba student."
    )
    student = parser.add_mutually_exclusive_group(required=True)
    student.add_argument(
        "--student-model",
        help="Official Mamba checkpoint id/local dir to partially import into an FHEMamba student",
    )
    student.add_argument(
        "--resume-student",
        help="Existing FHEMamba checkpoint directory to continue fine-tuning",
    )
    parser.add_argument("--teacher-model", help="Optional official Mamba teacher checkpoint")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--train-text", nargs="*", default=[])
    parser.add_argument(
        "--synthetic-token-count",
        type=int,
        default=0,
        help="Use random tokens for a smoke run when no train text is provided",
    )
    parser.add_argument("--synthetic-vocab-size", type=int, default=None)
    parser.add_argument("--layer", choices=["Mamba1", "Mamba2", "Mamba3"], default=None)
    parser.add_argument(
        "--fhe-mode",
        type=int,
        choices=[0, 1, 2, 3],
        default=1,
        help="0=plain, 1=FHE inference, 2=FHE training, 3=FHE training+inference for newly imported students",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default=None)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--distill-weight", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--parameter-clamp", type=float, default=None)
    parser.add_argument(
        "--allow-nonfinite",
        action="store_true",
        help="Do not abort on NaN/Inf loss. Intended only for debugging failed calibration runs.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    return parser.parse_args()


def _load_tokens(args: argparse.Namespace, student: MambaLMHeadModel) -> torch.Tensor:
    if args.train_text:
        tokenizer_name = args.tokenizer or args.teacher_model or args.student_model or args.resume_student
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        text = "\n".join(Path(path).read_text(encoding="utf-8") for path in args.train_text)
        token_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.flatten()
        if token_ids.numel() == 0:
            raise ValueError("training text tokenized to zero tokens")
        return token_ids

    if args.synthetic_token_count > 0:
        vocab_size = args.synthetic_vocab_size or student.backbone.embedding.num_embeddings
        generator = torch.Generator(device="cpu")
        generator.manual_seed(args.seed)
        return torch.randint(0, vocab_size, (args.synthetic_token_count,), generator=generator)

    raise ValueError("Provide --train-text or --synthetic-token-count")


def _load_student(args: argparse.Namespace, device, dtype):
    if args.resume_student:
        model = MambaLMHeadModel.from_pretrained(args.resume_student, device=device, dtype=dtype)
        return model, None
    ssm_cfg_overrides = {"layer": args.layer} if args.layer is not None else None
    return load_fhe_mamba_from_pretrained(
        args.student_model,
        fhe_mode=args.fhe_mode,
        ssm_cfg_overrides=ssm_cfg_overrides,
        device=device,
        dtype=dtype,
    )


def main() -> None:
    args = parse_args()
    if args.distill_weight > 0 and not args.teacher_model:
        raise ValueError("--distill-weight > 0 requires --teacher-model")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dtype = DTYPES[args.dtype] if args.dtype is not None else None
    student, import_report = _load_student(args, args.device, dtype)
    teacher = None
    if args.teacher_model:
        teacher = MambaLMHeadModel.from_pretrained(args.teacher_model, device=args.device, dtype=dtype)

    token_ids = _load_tokens(args, student)
    cfg = PlaintextTrainingConfig(
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        steps=args.steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        ce_weight=args.ce_weight,
        distill_weight=args.distill_weight,
        temperature=args.temperature,
        parameter_clamp=args.parameter_clamp,
        fail_on_nonfinite=not args.allow_nonfinite,
        seed=args.seed,
        log_every=args.log_every,
    )

    metrics_path = output_dir / "training_metrics.jsonl"
    metrics_file = metrics_path.open("w", encoding="utf-8")

    def log_metrics(metrics):
        metrics_file.write(json.dumps(metrics.to_dict()) + "\n")
        metrics_file.flush()
        if metrics.step == 1 or metrics.step % cfg.log_every == 0 or metrics.step == cfg.steps:
            print(json.dumps(metrics.to_dict(), sort_keys=True))

    try:
        metrics = fit_plaintext_student(
            student,
            token_ids,
            cfg,
            teacher=teacher,
            device=args.device,
            callback=log_metrics,
        )
    finally:
        metrics_file.close()

    student.save_pretrained(output_dir)
    (output_dir / "training_config.json").write_text(
        json.dumps(cfg.to_dict() if hasattr(cfg, "to_dict") else cfg.__dict__, indent=2),
        encoding="utf-8",
    )
    if import_report is not None:
        (output_dir / "fhe_pretrained_import_report.json").write_text(
            json.dumps(import_report.to_dict(), indent=2),
            encoding="utf-8",
        )
    final = metrics[-1].to_dict()
    print(f"Saved fine-tuned FHEMamba student to {output_dir}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Final metrics: {json.dumps(final, sort_keys=True)}")


if __name__ == "__main__":
    main()
