#!/usr/bin/env python3
"""Harvest GPU-only decode timing from an Nsight Systems SQLite export.

The WhiteMamba decode profiler brackets only the stateful continuation token
with ``cudaProfilerStart/Stop``.  Nsight's canned summaries aggregate all
devices, which double-counts work performed in parallel on multiple GPUs.
This script reports every device separately and uses the maximum device value
for the distributed, Sylph-parity full-depth projection.

Three accounting views are kept distinct:

* kernel sum: historical WhiteMamba Basis-B accounting;
* kernel union: overlap-aware time during which at least one kernel ran;
* resident-op union: kernels, memsets, and device/peer copies, excluding H2D;
* all-op union: overlap-aware kernels, memcopies, and memsets.

The first-to-last operation span is diagnostic only.  It includes GPU-idle
gaps caused by host submission and profiler overhead and is not GPU-only time.
"""

from __future__ import annotations

import argparse
import sqlite3
from collections.abc import Iterable
from pathlib import Path


KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"
MEMCPY = "CUPTI_ACTIVITY_KIND_MEMCPY"
MEMSET = "CUPTI_ACTIVITY_KIND_MEMSET"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path, help="Nsight Systems SQLite export")
    parser.add_argument("--depth-multiplier", type=float, default=28.0)
    parser.add_argument("--sylph", type=float, default=17.0)
    return parser.parse_args()


def union_ns(intervals: Iterable[tuple[int, int]]) -> int:
    """Return the measure of the union of sorted or unsorted ns intervals."""
    total = 0
    current_start: int | None = None
    current_end: int | None = None
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if current_start is None:
            current_start, current_end = start, end
        elif start > current_end:
            total += current_end - current_start
            current_start, current_end = start, end
        elif end > current_end:
            current_end = end
    if current_start is not None and current_end is not None:
        total += current_end - current_start
    return total


def table_exists(cur: sqlite3.Cursor, table: str) -> bool:
    return cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def rows_for_device(
    cur: sqlite3.Cursor, table: str, device: int
) -> list[tuple[int, int]]:
    if not table_exists(cur, table):
        return []
    return list(
        cur.execute(
            f"SELECT start,end FROM {table} WHERE deviceId=? ORDER BY start,end",
            (device,),
        )
    )


def copy_rows_for_device(
    cur: sqlite3.Cursor, device: int
) -> list[tuple[int, int, int]]:
    if not table_exists(cur, MEMCPY):
        return []
    return list(
        cur.execute(
            f"SELECT start,end,copyKind FROM {MEMCPY} "
            "WHERE deviceId=? ORDER BY start,end",
            (device,),
        )
    )


def sum_ns(rows: Iterable[tuple[int, int]]) -> int:
    return sum(end - start for start, end in rows)


def seconds(value: int) -> float:
    return value / 1e9


def main() -> None:
    args = parse_args()
    if args.depth_multiplier <= 0 or args.sylph <= 0:
        raise SystemExit("--depth-multiplier and --sylph must be positive")
    if not args.trace.is_file():
        raise SystemExit(f"missing trace: {args.trace}")

    db = sqlite3.connect(args.trace)
    cur = db.cursor()
    if not table_exists(cur, KERNEL):
        raise SystemExit(f"trace has no {KERNEL} table")
    devices = [
        row[0]
        for row in cur.execute(
            f"SELECT DISTINCT deviceId FROM {KERNEL} ORDER BY deviceId"
        )
    ]
    if not devices:
        raise SystemExit("trace contains no GPU kernels")

    copy_labels: dict[int, str] = {}
    if table_exists(cur, "ENUM_CUDA_MEMCPY_OPER"):
        copy_labels = dict(
            cur.execute("SELECT id,label FROM ENUM_CUDA_MEMCPY_OPER")
        )

    metrics: dict[int, dict[str, int]] = {}
    print(f"trace={args.trace}")
    print("accounting=decode capture only; nanosecond CUPTI activity intervals")
    for device in devices:
        kernels = rows_for_device(cur, KERNEL, device)
        copy_rows = copy_rows_for_device(cur, device)
        copies = [(start, end) for start, end, _ in copy_rows]
        resident_copies = [
            (start, end)
            for start, end, kind in copy_rows
            if copy_labels.get(kind) != "Host-to-Device"
        ]
        memsets = rows_for_device(cur, MEMSET, device)
        resident_ops = kernels + resident_copies + memsets
        all_ops = kernels + copies + memsets
        first = min(start for start, _ in all_ops)
        last = max(end for _, end in all_ops)
        values = {
            "kernel_sum": sum_ns(kernels),
            "kernel_union": union_ns(kernels),
            "copy_sum": sum_ns(copies),
            "memset_sum": sum_ns(memsets),
            "resident_op_sum": sum_ns(resident_ops),
            "resident_op_union": union_ns(resident_ops),
            "all_op_union": union_ns(all_ops),
            "op_span": last - first,
        }
        metrics[device] = values
        print(
            f"GPU{device}: kernels={len(kernels)} "
            f"kernel_sum={seconds(values['kernel_sum']):.6f}s "
            f"kernel_union={seconds(values['kernel_union']):.6f}s "
            f"copies={len(copies)} copy_sum={seconds(values['copy_sum']):.6f}s "
            f"memset_sum={seconds(values['memset_sum']):.6f}s "
            f"resident_op_union={seconds(values['resident_op_union']):.6f}s "
            f"all_op_union={seconds(values['all_op_union']):.6f}s "
            f"first_to_last_op={seconds(values['op_span']):.6f}s"
        )
        if copies and table_exists(cur, "ENUM_CUDA_MEMCPY_OPER"):
            for kind, count, duration, byte_count in cur.execute(
                f"SELECT copyKind,COUNT(*),SUM(end-start),SUM(bytes) FROM {MEMCPY} "
                "WHERE deviceId=? GROUP BY copyKind ORDER BY copyKind",
                (device,),
            ):
                print(
                    f"  copy[{copy_labels.get(kind, str(kind))}]: count={count} "
                    f"sum={seconds(duration):.6f}s bytes={byte_count}"
                )

    print(
        f"projection=NL2 x {args.depth_multiplier:g}; "
        f"Sylph={args.sylph:g}s on the same GPU count"
    )
    for metric in (
        "kernel_sum",
        "kernel_union",
        "resident_op_sum",
        "resident_op_union",
        "all_op_union",
        "op_span",
    ):
        per_nl2 = max(values[metric] for values in metrics.values())
        full = seconds(per_nl2) * args.depth_multiplier
        print(
            f"{metric}: max_device_NL2={seconds(per_nl2):.6f}s "
            f"full_depth={full:.6f}s gap={full / args.sylph:.6f}x"
        )
    print(
        "headline=resident_op_union for fully resident parity; kernel_sum preserves "
        "historical Basis-B; op_span is diagnostic, not GPU-only"
    )


if __name__ == "__main__":
    main()
