#!/usr/bin/env python3
"""Attribute decode-only Nsight GPU activities to WhiteMamba NVTX operators.

The application emits coarse ``WM_OP:*`` ranges on the CUDA-submitting host
thread only when ``WM_TABLE1_MODULE_NVTX=1``.  This harvester assigns each GPU
activity to the operator containing its correlated CUDA runtime call.  It then
computes per-device interval unions, so parallel GPUs and overlapping streams
are not added as if they were serial wall time.

The primary view is the same residency-matched view used by session 20:
kernels + memsets + device/peer copies, excluding host-to-device transfers.
Nested ``WM_SUBOP:*`` rows decompose selective scan but are not added to the
top-level operator total.
"""

from __future__ import annotations

import argparse
import bisect
import json
import sqlite3
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any


KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"
MEMCPY = "CUPTI_ACTIVITY_KIND_MEMCPY"
MEMSET = "CUPTI_ACTIVITY_KIND_MEMSET"
GRAPH = "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"
RUNTIME = "CUPTI_ACTIVITY_KIND_RUNTIME"
NVTX = "NVTX_EVENTS"

OP_ORDER = (
    "input_rmsnorm",
    "in_projection",
    "causal_conv1d",
    "selective_scan",
    "gate_silu",
    "gated_rmsnorm",
    "out_projection",
    "residual_add",
)
SUBOP_ORDER = ("delta_decay", "state_update_readout")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path, help="Nsight Systems SQLite export")
    parser.add_argument("--depth-multiplier", type=float, default=28.0)
    parser.add_argument("--json", type=Path, help="optional machine-readable output")
    parser.add_argument(
        "--graph-trace",
        choices=("auto", "off"),
        default="auto",
        help="auto: count whole-graph executions (CUDA-graph keyswitches) from "
        "GRAPH_TRACE when present; off: legacy kernel/memset/copy view",
    )
    return parser.parse_args()


def table_exists(cur: sqlite3.Cursor, table: str) -> bool:
    return cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def union_ns(intervals: Iterable[tuple[int, int]]) -> int:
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


def sum_ns(intervals: Iterable[tuple[int, int]]) -> int:
    return sum(end - start for start, end in intervals)


def seconds(value: int) -> float:
    return value / 1e9


def nvtx_ranges(
    cur: sqlite3.Cursor, prefix: str
) -> dict[int, list[tuple[int, int, str]]]:
    by_tid: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for start, end, text, tid in cur.execute(
        f"SELECT start,end,text,globalTid FROM {NVTX} "
        "WHERE end IS NOT NULL AND text LIKE ? ORDER BY globalTid,start,end",
        (f"{prefix}%",),
    ):
        if tid is None or end <= start:
            continue
        by_tid[int(tid)].append((int(start), int(end), text[len(prefix) :]))
    return by_tid


def correlation_map(
    cur: sqlite3.Cursor, ranges: dict[int, list[tuple[int, int, str]]]
) -> tuple[dict[int, str], int, int]:
    """Map CUDA correlation IDs to the innermost selected NVTX host interval.

    FIDESlib may submit work for separate devices from helper threads.  NVTX
    push/pop ranges are thread-local, but the semantic operator interval on the
    main thread still brackets those helper submissions in global time.  We
    therefore use timestamp containment across threads and separately report
    how many mapped runtime calls came from helper threads.
    """
    if not ranges:
        return {}, 0, 0
    entries = sorted(
        (start, end, label, tid)
        for tid, thread_ranges in ranges.items()
        for start, end, label in thread_ranges
    )
    starts = [item[0] for item in entries]
    mapping: dict[int, str] = {}
    ambiguous = 0
    helper_thread_calls = 0
    query = (
        f"SELECT start,end,globalTid,correlationId FROM {RUNTIME} "
        "WHERE correlationId IS NOT NULL AND start>=? AND start<=? "
        "ORDER BY start,end"
    )
    for start, end, tid, correlation in cur.execute(
        query, (entries[0][0], max(item[1] for item in entries))
    ):
        index = bisect.bisect_right(starts, int(start)) - 1
        candidates: list[tuple[int, int, str, int]] = []
        # Coarse WM_OP ranges are peers.  Looking backward also makes this
        # robust to an explicitly nested diagnostic range with the same prefix.
        while index >= 0 and entries[index][0] <= start:
            item = entries[index]
            if item[0] <= start and end <= item[1]:
                candidates.append(item)
            if item[1] <= start:
                break
            index -= 1
        if not candidates:
            continue
        _, _, label, range_tid = min(
            candidates, key=lambda item: item[1] - item[0]
        )
        if tid != range_tid:
            helper_thread_calls += 1
        correlation = int(correlation)
        previous = mapping.get(correlation)
        if previous is not None and previous != label:
            ambiguous += 1
            continue
        mapping[correlation] = label
    return mapping, ambiguous, helper_thread_calls


def ordered_labels(found: Iterable[str], preferred: tuple[str, ...]) -> list[str]:
    found_set = set(found)
    return [label for label in preferred if label in found_set] + sorted(
        found_set.difference(preferred)
    )


def main() -> None:
    args = parse_args()
    if args.depth_multiplier <= 0:
        raise SystemExit("--depth-multiplier must be positive")
    if not args.trace.is_file():
        raise SystemExit(f"missing trace: {args.trace}")

    db = sqlite3.connect(f"file:{args.trace}?mode=ro", uri=True)
    cur = db.cursor()
    required = (KERNEL, RUNTIME, NVTX)
    missing = [table for table in required if not table_exists(cur, table)]
    if missing:
        raise SystemExit(f"trace is missing required tables: {', '.join(missing)}")

    op_ranges = nvtx_ranges(cur, "WM_OP:")
    subop_ranges = nvtx_ranges(cur, "WM_SUBOP:")
    layer_ranges = nvtx_ranges(cur, "WM_LAYER")
    if not op_ranges:
        raise SystemExit("trace contains no WM_OP:* ranges")
    op_map, op_ambiguous, op_helper_calls = correlation_map(cur, op_ranges)
    subop_map, subop_ambiguous, subop_helper_calls = correlation_map(
        cur, subop_ranges
    )
    layer_map, layer_ambiguous, layer_helper_calls = correlation_map(
        cur, layer_ranges
    )

    devices = [
        int(row[0])
        for row in cur.execute(
            f"SELECT DISTINCT deviceId FROM {KERNEL} ORDER BY deviceId"
        )
    ]
    copy_labels: dict[int, str] = {}
    if table_exists(cur, "ENUM_CUDA_MEMCPY_OPER"):
        copy_labels = dict(cur.execute("SELECT id,label FROM ENUM_CUDA_MEMCPY_OPER"))

    # family -> label -> device -> intervals
    resident: dict[str, dict[str, dict[int, list[tuple[int, int]]]]] = {
        "op": defaultdict(lambda: defaultdict(list)),
        "subop": defaultdict(lambda: defaultdict(list)),
    }
    kernels: dict[str, dict[str, dict[int, list[tuple[int, int]]]]] = {
        "op": defaultdict(lambda: defaultdict(list)),
        "subop": defaultdict(lambda: defaultdict(list)),
    }
    by_kind: dict[
        str, dict[str, dict[str, dict[int, list[tuple[int, int]]]]]
    ] = {
        "op": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
        "subop": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
    }
    all_resident: dict[int, list[tuple[int, int]]] = defaultdict(list)
    assigned: dict[int, list[tuple[int, int]]] = defaultdict(list)
    unassigned: dict[int, list[tuple[int, int]]] = defaultdict(list)
    layer_assigned: dict[int, list[tuple[int, int]]] = defaultdict(list)
    layer_unclassified: dict[int, list[tuple[int, int]]] = defaultdict(list)
    outside_layers: dict[int, list[tuple[int, int]]] = defaultdict(list)
    activity_counts = defaultdict(int)
    h2d_count = 0
    h2d_bytes = 0

    def record(
        start: int, end: int, device: int, correlation: int | None, kind: str
    ) -> None:
        interval = (int(start), int(end))
        device = int(device)
        is_resident = kind != "h2d"
        if is_resident:
            all_resident[device].append(interval)
        label = op_map.get(int(correlation)) if correlation is not None else None
        in_layer = (
            correlation is not None and int(correlation) in layer_map
        )
        if in_layer and is_resident:
            layer_assigned[device].append(interval)
        elif is_resident:
            outside_layers[device].append(interval)
        if label is None:
            if is_resident:
                unassigned[device].append(interval)
            if in_layer and is_resident:
                layer_unclassified[device].append(interval)
        else:
            by_kind["op"][label][kind][device].append(interval)
            if is_resident:
                resident["op"][label][device].append(interval)
                assigned[device].append(interval)
                if kind == "kernel":
                    kernels["op"][label][device].append(interval)
        sublabel = (
            subop_map.get(int(correlation)) if correlation is not None else None
        )
        if sublabel is not None:
            by_kind["subop"][sublabel][kind][device].append(interval)
            if is_resident:
                resident["subop"][sublabel][device].append(interval)
                if kind == "kernel":
                    kernels["subop"][sublabel][device].append(interval)
        activity_counts[kind] += 1

    for start, end, device, correlation in cur.execute(
        f"SELECT start,end,deviceId,correlationId FROM {KERNEL}"
    ):
        record(start, end, device, correlation, "kernel")
    if table_exists(cur, MEMSET):
        for start, end, device, correlation in cur.execute(
            f"SELECT start,end,deviceId,correlationId FROM {MEMSET}"
        ):
            record(start, end, device, correlation, "memset")
    if table_exists(cur, MEMCPY):
        for start, end, device, correlation, copy_kind, byte_count in cur.execute(
            f"SELECT start,end,deviceId,correlationId,copyKind,bytes FROM {MEMCPY}"
        ):
            if copy_labels.get(copy_kind) == "Host-to-Device":
                h2d_count += 1
                h2d_bytes += int(byte_count)
                record(start, end, device, correlation, "h2d")
                continue
            record(start, end, device, correlation, "resident_copy")
    # FIDESlib runs keyswitch ModUp/relinearization as CUDA graphs.  With
    # graph-level tracing Nsight records them only here, never as kernels.
    # Graphs launched outside the decode layers (Nsight 2026.3 records them
    # beyond the capture range) fall into outside_layers via correlation.
    # With --cuda-graph-trace=node the graph kernels are already KERNEL rows
    # (graphNodeId set); whole-graph spans would then add intra-graph idle time.
    kernel_columns = {row[1] for row in cur.execute(f"PRAGMA table_info({KERNEL})")}
    node_level = "graphNodeId" in kernel_columns and cur.execute(
        f"SELECT 1 FROM {KERNEL} WHERE graphNodeId IS NOT NULL AND graphNodeId<>0 LIMIT 1"
    ).fetchone() is not None
    graph_included = (
        args.graph_trace == "auto" and table_exists(cur, GRAPH) and not node_level
    )
    if graph_included:
        for start, end, device, correlation in cur.execute(
            f"SELECT start,end,deviceId,correlationId FROM {GRAPH}"
        ):
            record(start, end, device, correlation, "graph")

    range_sources = {"op": op_ranges, "subop": subop_ranges}

    def family_rows(family: str, preferred: tuple[str, ...]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        host_ranges: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for thread_ranges in range_sources[family].values():
            for start, end, label in thread_ranges:
                host_ranges[label].append((start, end))
        for label in ordered_labels(resident[family], preferred):
            per_device_union = {
                device: union_ns(resident[family][label].get(device, []))
                for device in devices
            }
            per_device_sum = {
                device: sum_ns(resident[family][label].get(device, []))
                for device in devices
            }
            per_device_kernel_union = {
                device: union_ns(kernels[family][label].get(device, []))
                for device in devices
            }
            per_device_metrics: dict[int, dict[str, int]] = {}
            for device in devices:
                kinds = {
                    kind: by_kind[family][label][kind].get(device, [])
                    for kind in ("kernel", "graph", "memset", "resident_copy", "h2d")
                }
                resident_ops = (
                    kinds["kernel"]
                    + kinds["graph"]
                    + kinds["memset"]
                    + kinds["resident_copy"]
                )
                all_ops = resident_ops + kinds["h2d"]
                values: dict[str, int] = {}
                for kind, intervals in kinds.items():
                    values[f"{kind}_count"] = len(intervals)
                    values[f"{kind}_sum_ns"] = sum_ns(intervals)
                    values[f"{kind}_union_ns"] = union_ns(intervals)
                values["resident_op_sum_ns"] = sum_ns(resident_ops)
                values["resident_op_union_ns"] = union_ns(resident_ops)
                values["all_op_sum_ns"] = sum_ns(all_ops)
                values["all_op_union_ns"] = union_ns(all_ops)
                values["all_op_span_ns"] = (
                    max(end for _, end in all_ops)
                    - min(start for start, _ in all_ops)
                    if all_ops
                    else 0
                )
                per_device_metrics[device] = values
            bottleneck = max(devices, key=per_device_union.get)
            rows.append(
                {
                    "label": label,
                    "bottleneck_device": bottleneck,
                    "resident_union_ns": per_device_union[bottleneck],
                    "resident_sum_ns": per_device_sum[bottleneck],
                    "kernel_union_ns": max(per_device_kernel_union.values()),
                    "per_device_resident_union_ns": per_device_union,
                    "per_device_metrics": per_device_metrics,
                    "host_range_count": len(host_ranges[label]),
                    "host_range_sum_ns": sum_ns(host_ranges[label]),
                    "host_range_union_ns": union_ns(host_ranges[label]),
                }
            )
        return rows

    op_rows = family_rows("op", OP_ORDER)
    subop_rows = family_rows("subop", SUBOP_ORDER)
    total_by_device = {device: union_ns(all_resident[device]) for device in devices}
    assigned_by_device = {device: union_ns(assigned[device]) for device in devices}
    unassigned_by_device = {device: union_ns(unassigned[device]) for device in devices}
    layer_by_device = {device: union_ns(layer_assigned[device]) for device in devices}
    layer_unclassified_by_device = {
        device: union_ns(layer_unclassified[device]) for device in devices
    }
    outside_layers_by_device = {
        device: union_ns(outside_layers[device]) for device in devices
    }
    headline_device = max(devices, key=total_by_device.get)
    layer_device = max(devices, key=layer_by_device.get)
    headline_ns = total_by_device[headline_device]
    layer_ns = layer_by_device[layer_device]
    row_sum_ns = sum(row["resident_union_ns"] for row in op_rows)
    attributed_union_ns = max(assigned_by_device.values())

    print(f"trace={args.trace}")
    print(
        "accounting=kernels + CUDA-graph executions (unless --graph-trace off) + memsets + D2D/P2P copies; H2D excluded; "
        "CUDA-runtime correlation assigns GPU work to NVTX operators"
    )
    print(
        f"ranges=WM_OP:{sum(map(len, op_ranges.values()))} "
        f"WM_SUBOP:{sum(map(len, subop_ranges.values()))} "
        f"WM_LAYER:{sum(map(len, layer_ranges.values()))} "
        f"correlations={len(op_map)} ambiguous={op_ambiguous} "
        f"helper_thread_calls={op_helper_calls}"
    )
    print(
        "operator                          NL2 max-device  GPU  full-depth(x"
        f"{args.depth_multiplier:g})   share(row-sum)  kernel-union   H2D-union  host-range"
    )
    for row in op_rows:
        value = row["resident_union_ns"]
        print(
            f"{row['label']:<33} {seconds(value):>11.6f}s  "
            f"{row['bottleneck_device']:>3}  "
            f"{seconds(value) * args.depth_multiplier:>14.6f}s  "
            f"{(100.0 * value / row_sum_ns if row_sum_ns else 0):>7.2f}%  "
            f"{seconds(row['kernel_union_ns']):>11.6f}s  "
            f"{seconds(row['per_device_metrics'][row['bottleneck_device']]['h2d_union_ns']):>10.6f}s  "
            f"{seconds(row['host_range_sum_ns']):>10.6f}s"
        )
    print("nested selective-scan suboperators (not additive to rows above):")
    for row in subop_rows:
        value = row["resident_union_ns"]
        print(
            f"  {row['label']:<31} {seconds(value):>11.6f}s  "
            f"GPU{row['bottleneck_device']}  "
            f"full-depth={seconds(value) * args.depth_multiplier:.6f}s"
        )
    print(
        f"top_level_row_sum: NL2={seconds(row_sum_ns):.6f}s "
        f"full_depth={seconds(row_sum_ns) * args.depth_multiplier:.6f}s"
    )
    print(
        f"attributed_op_union: NL2={seconds(attributed_union_ns):.6f}s "
        f"full_depth={seconds(attributed_union_ns) * args.depth_multiplier:.6f}s"
    )
    print(
        f"capture_resident_union: GPU{headline_device} NL2={seconds(headline_ns):.6f}s "
        f"full_depth={seconds(headline_ns) * args.depth_multiplier:.6f}s"
    )
    print(
        f"layer_range_union: GPU{layer_device} NL2={seconds(layer_ns):.6f}s "
        f"full_depth={seconds(layer_ns) * args.depth_multiplier:.6f}s "
        f"module_coverage={100.0 * assigned_by_device[layer_device] / layer_ns:.3f}%"
    )
    print(
        f"coverage_on_headline_device={100.0 * assigned_by_device[headline_device] / headline_ns:.3f}% "
        f"unassigned_union={seconds(unassigned_by_device[headline_device]):.6f}s "
        f"layer_unclassified={seconds(layer_unclassified_by_device[layer_device]):.6f}s "
        f"outside_layers={seconds(outside_layers_by_device[headline_device]):.6f}s "
        f"H2D_excluded=count:{h2d_count},bytes:{h2d_bytes}"
    )
    print(
        f"headline=layer_range_union graph_trace_included={int(graph_included)} "
        f"node_level_graph_kernels={int(node_level)} "
        f"NL2={seconds(layer_ns):.6f}s full_depth={seconds(layer_ns) * args.depth_multiplier:.6f}s"
    )
    print(
        "note=row-sum can exceed attributed union when independently launched "
        "operators overlap on GPU streams; capture union is the non-additive headline"
    )

    if args.json:
        payload = {
            "trace": str(args.trace),
            "depth_multiplier": args.depth_multiplier,
            "graph_trace_included": graph_included,
            "node_level_graph_kernels": node_level,
            "headline": "layer_range_union",
            "headline_ns": layer_ns,
            "range_counts": {
                "op": sum(map(len, op_ranges.values())),
                "subop": sum(map(len, subop_ranges.values())),
            },
            "correlations": {
                "op": len(op_map),
                "op_ambiguous": op_ambiguous,
                "op_helper_thread_calls": op_helper_calls,
                "subop": len(subop_map),
                "subop_ambiguous": subop_ambiguous,
                "subop_helper_thread_calls": subop_helper_calls,
                "layer": len(layer_map),
                "layer_ambiguous": layer_ambiguous,
                "layer_helper_thread_calls": layer_helper_calls,
            },
            "activities": dict(activity_counts),
            "h2d_excluded": {"count": h2d_count, "bytes": h2d_bytes},
            "operators": op_rows,
            "suboperators": subop_rows,
            "top_level_row_sum_ns": row_sum_ns,
            "attributed_op_union_ns": attributed_union_ns,
            "capture_resident_union_ns": headline_ns,
            "capture_headline_device": headline_device,
            "layer_range_union_ns": layer_ns,
            "layer_range_headline_device": layer_device,
            "coverage_on_headline_device": (
                assigned_by_device[headline_device] / headline_ns
            ),
            "per_device_capture_union_ns": total_by_device,
            "per_device_assigned_union_ns": assigned_by_device,
            "per_device_unassigned_union_ns": unassigned_by_device,
            "per_device_layer_union_ns": layer_by_device,
            "per_device_layer_unclassified_union_ns": layer_unclassified_by_device,
            "per_device_outside_layer_union_ns": outside_layers_by_device,
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
