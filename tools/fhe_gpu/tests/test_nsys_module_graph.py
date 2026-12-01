"""Graph-execution accounting in nsys_decode_module_time_graph.py (synthetic traces)."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HARV = Path(__file__).resolve().parents[1] / "nsys_decode_module_time_graph.py"


def make_trace(path: Path, with_graph: bool = True, with_node: bool = False) -> None:
    db = sqlite3.connect(path)
    c = db.cursor()
    c.execute("CREATE TABLE NVTX_EVENTS(start INT,end INT,text TEXT,globalTid INT)")
    c.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INT,end INT,globalTid INT,correlationId INT)")
    c.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INT,end INT,deviceId INT,correlationId INT)")
    c.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start INT,end INT,deviceId INT,correlationId INT)")
    for start, end, text in [
        (0, 1000, "WM_LAYER0"),
        (0, 1000, "WM_OP:selective_scan"),
        (0, 1000, "WM_SUBOP:state_update_readout"),
    ]:
        c.execute("INSERT INTO NVTX_EVENTS VALUES(?,?,?,1)", (start, end, text))
    for corr, start in [(1, 10), (2, 20), (3, 5000)]:
        c.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,1,?)", (start, start + 1, corr))
    c.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(100,200,0,1)")  # 100 ns resident kernel
    if with_graph:
        c.execute("INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES(300,600,0,2)")  # 300 ns, launched in window
        c.execute("INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES(7000,9000,0,3)")  # launched outside window
    if with_node:
        c.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(350,450,0,2)")  # graph node inside the graph span
    db.commit()
    db.close()


def run(path: Path, *extra: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "o.json"
        subprocess.run(
            [sys.executable, str(HARV), str(path), "--depth-multiplier", "1", "--json", str(out), *extra],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(out.read_text())


class GraphTraceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "t.sqlite"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_graph_in_window_counted(self) -> None:
        make_trace(self.path)
        result = run(self.path)
        self.assertTrue(result["graph_trace_included"])
        self.assertEqual(result["headline"], "layer_range_union")
        self.assertEqual(result["headline_ns"], 400)

    def test_outside_window_graph_excluded(self) -> None:
        make_trace(self.path)
        self.assertEqual(run(self.path)["layer_range_union_ns"], 400)

    def test_graph_off_matches_legacy(self) -> None:
        make_trace(self.path)
        result = run(self.path, "--graph-trace", "off")
        self.assertFalse(result["graph_trace_included"])
        self.assertEqual(result["headline_ns"], 100)

    def test_graph_and_node_overlap_not_double_counted(self) -> None:
        make_trace(self.path, with_node=True)
        self.assertEqual(run(self.path)["headline_ns"], 400)

    def test_node_level_trace_ignores_graph_spans(self) -> None:
        # --cuda-graph-trace=node: graph kernels carry graphNodeId; whole-graph
        # spans (which include idle time inside the graph) must not be added.
        make_trace(self.path, with_node=True)
        db = sqlite3.connect(self.path)
        db.execute("ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN graphNodeId INT")
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=7 WHERE correlationId=2")
        db.commit()
        db.close()
        result = run(self.path)
        self.assertFalse(result["graph_trace_included"])
        self.assertEqual(result["headline_ns"], 200)  # kernel 100 ns + node kernel 100 ns


if __name__ == "__main__":
    unittest.main()
