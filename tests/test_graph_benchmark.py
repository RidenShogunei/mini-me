"""Metric checks for the offline graph benchmark. No retrieval I/O."""

import unittest

from mini_me.memory.graph_benchmark import aggregate, grade, quality


class Case:
    def __init__(self, need=(), conflict=False):
        self.need = tuple(need)
        self.conflict = conflict


class Ev:
    def __init__(self, ids=(), conflict=False):
        self.cards = tuple(type("Card", (), {"id": i})() for i in ids)
        self.conflict = conflict


def row(need=(), conflict=False, base=(), graph=(), base_conflict=False, graph_conflict=False, base_ms=1.0, graph_ms=2.0):
    case = Case(need, conflict)
    return {
        "case": case,
        "need": case.need,
        "conflict": conflict,
        "base": grade(case, Ev(base, base_conflict)),
        "graph": grade(case, Ev(graph, graph_conflict)),
        "base_ms": base_ms,
        "graph_ms": graph_ms,
    }


class GraphBenchmarkMetricsTest(unittest.TestCase):
    def test_grade_complete_coverage(self):
        case = Case(("a", "b"))
        self.assertFalse(grade(case, Ev(("a",)))["complete"])
        self.assertTrue(grade(case, Ev(("b", "a", "z")))["complete"])
        self.assertEqual(grade(case, Ev(("b", "a", "z")))["hits"], 3)

    def test_need_blank_conflict_and_pairs(self):
        report = aggregate([
            row(("a", "b"), base=("a",), graph=("b", "a"), base_ms=4, graph_ms=8),
            row(base=("x", "y"), graph=(), base_ms=2, graph_ms=6),
            row(conflict=True, base_conflict=False, graph_conflict=True, base_ms=10, graph_ms=1),
            row(("c",), base=("c",), graph=(), base_ms=1, graph_ms=3),
        ])
        self.assertEqual(report["cases"], 4)
        self.assertEqual(report["need"], {"n": 2, "baseline_complete": 1, "graph_complete": 1})
        self.assertEqual(report["no_need"], {"n": 2, "baseline_hits": 1, "graph_hits": 0})
        self.assertEqual(report["conflict"]["n"], 1)
        self.assertEqual(report["conflict"]["baseline_accuracy"], 0)
        self.assertEqual(report["conflict"]["graph_accuracy"], 1)
        self.assertEqual(report["paired"], {"wins": 3, "losses": 1, "ties": 0})
        self.assertEqual(report["timings_ms"]["baseline"]["p50"], 3)
        self.assertEqual(report["timings_ms"]["graph"]["max"], 8)

    def test_tie_and_conflict_quality(self):
        case = Case(conflict=True)
        arm = grade(case, Ev(conflict=True))
        self.assertEqual(quality(case, arm), 1)
        self.assertEqual(quality(case, grade(case, Ev(("a",), conflict=True))), 0)
        report = aggregate([row(("a",), base=("a",), graph=("a", "extra"), base_ms=1, graph_ms=1)])
        self.assertEqual(report["paired"], {"wins": 0, "losses": 1, "ties": 0})
        same = aggregate([row(("a",), base=("a",), graph=("a",), base_ms=5, graph_ms=5)])
        self.assertEqual(same["paired"]["ties"], 1)
        self.assertEqual(same["need"]["baseline_complete"], 1)
        self.assertIsNone(same["conflict"]["baseline_accuracy"])

    def test_empty(self):
        report = aggregate([])
        self.assertEqual(report["cases"], 0)
        self.assertEqual(report["paired"], {"wins": 0, "losses": 0, "ties": 0})
        self.assertIsNone(report["timings_ms"]["baseline"]["p50"])


if __name__ == "__main__":
    unittest.main()
