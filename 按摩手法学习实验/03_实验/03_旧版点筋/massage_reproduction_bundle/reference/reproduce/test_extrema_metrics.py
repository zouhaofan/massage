import itertools
import unittest

import numpy as np

from extrema_metrics import detect_events, event_scores, match_events


def events(times, kinds=None, forces=None):
    kinds = kinds if kinds is not None else ["peak"]*len(times)
    forces = forces if forces is not None else [20.0]*len(times)
    return [{"time_pct": float(t), "kind": k, "force_N": float(f)} for t, k, f in zip(times, kinds, forces)]


class ExtremaMetricTest(unittest.TestCase):
    def test_detector_preserves_previous_thresholds(self):
        t = np.linspace(0, 1, 201)
        y = 20+3*np.cos(8*np.pi*t)
        detected = detect_events(y, t)
        self.assertEqual(sum(e["kind"] == "peak" for e in detected), 3)
        self.assertEqual(sum(e["kind"] == "trough" for e in detected), 4)
        self.assertTrue(all(0 < e["index"] < 200 for e in detected))
        self.assertEqual(detect_events(20+.1*np.sin(8*np.pi*t), t), [])

    def test_plateau_and_endpoints(self):
        y = np.zeros(201)
        y[90:111] = 3
        detected = detect_events(y, np.linspace(0, 1, 201))
        self.assertEqual([e["index"] for e in detected], [100])

    def test_example_amplitude_mae(self):
        kinds = ["peak", "trough", "peak", "trough"]
        truth = events([20, 35, 55, 70], kinds, [25, 20, 28, 19])
        pred = events([21, 34, 56, 71], kinds, [24, 22, 26, 20])
        scores = event_scores(pred, truth, match_events(pred, truth))
        self.assertEqual(scores["extrema_mae_N"], 1.5)
        self.assertEqual(scores["f1"], 1)

    def test_missing_and_extra_not_ignored(self):
        pred, truth = events([20, 70]), events([20, 40, 55])
        scores = event_scores(pred, truth, match_events(pred, truth))
        self.assertEqual(scores["matched_events"], 1)
        self.assertEqual(scores["missed_events"], 2)
        self.assertEqual(scores["extra_events"], 1)
        self.assertAlmostEqual(scores["f1"], .4)

    def test_empty_matching_is_not_zero_error(self):
        for p, t, f1 in (([], events([20]), 0), (events([20]), [], 0),
                         (events([10]), events([30]), 0)):
            scores = event_scores(p, t, match_events(p, t))
            self.assertTrue(np.isnan(scores["extrema_mae_N"]))
            self.assertEqual(scores["f1"], f1)
        self.assertTrue(np.isnan(event_scores([], [], [])["f1"]))

    def test_types_tolerance_and_force_independence(self):
        truth = events([20, 30], ["peak", "trough"])
        pred = events([25, 36], ["peak", "trough"], [9999, -9999])
        self.assertEqual(match_events(pred, truth, 5), [(0, 0)])
        self.assertEqual(match_events(pred, truth, 4.99), [])
        changed = events([25, 36], ["peak", "trough"], [-9999, 9999])
        self.assertEqual(match_events(changed, truth, 5), [(0, 0)])
        self.assertEqual(match_events(events([20], ["trough"]), events([20], ["peak"])), [])

    def test_global_matching_not_greedy_nearest(self):
        pred, truth = events([3, 5]), events([0, 4])
        self.assertEqual(match_events(pred, truth, 3), [(0, 0), (1, 1)])
        self.assertEqual(match_events(events([0, 2]), events([1]), 2), [(0, 0)])

    def test_against_exhaustive_matching(self):
        rng = np.random.default_rng(71)
        for _ in range(30):
            pred = events(sorted(rng.choice(21, 4, replace=False)), rng.choice(["peak", "trough"], 4))
            truth = events(sorted(rng.choice(21, 4, replace=False)), rng.choice(["peak", "trough"], 4))
            candidates = []
            for size in range(5):
                for pi in itertools.combinations(range(4), size):
                    for ti in itertools.combinations(range(4), size):
                        pairs = tuple(zip(pi, ti))
                        if all(pred[p]["kind"] == truth[t]["kind"] and abs(pred[p]["time_pct"]-truth[t]["time_pct"]) <= 5 for p, t in pairs):
                            candidates.append((size, sum(abs(pred[p]["time_pct"]-truth[t]["time_pct"]) for p, t in pairs), pairs))
            expected = min(candidates, key=lambda v: (-v[0], v[1], v[2]))[2]
            self.assertEqual(match_events(pred, truth), list(expected))


if __name__ == "__main__":
    unittest.main()
