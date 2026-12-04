"""Event-level waveform metrics, with no fitting or force-dependent pairing."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import find_peaks


def detect_events(curve, t):
    curve, t = np.asarray(curve, float), np.asarray(t, float)
    if curve.shape != t.shape or curve.ndim != 1 or not np.isfinite(curve).all():
        raise ValueError("Invalid force curve")
    if not np.all(np.diff(t) > 0) or not np.allclose(np.diff(t), t[1]-t[0]):
        raise ValueError("Uniform increasing normalized time required")
    if not np.isclose(t[0], 0) or not np.isclose(t[-1], 1):
        raise ValueError("Expected normalized interval [0,1]")
    distance = max(1, int(round(.08*(len(t)-1))))
    events = []
    for kind, sign in (("peak", 1), ("trough", -1)):
        indices, properties = find_peaks(sign*curve, prominence=1.0, distance=distance)
        for i, prominence in zip(indices, properties["prominences"]):
            events.append({"kind": kind, "index": int(i), "time_pct": float(t[i]*100),
                           "force_N": float(curve[i]), "prominence_N": float(prominence)})
    return sorted(events, key=lambda e: (e["time_pct"], e["kind"]))


def match_events(predicted, target, tolerance_pct=5.0):
    if not np.isfinite(tolerance_pct) or tolerance_pct < 0:
        raise ValueError("Invalid matching tolerance")
    for events in (predicted, target):
        times = [e["time_pct"] for e in events]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Events must be strictly ordered in time")

    @lru_cache(None)
    def visit(i, j):
        if i == len(predicted) or j == len(target):
            return (0, 0.0, ())
        choices = [visit(i+1, j), visit(i, j+1)]
        dt = abs(predicted[i]["time_pct"]-target[j]["time_pct"])
        if predicted[i]["kind"] == target[j]["kind"] and dt <= tolerance_pct+1e-9:
            count, cost, pairs = visit(i+1, j+1)
            choices.append((count+1, cost+dt, ((i, j),)+pairs))
        return min(choices, key=lambda value: (-value[0], value[1], value[2]))

    return list(visit(0, 0)[2])


def event_scores(predicted, target, pairs):
    pi, ti = [p for p, _ in pairs], [q for _, q in pairs]
    if len(set(pi)) != len(pi) or len(set(ti)) != len(ti):
        raise ValueError("Events may only be used once")
    differences = [abs(predicted[p]["force_N"]-target[q]["force_N"]) for p, q in pairs]
    times = [abs(predicted[p]["time_pct"]-target[q]["time_pct"]) for p, q in pairs]
    count, npred, ntrue = len(pairs), len(predicted), len(target)
    mean = lambda values: float(np.mean(values)) if len(values) else float("nan")
    result = {"extrema_mae_N": mean(differences), "matched_time_mae_pct": mean(times),
        "matched_events": count, "predicted_events": npred, "true_events": ntrue,
        "missed_events": ntrue-count, "extra_events": npred-count,
        "precision": count/npred if npred else float("nan"),
        "recall": count/ntrue if ntrue else float("nan"),
        "f1": 2*count/(npred+ntrue) if npred+ntrue else float("nan")}
    for kind in ("peak", "trough"):
        subpairs = [(p, q) for p, q in pairs if predicted[p]["kind"] == kind]
        assert all(predicted[p]["kind"] == target[q]["kind"] for p, q in subpairs)
        result[kind+"_mae_N"] = mean([abs(predicted[p]["force_N"]-target[q]["force_N"]) for p, q in subpairs])
        result["matched_"+kind+"s"] = len(subpairs)
        result["true_"+kind+"s"] = sum(e["kind"] == kind for e in target)
        result["predicted_"+kind+"s"] = sum(e["kind"] == kind for e in predicted)
    return result
