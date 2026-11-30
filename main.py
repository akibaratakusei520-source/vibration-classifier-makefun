#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one case ({"timestamps": [...], "values": [...]}) from every .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} to the matching
.out file in MAKEFUN_OUTPUT_DIR.

Method, in the brief's own order:

1.  Split the readings into active ones and low inactive (floor) readings. The
    floor is the level the sensor idles at; a reading counts as active when it
    sits clearly above that floor. Glitches still count as active readings.
2.  Rules A and B: fewer than 15 active readings, or an active span under 14
    days, is insufficient_data whatever the shape.
3.  On the active series, remove isolated glitches (a reading far from the
    median of its neighbours, which agree with each other), then follow the
    baseline with a rolling median so cycles and heavy-tailed noise wash out.
4.  Find the first sustained departure of the baseline from its starting level.
    What happens after it decides the label: it comes back down and stays down
    (spike_recovery), it levels off at the new height (step_stable), or it
    keeps climbing to the end (sustained_rise). No sustained departure is
    no_change.
5.  Rule C and the confirmation gates: a departure only at the very end, with
    too few elevated readings or too short a span on either side to confirm,
    is insufficient_data, as is the ambiguous band between C and confirmation.

The onset reported is the midpoint between the last pre-departure active
reading and the first active reading at or after the departure, which is the
middle of the bracketing interval the scorer allows.
"""

import json
import math
import os
import sys

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")


def median(xs):
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def quantile(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    pos = q * (len(sorted_xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def split_active(values):
    """Boolean mask: True where a reading is an active (non-floor) reading."""
    sv = sorted(values)
    floor = quantile(sv, 0.10)
    med = median(values)
    top = quantile(sv, 0.90)
    # The floor cluster hugs the minimum; the active band sits around the
    # median. A threshold a third of the way from the floor to the median
    # separates them when both exist; when nothing idles, everything is active.
    if med - floor <= 0.05 * max(top - floor, 1e-12):
        return [True] * len(values)
    threshold = floor + 0.30 * (med - floor)
    return [v > threshold for v in values]


def deglitch(ts, vs):
    """Drop isolated one-reading glitches from an active series.

    A reading is a glitch when it sits far from the median of its two
    neighbours on each side and those neighbours agree with each other.
    Returns (kept_ts, kept_vs, glitch_flags aligned with the input).
    """
    n = len(vs)
    keep = [True] * n
    if n < 5:
        return ts, vs, keep
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        neigh = [vs[j] for j in range(lo, hi) if j != i]
        if len(neigh) < 3:
            continue
        centre = median(neigh)
        spread = median([abs(x - centre) for x in neigh]) * 1.4826
        scale = max(spread, 0.06 * max(centre, 1e-9), 1e-9)
        if abs(vs[i] - centre) > 6.0 * scale:
            # Only isolated: a neighbour far from centre too means a real move.
            far = sum(1 for x in neigh if abs(x - centre) > 6.0 * scale)
            if far == 0:
                keep[i] = False
    kts = [t for t, k in zip(ts, keep) if k]
    kvs = [v for v, k in zip(vs, keep) if k]
    return kts, kvs, keep


def rolling_median(vs, half=3):
    n = len(vs)
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(vs[lo:hi]))
    return out


def classify(timestamps, values):
    n = len(values)
    active = split_active(values)
    at = [t for t, a in zip(timestamps, active) if a]
    av = [v for v, a in zip(values, active) if a]

    # Rules A and B, on active readings with glitches counted.
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    ts, vs, _ = deglitch(at, av)
    if len(ts) < 12:
        return "no_change", None
    base = rolling_median(vs)

    # Starting level: the level the series settles at near its start. A
    # restart transient starts high and decays within the first stretch, so
    # the estimate reads the lower half of the first 40% of the baseline:
    # transients and early bumps sit in the upper half and are ignored.
    head = base[:max(10, int(len(base) * 0.4))]
    lower_half = sorted(head)[:max(3, len(head) // 2)]
    level0 = median(lower_half)

    resid = [v - b for v, b in zip(vs, base)]
    resid_med = median(resid)
    sigma = 1.4826 * median([abs(r - resid_med) for r in resid])
    delta = max(0.13 * level0, 4.0 * sigma, 1e-9)

    # First sustained departure. A step may arrive along a finite ramp, and
    # its onset is when the transition begins, so the trigger sits at a third
    # of the full delta; the departure is real only if the baseline goes on
    # to cross the full delta and does not fall back to the starting level.
    # Find the departure as a run of the baseline above the full delta that
    # stays up: at least a few readings deep, and still up five days later.
    # A start-of-series transient fails the stay, and a bump that subsides
    # never opens a run at all.
    dep_full = None
    i = 6
    while i < len(base):
        if base[i] <= level0 + delta:
            i += 1
            continue
        stay = base[i:i + 6]
        m = i
        while m < len(base) and ts[m] < ts[i] + 5.0:
            m += 1
        # The raw readings must support the crossing too: a brief burst of
        # a few readings (a restart transient) inflates the rolling median
        # for a stretch, but most of the next ten raw readings stay low.
        support = sum(1 for x in vs[i:i + 10] if x > level0 + 0.75 * delta)
        if (len(stay) < 3 or min(stay) > level0 + 0.5 * delta) and (
            m >= len(base) or base[m] > level0 + 0.5 * delta
        ) and support >= 7:
            dep_full = i
            break
        i += 1
    if dep_full is None:
        return "no_change", None

    # Walk back down the climb to where it left the starting level: the
    # ramp's first lift. The readings just before that lift must themselves
    # sit at the starting level, else the "lift" is a transient's tail.
    dep_early = dep_full
    k = dep_full
    while k > 6 and base[k - 1] > level0 + 0.2 * delta:
        k -= 1
        if base[k] > level0 + 0.35 * delta:
            dep_early = k
    if median(base[dep_early - 6:dep_early]) > level0 + 0.35 * delta:
        dep_early = dep_full

    # One ramp or two stages? A long flat stretch between the first lift and
    # the full crossing means the early lift was a separate stage, and the
    # change begins at the crossing; a steady ramp begins at the first lift.
    dep = dep_full
    if dep_early is not None and dep_early < dep_full:
        run_start = None
        plateau = False
        for k in range(dep_early, dep_full):
            if run_start is None:
                run_start = k
            seg = base[run_start:k + 1]
            if max(seg) - min(seg) > max(0.15 * delta, 2.0 * sigma):
                run_start = k
                seg = base[k:k + 1]
            if len(seg) >= 5 or (len(seg) >= 3 and ts[k] - ts[run_start] >= 6.0):
                plateau = True
                break
        if not plateau:
            dep = dep_early

    onset_time = (ts[dep - 1] + ts[dep]) / 2.0 if dep > 0 else ts[0]

    pre_n = dep
    post = base[dep:]
    post_ts = ts[dep:]

    # Recovery: the baseline comes back down toward the starting level and
    # the last stretch stays there. "Mostly" counts: the tail may settle a
    # little above where it started, as long as it has given back most of
    # the elevation.
    tail_n = max(4, len(base) // 5)
    peak = max(post)
    tail_med = median(base[-tail_n:])
    recovered = tail_med <= level0 + 0.45 * (peak - level0) and max(base[-tail_n:]) <= level0 + 1.1 * delta
    if recovered and peak > level0 + delta:
        label = "spike_recovery"
    else:
        # Step or rise: compare the last stretch with the stretch just after
        # the departure. Still climbing means a rise; level means a step.
        early_post = median(post[:max(3, len(post) // 3)])
        late_post = median(post[-max(3, len(post) // 3):])
        if late_post > early_post + max(0.10 * level0, 2.5 * sigma) and base[-1] >= max(post) - delta:
            label = "sustained_rise"
        else:
            label = "step_stable"

    # Rule C: a clear upward departure only at the very end, with 2 to 5
    # elevated active readings (glitches excluded) and a short tail window.
    elevated = len(post)
    if label in ("sustained_rise", "step_stable"):
        if 2 <= elevated <= 5:
            mid = onset_time
            if ts[-1] - mid < 7.0:
                return "insufficient_data", None
        # The ambiguous band between C and confirmation.
        if elevated == 6 or (7.0 <= post_ts[-1] - post_ts[0] < 14.0 and label != "spike_recovery"):
            return "insufficient_data", None

    # Confirmation gates: enough readings, spanning enough time, on both
    # sides of the onset. For a spike the post group must also recover, which
    # the label already required.
    pre_span = ts[dep - 1] - ts[0] if dep > 0 else 0.0
    post_span = post_ts[-1] - post_ts[0] if post_ts else 0.0
    if pre_n < 6 or pre_span < 10.0:
        return "insufficient_data", None
    if len(post) < 7 or post_span < 14.0:
        return "insufficient_data", None

    return label, onset_time


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in sorted(os.listdir(INPUT_DIR)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as fh:
            case = json.loads(fh.readline())
        label, onset = classify(case["timestamps"], case["values"])
        answer = {"label": label, "onset_time": onset}
        with open(os.path.join(OUTPUT_DIR, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
