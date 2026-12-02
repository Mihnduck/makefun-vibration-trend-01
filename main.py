#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads every .in file in MAKEFUN_INPUT_DIR (default /input): one JSON line with
keys "timestamps" and "values" (equal-length arrays). Writes one JSON line per
case to MAKEFUN_OUTPUT_DIR (default /output), same stem, keys "label" and
"onset_time".

Labels: sustained_rise | step_stable | spike_recovery | no_change |
insufficient_data. Onset is a finite number inside the input time range for
change labels, else null.

Method (all from scratch, stdlib only):
  1. Separate inactive "floor" readings from active readings: inactive
     periods log low floor values, so find the largest gap between consecutive
     sorted log-values. Split there when the gap is large (> ln 5), or when
     it is moderate (> ln 1.35) and the lower cluster is interleaved in time
     with the upper one (a genuine step is time-separated, floor readings are
     scattered through the timeline).
  2. Remove isolated sensor glitches: runs of <= 2 consecutive readings that
     deviate > 2.5x from the local median AND whose surrounding levels agree
     (a real step stays high afterwards, a glitch returns to the same level).
     Glitch timestamps are kept for rules A/B (they count as active).
  3. Rules A/B on active readings (glitches included): < 15 active readings,
     or active span < 14 days -> insufficient_data.
  4. Changepoint: Welch t-test on log-values over every split (prefix sums,
     O(n)), requiring >= 6 readings before spanning >= 10 days and >= 7
     after spanning >= 14 days. A split only counts as a confirmed change
     when |t| > 5 and the log-mean shift exceeds ln(1.25).
  5. Onset: if the post-split segment is flat -> midpoint between the last
     pre-split and first post-split reading (step). If it rises -> fit a line
     to the post-split log-values and take where it crosses the baseline
     level (rise). For a spike -> walk back from the split to the first
     reading exceeding 1.3x baseline.
  6. Shape: if the post-onset tail returns near baseline while the peak was
     high -> spike_recovery. Else if the post segment (excluding the first
     25%, which may hold a step ramp) still rises -> sustained_rise. Else
     -> step_stable.
  7. Rule C (only when no confirmed change was found): a clear upward
     departure only at the very end, with 2-5 elevated active readings and
     (last_active_t - midpoint(last pre-departure active t, first elevated
     tail t)) < 7 days -> insufficient_data. Otherwise -> no_change.
"""
import json
import math
import os
import sys

LN5 = math.log(5.0)
LN135 = math.log(1.35)
LN16 = math.log(1.6)
MIN_SHIFT = math.log(1.12)  # smallest real level shift (a 1.2x step is real)


def breakpoint_search(ts, logs, k):
    """Best two-line breakpoint (a line before, a line after).

    The onset is a kink: the baseline may drift slowly (a flat model would
    fire early on the drift), so fit a line to each side and minimise the
    total SSE. A step is a level jump between the two lines; a rise is a
    slope change. Returns the breakpoint index b (first post-breakpoint
    reading). Prefix sums make every candidate O(1), so the search is O(n).
    """
    n = len(logs)
    s_t = [0.0] * (n + 1)
    s_y = [0.0] * (n + 1)
    s_tt = [0.0] * (n + 1)
    s_ty = [0.0] * (n + 1)
    s_yy = [0.0] * (n + 1)
    for i in range(n):
        t, y = ts[i], logs[i]
        s_t[i + 1] = s_t[i] + t
        s_y[i + 1] = s_y[i] + y
        s_tt[i + 1] = s_tt[i] + t * t
        s_ty[i + 1] = s_ty[i] + t * y
        s_yy[i + 1] = s_yy[i] + y * y

    def line_sse(a, b):
        nn = b - a
        if nn < 2:
            return 0.0
        sx = s_t[b] - s_t[a]
        sy = s_y[b] - s_y[a]
        sxx = s_tt[b] - s_tt[a]
        sxy = s_ty[b] - s_ty[a]
        syy = s_yy[b] - s_yy[a]
        denom = nn * sxx - sx * sx
        if denom <= 1e-12:
            return max(0.0, syy - sy * sy / nn)
        slope = (nn * sxy - sx * sy) / denom
        inter = (sy - slope * sx) / nn
        return max(0.0, syy - inter * sy - slope * sxy)

    lo = max(6, k - n // 3)
    hi = min(n - 7, k + n // 3)
    stride = max(1, n // 2000)
    best_b, best_sse = None, None
    for b in range(lo, hi + 1, stride):
        if ts[b - 1] - ts[0] < 10.0 or ts[-1] - ts[b] < 14.0:
            continue
        sse = line_sse(0, b) + line_sse(b, n)
        if best_sse is None or sse < best_sse:
            best_b, best_sse = b, sse
    if best_b is not None:
        for b in range(max(lo, best_b - stride),
                       min(hi, best_b + stride) + 1):
            if ts[b - 1] - ts[0] < 10.0 or ts[-1] - ts[b] < 14.0:
                continue
            sse = line_sse(0, b) + line_sse(b, n)
            if sse < best_sse:
                best_b, best_sse = b, sse
    return best_b


def floor_split(ts, vs):
    """Return (active_ts, active_vs) after removing floor readings.

    ts/vs are sorted by time. Floor readings are the low cluster separated
    from the active cluster by the largest gap in sorted log-values.
    """
    n = len(vs)
    if n < 2:
        return ts, vs
    logs = [math.log(v) for v in vs]
    order = sorted(range(n), key=lambda i: logs[i])
    best_gap, best_k = 0.0, -1
    for k in range(n - 1):
        g = logs[order[k + 1]] - logs[order[k]]
        if g > best_gap:
            best_gap, best_k = g, k
    if best_gap <= LN135:
        return ts, vs
    low = set(order[: best_k + 1])
    high = order[best_k + 1:]
    # the upper cluster must be a real cluster, not a few scattered
    # outliers: >= 4 readings and either >= 5% of the series or
    # concentrated in < half the time span (a short active tail after a
    # long inactive period is real; a few high outliers scattered over
    # the whole timeline are not)
    if len(high) < 4:
        return ts, vs
    total_span = ts[-1] - ts[0]
    high_span = max(ts[i] for i in high) - min(ts[i] for i in high)
    if len(high) < 0.05 * n and high_span >= 0.5 * total_span:
        return ts, vs
    if best_gap > LN5:
        split = True
    else:
        # moderate gap: a high cluster that occupies a small time span
        # and is followed by a return to the low level is an excursion
        # (a spike), not the active series -- the low level is the
        # baseline it returns to, not a floor
        high_span = max(ts[i] for i in high) - min(ts[i] for i in high)
        high_end = max(ts[i] for i in high)
        return_frac = (sum(1 for i in low if ts[i] > high_end)
                       / len(low))
        total_span = ts[-1] - ts[0]
        if high_span < 0.5 * total_span and return_frac > 0.2:
            return ts, vs
        # otherwise floor only if the low cluster is interleaved in
        # time with the high cluster (a genuine step is time-separated)
        t_first_high = ts[high[0]]
        after = sum(1 for i in low if ts[i] > t_first_high)
        split = after > 0.2 * len(low)
    if not split:
        return ts, vs
    keep = [i for i in range(n) if i not in low]
    return [ts[i] for i in keep], [vs[i] for i in keep]


def remove_glitches(ts, vs):
    """Return (ts_clean, vs_clean) with isolated glitch runs removed.

    A glitch is a run of <= 2 consecutive readings bounded by two large
    jumps in log space (each > ln 2.5) of opposite sign that cancel within
    ln 1.5 (the level before the run agrees with the level after it). A
    real step has one jump and no return; a rise or spike has small
    per-reading jumps. Pure differences, O(n), no per-reading sort.
    """
    n = len(vs)
    if n < 5:
        return ts, vs
    logs = [math.log(v) for v in vs]
    jump = math.log(2.5)
    cancel = math.log(1.5)
    keep = [True] * n
    i = 1
    while i < n:
        d_in = logs[i] - logs[i - 1]
        if abs(d_in) <= jump:
            i += 1
            continue
        found = False
        for m in (1, 2):
            j = i + m
            if j < n:
                d_out = logs[j] - logs[j - 1]
                if (abs(d_out) > jump and d_in * d_out < 0
                        and abs(d_in + d_out) < cancel):
                    for r in range(i, j):
                        keep[r] = False
                    i = j + 1
                    found = True
                    break
        if not found:
            i += 1
    return ([t for t, k in zip(ts, keep) if k],
            [v for v, k in zip(vs, keep) if k])


def prefix_sums(xs):
    s = [0.0] * (len(xs) + 1)
    s2 = [0.0] * (len(xs) + 1)
    for i, x in enumerate(xs):
        s[i + 1] = s[i] + x
        s2[i + 1] = s2[i] + x * x
    return s, s2


def best_split(ts, logs):
    """Best changepoint by Welch t on log-values. Returns (k, t, diff) or None.

    k = split index (first post-split reading). Requires >= 6 before
    spanning >= 10 days and >= 7 after spanning >= 14 days.
    Coarse-to-fine over k (stride ~ n/2000) so a 30,000-reading case stays
    well under the 1.2 s cap.
    """
    n = len(logs)
    if n < 13:
        return None
    s, s2 = prefix_sums(logs)

    def score(k):
        n1, n2 = k, n - k
        if n2 < 7:
            return None
        if ts[k - 1] - ts[0] < 10.0:
            return None
        if ts[-1] - ts[k] < 14.0:
            return None
        m1 = s[k] / n1
        m2 = (s[n] - s[k]) / n2
        diff = m2 - m1
        if diff <= 0:
            return None
        v1 = s2[k] / n1 - m1 * m1
        v2 = (s2[n] - s2[k]) / n2 - m2 * m2
        if v1 < 0:
            v1 = 0.0
        if v2 < 0:
            v2 = 0.0
        se = math.sqrt(v1 / n1 + v2 / n2)
        if se <= 1e-12:
            t = 1e9 if diff > 0 else 0.0
        else:
            t = diff / se
        return (t, diff)

    stride = max(1, n // 2000)
    best = None
    for k in range(6, n - 6, stride):
        sc = score(k)
        if sc and (best is None or sc[0] > best[1]):
            best = (k, sc[0], sc[1])
    if best is None:
        return None
    for k in range(max(6, best[0] - stride),
                   min(n - 6, best[0] + stride) + 1):
        sc = score(k)
        if sc and sc[0] > best[1]:
            best = (k, sc[0], sc[1])
    return best


def median(xs):
    xs = sorted(xs)
    m = len(xs)
    if m == 0:
        return 0.0
    if m % 2:
        return xs[m // 2]
    return 0.5 * (xs[m // 2 - 1] + xs[m // 2])


def line_fit(xs, ys):
    """Least squares y = a + b*x. Returns (a, b)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return my, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return my - b * mx, b


def rule_c(ts, logs):
    """End-only upward departure with 2-5 elevated tail readings?

    Baseline = median of all but the last 5 readings. Tail = last 2-5
    readings elevated > 1.5x baseline, and the time from the midpoint of
    (last pre-departure active, first elevated tail) to the last active
    reading is < 7 days.
    """
    n = len(logs)
    if n < 8:
        return False
    base = median(logs[:-5])
    thresh = base + math.log(1.5)
    tail = 0
    first_tail = None
    for i in range(n - 1, -1, -1):
        if logs[i] > thresh:
            tail += 1
            first_tail = i
        else:
            break
    if tail < 2 or tail > 5:
        return False
    last_pre = first_tail - 1
    if last_pre < 0:
        return False
    mid = 0.5 * (ts[last_pre] + ts[first_tail])
    return (ts[-1] - mid) < 7.0


def find_spike(cts, logs):
    """Short spike the mean-shift test misses.

    A spike is a cluster of >= 4 readings at >= 1.8x the robust baseline
    with a peak >= 2.2x (a restart transient peaks lower), spanning
    >= 3 days, with the tail returning to < 1.3x baseline, >= 6 readings
    before spanning >= 10 days and >= 7 after spanning >= 14 days. A
    step or rise never returns to baseline, so they cannot pass. Returns
    the onset time (first reading > 1.3x baseline walking back from the
    cluster) or None.
    """
    n = len(logs)
    if n < 20:
        return None
    base = median(logs)
    hi = base + math.log(1.8)
    lo = base + math.log(1.3)
    peak_needed = base + math.log(2.2)
    i = 0
    while i < n:
        if logs[i] <= hi:
            i += 1
            continue
        j = i
        gap = 0
        while j < n:
            if logs[j] > hi:
                gap = 0
            else:
                gap += 1
                if gap > 1:
                    break
            j += 1
        end = j - gap  # last elevated reading, exclusive
        count = end - i
        if (count >= 4 and cts[end - 1] - cts[i] >= 3.0
                and max(logs[i:end]) >= peak_needed):
            pre_ok = i >= 6 and (cts[i - 1] - cts[0] >= 10.0)
            post_ok = (n - i) >= 7 and (cts[-1] - cts[i] >= 14.0)
            if pre_ok and post_ok:
                tail = logs[-5:]
                if median(tail) < lo and end <= n - 7:
                    onset = cts[i]
                    for r in range(i, -1, -1):
                        if logs[r] > lo:
                            onset = cts[r]
                        else:
                            break
                    return onset
        i = max(end, i + 1)
    return None


def departure_onset(cts, logs, b):
    """Onset for a slowing (concave) rise: first sustained departure.

    For a concave rise the slope is highest right at the onset, so the
    series departs from the baseline fast; find the first time the
    5-reading rolling median of log-values exceeds the pre-breakpoint
    baseline by ln(1.2) and stays above for the next 3 smoothed readings.
    Returns the midpoint between that reading and the previous one, or
    None.
    """
    n = len(cts)
    if n < 8:
        return None
    base = median(logs[:b])
    thresh = base + math.log(1.2)
    sm = []
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        s = sorted(logs[lo:hi])
        sm.append(s[len(s) // 2])
    for i in range(n):
        if sm[i] > thresh:
            if all(sm[j] > thresh for j in range(i, min(n, i + 3))):
                if i == 0:
                    return cts[0]
                return 0.5 * (cts[i - 1] + cts[i])
    return None


def classify(ts, vs):
    """Return (label, onset_time)."""
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    # 1. floor removal
    ats, avs = floor_split(ts, vs)
    # 2. rules A/B on active readings (glitches count, floor excluded)
    na = len(ats)
    if na < 15 or (na and ats[-1] - ats[0] < 14.0):
        return "insufficient_data", None
    # 3. glitch removal for analysis
    cts, cvs = remove_glitches(ats, avs)
    if len(cts) < 13:
        return "insufficient_data", None
    logs = [math.log(v) for v in cvs]
    # 4. short spike first: the mean-shift test misses a brief spike on a
    #    long baseline tail (the spike inflates the post variance), and a
    #    step/rise can never return to baseline, so this cannot misfire
    spike_onset = find_spike(cts, logs)
    if spike_onset is not None:
        return "spike_recovery", spike_onset
    # 5. changepoint
    split = best_split(cts, logs)
    if split is None or split[1] <= 5.0 or split[2] <= MIN_SHIFT:
        if rule_c(cts, logs):
            return "insufficient_data", None
        return "no_change", None
    k, tstat, diff = split
    # onset: two-line breakpoint (a line before, a line after); the
    # transition sits between the last pre- and first post-breakpoint
    # readings, so the midpoint is the estimate
    b = breakpoint_search(cts, logs, k)
    if b is None:
        b = k
    onset_mid = 0.5 * (cts[b - 1] + cts[b])
    # 6. shape on the post-onset (post-breakpoint) segment: the t-split
    #    sits late on a slow rise, so measuring the shape from the split
    #    would call a slow rise a step
    pre = logs[:b]
    post = logs[b:]
    base = median(pre)
    m = len(post)
    skip = max(1, m // 4)
    tail_post = post[skip:]
    tail_ts = cts[b + skip:]
    if len(tail_post) >= 4:
        _, slope = line_fit(tail_ts, tail_post)
        span = tail_ts[-1] - tail_ts[0]
        rise = slope * span
    else:
        rise = 0.0
    # second rise measure: end level vs the level just after the ramp
    # (a slowing rise flattens its tail slope but still climbs overall)
    mid_post = median(post[skip:skip + max(2, m // 6)])
    rise2 = median(post[-5:]) - mid_post
    post_end = median(post[-5:])
    post_max = sorted(post)[int(0.9 * (len(post) - 1))]
    # spike: tail back near baseline while the peak was high and the drop
    # from peak to tail is large (a flat plateau fails the drop test)
    if (post_end < base + LN16 and post_max > base + LN16
            and post_max - post_end > LN135):
        onset = cts[b]
        for i in range(b, -1, -1):
            if logs[i] > base + math.log(1.3):
                onset = cts[i]
            else:
                break
        return "spike_recovery", onset
    if rise > math.log(1.35) or rise2 > math.log(1.35):
        # sustained rise: if the rise is slowing (early slope >> late
        # slope) it departs from the baseline fast, so use the first
        # sustained departure; otherwise the two-line breakpoint
        # overshoots (dominant kink late) while the line-intersection
        # undershoots, so blend 0.7/0.3
        third = max(2, m // 3)
        _, s_early = line_fit(cts[b:b + third], logs[b:b + third])
        _, s_late = line_fit(cts[-third:], logs[-third:])
        if s_late > 1e-9 and s_early / s_late > 1.5:
            onset = departure_onset(cts, logs, b)
            if onset is not None:
                return "sustained_rise", onset
        a_pre, b_pre = line_fit(cts[:b], logs[:b])
        a_post, b_post = line_fit(cts[b:], logs[b:])
        if abs(b_post - b_pre) > 1e-6:
            inter = (a_pre - a_post) / (b_post - b_pre)
            inter = max(cts[0], min(cts[b], inter))
        else:
            inter = onset_mid
        return "sustained_rise", 0.7 * onset_mid + 0.3 * inter
    # step: the t-test split sits exactly on a sharp step, so use it
    return "step_stable", 0.5 * (cts[k - 1] + cts[k])


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except FileNotFoundError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as f:
                case = json.loads(f.read())
            ts = [float(t) for t in case["timestamps"]]
            vs = [float(v) for v in case["values"]]
            pairs = sorted(zip(ts, vs))
            ts = [p[0] for p in pairs]
            vs = [p[1] for p in pairs]
            label, onset = classify(ts, vs)
        except Exception:
            label, onset = "insufficient_data", None
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
