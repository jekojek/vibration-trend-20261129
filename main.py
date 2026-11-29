#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...], "values": [...]} -- irregularly sampled vibration
amplitudes over elapsed days -- and writes one JSON line per matching
.out file in MAKEFUN_OUTPUT_DIR (default /output):
{"label": <one of the five labels>, "onset_time": <days | null>}.

Method (all in log10 amplitude space, standard library only):

  1. Split off low inactive ("floor") readings: the largest gap in the
     sorted log values, accepted only when the lower cluster is tiny in
     absolute terms and small against the operating level. A tiny lower
     cluster surrounded by active readings is a glitch, not floor.
  2. Drop isolated sensor glitches: one reading far from both agreeing
     neighbours. Glitches still count for the data-sufficiency rules.
  3. Rules A/B: fewer than 15 active readings, or active span under
     14 days -> insufficient_data.
  4. Track the upper envelope E: a rolling 75th percentile of the clean
     log values. Recurring operating levels make the raw series jump
     between two levels; the envelope is flat while the baseline is
     flat, so departures show on it cleanly.
  5. Spike check: a sustained multi-day elevation whose raw peak stands
     well above the surrounding envelope and which recovers toward the
     earlier baseline -> spike_recovery.
  6. D-scan: the split maximising (mean envelope after) minus (mean
     envelope before) locates a step or a rise; the post-split shape
     decides sustained_rise vs step_stable. A rise onset is found by
     walking back from the split while the local slope stays positive.
  7. No confirmed change: rule C (a clear departure only in the last
     2-5 readings, too recent to confirm) -> insufficient_data, else
     no_change.

Deterministic: no randomness, no wall clock, no environment dependence
beyond the two input/output directory variables, so two runs on the
same input produce byte-identical output.
"""

import json
import math
import os
import sys
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- tuning constants (log10 units unless noted) ---------------------------
FLOOR_GAP = 0.15        # smallest log gap that can split floor from active
FLOOR_ABS_MAX = 0.30    # floor readings are tiny in absolute terms
FLOOR_RATIO = 0.45      # ... and small against the operating level
GLITCH_DEV = 0.80       # a glitch deviates this far from both neighbours
GLITCH_AGREE = 0.30     # ... while the neighbours agree within this
MIN_ACTIVE = 15         # rule A: fewer active readings -> insufficient
MIN_ACTIVE_SPAN = 14.0  # rule B: active span under this (days) -> insufficient
MIN_PRE_COUNT = 6       # confirmed change: readings strictly before onset
MIN_PRE_SPAN = 10.0     # ... spanning this many days
MIN_POST_COUNT = 7      # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0    # ... spanning this many days
CHANGE_D = 0.055        # smallest sustained level shift that counts
LOCAL_SHIFT = 0.04      # ... or a local shift this big at the kink
BIG_D = 0.15            # a shift this big counts even if gradual
SPIKE_PEAK = 0.20       # spike peak above the surrounding baseline
SPIKE_END = 0.25        # spike recovery: end within this of the baseline
SPIKE_RUN = 4           # spike: at least this many highly-elevated readings
SPIKE_RUN_SPAN = 2.0    # ... spanning this many days
RISE_END_TREND = 0.05   # still rising at the end -> sustained_rise
RISE_SHAPE = 0.15       # ... or rose this much overall with a rising tail
RISE_TAIL = 0.015       # ... tail trend needed alongside the overall rise
RULE_C_ELEV = 0.12      # rule C: tail median above the baseline by this
RULE_C_DAYS = 7.0       # rule C: departure-to-end time under this (days)


# --- small helpers ---------------------------------------------------------

def pct(sorted_vals, q):
    """Linear-interpolation percentile of an already sorted list."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def rolling_median(vals, half=1):
    """Centred rolling median with a shrinking window at the edges."""
    n = len(vals)
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(median(vals[lo:hi]))
    return out


def rolling_q75(vals, half=2):
    """Centred rolling 75th percentile, window shrinking at the edges.

    The upper envelope of the series: recurring low operating levels
    drop out of it, while the operating level (and any rise, step or
    spike on it) stays in it.
    """
    n = len(vals)
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(pct(sorted(vals[lo:hi]), 0.75))
    return out


# --- preprocessing: floor split + glitches ---------------------------------

def split_floor(times, logs, values):
    """Return (active_idx, glitch_idx): indices into the input arrays.

    active_idx are the non-floor readings (glitches included); glitch_idx
    are the isolated outliers among them, still counted as active.
    """
    n = len(logs)
    order = sorted(range(n), key=lambda i: logs[i])
    sorted_logs = [logs[i] for i in order]
    # Largest gap in the sorted log values.
    best_gap = 0.0
    best_k = -1
    for k in range(n - 1):
        gap = sorted_logs[k + 1] - sorted_logs[k]
        if gap > best_gap:
            best_gap = gap
            best_k = k
    floor = set()
    if best_k >= 0 and best_gap >= FLOOR_GAP:
        lower = order[: best_k + 1]
        upper = order[best_k + 1:]
        lower_max = max(values[i] for i in lower)
        upper_med = median([values[i] for i in upper])
        if lower_max <= FLOOR_ABS_MAX and lower_max <= FLOOR_RATIO * upper_med:
            floor = set(lower)
    active = [i for i in range(n) if i not in floor]
    # A tiny lower cluster surrounded by active readings is a glitch (or
    # several), not an inactive stretch: count it as active.
    if floor and len(floor) <= 3:
        interior = True
        for i in floor:
            if i == 0 or i == n - 1:
                interior = False
                break
            if (i - 1) in floor or (i + 1) in floor:
                interior = False
                break
        if interior:
            active = sorted(active + list(floor))
            floor = set()
    glitches = find_glitches(active, logs)
    return active, glitches


def find_glitches(active, logs):
    """Indices (into `active`) of isolated single-reading outliers."""
    glitches = set()
    m = len(active)
    for pos in range(m):
        i = active[pos]
        if pos == 0:
            if m < 3:
                continue
            a, b = logs[active[1]], logs[active[2]]
            if abs(logs[i] - median([a, b])) > GLITCH_DEV and abs(a - b) < GLITCH_AGREE:
                glitches.add(pos)
            continue
        if pos == m - 1:
            if m < 3:
                continue
            a, b = logs[active[m - 2]], logs[active[m - 3]]
            if abs(logs[i] - median([a, b])) > GLITCH_DEV and abs(a - b) < GLITCH_AGREE:
                glitches.add(pos)
            continue
        before = logs[active[pos - 1]]
        after = logs[active[pos + 1]]
        if abs(before - after) < GLITCH_AGREE:
            if abs(logs[i] - (before + after) / 2.0) > GLITCH_DEV:
                glitches.add(pos)
    return glitches


# --- D-scan: split maximising the envelope level shift -------------------

def d_scan(tc, env):
    """Split index maximising (mean envelope after) - (mean before).

    Returns (k, d): k is -1 when no split meets the confirmation
    requirements (at least 6 readings spanning 10 days before, at
    least 7 spanning 14 days after). Prefix sums make it O(n). The
    maximum sits at a step, and late in a rise (the walk-back below
    then finds where the rise started).
    """
    n = len(tc)
    ps = [0.0] * (n + 1)
    for i in range(n):
        ps[i + 1] = ps[i] + env[i]
    best = None
    best_k = -1
    t0 = tc[0]
    t_end = tc[-1]
    for k in range(MIN_PRE_COUNT, n - MIN_POST_COUNT + 1):
        if tc[k - 1] - t0 < MIN_PRE_SPAN:
            continue
        if t_end - tc[k] < MIN_POST_SPAN:
            continue
        d = (ps[n] - ps[k]) / (n - k) - ps[k] / k
        if best is None or d > best:
            best = d
            best_k = k
    if best is None:
        return -1, 0.0
    return best_k, best


# --- rule C: a departure only at the very end ------------------------------

def rule_c(times_all, clean_pos, tc, yc):
    """True when the tail alone triggers rule C (insufficient_data).

    times_all: active timestamps (glitches included); clean_pos: each
    clean reading's position in times_all; tc/yc: clean times/log values.
    """
    n = len(tc)
    if n < 8:
        return False
    sorted_yc = sorted(yc)
    for m in range(2, 6):
        if m >= n:
            continue
        tail = yc[n - m:]
        base = pct(sorted(yc[: n - m]), 0.75)
        if median(tail) - base <= RULE_C_ELEV:
            continue
        # Decaying tail: a restart transient, not a departure.
        if tail[-1] < tail[0] - 0.15:
            continue
        if len(tail) >= 4:
            if median(tail[-2:]) < median(tail[:2]) - 0.08:
                continue
        # A return to an earlier high regime is not a new departure.
        tail_med = median(tail)
        returned = False
        for s in range(0, n - m - 4):
            if abs(median(yc[s:s + 5]) - tail_med) <= 0.08:
                returned = True
                break
        if returned:
            continue
        # Time condition, on the full active timestamps (glitches kept).
        p = clean_pos[n - m]
        if p == 0:
            continue
        first_elev = times_all[p]
        pre_last = times_all[p - 1]
        mid = (pre_last + first_elev) / 2.0
        if times_all[-1] - mid < RULE_C_DAYS:
            return True
    return False


# --- main classification ---------------------------------------------------

def classify(times, values):
    """Return (label, onset_time or None) for one series."""
    n = len(times)
    logs = []
    for v in values:
        if v is None or not math.isfinite(v) or v <= 0.0:
            logs.append(None)
        else:
            logs.append(math.log10(v))
    # Non-positive / non-finite readings are glitches, never baseline.
    good = [i for i in range(n) if logs[i] is not None]
    if len(good) < 4:
        return "insufficient_data", None
    t = [times[i] for i in good]
    y = [logs[i] for i in good]
    v = [values[i] for i in good]

    active, glitches = split_floor(t, y, v)
    # Active timestamps (glitches included) for rules A/B/C.
    ta = [t[i] for i in active]
    if len(ta) < MIN_ACTIVE or ta[-1] - ta[0] < MIN_ACTIVE_SPAN:
        return "insufficient_data", None

    # Clean series for shape analysis; keep each reading's active position.
    clean = [pos for pos in range(len(active)) if pos not in glitches]
    if len(clean) < 8:
        return "insufficient_data", None
    tc = [ta[pos] for pos in clean]
    yc = [y[active[pos]] for pos in clean]
    env = rolling_q75(yc)
    nc = len(tc)

    # Robust early/late envelope levels (the operating level, so a
    # bimodal recurring-level series is judged against its high level).
    edge = max(6, nc // 5)
    early75 = pct(sorted(env[:edge]), 0.75)
    late75 = pct(sorted(env[-edge:]), 0.75)
    peak_raw = max(yc)
    peak_idx = yc.index(peak_raw)

    # --- spike: sustained elevation, peak mid-series, recovery -----------
    if (
        peak_raw - max(early75, late75) > SPIKE_PEAK
        and peak_idx < 0.8 * nc
        and late75 - early75 < SPIKE_END
    ):
        thresh = early75 + 0.15
        # Longest run of highly-elevated envelope readings.
        best_run = (0, -1, -1)
        run_start = -1
        for i in range(nc):
            if env[i] > thresh:
                if run_start < 0:
                    run_start = i
            else:
                if run_start >= 0:
                    cnt = i - run_start
                    if cnt > best_run[0]:
                        best_run = (cnt, run_start, i - 1)
                    run_start = -1
        if run_start >= 0:
            cnt = nc - run_start
            if cnt > best_run[0]:
                best_run = (cnt, run_start, nc - 1)
        cnt, rs, re_ = best_run
        # Raw elevated readings inside the run: a genuine spike has
        # several, a brief overshoot on a step has one or two.
        raw_high = [i for i in range(rs, re_ + 1) if yc[i] > thresh]
        raw_span = (
            tc[raw_high[-1]] - tc[raw_high[0]] if len(raw_high) >= 2 else 0.0
        )
        if (
            cnt >= SPIKE_RUN
            and tc[re_] - tc[rs] >= SPIKE_RUN_SPAN
            and nc - 1 - re_ >= 5
            and len(raw_high) >= 3
            and raw_span >= 1.5
            and median(env[-max(6, nc // 4):]) < early75 + SPIKE_END
        ):
            j = rs
            while j > 0 and env[j - 1] > early75 + 0.05:
                j -= 1
            onset = (tc[j - 1] + tc[j]) / 2.0 if j > 0 else tc[0]
            return "spike_recovery", onset

    # --- D-scan for a confirmed step / rise ------------------------------
    k, d = d_scan(tc, env)
    if k > 0 and d > CHANGE_D:
        # Median-based shift: robust to the restart transient, which
        # inflates the pre-segment mean. Local shift over 8 readings
        # each side: a step jumps locally, a slow drift does not.
        d_med = median(env[k:]) - median(env[:k])
        before = env[max(0, k - 8):k]
        after = env[k:k + 8]
        local = median(after) - median(before)
        if d_med > CHANGE_D and (local > LOCAL_SHIFT or d_med > BIG_D):
            # Walk back from the split while the climb continues, on the
            # raw clean log values lightly smoothed (rolling median-3:
            # the envelope's smoothing delays a rise's visibility by
            # several readings): the trailing slope (the 4 readings
            # before j against the 4 before those) stays positive
            # through a rise and dies at its start, with no forward
            # leak. One dip in the early rise is noise, so stop only
            # on three failures in a row and take the first of the
            # run as the onset.
            ys3 = rolling_median(yc, 1)
            j = k
            fails = 0
            first_fail = None
            while j >= 8:
                if median(ys3[j - 4:j]) - median(ys3[j - 8:j - 4]) > 0.03:
                    fails = 0
                    first_fail = None
                    j -= 1
                else:
                    if first_fail is None:
                        first_fail = j
                    fails += 1
                    if fails >= 3:
                        break
                    j -= 1
            if first_fail is not None:
                j = first_fail
            # Step vs rise on the whole post-onset segment: a rise is
            # still climbing at the end, a step has plateaued.
            post = env[j:]
            m = len(post)
            q = max(2, m // 4)
            post_start = median(post[:q])
            post_end = median(post[-q:])
            end_trend = median(post[-q:]) - median(post[-2 * q:-q])
            is_rise = end_trend > RISE_END_TREND or (
                post_end - post_start > RISE_SHAPE and end_trend > RISE_TAIL
            )
            if is_rise:
                onset = (tc[j - 1] + tc[j]) / 2.0 if j > 0 else tc[0]
                return "sustained_rise", onset
            # A step onto a level seen before as a sustained regime is
            # a return to an earlier operating level, not a new step:
            # the landing level must match an earlier window AND stand
            # clearly above the level just before the change.
            post_med = median(env[k:])
            pre_med = median(env[max(0, k - 8):k])
            returned = False
            for s in range(0, max(0, k - 7)):
                if tc[s + 7] - tc[s] < 5.0:
                    continue
                if (
                    abs(median(env[s:s + 8]) - post_med) <= 0.05
                    and abs(median(env[s:s + 8]) - pre_med) > 0.12
                ):
                    returned = True
                    break
            if not returned:
                onset = (tc[k - 1] + tc[k]) / 2.0
                return "step_stable", onset

    # --- no confirmed change: rule C, else no change ----------------------
    if rule_c(ta, clean, tc, yc):
        return "insufficient_data", None
    return "no_change", None


# --- entrypoint ------------------------------------------------------------

def process_file(in_path, out_path):
    """Read one .in file, classify it, write the matching .out file."""
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    times = data["timestamps"]
    values = data["values"]
    if len(times) != len(values) or len(times) < 1:
        raise ValueError("timestamps and values must be equal-length arrays")
    label, onset = classify(times, values)
    if onset is not None:
        onset = float(onset)
        if onset < times[0]:
            onset = float(times[0])
        if onset > times[-1]:
            onset = float(times[-1])
    answer = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer) + "\n")


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if not os.path.isdir(in_dir):
        print("error: input directory not found: %s" % in_dir, file=sys.stderr)
        print("set MAKEFUN_INPUT_DIR or mount the case at /input", file=sys.stderr)
        return 2
    try:
        names = sorted(os.listdir(in_dir))
    except OSError as exc:
        print("error: cannot list input directory %s: %s" % (in_dir, exc),
              file=sys.stderr)
        return 2
    in_files = [name for name in names if name.endswith(".in")]
    if not in_files:
        print("error: no .in file in input directory: %s" % in_dir,
              file=sys.stderr)
        print("expected at least one case file such as <id>.in", file=sys.stderr)
        return 2
    os.makedirs(out_dir, exist_ok=True)
    processed = 0
    for name in in_files:
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            process_file(in_path, out_path)
            processed += 1
        except Exception as exc:  # one bad case must not kill the rest
            print("warning: skipping %s: %s" % (name, exc), file=sys.stderr)
    if processed == 0:
        print("error: no input file could be read in: %s" % in_dir,
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
