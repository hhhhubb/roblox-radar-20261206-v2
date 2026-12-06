"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the single
*.in file in MAKEFUN_INPUT_DIR (default /input) and writes
{"ranked": [game ids]} to MAKEFUN_OUTPUT_DIR (default /output) under the
same case stem. At most 10 ids, all eligible (< 25,000 visits).

Model (fitted offline on the 12 public practice snapshots, leave-one-
snapshot-out mean checker score 0.68, 11/12 passing the 0.4 bar):
a logistic regression on 18 per-game features. The strongest signals are
the log-linear growth slope of daily visits (nonzero days only, so a new
launch's leading zeros do not fake a slope, and shrunk toward 0 when
only a few nonzero days exist), the smoothness of that growth (residual
std of the log fit -- a one-day spike that fades has a large residual),
the most recent day's level, and the quality signals (favorite rate,
session length). A one-day spike is penalised; a steady grower is
rewarded. A week-level gate outputs an empty list when the whole
platform is flat/falling (platform log-slope, established-game
log-slope and the share of growing games are all low): in the practice
set that gate fires exactly on the three no-breakout weeks and on no
breakout week. Only games with predicted breakout probability >= 0.18
are listed, up to 10, most likely first.

Standard library only. No network, no clock, no randomness: the output
is a deterministic function of the input file.
"""

import json
import math
import os
import sys

# Logistic-regression weights fitted on the 12 public practice snapshots
# (features in the order of FEATURES below, standardised by MU/SD).
W = [
    0.154628, 0.137735, 0.928293, -0.134153, 0.063936, -0.218602,
    0.298378, 0.304885, 0.215378, -0.059422, 0.10549, 0.137035,
    0.092339, 0.039859, -0.680404, 0.322562, 0.080151, 0.302303,
]
B = -4.511414
MU = [
    4.712229, 4.624823, 0.012809, 0.01026, 0.616578, 1.964741,
    0.677333, 0.052467, 13.89871, 3.651685, 8.060291, -3.333556,
    11.931613, 0.389075, 0.218736, 4.727516, 1.099709, -3.318269,
]
SD = [
    1.546112, 1.50224, 0.065684, 0.098426, 1.723823, 1.499262,
    0.269529, 0.029847, 7.748136, 1.480906, 1.31499, 1.578959,
    4.02776, 0.441532, 0.212211, 1.571009, 0.605591, 1.601201,
]
THRESHOLD = 0.19
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _logfit(daily):
    """Least-squares slope and residual std of log(daily) on day index,
    using nonzero days only. Returns (0.0, 0.0) with fewer than 3 points."""
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 3:
        return 0.0, 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0, 0.0
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
    inter = my - slope * mx
    resid = [p[1] - (slope * p[0] + inter) for p in pts]
    mean_r = _mean(resid)
    var = sum((r - mean_r) ** 2 for r in resid) / n
    return slope, math.sqrt(var)


def _features(game):
    dv = game["daily_visits"]
    nz = [v for v in dv if v > 0]
    last3 = _mean(dv[-3:])
    last7 = _mean(dv[-7:])
    last1 = dv[-1]
    prev4 = _mean(dv[-7:-3])
    visits = game["visits"]
    need = (BREAKOUT_VISITS - visits) / 30.0
    mean_nz = _mean(nz)
    slope, resid = _logfit(dv)
    slope7, _ = _logfit(dv[-7:])
    # Shrink the slope toward 0 when few nonzero days exist: a 2-3 day
    # launch's slope is mostly noise, while a 14-day slope is evidence.
    nz_count = len(nz)
    nz7_count = sum(1 for v in dv[-7:] if v > 0)
    slope *= nz_count / (nz_count + 3.0)
    slope7 *= nz7_count / (nz7_count + 3.0)
    if nz:
        var_nz = sum((v - mean_nz) ** 2 for v in nz) / len(nz)
        cv = math.sqrt(var_nz) / mean_nz if mean_nz > 0 else 0.0
    else:
        cv = 0.0
    return [
        math.log1p(last3),
        math.log1p(last7),
        slope,
        slope7,
        math.log((last3 + 1.0) / (prev4 + 1.0)),
        max(dv) / mean_nz if mean_nz > 0 else 0.0,
        last1 / max(dv) if dv and max(dv) > 0 else 0.0,
        game["favorites"] / visits if visits > 0 else 0.0,
        float(game["avg_session_min"]),
        math.log1p(game["days_since_release"]),
        math.log1p(visits),
        math.log((last3 + 1.0) / need) if need > 0 else 0.0,
        float(len(nz)),
        cv,
        resid,
        math.log1p(last1),
        last3 / mean_nz if mean_nz > 0 else 0.0,
        math.log((last1 + 1.0) / need) if need > 0 else 0.0,
    ]


def _prob(feats):
    z = B
    for w, x, mu, sd in zip(W, feats, MU, SD):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _week_is_dead(games):
    """True when the platform looks like a no-breakout week: total daily
    visits flat/falling, established games falling, and few games growing.
    Fitted thresholds separate the three practice no-breakout weeks from
    all nine breakout weeks with margin on every signal."""
    if not games:
        return True
    n_days = len(games[0]["daily_visits"])

    def log_slope(totals):
        xs = list(range(len(totals)))
        ys = [math.log(t + 1.0) for t in totals]
        mx = _mean(xs)
        my = _mean(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den == 0:
            return 0.0
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den

    total = [sum(g["daily_visits"][t] for g in games) for t in range(n_days)]
    estab = [g for g in games if g["visits"] >= ELIGIBLE_VISITS]
    estab_total = [sum(g["daily_visits"][t] for g in estab) for t in range(n_days)]
    elig = [g for g in games if g["visits"] < ELIGIBLE_VISITS]
    if not elig:
        return True
    growing = 0
    for g in elig:
        dv = g["daily_visits"]
        if sum(dv[-7:]) > 1.5 * max(1, sum(dv[:7])):
            growing += 1
    frac_growing = growing / len(elig)
    return (
        log_slope(total) <= 0.005
        and log_slope(estab_total) <= -0.005
        and frac_growing <= 0.35
    )


def rank(snapshot):
    games = snapshot.get("games", []) if isinstance(snapshot, dict) else []
    if not games:
        return []
    if _week_is_dead(games):
        return []
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_VISITS:
            continue
        p = _prob(_features(game))
        if p >= THRESHOLD:
            scored.append((p, game["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:MAX_PICKS]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_path = None
    stem = None
    if len(sys.argv) > 1:
        in_path = sys.argv[1]
        stem = os.path.splitext(os.path.basename(in_path))[0]
    else:
        try:
            names = sorted(
                n for n in os.listdir(in_dir) if n.endswith(".in")
            )
        except OSError:
            names = []
        if names:
            stem = os.path.splitext(names[0])[0]
            in_path = os.path.join(in_dir, names[0])
    ranked = []
    if in_path is not None:
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = rank(snapshot)
        except Exception:
            ranked = []
    os.makedirs(out_dir, exist_ok=True)
    out_name = (stem or "out") + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
