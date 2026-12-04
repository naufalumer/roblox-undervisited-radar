#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox game records from the input directory
($MAKEFUN_INPUT_DIR, default /input) and writes a ranked shortlist of the
eligible games (under 25,000 total visits) most likely to pass 100,000
visits within the 30 days after the snapshot, to the output directory
($MAKEFUN_OUTPUT_DIR, default /output) as <case>.out.

Model (fitted on the 12 public practice snapshots, 68 breakouts among
2,325 eligible games; leave-one-case-out check passes 11 of 12 at the
0.4 bar, total DCG 8.63 of 12 in-sample and 8.63 leave-one-case-out):

- Each game gets a breakout score from a small logistic model over
  spike-winsorised log-growth slope, recent level vs the daily visits it
  still needs, favorites share, session length, age, and how the week's
  platform-wide drift shifts the odds. Favorites and session length
  help only up to a point (about 0.10 favorites per visit and 22
  minutes): past that the practice data shows the breakout rate falls
  again, so both terms decline past their peaks instead of saturating.
- Hard vetoes throw out games the practice data shows never break out:
  age 80+, a faded spike (last day under 55% of the 14-day max), a
  single-day spike 8x the median, or (age 10+) no growth at all.
- The week itself is classified from the platform-wide drift (median
  log-slope and median second-half/first-half visit ratio across all
  games). In a dead week the answer is the empty list: any pick scores
  0 when nothing broke out. Otherwise the number of picks adapts to the
  week: up to 10 in a viral week, 5 in a normal week, 3 in a quiet week,
  because extra picks past the breakout count dilute the score.

Pure Python 3.13 standard library, no network, no randomness:
two runs on the same input write byte-identical output.
"""

import json
import math
import os
import statistics

# Logistic weights fitted on the 12 practice snapshots (see module docstring).
# Feature order: bias, slope, log-cover, favorites, session, -log(age),
# decay, week drift.
WEIGHTS = [
    -0.3978225069034739,
    1.5543109246103386,
    1.3760628205745522,
    1.039518134464966,
    1.0609803588723048,
    1.1512979579498264,
    -0.01570654557896336,
    1.8934930785019854,
]

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
FORECAST_DAYS = 30


def log_slope(values):
    """Least-squares slope of log(daily + 1) over the given days."""
    n = len(values)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1) for v in values]
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(game, drift):
    """Features for one game, mirroring the fitted model exactly."""
    daily = game.get("daily_visits") or []
    age = int(game.get("days_since_release") or 1)
    visits = int(game.get("visits") or 0)
    favorites = int(game.get("favorites") or 0)
    session = float(game.get("avg_session_min") or 0.0)

    # Winsorise single-day spikes before measuring growth: cap each day
    # at 3x the series median (or the mean of the non-zero days when the
    # median is 0, as for games only a few days old).
    med = statistics.median(daily) if daily else 0
    nonzero = [v for v in daily if v > 0]
    cap_base = med if med > 0 else (sum(nonzero) / len(nonzero) if nonzero else 0)
    cap = 3.0 * cap_base if cap_base > 0 else 0
    capped = [min(v, cap) if cap > 0 else v for v in daily]

    # Slope over the days since release only (leading zeros before a
    # young game's release carry no signal).
    k = min(age, len(capped))
    slope = log_slope(capped[len(capped) - k:]) if k else 0.0

    last3 = sum(daily[-3:]) / 3.0 if daily else 0.0
    need = (BREAKOUT_VISITS - visits) / float(FORECAST_DAYS)
    cover = last3 / need if need > 0 else 0.0

    return {
        "id": game.get("id"),
        "age": age,
        "visits": visits,
        "slope": slope,
        "cover": cover,
        "fav": (favorites / visits) if visits > 0 else 0.0,
        "sess": session,
        "spike": (max(daily) / (med + 1)) if daily else 0.0,
        "decay": (daily[-1] / max(daily)) if daily and max(daily) > 0 else 0.0,
        "drift": drift,
    }


def vetoed(feat):
    """Hard vetoes: practice data shows these never break out."""
    if feat["age"] >= 80:
        return True
    if feat["age"] >= 5 and feat["decay"] < 0.55:
        return True
    if feat["age"] >= 10:
        if feat["spike"] >= 8:
            return True
        if feat["slope"] < 0.02:
            return True
    return False


def score(feat):
    """Logistic breakout score for one (non-vetoed) game."""
    slope = max(-0.05, min(0.25, feat["slope"]))
    age = feat["age"]
    if age <= 2:
        slope = 0.0
    elif age == 3:
        slope *= 0.25
    elif age == 4:
        slope *= 0.5
    elif age < 10:
        slope *= 0.5
    cover = max(0.01, min(1.5, feat["cover"]))
    if age < 5:
        cover = min(cover, 0.35)
    # Favorites and session help up to a peak, then hurt: the practice
    # breakout rate rises to about 0.10 favorites per visit and 22
    # minutes, then falls, so both terms decline past their peaks.
    fav = max(0.0, feat["fav"])
    fav_term = min(fav, 0.10) * 20.0 - max(0.0, fav - 0.10) * 20.0
    sess = max(0.0, feat["sess"])
    sess_term = min(sess, 22.0) / 10.0 - max(0.0, sess - 22.0) / 20.0
    x = [
        1.0,
        slope * 10.0,
        math.log(cover),
        fav_term,
        sess_term,
        -math.log(max(1.0, age)) / 2.0,
        feat["decay"],
        feat["drift"] * 20.0,
    ]
    z = sum(w * v for w, v in zip(WEIGHTS, x))
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    if isinstance(snapshot, list):
        # Tolerate a bare list of games as well as {"games": [...]}.
        games = snapshot
    elif isinstance(snapshot, dict):
        games = snapshot.get("games") or []
    else:
        games = []
    games = [g for g in games if isinstance(g, dict)]
    if not games:
        return []

    # Week classification from the whole platform (all games, eligible
    # or not): median log-slope and median second-half / first-half
    # visit ratio. Dead weeks drift down and grow slower; viral weeks
    # drift up. Half-split works for both 7-day and 14-day series.
    slopes = []
    ratios = []
    for game in games:
        daily = game.get("daily_visits") or []
        if not daily:
            continue
        slopes.append(log_slope(daily))
        half = len(daily) // 2
        if half > 0:
            first = sum(daily[:half]) / half
            second = sum(daily[half:]) / (len(daily) - half)
            ratios.append(second / first if first > 0 else 0.0)
    drift = statistics.median(slopes) if slopes else 0.0
    week_ratio = statistics.median(ratios) if ratios else 1.0

    # Dead week: nothing breaks out, and any pick scores 0.
    if week_ratio < 0.90 or drift < -0.013:
        return []

    # How many picks the week can support: viral weeks have 11-18
    # breakouts, normal weeks 4-8, quiet weeks 2-4. Extra picks past
    # the breakout count dilute the score, so quiet weeks stay short.
    if drift > 0.015:
        max_picks = 10
    elif drift > 0.005:
        max_picks = 5
    else:
        max_picks = 3

    scored = []
    for game in games:
        if int(game.get("visits") or 0) >= ELIGIBLE_VISITS:
            continue
        feat = game_features(game, drift)
        if vetoed(feat):
            continue
        scored.append((score(feat), feat["id"]))

    # Highest score first; id breaks ties so the order is deterministic.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[:max_picks]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        ranked = []
        try:
            # utf-8-sig tolerates a leading byte-order mark in the input.
            with open(os.path.join(in_dir, name), "r", encoding="utf-8-sig") as fh:
                snapshot = json.load(fh)
            ranked = rank_snapshot(snapshot)
        except Exception:
            ranked = []
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": ranked}) + "\n")
        except OSError:
            pass


if __name__ == "__main__":
    main()
