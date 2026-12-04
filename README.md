# roblox-undervisited-radar

Entry for make.fun competition
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`:
rank the Roblox games under 25,000 total visits most likely to pass
100,000 visits within 30 days.

Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

## Program

`main.py` — pure Python 3.13 standard library, no network, deterministic
(two runs on the same input are byte-identical). Reads each snapshot
from `$MAKEFUN_INPUT_DIR` (default `/input`) and writes
`{"ranked": [...]}` to `$MAKEFUN_OUTPUT_DIR` (default `/output`).

Model: a small logistic score per eligible game over spike-winsorised
log-growth slope, recent daily level vs the visits still needed to reach
100,000, favorites share, session length, age, and the week's
platform-wide drift. Hard vetoes drop games the practice data shows
never break out (age 80+, faded spikes, single-day spikes, no growth).
The week itself is classified from platform-wide drift; in a dead week
the answer is the empty list, and the number of picks adapts to the
week (up to 10 viral, 5 normal, 3 quiet).

What the 12 practice snapshots showed (68 breakouts among 2,325
eligible games):

- A raw exponential projection is useless: slopes near +0.3 explode to
  tens of millions of projected visits, and the top of that ranking is
  almost all non-breakouts. Growth fades; the model scores the slope,
  not the projection.
- The spike trap is the sharpest signal. Games whose last day is under
  55% of their 14-day max, or whose max day is 8x their median, never
  broke out in practice (0 of 144 and 0 of 151). Steady growers keep
  their last day near their max.
- Favorites and session length help only up to a point (about 0.10
  favorites per visit, 22 minutes); past that the breakout rate falls,
  so both terms decline past their peaks instead of saturating.
- Young games are lottery tickets: slopes over 1–4 days of history are
  noise, so the model ignores them below age 5 and ranks the young on
  favorites, session length, and a moderate level instead.
- The week type is visible in the data: median platform slope is about
  −0.02 in dead weeks, −0.01 to 0.00 in quiet weeks, +0.01 in normal
  weeks, and +0.03 in viral weeks, so the dead-week gate and the pick
  counts key off it.

## Run locally

```sh
mkdir -p /tmp/in /tmp/out
cp <kit>/examples/input/p07.in /tmp/in/
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
node <kit>/examples/reference/checker/pack/main.ts \
  <kit>/examples/input/p07.in <kit>/examples/reference/p07.out /tmp/out/p07.out
```

## Scores (measured with the kit's checker)

- Example ex1: **1.0000** (bar 1, pass).
- Practice p01–p12: **11 of 12 pass** at the 0.4 bar
  (p02 0.77, p03 0.77, p04 0.64, p05 0.55, p06 0.45, p07 0.63,
  p08 0.86, p09 0.70, p10–p12 1.00 each; p01 0.30, the only miss).
- Runtime about 0.1–0.3 s per snapshot, well inside the 2 s cap.
- Leave-one-case-out check (weights refit on 11 snapshots, tested on
  the held-out one): **11 of 12 pass**, total DCG 8.63 of 12 — the
  model is not just fitted to the practice set.

## Limitations

- p01 (0.30) is the one practice miss: a quiet week with only 2
  breakouts, one of them a 3-day-old launch whose first day was its
  peak. Two look-alike young launches sit above it, and the snapshot
  barely separates them — that pick is close to a coin flip.
- About 1 in 7 practice breakouts were flat at the snapshot and only
  started rising inside the 30 days after it. Nothing in the snapshot
  predicts those, so the model does not chase them; it accepts missing
  them rather than diluting the list with flat games.
- The dead-week gate keys off platform drift measured on the practice
  weeks (dead −0.02, quiet −0.01 to 0.00). A hidden dead week drifting
  near the boundary could slip past it; the gate uses two tripwires
  (drift and the second-half/first-half ratio) to make that less likely.

## License

MIT — see LICENSE.
