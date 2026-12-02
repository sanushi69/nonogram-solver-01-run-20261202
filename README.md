# Nonogram solver — entry 2

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Entry 2 for the [make.fun bounty **nonogram-solver-01-run-20261202**](https://make.fun/bounty/nonogram-solver-01-run-20261202)
(Build the best nonogram solver, $150, deadline 2026-12-04T12:00:00Z).
A total reset of entry 1: entry 1 scored 600,000 (6/10) with exact DP +
probing; this entry adds belief propagation and line-placement search.

## Practice score

**1,000,000 (10/10)** on the practice set, **~3.5 s** wall for the whole
10-puzzle set (limit 60 s), deterministic (two runs byte-identical).
Verified with the kit's `grade-local --driver process`: all 10 instances
1000/1000, `passed: 1`, size 34,321 bytes.

## How it works (`main.ts`, Node 22, no dependencies)

- **Exact DP line solver** — forward/backward placement counts per line,
  per-cell marginals via the empty-count identity, O(n·k) a line.
- **Worklist propagation** — only rows/columns touched by a new fix are
  re-solved.
- **Loopy belief propagation (25 rounds)** — row/column factors exchange
  *extrinsic* messages (each factor's marginal with the cell's own incoming
  prior divided out in odds space, so nothing is counted twice).
- **Progressive decimation** — fix every cell BP is sure about, starting
  strict (threshold 0.001) and relaxing (0.01, 0.05, 0.1, 0.2). Each round
  is validated twice (a placement check over the most constrained lines,
  then a short search that must not exhaust its tree); a poisoned round is
  rolled back.
- **Full probing** — probe the most uncertain cells both ways, keep cells
  forced to the same value in both branches.
- **Line-placement search** — DFS branching on a whole line's placements
  (most constrained line, ranked by the line's own DP marginals), with
  single-cell branching as fallback. All budgets are deterministic work
  counts, never the wall clock.

## Run locally

```sh
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads every `<id>/puzzle.txt` under the input dir and writes
`<id>/solution.txt` (`#` filled, `.` empty, one line a row).
