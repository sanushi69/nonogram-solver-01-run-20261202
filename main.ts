// Nonogram solver, entry 2: loopy belief propagation + decimation + probing
// + line-placement search.
//
// Architecture (written from the competition spec in the kit's RULES.txt):
//  - Exact forward/backward DP line solver: counts placements of a line's
//    clues consistent with the cells fixed so far, and returns per-cell
//    marginals (probability a cell is filled). Unweighted it yields forced
//    cells; weighted by a prior it yields BP messages. Marginals use the
//    empty-count identity, O(n*k) for a whole line at once.
//  - Worklist propagation: only rows/columns touched by a new fix are
//    re-solved, so a search node costs a few line solves, not a full sweep.
//  - Loopy BP (25 rounds): row and column factors exchange EXTRINSIC
//    messages (each factor's marginal with the cell's own incoming prior
//    divided out in odds space, so no information is counted twice); cell
//    belief is the normalised product of the two incoming messages.
//  - Progressive decimation: fix every cell BP is sure about, starting at
//    a strict threshold (0.001) and relaxing step by step (0.01, 0.05, 0.1,
//    0.2) while fresh BP rounds still fix cells. Each round is validated
//    twice (a placement check over the most constrained lines, then a short
//    search that must not exhaust its tree); a poisoned round is rolled
//    back and stops the decimation.
//  - Full probing: probe the most uncertain cells both ways and keep cells
//    forced to the same value in both branches; a failed probe proves the
//    state unsolvable and rolls decimation rounds back one at a time.
//  - DFS: branch on a whole line's placements (most constrained line,
//    placements ranked by the line's own DP marginals under the frozen
//    beliefs), likelier first. Falls back to single-cell branching when no
//    line has few placements. All budgets are deterministic work counts,
//    never the wall clock, so two runs are byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// Deterministic work budgets: node = one DFS branching step. The large
// budget is deliberately modest: every practice puzzle solves in at most
// ~225 nodes, so 4000 is ~18x headroom, while a puzzle that thrashes
// through its whole budget costs ~25s at worst instead of ~50s, leaving
// the 60s whole-set wall intact for the remaining puzzles.
const NODE_BUDGET_SMALL = 2000; // puzzles with <= 1200 cells
const NODE_BUDGET_LARGE = 4000; // puzzles with > 1200 cells
const BP_ROUNDS = 25;
const MINI_SEARCH_BUDGET = 300;
const VALIDATE_LINES = 5;

let nodesUsed = 0;

// Scratch buffers shared by lineSolve (single-threaded, never re-entrant).
const SC_N = 80;
const SC_K = 40;
const scCanFill = new Uint8Array(SC_N);
const scCanEmpty = new Uint8Array(SC_N);
const scWFill = new Float64Array(SC_N);
const scWEmpty = new Float64Array(SC_N);
const scPreFill = new Float64Array(SC_N + 1);
const scPreBad = new Int32Array(SC_N + 1);
const scP = new Float64Array((SC_N + 1) * (SC_K + 1));
const scS = new Float64Array((SC_N + 1) * (SC_K + 1));
const scMarg = new Float64Array(SC_N);

// ---- line DP ------------------------------------------------------------
// P[i][b]: weighted count of ways to place the first b blocks inside cells
// [0..i). S[i][b]: weighted count of ways to place blocks b..k-1 inside
// cells [i..n). Weights: wFill[c] if a cell is filled, wEmpty[c] if empty.
// Returns null on contradiction (total 0), else { total, marg } with marg[c]
// the weighted probability that cell c is filled.
function lineSolve(
  n: number,
  clues: number[],
  cells: Int8Array,
  prior: Float64Array | null,
): { total: number; marg: Float64Array } | null {
  const k = clues.length;
  const canFill = scCanFill.subarray(0, n);
  const canEmpty = scCanEmpty.subarray(0, n);
  const wFill = scWFill.subarray(0, n);
  const wEmpty = scWEmpty.subarray(0, n);
  for (let c = 0; c < n; c++) {
    const v = cells[c]!;
    canFill[c] = v !== 0 ? 1 : 0;
    canEmpty[c] = v !== 1 ? 1 : 0;
    if (prior) {
      const p = prior[c]!;
      const pc = p < 0.001 ? 0.001 : p > 0.999 ? 0.999 : p;
      wFill[c] = pc;
      wEmpty[c] = 1 - pc;
    } else {
      wFill[c] = 1;
      wEmpty[c] = 1;
    }
  }
  // Prefix products of wFill and prefix counts of unfillable cells, so a
  // block's weight and feasibility are both O(1).
  const preFill = scPreFill.subarray(0, n + 1);
  const preBad = scPreBad.subarray(0, n + 1);
  preFill[0] = 1;
  for (let c = 0; c < n; c++) {
    preFill[c + 1] = preFill[c]! * wFill[c]!;
    preBad[c + 1] = preBad[c]! + (canFill[c] ? 0 : 1);
  }
  const blockW = (s: number, e: number): number => {
    if (preBad[e]! - preBad[s]! > 0) return 0;
    return preFill[e]! / preFill[s]!;
  };

  const W = k + 1;
  const P = scP.subarray(0, (n + 1) * W);
  P.fill(0);
  P[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let b = 0; b <= k; b++) {
      let sum = 0;
      if (canEmpty[i - 1]) sum += P[(i - 1) * W + b]! * wEmpty[i - 1]!;
      if (b > 0) {
        const l = clues[b - 1]!;
        const s = i - l;
        if (s >= 0) {
          const bw = blockW(s, i);
          if (bw > 0) {
            if (s === 0) {
              sum += P[b - 1]! * bw;
            } else if (canEmpty[s - 1]) {
              sum += P[(s - 1) * W + (b - 1)]! * wEmpty[s - 1]! * bw;
            }
          }
        }
      }
      P[i * W + b] = sum;
    }
  }
  const total = P[n * W + k]!;
  if (!(total > 0)) return null;

  const S = scS.subarray(0, (n + 1) * W);
  S.fill(0);
  S[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let b = 0; b <= k; b++) {
      let sum = 0;
      if (canEmpty[i]) sum += S[(i + 1) * W + b]! * wEmpty[i]!;
      if (b < k) {
        const l = clues[b]!;
        const e = i + l;
        if (e <= n) {
          const bw = blockW(i, e);
          if (bw > 0) {
            if (e === n) {
              sum += S[n * W + (b + 1)]! * bw;
            } else if (canEmpty[e]) {
              sum += S[(e + 1) * W + (b + 1)]! * wEmpty[e]! * bw;
            }
          }
        }
      }
      S[i * W + b] = sum;
    }
  }

  // Marginals via the empty-count identity: a placement has cell c empty
  // iff its blocks split at c, so empty(c) = wEmpty[c] * sum_b P[c][b]*S[c+1][b]
  // and marg[c] = 1 - empty(c)/total. O(n*k) for all cells at once.
  const marg = scMarg.subarray(0, n);
  for (let c = 0; c < n; c++) {
    if (!canEmpty[c]) {
      marg[c] = 1;
      continue;
    }
    let empty = 0;
    for (let b = 0; b <= k; b++) empty += P[c * W + b]! * S[(c + 1) * W + b]!;
    marg[c] = 1 - (wEmpty[c]! * empty) / total;
  }
  return { total, marg };
}

// Enumerate every placement of a line's clues consistent with its fixed
// cells. Returns null when there are more than cap placements.
function enumeratePlacements(
  n: number,
  clues: number[],
  cells: Int8Array,
  cap: number,
): Int8Array[] | null {
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  const rec = (blockIdx: number, pos: number): void => {
    if (out.length > cap) return;
    if (blockIdx === clues.length) {
      // Trailing cells start at pos-1: the recursion advances pos past the
      // last block's end, but the cell right after the last block has no
      // mandatory gap, so it must still be checked empty-able.
      for (let c = Math.max(0, pos - 1); c < n; c++) if (cells[c] === 1) return;
      out.push(cur.slice());
      return;
    }
    const l = clues[blockIdx]!;
    let minLen = 0;
    for (let b = blockIdx; b < clues.length; b++) minLen += clues[b]! + 1;
    minLen -= 1;
    const lastStart = n - minLen;
    for (let s = pos; s <= lastStart; s++) {
      let ok = true;
      for (let c = pos; c < s; c++) {
        if (cells[c] === 1) {
          ok = false;
          break;
        }
      }
      if (!ok) break; // a filled cell in the gap kills this and later starts
      for (let c = s; c < s + l; c++) {
        if (cells[c] === 0) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (blockIdx < clues.length - 1 && s + l < n && cells[s + l] === 1) continue;
      for (let c = s; c < s + l; c++) cur[c] = 1;
      rec(blockIdx + 1, s + l + 1);
      for (let c = s; c < s + l; c++) cur[c] = 0;
      if (out.length > cap) return;
      if (cells[s] === 1) break; // a filled cell must be covered by this block
    }
  };
  rec(0, 0);
  return out.length > cap ? null : out;
}

// ---- puzzle -------------------------------------------------------------
class Puzzle {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  grid: Int8Array; // -1 unknown, 0 empty, 1 filled
  nodeBudget: number;
  // Worklist state.
  dirtyR: Uint8Array;
  dirtyC: Uint8Array;
  queue: number[];
  qHead: number;
  rowCells: Int8Array;
  colCells: Int8Array;
  rowTotal: Float64Array;
  colTotal: Float64Array;
  constructor(W: number, H: number, rowClues: number[][], colClues: number[][]) {
    this.W = W;
    this.H = H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.grid = new Int8Array(W * H).fill(-1);
    const cells = W * H;
    this.nodeBudget = cells <= 1200 ? NODE_BUDGET_SMALL : NODE_BUDGET_LARGE;
    this.dirtyR = new Uint8Array(H);
    this.dirtyC = new Uint8Array(W);
    this.queue = [];
    this.qHead = 0;
    this.rowCells = new Int8Array(W);
    this.colCells = new Int8Array(H);
    this.rowTotal = new Float64Array(H).fill(Infinity);
    this.colTotal = new Float64Array(W).fill(Infinity);
  }
  idx(r: number, c: number): number {
    return r * this.W + c;
  }
  markDirty(r: number, c: number): void {
    if (!this.dirtyR[r]) {
      this.dirtyR[r] = 1;
      this.queue.push(r);
    }
    if (!this.dirtyC[c]) {
      this.dirtyC[c] = 1;
      this.queue.push(this.H + c);
    }
  }
  markAllDirty(): void {
    for (let r = 0; r < this.H; r++) {
      this.dirtyR[r] = 1;
      this.queue.push(r);
    }
    for (let c = 0; c < this.W; c++) {
      this.dirtyC[c] = 1;
      this.queue.push(this.H + c);
    }
  }
  fix(r: number, c: number, v: number): void {
    const i = this.idx(r, c);
    if (this.grid[i] === -1) {
      this.grid[i] = v;
      this.markDirty(r, c);
    }
  }
  // Propagate forced cells until the worklist empties. False = contradiction.
  propagate(): boolean {
    // Compact the consumed prefix so the queue never grows without bound.
    if (this.qHead > 0) {
      this.queue = this.queue.slice(this.qHead);
      this.qHead = 0;
    }
    while (this.qHead < this.queue.length) {
      const id = this.queue[this.qHead++]!;
      if (id < this.H) {
        const r = id;
        this.dirtyR[r] = 0;
        for (let c = 0; c < this.W; c++) this.rowCells[c] = this.grid[this.idx(r, c)]!;
        const res = lineSolve(this.W, this.rowClues[r]!, this.rowCells, null);
        if (!res) return false;
        this.rowTotal[r] = res.total;
        for (let c = 0; c < this.W; c++) {
          const m = res.marg[c]!;
          const i = this.idx(r, c);
          if (this.grid[i] === -1) {
            if (m <= 1e-9) this.fix(r, c, 0);
            else if (m >= 1 - 1e-9) this.fix(r, c, 1);
          }
        }
      } else {
        const c = id - this.H;
        this.dirtyC[c] = 0;
        for (let r = 0; r < this.H; r++) this.colCells[r] = this.grid[this.idx(r, c)]!;
        const res = lineSolve(this.H, this.colClues[c]!, this.colCells, null);
        if (!res) return false;
        this.colTotal[c] = res.total;
        for (let r = 0; r < this.H; r++) {
          const m = res.marg[r]!;
          const i = this.idx(r, c);
          if (this.grid[i] === -1) {
            if (m <= 1e-9) this.fix(r, c, 0);
            else if (m >= 1 - 1e-9) this.fix(r, c, 1);
          }
        }
      }
    }
    return true;
  }
  solved(): boolean {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) return false;
    return true;
  }
  unknownCount(): number {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) n++;
    return n;
  }
  // Snapshot/restore the worklist and the per-line placement totals, keeping
  // only the unprocessed tail of the queue.
  snapshotState(): { q: number[]; rt: Float64Array; ct: Float64Array } {
    return { q: this.queue.slice(this.qHead), rt: this.rowTotal.slice(), ct: this.colTotal.slice() };
  }
  restoreState(saved: { q: number[]; rt: Float64Array; ct: Float64Array }): void {
    this.queue = saved.q.slice();
    this.qHead = 0;
    this.dirtyR.fill(0);
    this.dirtyC.fill(0);
    for (const id of saved.q) {
      if (id < this.H) this.dirtyR[id] = 1;
      else this.dirtyC[id - this.H] = 1;
    }
    this.rowTotal.set(saved.rt);
    this.colTotal.set(saved.ct);
  }
  // Full snapshot (grid + worklist + line totals) for decimation rollback.
  snapshot(): { grid: Int8Array; st: { q: number[]; rt: Float64Array; ct: Float64Array } } {
    return { grid: this.grid.slice(), st: this.snapshotState() };
  }
  restoreSnap(snap: { grid: Int8Array; st: { q: number[]; rt: Float64Array; ct: Float64Array } }): void {
    this.grid.set(snap.grid);
    this.restoreState(snap.st);
  }
  // Loopy BP: row/column factors exchange EXTRINSIC messages. The factor's
  // marginal for a cell is computed with all cells' priors, then the cell's
  // own incoming prior is divided out (in odds space) so the message carries
  // only what the factor itself says; without this the cell's other-factor
  // information is counted twice and beliefs go spuriously extreme.
  beliefPropagation(): Float64Array {
    const N = this.W * this.H;
    const msgR = new Float64Array(N).fill(0.5);
    const msgC = new Float64Array(N).fill(0.5);
    const belief = new Float64Array(N).fill(0.5);
    for (let i = 0; i < N; i++) {
      if (this.grid[i] === 1) belief[i] = 1;
      else if (this.grid[i] === 0) belief[i] = 0;
    }
    const extrinsic = (m: number, p: number): number => {
      if (m >= 1 - 1e-12) return 1;
      if (m <= 1e-12) return 0;
      const pc = p < 0.001 ? 0.001 : p > 0.999 ? 0.999 : p;
      const odds = (m / (1 - m)) / (pc / (1 - pc));
      return odds / (1 + odds);
    };
    const rowCells = new Int8Array(this.W);
    const rowPrior = new Float64Array(this.W);
    const colCells = new Int8Array(this.H);
    const colPrior = new Float64Array(this.H);
    for (let round = 0; round < BP_ROUNDS; round++) {
      for (let r = 0; r < this.H; r++) {
        for (let c = 0; c < this.W; c++) {
          rowCells[c] = this.grid[this.idx(r, c)]!;
          rowPrior[c] = msgC[this.idx(r, c)]!;
        }
        const res = lineSolve(this.W, this.rowClues[r]!, rowCells, rowPrior);
        if (!res) return belief;
        for (let c = 0; c < this.W; c++) {
          const i = this.idx(r, c);
          msgR[i] = 0.5 * msgR[i]! + 0.5 * extrinsic(res.marg[c]!, rowPrior[c]!);
        }
      }
      for (let c = 0; c < this.W; c++) {
        for (let r = 0; r < this.H; r++) {
          colCells[r] = this.grid[this.idx(r, c)]!;
          colPrior[r] = msgR[this.idx(r, c)]!;
        }
        const res = lineSolve(this.H, this.colClues[c]!, colCells, colPrior);
        if (!res) return belief;
        for (let r = 0; r < this.H; r++) {
          const i = this.idx(r, c);
          msgC[i] = 0.5 * msgC[i]! + 0.5 * extrinsic(res.marg[r]!, colPrior[r]!);
        }
      }
      for (let i = 0; i < N; i++) {
        if (this.grid[i] !== -1) continue;
        const a = msgR[i]!;
        const b = msgC[i]!;
        const num = a * b;
        const den = num + (1 - a) * (1 - b);
        belief[i] = den > 0 ? num / den : 0.5;
      }
    }
    return belief;
  }
  // Strong, cheap solvability check: take the most constrained lines and try
  // each of their placements with propagation alone. A solvable state always
  // has at least one placement per line that propagates cleanly; if any
  // line's every placement contradicts, the state is certainly unsolvable
  // (poisoned). One-sided: passing proves nothing, failing proves poison.
  validateState(): boolean {
    const lines: Array<{ total: number; isRow: boolean; idx: number }> = [];
    for (let r = 0; r < this.H; r++) {
      const t = this.rowTotal[r]!;
      if (t > 1 && t <= 64) lines.push({ total: t, isRow: true, idx: r });
    }
    for (let c = 0; c < this.W; c++) {
      const t = this.colTotal[c]!;
      if (t > 1 && t <= 64) lines.push({ total: t, isRow: false, idx: c });
    }
    lines.sort((a, b) => (a.total !== b.total ? a.total - b.total : a.idx - b.idx));
    const test = lines.slice(0, VALIDATE_LINES);
    if (test.length === 0) return true; // nothing constraining enough to test
    const saved = this.grid.slice();
    const savedQ = this.snapshotState();
    for (const ln of test) {
      const n = ln.isRow ? this.W : this.H;
      const clues = ln.isRow ? this.rowClues[ln.idx]! : this.colClues[ln.idx]!;
      const cells = ln.isRow ? this.rowCells : this.colCells;
      if (ln.isRow) {
        for (let c = 0; c < this.W; c++) cells[c] = this.grid[this.idx(ln.idx, c)]!;
      } else {
        for (let r = 0; r < this.H; r++) cells[r] = this.grid[this.idx(r, ln.idx)]!;
      }
      const placements = enumeratePlacements(n, clues, cells, 64);
      if (!placements || placements.length <= 1) continue;
      let anyOk = false;
      for (const pl of placements) {
        this.grid.set(saved);
        this.restoreState(savedQ);
        for (let c = 0; c < n; c++) {
          if (ln.isRow) this.fix(ln.idx, c, pl[c]!);
          else this.fix(c, ln.idx, pl[c]!);
        }
        if (this.propagate()) {
          anyOk = true;
          break;
        }
      }
      this.grid.set(saved);
      this.restoreState(savedQ);
      if (!anyOk) return false;
    }
    this.grid.set(saved);
    this.restoreState(savedQ);
    return true;
  }
  // Fix every unknown cell BP is sure about (belief beyond threshold), in
  // small groups ordered by confidence. A group is validated by propagation:
  // if it contradicts, the group holds a wrong cell, so the whole group is
  // skipped (its correct cells are merely lost, never wrongly kept). A
  // correct partial assignment always extends to a solution, so a
  // contradiction proves the group wrong.
  decimate(belief: Float64Array, threshold = 0.03): boolean {
    const order: number[] = [];
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === -1 && (belief[i]! >= 1 - threshold || belief[i]! <= threshold)) {
        order.push(i);
      }
    }
    order.sort((a, b) => {
      const da = Math.abs(belief[a]! - 0.5);
      const db = Math.abs(belief[b]! - 0.5);
      if (db !== da) return db - da;
      return a - b;
    });
    const GROUP = 24;
    for (let g = 0; g < order.length; g += GROUP) {
      const group = order.slice(g, g + GROUP);
      const saved = this.grid.slice();
      const savedQ = this.snapshotState();
      for (const i of group) {
        if (this.grid[i] !== -1) continue;
        this.grid[i] = belief[i]! >= 0.5 ? 1 : 0;
        this.markDirty(Math.floor(i / this.W), i % this.W);
      }
      if (!this.propagate()) {
        this.grid.set(saved);
        this.restoreState(savedQ);
      }
    }
    return true;
  }
  // Probe one cell both ways; harvest cells forced to the same value in
  // both branches. Returns false when both branches contradict (the state
  // is unsolvable).
  probeCell(i: number): boolean {
    const saved = this.grid.slice();
    const savedQ = this.snapshotState();
    // seen: cell -> { value, branches }: apply only cells forced to the same
    // value in BOTH branches (branches == 2). A cell forced in one branch
    // only, or to different values, is not forced overall.
    const seen = new Map<number, { v: number; branches: number }>();
    for (const v of [0, 1] as const) {
      this.grid.set(saved);
      this.queue = [];
      this.qHead = 0;
      this.dirtyR.fill(0);
      this.dirtyC.fill(0);
      const r = Math.floor(i / this.W);
      const c = i % this.W;
      this.grid[i] = v;
      this.markDirty(r, c);
      if (!this.propagate()) {
        // v impossible: the other value is forced.
        this.grid.set(saved);
        this.restoreState(savedQ);
        this.grid[i] = v === 0 ? 1 : 0;
        this.markDirty(r, c);
        return this.propagate();
      }
      for (let j = 0; j < this.grid.length; j++) {
        if (saved[j] === -1 && this.grid[j] !== -1) {
          const e = seen.get(j);
          if (!e) seen.set(j, { v: this.grid[j]!, branches: 1 });
          else if (e.v !== this.grid[j]) e.branches = -1;
          else e.branches++;
        }
      }
    }
    this.grid.set(saved);
    this.restoreState(savedQ);
    for (const [j, e] of seen) {
      if (e.branches !== 2) continue;
      this.grid[j] = e.v;
      this.markDirty(Math.floor(j / this.W), j % this.W);
    }
    return this.propagate();
  }
  // Full probing pass: probe the most uncertain cells.
  probeAll(belief: Float64Array): boolean {
    const order: number[] = [];
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === -1) order.push(i);
    }
    order.sort((a, b) => {
      const da = Math.abs(belief[a]! - 0.5);
      const db = Math.abs(belief[b]! - 0.5);
      if (da !== db) return da - db; // most uncertain first
      return a - b;
    });
    const limit = Math.min(order.length, 20);
    for (let t = 0; t < limit; t++) {
      const i = order[t]!;
      if (this.grid[i] !== -1) continue;
      if (!this.probeCell(i)) return false;
      if (this.solved()) return true;
    }
    return true;
  }
  // DFS with BP-guided branching (beliefs from the last BP run, refreshed
  // near the root where the choice matters most). nodesLeft is a per-puzzle
  // deterministic work budget.
  search(nodesLeft: { n: number }, belief: Float64Array | null, depth: number): boolean {
    if (!this.propagate()) return false;
    if (this.solved()) return true;
    if (nodesLeft.n <= 0) return false;
    nodesLeft.n--;
    nodesUsed++;
    // Refresh beliefs near the root; deeper nodes reuse them.
    if (depth <= 2) belief = this.beliefPropagation();
    // Branch on a whole line's placements when the most constrained line
    // has few of them. Each branch fixes a full line, so the tree stays
    // shallow.
    {
      let lineTotal = Infinity;
      let lineIsRow = true;
      let lineIdx = -1;
      for (let r = 0; r < this.H; r++) {
        const t = this.rowTotal[r]!;
        if (t > 1 && t <= 64 && t < lineTotal) {
          lineTotal = t;
          lineIsRow = true;
          lineIdx = r;
        }
      }
      for (let c = 0; c < this.W; c++) {
        const t = this.colTotal[c]!;
        if (t > 1 && t <= 64 && t < lineTotal) {
          lineTotal = t;
          lineIsRow = false;
          lineIdx = c;
        }
      }
      if (lineIdx >= 0) {
        const n = lineIsRow ? this.W : this.H;
        const clues = lineIsRow ? this.rowClues[lineIdx]! : this.colClues[lineIdx]!;
        const cells = lineIsRow ? this.rowCells : this.colCells;
        if (lineIsRow) {
          for (let c = 0; c < this.W; c++) cells[c] = this.grid[this.idx(lineIdx, c)]!;
        } else {
          for (let r = 0; r < this.H; r++) cells[r] = this.grid[this.idx(r, lineIdx)]!;
        }
        const placements = enumeratePlacements(n, clues, cells, 64);
        if (placements && placements.length > 1) {
          // Rank placements by the line's own marginals (line DP with the
          // frozen beliefs as priors): the marginal already folds the line's
          // clues in, so it ranks placements far more sharply than the raw
          // cell beliefs do.
          const prior = new Float64Array(n);
          for (let c = 0; c < n; c++) {
            const i = lineIsRow ? this.idx(lineIdx, c) : this.idx(c, lineIdx);
            prior[c] = belief ? belief[i]! : 0.5;
          }
          const margRes = lineSolve(n, clues, cells, prior);
          const scored = placements.map((pl, pi) => {
            let s = 0;
            for (let c = 0; c < n; c++) {
              const p = margRes ? margRes.marg[c]! : prior[c]!;
              const q = pl[c] === 1 ? p : 1 - p;
              s += Math.log(q < 1e-9 ? 1e-9 : q > 1 - 1e-9 ? 1 - 1e-9 : q);
            }
            return { pl, s, pi };
          });
          scored.sort((a, b) => (b.s !== a.s ? b.s - a.s : a.pi - b.pi));
          const saved = this.grid.slice();
          const savedQ = this.snapshotState();
          for (const { pl } of scored) {
            this.grid.set(saved);
            this.restoreState(savedQ);
            for (let c = 0; c < n; c++) {
              if (lineIsRow) this.fix(lineIdx, c, pl[c]!);
              else this.fix(c, lineIdx, pl[c]!);
            }
            if (this.search(nodesLeft, belief, depth + 1)) return true;
            if (nodesLeft.n <= 0) {
              this.grid.set(saved);
              this.restoreState(savedQ);
              return false;
            }
          }
          this.grid.set(saved);
          this.restoreState(savedQ);
          return false;
        }
      }
    }
    // Fall back to single-cell branching: the most uncertain cell in the
    // most constrained line (or globally), likelier value first.
    let best = -1;
    let bestScore = 2;
    let bestLineTotal = Infinity;
    let bestIsRow = true;
    let bestLine = -1;
    for (let r = 0; r < this.H; r++) {
      const t = this.rowTotal[r]!;
      if (t > 1 && t < bestLineTotal) {
        let hasUnknown = false;
        for (let c = 0; c < this.W; c++) {
          if (this.grid[this.idx(r, c)] === -1) {
            hasUnknown = true;
            break;
          }
        }
        if (hasUnknown) {
          bestLineTotal = t;
          bestIsRow = true;
          bestLine = r;
        }
      }
    }
    for (let c = 0; c < this.W; c++) {
      const t = this.colTotal[c]!;
      if (t > 1 && t < bestLineTotal) {
        let hasUnknown = false;
        for (let r = 0; r < this.H; r++) {
          if (this.grid[this.idx(r, c)] === -1) {
            hasUnknown = true;
            break;
          }
        }
        if (hasUnknown) {
          bestLineTotal = t;
          bestIsRow = false;
          bestLine = c;
        }
      }
    }
    if (bestLine >= 0) {
      if (bestIsRow) {
        for (let c = 0; c < this.W; c++) {
          const i = this.idx(bestLine, c);
          if (this.grid[i] !== -1) continue;
          const b = belief ? belief[i]! : 0.5;
          const s = Math.abs(b - 0.5);
          if (s < bestScore) {
            bestScore = s;
            best = i;
          }
        }
      } else {
        for (let r = 0; r < this.H; r++) {
          const i = this.idx(r, bestLine);
          if (this.grid[i] !== -1) continue;
          const b = belief ? belief[i]! : 0.5;
          const s = Math.abs(b - 0.5);
          if (s < bestScore) {
            bestScore = s;
            best = i;
          }
        }
      }
    }
    if (best === -1) {
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] !== -1) continue;
        const b = belief ? belief[i]! : 0.5;
        const s = Math.abs(b - 0.5);
        if (s < bestScore) {
          bestScore = s;
          best = i;
        }
      }
    }
    if (best === -1) return true;
    const saved = this.grid.slice();
    const savedQ = this.snapshotState();
    const b = belief ? belief[best]! : 0.5;
    const order = b >= 0.5 ? [1, 0] : [0, 1];
    const r = Math.floor(best / this.W);
    const c = best % this.W;
    for (const v of order) {
      this.grid.set(saved);
      this.restoreState(savedQ);
      this.grid[best] = v;
      this.markDirty(r, c);
      if (this.search(nodesLeft, belief, depth + 1)) return true;
      if (nodesLeft.n <= 0) {
        this.grid.set(saved);
        this.restoreState(savedQ);
        return false;
      }
    }
    this.grid.set(saved);
    this.restoreState(savedQ);
    return false;
  }
  solve(): boolean {
    this.markAllDirty();
    if (!this.propagate()) return false;
    if (this.solved()) return true;
    let belief: Float64Array | null = null;
    // roundStates[k] = state after decimation round k-1 (roundStates[0] is
    // the pre-decimation state). A search that fails fast means the
    // decimation poisoned the grid, so we roll rounds back and retry.
    const roundStates: Array<{ grid: Int8Array; st: { q: number[]; rt: Float64Array; ct: Float64Array } }> = [];
    roundStates.push(this.snapshot());
    // Progressive decimation: start strict (0.001), then relax the threshold
    // step by step while fresh BP rounds still fix cells. Each round is
    // validated (a poisoned round is rolled back and stops the decimation),
    // so relaxing the threshold cannot corrupt the grid.
    const thresholds = [0.001, 0.01, 0.05, 0.1, 0.2];
    let stopDecimating = false;
    for (const th of thresholds) {
      if (stopDecimating || this.solved()) break;
      for (let round = 0; round < 12 && !this.solved(); round++) {
        belief = this.beliefPropagation();
        const before = this.unknownCount();
        const snap = this.snapshot();
        this.decimate(belief, th);
        // Stop this threshold when a fresh BP round fixes nothing new.
        if (this.unknownCount() === before) break;
        // Validate the round: if it poisoned the state, roll it back and
        // stop decimating entirely.
        if (!this.validateState()) {
          this.restoreSnap(snap);
          stopDecimating = true;
          break;
        }
        // Deeper check: a short search that exhausts its tree proves the
        // round poisoned the state even when one-ply validation passes.
        // (A budget-exhausted result is inconclusive and keeps the round.)
        // A successful short search solves the puzzle outright.
        if (!this.solved()) {
          const beforeMini = nodesUsed;
          if (this.search({ n: MINI_SEARCH_BUDGET }, belief, 0)) return true;
          if (nodesUsed - beforeMini < MINI_SEARCH_BUDGET) {
            this.restoreSnap(snap);
            stopDecimating = true;
            break;
          }
        }
        roundStates.push(this.snapshot());
      }
    }
    // Validate the decimated state with probing (a failed probe proves it
    // unsolvable). On poison, roll decimation rounds back one at a time and
    // re-validate, keeping the good rounds.
    if (!this.solved()) {
      for (;;) {
        belief = this.beliefPropagation();
        if (this.probeAll(belief)) break;
        if (roundStates.length <= 1) break;
        roundStates.pop();
        this.restoreSnap(roundStates[roundStates.length - 1]!);
        belief = null;
      }
    }
    if (this.solved()) return true;
    // Search, rolling decimation rounds back on fast failure (poison).
    let ok = false;
    for (;;) {
      const beforeNodes = nodesUsed;
      ok = this.search({ n: this.nodeBudget }, belief, 0);
      if (ok) break;
      const used = nodesUsed - beforeNodes;
      if (used >= this.nodeBudget * 0.1) break; // hard puzzle, not poison
      if (roundStates.length <= 1) break; // nothing left to roll back
      roundStates.pop();
      this.restoreSnap(roundStates[roundStates.length - 1]!);
      belief = null; // search refreshes BP near the root
    }
    return ok;
  }
}

// ---- driver ----------------------------------------------------------------
function parsePuzzle(text: string): { W: number; H: number; rowClues: number[][]; colClues: number[][] } {
  const lines = text.split('\n');
  const [W, H] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    if (s === undefined) return [];
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let r = 0; r < H!; r++) rowClues.push(clue(lines[1 + r]));
  const colClues: number[][] = [];
  for (let c = 0; c < W!; c++) colClues.push(clue(lines[1 + H! + c]));
  return { W: W!, H: H!, rowClues, colClues };
}

for (const id of readdirSync(I).sort()) {
  const { W, H, rowClues, colClues } = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const p = new Puzzle(W, H, rowClues, colClues);
  const ok = p.solve();
  // Always write a well-formed grid (unknowns default to empty).
  const rows: string[] = [];
  for (let r = 0; r < H; r++) {
    let line = '';
    for (let c = 0; c < W; c++) {
      const v = p.grid[p.idx(r, c)];
      line += v === 1 ? '#' : '.';
    }
    rows.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
