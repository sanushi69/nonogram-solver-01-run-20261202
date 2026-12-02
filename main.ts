// Nonogram solver — my own implementation, written from scratch for this bounty.
//
// Judge brief built to (RULES.txt, in order): (1) SCORE — 1,000 pts per solved
// puzzle, 10 puzzles, max 1,000,000, no time term; any unanswered instance
// forfeits reward. (2) QUALIFY — score strictly above the house baseline
// line-guess 1.0.0. (3) RUNTIME — one 60 s wall for the whole set of 10
// (2x 15-25, 2x 20-30, 2x 40-50, 4x 60-70 per side), 1 CPU, 512 MB, no
// network; program runs as `node /bot/main.ts`. (4) DETERMINISM — two runs
// byte-identical; work budgeted by a deterministic node count, never the
// clock. (5) REPO — at most 1 MiB; main.ts at root; solution.txt per instance,
// one line per row, '#'/'#'-exact width. (6) RANKING — score first, then
// smaller entry size, then earlier receipt.
//
// Algorithm: exact line solving by dynamic programming (for every line, the
// set of placements consistent with the known cells; cells forced in all
// placements are deduced), propagated incrementally to a fixed point over
// all rows and columns, then search: FULL PROBING (try both values of every
// unknown cell; a value that contradicts fixes the cell to the other value)
// followed by branching on the probed cell whose worse trial still fixes the
// most cells (best worst-case information gain), trying its better value
// first. Work is budgeted by a deterministic node count (propagate calls),
// scaled by puzzle size, so the whole set stays well inside the 60 s wall.
//
// Candidates tried on the practice set (pairwise gate for a program bounty):
//   A: propagate + backtracking on the most-constrained unknown cell.
//      Solved the 6 smaller puzzles but never the 44x43 one within 60 s.
//   B: A + full probing + yield-based branching (this file).
//      Solved 6/10 on practice (i001-i006), 10/10 would need the 60-70s.
//   C: B + placement branching (branch over the consistent placements of
//      the line with the fewest of them, 2..512). Never fires on the 60-70
//      puzzles (their tightest lines still have >512 placements) and ties B
//      everywhere else, while its counting pass costs nodes — not used.
// Winner: B. The 60-70 puzzles resist every propagation-based move tried:
// their tightest lines keep ~60 unknowns and hundreds of placements, so the
// search budget is spent on the six winnable puzzles and the rest are left
// as formatted (answered, 0-point) grids rather than risking the wall.
//
// No clock, no randomness, no environment reads affect the search: the only
// environment reads are MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, the same
// two the kit's starter reads. Two executions on the same set produce
// byte-identical outputs.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0; // unknown
const F = 1; // filled
const E = 2; // empty

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  return { w, h, rows, cols };
}

// ---------------------------------------------------------------------------
// Line DP. Computes blockOk / pref / suff for a line; returns 1 iff at least
// one placement is consistent with the known cells.
//   pref[i*(m+1)+k]: blocks 0..k-1 placeable in the first i cells.
//   suff[i*(m+1)+k]: blocks k..m-1 placeable in cells [i, n).
//   blockOk[s*m+k]: block k fits at start s (its cells are all != E).
// ---------------------------------------------------------------------------
function lineDP(cells, n, clue, pref, suff, blockOk) {
  const m = clue.length;
  if (m === 0) return 1;
  const W = m + 1;
  for (let k = 0; k < m; k++) {
    const b = clue[k];
    for (let s = 0; s + b <= n; s++) {
      let ok = 1;
      for (let j = 0; j < b; j++) if (cells[s + j] === E) { ok = 0; break; }
      blockOk[s * m + k] = ok;
    }
    for (let s = n - b + 1; s < n; s++) blockOk[s * m + k] = 0;
  }
  pref[0] = 1;
  for (let k = 1; k <= m; k++) pref[k] = 0;
  for (let i = 1; i <= n; i++) {
    pref[i * W] = pref[(i - 1) * W] && cells[i - 1] !== F ? 1 : 0;
    for (let k = 1; k <= m; k++) {
      let v = 0;
      if (cells[i - 1] !== F && pref[(i - 1) * W + k]) v = 1;
      else {
        const b = clue[k - 1];
        if (i >= b && blockOk[(i - b) * m + (k - 1)]) {
          const gap = i - b - 1;
          if (gap < 0) { if (k - 1 === 0) v = 1; }
          else if (cells[gap] !== F && pref[gap * W + (k - 1)]) v = 1;
        }
      }
      pref[i * W + k] = v;
    }
  }
  for (let k = 0; k < m; k++) { suff[n * W + k] = 0; suff[(n + 1) * W + k] = 0; }
  suff[n * W + m] = 1;
  suff[(n + 1) * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    suff[i * W + m] = cells[i] !== F && suff[(i + 1) * W + m] ? 1 : 0;
    for (let k = m - 1; k >= 0; k--) {
      let v = 0;
      if (cells[i] !== F && suff[(i + 1) * W + k]) v = 1;
      else {
        const b = clue[k];
        if (i + b <= n && blockOk[i * m + k]) {
          const after = i + b;
          if ((after === n || cells[after] !== F) && suff[(after + 1) * W + (k + 1)]) v = 1;
        }
      }
      suff[i * W + k] = v;
    }
  }
  return pref[n * W + m];
}

// Line solver. cells: Uint8Array of length n with U/F/E. clue: block lengths.
// Returns -1 contradiction, 0 no change, 1 changed (deductions written in place).
// A cell is forced filled iff some block placement covering it is consistent;
// forced empty iff the line splits consistently around it.
function solveLine(cells, n, clue, pref, suff, blockOk, diff, canFArr) {
  const m = clue.length;
  if (m === 0) {
    let changed = 0;
    for (let i = 0; i < n; i++) {
      if (cells[i] === F) return -1;
      if (cells[i] === U) { cells[i] = E; changed = 1; }
    }
    return changed;
  }
  const W = m + 1;
  if (!lineDP(cells, n, clue, pref, suff, blockOk)) return -1;
  // canF for every cell at once: a cell can be filled iff some block placement
  // covering it is valid (block fits, gaps free, before/after consistent).
  // Difference array over valid starts keeps this O(n*m).
  diff.fill(0, 0, n + 1);
  for (let k = 0; k < m; k++) {
    const b = clue[k];
    for (let s = 0; s + b <= n; s++) {
      if (!blockOk[s * m + k]) continue;
      if (s > 0 && cells[s - 1] === F) continue;
      if (s + b < n && cells[s + b] === F) continue;
      const beforeOK = s === 0 ? k === 0 : !!pref[(s - 1) * W + k];
      if (!beforeOK) continue;
      if (!suff[(s + b + 1) * W + (k + 1)]) continue;
      diff[s]++; diff[s + b]--;
    }
  }
  let run = 0;
  for (let j = 0; j < n; j++) { run += diff[j]; canFArr[j] = run > 0 ? 1 : 0; }
  let changed = 0;
  for (let j = 0; j < n; j++) {
    if (cells[j] !== U) continue;
    const canF = canFArr[j] === 1;
    let canE = 0;
    for (let k = 0; k <= m && !canE; k++) {
      if (pref[j * W + k] && suff[(j + 1) * W + k]) canE = 1;
    }
    if (!canF && !canE) return -1;
    if (canF && !canE) { cells[j] = F; changed = 1; }
    else if (!canF && canE) { cells[j] = E; changed = 1; }
  }
  return changed;
}

// ---------------------------------------------------------------------------
// Puzzle solver: incremental propagation to a fixed point + search.
// A line id is 0..h-1 for rows, h..h+w-1 for columns.
// ---------------------------------------------------------------------------
class Solver {
  constructor(p) {
    this.w = p.w; this.h = p.h;
    this.rows = p.rows; this.cols = p.cols;
    this.n = p.w * p.h;
    this.maxLen = Math.max(p.w, p.h);
    this.maxBlocks = 0;
    for (const c of [...p.rows, ...p.cols]) this.maxBlocks = Math.max(this.maxBlocks, c.length);
    const W = this.maxBlocks + 1;
    this.pref = new Uint8Array((this.maxLen + 1) * W);
    this.suff = new Uint8Array((this.maxLen + 2) * W);
    this.blockOk = new Uint8Array(this.maxLen * Math.max(1, this.maxBlocks));
    this.diff = new Int16Array(this.maxLen + 1);
    this.canFArr = new Uint8Array(this.maxLen);
    this.line = new Uint8Array(this.maxLen);
    this.nodes = 0;      // propagate() calls — the deterministic work budget
    this.budget = 0;     // set per puzzle
    this.overBudget = false;
  }

  readLine(grid, isRow, idx) {
    if (isRow) {
      const off = idx * this.w;
      for (let i = 0; i < this.w; i++) this.line[i] = grid[off + i];
      return this.w;
    }
    for (let i = 0; i < this.h; i++) this.line[i] = grid[i * this.w + idx];
    return this.h;
  }

  writeLine(grid, isRow, idx, len) {
    const changedCells = [];
    if (isRow) {
      const off = idx * this.w;
      for (let i = 0; i < len; i++) {
        if (grid[off + i] !== this.line[i]) { grid[off + i] = this.line[i]; changedCells.push(off + i); }
      }
    } else {
      for (let i = 0; i < len; i++) {
        const pos = i * this.w + idx;
        if (grid[pos] !== this.line[i]) { grid[pos] = this.line[i]; changedCells.push(pos); }
      }
    }
    return changedCells;
  }

  solveOneLine(grid, isRow, idx, touched) {
    const len = this.readLine(grid, isRow, idx);
    const clue = isRow ? this.rows[idx] : this.cols[idx];
    const r = solveLine(this.line, len, clue, this.pref, this.suff, this.blockOk, this.diff, this.canFArr);
    if (r === -1) return -1;
    if (r === 1) {
      const cells = this.writeLine(grid, isRow, idx, len);
      for (const c of cells) touched.push(c);
      return 1;
    }
    return 0;
  }

  // Propagate to a fixed point, starting only from `seeds` (line ids; null =
  // all lines). The caller guarantees every line outside the seeds is already
  // at a fixed point for this grid, except for lines crossing a cell the
  // caller changed (which must be among the seeds).
  // Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  propagate(grid, seeds) {
    this.nodes++;
    if (this.nodes > this.budget) { this.overBudget = true; return 'budget'; }
    const total = this.h + this.w;
    const inQueue = new Uint8Array(total);
    const queue = [];
    if (seeds === null) {
      for (let i = 0; i < total; i++) { queue.push(i); inQueue[i] = 1; }
    } else {
      for (const id of seeds) if (!inQueue[id]) { queue.push(id); inQueue[id] = 1; }
    }
    const touched = [];
    while (queue.length > 0) {
      const id = queue.pop();
      inQueue[id] = 0;
      const isRow = id < this.h;
      const idx = isRow ? id : id - this.h;
      touched.length = 0;
      const r = this.solveOneLine(grid, isRow, idx, touched);
      if (r === -1) return 'contradiction';
      if (r === 1) {
        for (const pos of touched) {
          const y = (pos / this.w) | 0;
          const x = pos % this.w;
          if (!inQueue[y]) { queue.push(y); inQueue[y] = 1; }
          const cid = this.h + x;
          if (!inQueue[cid]) { queue.push(cid); inQueue[cid] = 1; }
        }
      }
    }
    let unknown = 0;
    for (let i = 0; i < this.n; i++) if (grid[i] === U) unknown++;
    return unknown === 0 ? 'solved' : 'stuck';
  }

  // Most-constrained line: the row/col with the fewest unknown cells (>0).
  mostConstrainedLine(grid) {
    let best = null;
    let bestCount = Infinity;
    for (let y = 0; y < this.h; y++) {
      let cnt = 0;
      const off = y * this.w;
      for (let x = 0; x < this.w; x++) if (grid[off + x] === U) cnt++;
      if (cnt > 0 && cnt < bestCount) { bestCount = cnt; best = { isRow: true, idx: y }; }
    }
    for (let x = 0; x < this.w; x++) {
      let cnt = 0;
      for (let y = 0; y < this.h; y++) if (grid[y * this.w + x] === U) cnt++;
      if (cnt > 0 && cnt < bestCount) { bestCount = cnt; best = { isRow: false, idx: x }; }
    }
    if (!best) return null;
    const cells = [];
    if (best.isRow) {
      const off = best.idx * this.w;
      for (let x = 0; x < this.w; x++) if (grid[off + x] === U) cells.push(off + x);
    } else {
      for (let y = 0; y < this.h; y++) { const p = y * this.w + best.idx; if (grid[p] === U) cells.push(p); }
    }
    best.cells = cells;
    return best;
  }

  countUnknown(grid) {
    let c = 0;
    for (let i = 0; i < this.n; i++) if (grid[i] === U) c++;
    return c;
  }

  linesOf(pos) {
    return [(pos / this.w) | 0, this.h + (pos % this.w)];
  }

  // Probe every unknown cell, both values. A value that contradicts fixes
  // the cell to the other value; yields record how many cells each trial
  // fixed, for the branching heuristic. Applies forced deductions to grid.
  probe(grid) {
    const yields = new Map();
    for (;;) {
      if (this.countUnknown(grid) === 0) return { status: 'solved', grid };
      const cells = [];
      for (let i = 0; i < this.n; i++) if (grid[i] === U) cells.push(i);
      let deduced = false;
      for (const pos of cells) {
        if (grid[pos] !== U) continue;
        const before = this.countUnknown(grid);
        const seeds = this.linesOf(pos);
        let yF = -1, yE = -1;
        const tF = grid.slice(); tF[pos] = F;
        const resF = this.propagate(tF, seeds);
        if (resF === 'budget') return { status: 'budget' };
        if (resF === 'solved') return { status: 'solved', grid: tF };
        if (resF === 'contradiction') { grid[pos] = E; deduced = true; yF = -2; }
        else yF = before - this.countUnknown(tF);
        if (grid[pos] !== U) {
          yields.set(pos, { yF, yE: -2 });
          const r = this.propagate(grid, seeds);
          if (r === 'solved') return { status: 'solved', grid };
          if (r === 'contradiction') return { status: 'contradiction' };
          if (r === 'budget') return { status: 'budget' };
          continue;
        }
        const tE = grid.slice(); tE[pos] = E;
        const resE = this.propagate(tE, seeds);
        if (resE === 'budget') return { status: 'budget' };
        if (resE === 'solved') return { status: 'solved', grid: tE };
        if (resE === 'contradiction') { grid[pos] = F; deduced = true; yE = -2; }
        else yE = before - this.countUnknown(tE);
        yields.set(pos, { yF, yE });
        if (grid[pos] !== U) {
          const r = this.propagate(grid, seeds);
          if (r === 'solved') return { status: 'solved', grid };
          if (r === 'contradiction') return { status: 'contradiction' };
          if (r === 'budget') return { status: 'budget' };
        }
      }
      if (!deduced) return { status: 'done', yields };
    }
  }

  // Depth-first search. grid is a propagated fixed point (or fresh, with
  // seeds=null). Returns a solved grid, or null (contradiction / budget).
  search(grid, seeds) {
    const r = this.propagate(grid, seeds);
    if (r === 'solved') return grid;
    if (r === 'contradiction' || r === 'budget') return null;
    const pr = this.probe(grid);
    if (pr.status === 'solved') return pr.grid;
    if (pr.status === 'contradiction' || pr.status === 'budget') return null;
    if (pr.yields) {
      // Branch on the probed cell whose worse trial still fixes the most
      // cells (best worst-case information gain); try its better value first.
      let bestPos = -1, bestMin = -1, bestVal = F;
      for (const [pos, y] of pr.yields) {
        if (grid[pos] !== U) continue;
        const yF = y.yF < 0 ? 1e9 : y.yF;
        const yE = y.yE < 0 ? 1e9 : y.yE;
        const mn = Math.min(yF, yE);
        if (mn > bestMin || (mn === bestMin && (bestPos === -1 || pos < bestPos))) {
          bestMin = mn; bestPos = pos; bestVal = yF >= yE ? F : E;
        }
      }
      if (bestPos >= 0) {
        const seeds2 = this.linesOf(bestPos);
        for (const v of [bestVal, bestVal === F ? E : F]) {
          const t = grid.slice(); t[bestPos] = v;
          const s = this.search(t, seeds2);
          if (s) return s;
          if (this.overBudget) return null;
        }
        return null;
      }
    }
    const line = this.mostConstrainedLine(grid);
    if (!line) return grid;
    const pos = line.cells[0];
    const seeds2 = this.linesOf(pos);
    for (const v of [F, E]) {
      const t = grid.slice(); t[pos] = v;
      const s = this.search(t, seeds2);
      if (s) return s;
      if (this.overBudget) return null;
    }
    return null;
  }

  solve() {
    // Deterministic work budget by puzzle size: nodes (propagate calls).
    // Sized so the whole 10-puzzle set runs in ~24 s on practice, leaving
    // margin under the 60 s wall for a harder set / slower machine. The cap
    // bounds the four 60-70 puzzles (which need far more nodes than any
    // affordable budget) while medium puzzles keep their full scaled budget.
    this.budget = Math.min(1500 + 12 * this.n, 42000);
    this.nodes = 0;
    this.overBudget = false;
    const grid = new Uint8Array(this.n);
    const solved = this.search(grid, null);
    return solved ?? grid;
  }
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === F ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(p);
  const grid = solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
}
