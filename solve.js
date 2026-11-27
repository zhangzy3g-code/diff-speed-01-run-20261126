// Fast drop-in for makefun-diff 1.0.0.
//
// Semantics (identical to the reference, vendor/makefun-diff/index.js):
//  lines are cut after every "\n" (a "\r" is part of its line); a last line
//  with no "\n" is a line too. Common prefix kept, then common suffix of the
//  rest. Between them Myers's greedy search: for d = 0, 1, ... and each
//  diagonal k = x - y from -d to d in steps of 2, the furthest point a path
//  of d edits reaches on k is one old line past the (d-1)-point on k-1 (a
//  deletion) or one new line past the (d-1)-point on k+1 (an insertion),
//  whichever lies further into the old text, the deletion on a tie; a move
//  past either text's end is no candidate; no edge-diagonal pruning; from
//  that point the path follows every run of equal lines as far as it goes.
//  The first path to reach both ends is the script.
//  Patch: "makefun-diff/1 old=N new=M hunks=H deleted=D inserted=I", then
//  hunks "@ os ol ns nl" with "=" / "-" / "+" lines, deletions before
//  insertions in each change run, up to 3 context lines, hunks merged when
//  <= 6 kept lines apart, "%" after a line with no trailing newline,
//  identical texts = header line alone.
//
// Speed: lines are hashed to integers once (one shared Map over line
// contents, id = 2*base + (bare last line ? 1 : 0), so equal lines share an
// id and no per-line string is built); Myers runs over Int32Arrays with a
// single flat trace buffer (row d starts at d*(d+1)/2, entry j = (k+d)/2);
// the patch is built from pushed pieces joined once. No per-path objects,
// no per-line string allocations in the hot loop. Scratch (Map, id buffers,
// trace) is reused across cases but fully rewritten per case; no answer or
// input data is carried from one case to the next.

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** Flat trace buffer, reused across cases (fully rewritten per run). */
let trace = new Int32Array(0);
let traceCapD = -1; // largest D the buffer holds rows 0..D for

function ensureTrace(D) {
  if (D <= traceCapD) return;
  let cap = traceCapD < 0 ? 4096 : traceCapD;
  while (cap < D) cap *= 2;
  // rows 0..cap hold sum_{d=0}^{cap} (d+1) = (cap+1)(cap+2)/2 entries
  const next = new Int32Array(((cap + 1) * (cap + 2)) / 2);
  if (trace.length > 0) next.set(trace.subarray(0, ((traceCapD + 1) * (traceCapD + 2)) / 2));
  trace = next;
  traceCapD = cap;
}

/** Scratch, reused across cases (cleared / fully rewritten per run). */
let idMap = new Map();
let bufA = new Int32Array(0);
let bufB = new Int32Array(0);

function ensureBuf(buf, len) {
  if (buf.length >= len) return buf;
  let cap = buf.length > 0 ? buf.length : 32768;
  while (cap < len) cap *= 2;
  return new Int32Array(cap);
}

export function run(input) {
  const oldText = input.old;
  const newText = input.new;

  // Split into line contents (no '\n' attached); the last line is bare
  // when the text does not end with '\n'. Line i has a newline unless it
  // is the last line and bare. This matches the reference tokenize().
  const aParts = oldText.split('\n');
  const aLast = aParts.length - 1;
  const N = aLast + (aParts[aLast] !== '' ? 1 : 0);
  const oldBare = aParts[aLast] !== '';
  const bParts = newText.split('\n');
  const bLast = bParts.length - 1;
  const M = bLast + (bParts[bLast] !== '' ? 1 : 0);
  const newBare = bParts[bLast] !== '';

  // Hash lines to integers: id = 2*base(content) + (bare ? 1 : 0).
  idMap.clear();
  let nextId = 0;
  bufA = ensureBuf(bufA, N);
  const A = bufA.subarray(0, N);
  for (let i = 0; i < N; i++) {
    const s = aParts[i];
    let base = idMap.get(s);
    if (base === undefined) {
      base = nextId++;
      idMap.set(s, base);
    }
    A[i] = base * 2 + (i === N - 1 && oldBare ? 1 : 0);
  }
  bufB = ensureBuf(bufB, M);
  const B = bufB.subarray(0, M);
  for (let i = 0; i < M; i++) {
    const s = bParts[i];
    let base = idMap.get(s);
    if (base === undefined) {
      base = nextId++;
      idMap.set(s, base);
    }
    B[i] = base * 2 + (i === M - 1 && newBare ? 1 : 0);
  }

  // Common prefix, then common suffix of what is left.
  let prefix = 0;
  while (prefix < N && prefix < M && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < N - prefix && suffix < M - prefix && A[N - 1 - suffix] === B[M - 1 - suffix]) suffix++;

  const a0 = prefix;
  const a1 = N - suffix;
  const b0 = prefix;
  const b1 = M - suffix;
  const n = a1 - a0;
  const m = b1 - b0;
  const As = A.subarray(a0, a1);
  const Bs = B.subarray(b0, b1);

  // ---- Myers forward pass over the middle slice ----
  // trace row d base = d*(d+1)/2, entry j (k = 2j-d) holds furthest x, or -1.
  // D is ~a few thousand for these cases; grow the buffer if ever exceeded.
  ensureTrace(4096);
  let T = trace;
  let D = -1;
  let kF = 0;

  // d = 0
  {
    let x = 0;
    let y = 0;
    while (x < n && y < m && As[x] === Bs[y]) {
      x++;
      y++;
    }
    T[0] = x;
    if (x === n && y === m) {
      D = 0;
      kF = 0;
    }
  }

  outer: for (let d = 1; D < 0 && d <= n + m; d++) {
    const pb = ((d - 1) * d) / 2;
    const cb = (d * (d + 1)) / 2;
    if (cb + d + 1 > T.length) {
      ensureTrace(d * 2);
      T = trace;
    }
    // j = 0, k = -d: insertion only (diagonal k-1 is out of range at d-1).
    {
      const p = T[pb];
      if (p >= 0 && p + d - 1 < m) {
        let x = p;
        let y = x + d;
        while (x < n && y < m && As[x] === Bs[y]) {
          x++;
          y++;
        }
        T[cb] = x;
        if (x === n && y === m) {
          D = d;
          kF = -d;
          break outer;
        }
      } else {
        T[cb] = -1;
      }
    }
    // 0 < j < d: both candidates; deletion wins ties (xd >= xi).
    for (let j = 1; j < d; j++) {
      const k = 2 * j - d;
      const pDel = T[pb + j - 1];
      const pIns = T[pb + j];
      let x = -1;
      if (pDel >= 0 && pDel < n) x = pDel + 1;
      if (pIns >= 0 && pIns - k - 1 < m && pIns > x) x = pIns;
      if (x < 0) {
        T[cb + j] = -1;
        continue;
      }
      let y = x - k;
      while (x < n && y < m && As[x] === Bs[y]) {
        x++;
        y++;
      }
      T[cb + j] = x;
      if (x === n && y === m) {
        D = d;
        kF = k;
        break outer;
      }
    }
    // j = d, k = d: deletion only (diagonal k+1 is out of range at d-1).
    {
      const p = T[pb + d - 1];
      if (p >= 0 && p < n) {
        let x = p + 1;
        let y = x - d;
        while (x < n && y < m && As[x] === Bs[y]) {
          x++;
          y++;
        }
        T[cb + d] = x;
        if (x === n && y === m) {
          D = d;
          kF = d;
          break outer;
        }
      } else {
        T[cb + d] = -1;
      }
    }
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  // ---- Backtrack: rebuild the edit runs of the middle slice ----
  // rev holds runs in reverse order (kind, count), merged.
  const revKind = [];
  const revCount = [];
  const pushRev = (kind, count) => {
    if (count <= 0) return;
    const l = revKind.length;
    if (l > 0 && revKind[l - 1] === kind) {
      revCount[l - 1] += count;
    } else {
      revKind.push(kind);
      revCount.push(count);
    }
  };

  {
    let d = D;
    let k = kF;
    let x = n;
    let y = m;
    while (d > 0) {
      const pb = ((d - 1) * d) / 2;
      const j = (k + d) / 2;
      let xd = -1;
      let xi = -1;
      if (j > 0) {
        const p = T[pb + j - 1];
        if (p >= 0 && p < n) xd = p + 1;
      }
      if (j < d) {
        const p = T[pb + j];
        if (p >= 0 && p - k - 1 < m) xi = p;
      }
      let prevK;
      let prevX;
      let prevY;
      let kind;
      let landX;
      if (xd >= xi) {
        // deletion from diagonal k-1
        prevK = k - 1;
        prevX = T[pb + j - 1];
        prevY = prevX - prevK;
        kind = DELETE;
        landX = prevX + 1;
      } else {
        // insertion from diagonal k+1
        prevK = k + 1;
        prevX = T[pb + j];
        prevY = prevX - prevK;
        kind = INSERT;
        landX = prevX;
      }
      pushRev(KEEP, x - landX);
      pushRev(kind, 1);
      x = prevX;
      y = prevY;
      k = prevK;
      d--;
    }
    // d = 0 snake from (0,0)
    pushRev(KEEP, x);
  }

  // Forward runs of the middle slice.
  const runsKind = [];
  const runsCount = [];
  for (let i = revKind.length - 1; i >= 0; i--) {
    runsKind.push(revKind[i]);
    runsCount.push(revCount[i]);
  }

  // ---- Patch (same construction as the reference) ----
  // Change runs: stretches of deletions/insertions between kept lines.
  const changes = []; // {o, p, dels, ins}
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  const feed = (kind, count) => {
    if (kind === KEEP) {
      o += count;
      p += count;
      return;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DELETE) {
      c.dels += count;
      o += count;
      deleted += count;
    } else {
      c.ins += count;
      p += count;
      inserted += count;
    }
  };
  if (prefix > 0) feed(KEEP, prefix);
  for (let i = 0; i < runsKind.length; i++) feed(runsKind[i], runsCount[i]);
  if (suffix > 0) feed(KEEP, suffix);

  // Hunks: change runs at most 6 kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }

  // Emit one patch line: op, the line's contents, '\n', plus "%\n" when the
  // line is the text's bare last line.
  const out = [`makefun-diff/1 old=${N} new=${M} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, N - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) {
        out.push('=', aParts[at], at === N - 1 && oldBare ? '\n%\n' : '\n');
      }
      for (let i = 0; i < c.dels; i++) {
        const idx = c.o + i;
        out.push('-', aParts[idx], idx === N - 1 && oldBare ? '\n%\n' : '\n');
      }
      for (let i = 0; i < c.ins; i++) {
        const idx = c.p + i;
        out.push('+', bParts[idx], idx === M - 1 && newBare ? '\n%\n' : '\n');
      }
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) {
      out.push('=', aParts[at], at === N - 1 && oldBare ? '\n%\n' : '\n');
    }
  }
  return out.join('');
}
