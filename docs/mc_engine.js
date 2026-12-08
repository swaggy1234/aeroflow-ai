/* AeroFlow AI: turnaround Monte Carlo and scheduling engine (no DOM; used by montecarlo.html and the tests).

   Techniques, named honestly:
     PROBABILITY   Monte Carlo simulation of triangular task durations (the professor's model and extensions)
     OPTIMIZATION  Hungarian algorithm: assigns free crews/equipment to waiting tasks at each decision moment,
                   subject to precedence, capacity and no-pushback-before-schedule constraints
     ML            ordinary least-squares regression that predicts task durations from passengers and bags,
                   trained on SIMULATED aircraft (it learns the simulator's assumptions, not Logan's reality)
   Task values are placeholder ASSUMPTIONS taken from aeroflow/sim/taskgraph.py (not measured at Logan).
*/
(function (root) {
  'use strict';

  // ------------------------------------------------------------------ random numbers
  function rng(seed) {                      // mulberry32: small, fast, deterministic
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function triQuantile(u, a, c, b) {        // inverse CDF of Triangular(min a, mode c, max b)
    if (!(b > a)) return a;
    const F = (c - a) / (b - a);
    return u < F ? a + Math.sqrt(u * (b - a) * (c - a)) : b - Math.sqrt((1 - u) * (b - a) * (b - c));
  }
  const triMean = (a, c, b) => (a + b + c) / 3;
  const triVar = (a, c, b) => (a * a + b * b + c * c - a * b - a * c - b * c) / 18;
  function triPdf(x, a, c, b) {
    if (x < a || x > b || !(b > a)) return 0;
    if (x < c) return 2 * (x - a) / ((b - a) * (c - a));
    if (x === c) return 2 / (b - a);
    return 2 * (b - x) / ((b - a) * (b - c));
  }
  const normPdf = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));

  // ------------------------------------------------------------------ the task model (ASSUMPTION)
  // res: 'gate' = the aircraft's own jet bridge / gate agent (never shared); others are shared at the pier.
  const DEFAULT_TASKS = [
    { id: 'DEPLANE',    label: 'Deplane passengers',      res: 'gate',     preds: [],                                   min: 7,  mode: 10, max: 16, driver: 'pax' },
    { id: 'BAG_UNLOAD', label: 'Unload bags',             res: 'baggage',  preds: [],                                   min: 8,  mode: 12, max: 19, driver: 'bags' },
    { id: 'INSPECT',    label: 'Walk-around inspection',  res: 'mechanic', preds: [],                                   min: 7,  mode: 10, max: 15, driver: 'fixed' },
    { id: 'FUEL',       label: 'Refuel',                  res: 'fuel',     preds: [],                                   min: 10, mode: 14, max: 22, driver: 'fixed' },
    { id: 'CLEAN',      label: 'Clean cabin',             res: 'cleaning', preds: ['DEPLANE'],                          min: 8,  mode: 12, max: 19, driver: 'pax' },
    { id: 'CATER',      label: 'Catering',                res: 'catering', preds: ['DEPLANE'],                          min: 7,  mode: 10, max: 16, driver: 'pax' },
    { id: 'BAG_LOAD',   label: 'Load bags',               res: 'baggage',  preds: ['BAG_UNLOAD'],                       min: 10, mode: 15, max: 24, driver: 'bags' },
    { id: 'BOARD',      label: 'Board passengers',        res: 'gate',     preds: ['CLEAN', 'CATER', 'FUEL', 'INSPECT'], min: 15, mode: 22, max: 35, driver: 'pax' },
    { id: 'PUSH',       label: 'Pushback',                res: 'tug',      preds: ['BOARD', 'BAG_LOAD'],                min: 3,  mode: 4,  max: 7,  driver: 'fixed' },
  ];
  const READY_IDS = ['BOARD', 'BAG_LOAD'];  // aircraft is "ready" when both are done; PUSH waits for the schedule
  const RESOURCES = {
    baggage:  { label: 'Baggage crews',    kind: 'staff' },
    cleaning: { label: 'Cleaning crews',   kind: 'staff' },
    mechanic: { label: 'Mechanics',        kind: 'staff' },
    fuel:     { label: 'Fuel trucks',      kind: 'equipment' },
    catering: { label: 'Catering trucks',  kind: 'equipment' },
    tug:      { label: 'Pushback tugs',    kind: 'equipment' },
  };
  const DEFAULT_CONFIG = {
    runs: 10000, seed: 1, schedTurn: 60,
    resources: { baggage: 3, cleaning: 2, mechanic: 2, fuel: 2, catering: 2, tug: 2 },
    bankSize: 6, spacing: 6, lateMax: 10, weather: 0, breakdownP: 0.05, travelPerGate: 1.5,
    seats: 180, repair: [5, 15, 30],
  };
  const REF_PAX = 153, REF_BAGS = 122;       // triangular values describe a reference flight (180 seats, 85% full)
  const BREAKDOWN_RES = { fuel: 1, catering: 1, tug: 1 };

  function clone(x) { return JSON.parse(JSON.stringify(x)); }
  function prepare(tasks) {                  // indices, predecessors, topological order
    const idx = {}; tasks.forEach((t, i) => { idx[t.id] = i; });
    const preds = tasks.map(t => t.preds.map(p => idx[p]));
    const order = [], seen = new Array(tasks.length).fill(0);
    const visit = i => { if (seen[i] === 2) return; if (seen[i] === 1) throw new Error('task graph has a cycle');
      seen[i] = 1; preds[i].forEach(visit); seen[i] = 2; order.push(i); };
    tasks.forEach((_, i) => visit(i));
    const succ = tasks.map(() => []); preds.forEach((ps, i) => ps.forEach(p => succ[p].push(i)));
    return { idx, preds, succ, order, ready: READY_IDS.map(id => idx[id]), push: idx.PUSH, n: tasks.length };
  }

  // ------------------------------------------------------------------ statistics
  function quantileSorted(s, q) {
    if (!s.length) return NaN;
    const p = (s.length - 1) * q, lo = Math.floor(p), hi = Math.ceil(p);
    return s[lo] + (s[hi] - s[lo]) * (p - lo);
  }
  function describe(xs, threshold) {
    const n = xs.length; let m = 0;
    for (let i = 0; i < n; i++) m += xs[i];
    m /= n;
    let v = 0, m3 = 0;
    for (let i = 0; i < n; i++) { const d = xs[i] - m; v += d * d; m3 += d * d * d; }
    const variance = v / (n - 1), sd = Math.sqrt(variance);
    const skew = (m3 / n) / Math.pow(v / n, 1.5);
    const s = Float64Array.from(xs).sort();
    const half = 1.96 * sd / Math.sqrt(n);
    let over = 0;
    if (threshold != null) for (let i = 0; i < n; i++) if (xs[i] > threshold) over++;
    const p = over / n;
    return { n, mean: m, variance, sd, skew, ci95: [m - half, m + half], p5: quantileSorted(s, 0.05),
             p50: quantileSorted(s, 0.5), p95: quantileSorted(s, 0.95), min: s[0], max: s[n - 1],
             pOver: threshold == null ? null : p,
             pOverCi95: threshold == null ? null : [Math.max(0, p - 1.96 * Math.sqrt(p * (1 - p) / n)),
                                                    Math.min(1, p + 1.96 * Math.sqrt(p * (1 - p) / n))] };
  }
  function histogram(xs, bins, lo, hi) {
    if (lo == null) { lo = Infinity; hi = -Infinity; for (const x of xs) { if (x < lo) lo = x; if (x > hi) hi = x; } }
    if (!(hi > lo)) hi = lo + 1;
    const w = (hi - lo) / bins, c = new Array(bins).fill(0);
    for (const x of xs) { let k = Math.floor((x - lo) / w); if (k < 0) k = 0; if (k >= bins) k = bins - 1; c[k]++; }
    return { lo, hi, w, counts: c, n: xs.length };
  }

  // ------------------------------------------------------------------ part 1 and 2: one aircraft
  /* Draws N x n durations once. Sequential (professor's baseline) = sum of all n tasks.
     Parallel = longest path through the dependency graph (unlimited crews), on the SAME draws. */
  function runSingle(tasks, N, seed, schedTurn) {
    const g = prepare(tasks), n = g.n, r = rng(seed);
    const draws = tasks.map(() => new Float64Array(N));
    const seq = new Float64Array(N), par = new Float64Array(N), critical = new Array(n).fill(0);
    const fin = new Float64Array(n), d = new Float64Array(n), paths = new Map();
    for (let k = 0; k < N; k++) {
      let sum = 0;
      for (let i = 0; i < n; i++) { const t = tasks[i]; d[i] = triQuantile(r(), t.min, t.mode, t.max); draws[i][k] = d[i]; sum += d[i]; }
      seq[k] = sum;
      let end = 0, last = 0;
      for (const i of g.order) { let s = 0; for (const p of g.preds[i]) if (fin[p] > s) s = fin[p]; fin[i] = s + d[i]; if (fin[i] > end) { end = fin[i]; last = i; } }
      par[k] = end;
      let i = last, key = '';                          // walk the critical path back
      for (;;) { critical[i]++; key = i + (key ? ',' + key : ''); let best = -1, bt = -1; for (const p of g.preds[i]) if (fin[p] > bt) { bt = fin[p]; best = p; } if (best < 0) break; i = best; }
      paths.set(key, (paths.get(key) || 0) + 1);
    }
    const pathList = [...paths.entries()].sort((a, b) => b[1] - a[1]).map(([k, c]) => {
      const ids = k.split(',').map(Number);
      const m = ids.reduce((a, j) => a + triMean(tasks[j].min, tasks[j].mode, tasks[j].max), 0);
      const v = ids.reduce((a, j) => a + triVar(tasks[j].min, tasks[j].mode, tasks[j].max), 0);
      return { tasks: ids.map(j => tasks[j].id), share: c / N, mean: m, variance: v, sd: Math.sqrt(v),
               pOverNormal: v > 0 ? 1 - normCdf((schedTurn - m) / Math.sqrt(v)) : (m > schedTurn ? 1 : 0) };
    });
    const mu = tasks.reduce((a, t) => a + triMean(t.min, t.mode, t.max), 0);
    const va = tasks.reduce((a, t) => a + triVar(t.min, t.mode, t.max), 0);
    return { N, draws, seq, par, seqStats: describe(seq, schedTurn), parStats: describe(par, schedTurn),
             analytic: { mean: mu, variance: va, sd: Math.sqrt(va),
                         pOverNormal: 1 - normCdf((schedTurn - mu) / Math.sqrt(va)) },
             taskStats: tasks.map((t, i) => ({ id: t.id, mc: describe(draws[i]), mean: triMean(t.min, t.mode, t.max),
                                               variance: triVar(t.min, t.mode, t.max) })),
             criticality: critical.map(c => c / N), paths: pathList };
  }
  function normCdf(z) {                                 // Abramowitz-Stegun 7.1.26 via erf
    const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z / 2);
    return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
  }

  // ------------------------------------------------------------------ Hungarian algorithm
  /* Minimum-cost assignment for a rows x cols matrix (rows <= cols handled; otherwise transposed).
     Returns rowToCol (-1 = unassigned). O(n^2 m), potentials version. */
  function hungarian(cost) {
    const R = cost.length; if (!R) return [];
    const C = cost[0].length; if (!C) return new Array(R).fill(-1);
    if (R > C) {
      const T = []; for (let j = 0; j < C; j++) { T.push([]); for (let i = 0; i < R; i++) T[j].push(cost[i][j]); }
      const cr = hungarian(T), out = new Array(R).fill(-1);
      cr.forEach((i, j) => { if (i >= 0) out[i] = j; });
      return out;
    }
    const INF = 1e18, u = new Float64Array(R + 1), v = new Float64Array(C + 1), p = new Int32Array(C + 1), way = new Int32Array(C + 1);
    for (let i = 1; i <= R; i++) {
      p[0] = i; let j0 = 0;
      const minv = new Float64Array(C + 1).fill(INF), used = new Uint8Array(C + 1);
      do {
        used[j0] = 1; const i0 = p[j0]; let delta = INF, j1 = 0;
        for (let j = 1; j <= C; j++) if (!used[j]) {
          const cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
          if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
          if (minv[j] < delta) { delta = minv[j]; j1 = j; }
        }
        for (let j = 0; j <= C; j++) { if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta; }
        j0 = j1;
      } while (p[j0] !== 0);
      do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
    }
    const out = new Array(R).fill(-1);
    for (let j = 1; j <= C; j++) if (p[j]) out[p[j] - 1] = j - 1;
    return out;
  }

  // ------------------------------------------------------------------ part 3: a bank of aircraft at a pier
  const driverFactor = (t, pax, bags) => t.driver === 'pax' ? 0.5 + 0.5 * pax / REF_PAX
                                        : t.driver === 'bags' ? 0.5 + 0.5 * bags / REF_BAGS : 1;
  /* All random inputs of one run, drawn once and shared by every policy (common random numbers). */
  function drawRun(tasks, cfg, r) {
    const K = cfg.bankSize, out = [];
    for (let k = 0; k < K; k++) {
      const schedIn = k * cfg.spacing;
      const arr = schedIn + triQuantile(r(), -3, 0, Math.max(0, cfg.lateMax));
      const pax = Math.round(cfg.seats * triQuantile(r(), 0.6, 0.85, 1.0));
      const bags = Math.round(pax * triQuantile(r(), 0.5, 0.8, 1.1));
      const dur = tasks.map(t => {
        const base = triQuantile(r(), t.min, t.mode, t.max) * driverFactor(t, pax, bags) * (1 + cfg.weather);
        const brk = r() < (BREAKDOWN_RES[t.res] ? cfg.breakdownP : 0);
        const extra = triQuantile(r(), cfg.repair[0], cfg.repair[1], cfg.repair[2]);
        return base + (brk ? extra : 0);
      });
      out.push({ k, gate: k + 1, schedIn, arr, std: schedIn + cfg.schedTurn, pax, bags, dur });
    }
    return out;
  }

  /* Expected durations the optimizer plans with.
     'math': triangular mean x weather + expected breakdown delay (ignores passengers and bags)
     'ml':   the regression's prediction from this aircraft's passengers and bags */
  function estimator(tasks, cfg, model) {
    const rep = triMean(cfg.repair[0], cfg.repair[1], cfg.repair[2]);
    return (ac, i) => {
      if (model) return Math.max(0.5, model[i][0] + model[i][1] * ac.pax + model[i][2] * ac.bags);
      const t = tasks[i];
      return triMean(t.min, t.mode, t.max) * (1 + cfg.weather) + (BREAKDOWN_RES[t.res] ? cfg.breakdownP * rep : 0);
    };
  }

  /* Event simulation of one run under one policy. policy: 'fcfs' | 'opt'. est: estimator (opt only). */
  function simulateBank(tasks, g, cfg, run, policy, est, trace) {
    const n = g.n, K = run.length, INF = Infinity;
    const start = run.map(() => new Float64Array(n).fill(INF)), fin = run.map(() => new Float64Array(n).fill(INF));
    const who = trace ? run.map(() => new Array(n).fill(null)) : null;
    const crews = {};
    for (const res in RESOURCES) crews[res] = Array.from({ length: Math.max(0, cfg.resources[res] | 0) }, (_, c) => ({ c, free: -INF, pos: 0 }));
    // tail[k][i]: planned minutes from the start of task i until the aircraft is ready (CPM backward pass)
    let tail = null;
    if (policy === 'opt') {
      tail = run.map(ac => {
        const tl = new Float64Array(n), rev = g.order.slice().reverse();
        for (const i of rev) { let m = 0; for (const s of g.succ[i]) if (s !== g.push && tl[s] > m) m = tl[s]; tl[i] = (i === g.push ? 0 : est(ac, i)) + m; }
        return tl;
      });
    }
    let travel = 0, t = Math.min(...run.map(a => a.arr)), left = K * n, guard = 0;
    const byRes = {}; for (const res in RESOURCES) byRes[res] = [];
    const gateIds = [];
    tasks.forEach((x, i) => (x.res === 'gate' ? gateIds : byRes[x.res]).push(i));
    const isReady = (k, i, now) => {
      if (start[k][i] !== INF || now < run[k].arr) return false;
      for (const p of g.preds[i]) if (!(fin[k][p] <= now)) return false;
      return i !== g.push || now >= run[k].std;
    };
    const begin = (k, i, s, crew) => {
      start[k][i] = s; fin[k][i] = s + run[k].dur[i]; left--;
      if (crew) { crew.free = fin[k][i]; crew.pos = run[k].gate; }
      if (who) who[k][i] = crew ? crew.c : null;
    };
    while (left > 0) {
      if (++guard > 100000) throw new Error('simulation did not finish');
      for (let k = 0; k < K; k++) for (const i of gateIds) if (isReady(k, i, t)) begin(k, i, t, null);
      for (const res in crews) {
        const ids = byRes[res]; if (!ids.length) continue;
        const free = [];
        for (const c of crews[res]) if (c.free <= t) free.push(c);
        if (!free.length) continue;
        const wait = [];
        for (let k = 0; k < K; k++) for (const i of ids) if (isReady(k, i, t)) wait.push([k, i]);
        if (!wait.length) continue;
        const dist = (c, k) => cfg.travelPerGate * Math.abs(c.pos - run[k].gate);
        if (policy === 'fcfs') {                        // conventional: oldest arrival first, first free crew
          wait.sort((a, b) => run[a[0]].arr - run[b[0]].arr || a[1] - b[1]);
          for (let j = 0; j < Math.min(free.length, wait.length); j++) {
            const [k, i] = wait[j], c = free[j], tv = dist(c, k);
            travel += tv; begin(k, i, t + tv, c);
          }
        } else {                                        // optimized: Hungarian on travel + task slack
          /* cost = crew driving minutes + the task's float (latest start that keeps its aircraft on time, minus
             now). Minimising the sum sends crews to the tasks with least float, preferring short drives. */
          const cost = free.map(c => wait.map(([k, i]) => dist(c, k) + (run[k].std - tail[k][i] - t)));
          const a = hungarian(cost);
          a.forEach((j, ci) => { if (j >= 0) { const [k, i] = wait[j], c = free[ci], tv = dist(c, k); travel += tv; begin(k, i, t + tv, c); } });
        }
      }
      let nx = INF;                                     // next moment anything can change
      for (let k = 0; k < K; k++) {
        if (run[k].arr > t && run[k].arr < nx) nx = run[k].arr;
        if (run[k].std > t && run[k].std < nx) nx = run[k].std;
        for (let i = 0; i < n; i++) { const f = fin[k][i]; if (f > t && f < nx) nx = f; const s = start[k][i]; if (s > t && s < nx) nx = s; }
      }
      for (const res in crews) for (const c of crews[res]) if (c.free > t && c.free < nx) nx = c.free;
      if (nx === INF) {
        if (left > 0) throw new Error('deadlock: a task needs a resource type with zero units');
        break;
      }
      t = nx;
    }
    const ac = run.map((a, k) => {
      const ready = Math.max(...g.ready.map(i => fin[k][i]));
      return { ready, push: start[k][g.push], delay: start[k][g.push] - a.std, readyLate: Math.max(0, ready - a.std),
               turn: fin[k][g.push] - a.arr };
    });
    const res = { ac, totalDelay: ac.reduce((s, a) => s + a.delay, 0), travel,
                  onTime15: ac.filter(a => a.delay <= 15).length,
                  readyByStd: ac.filter((a, k) => a.ready <= run[k].std + 1e-9).length };
    if (trace) res.trace = { start, fin, who };
    return res;
  }

  // ------------------------------------------------------------------ ML: least squares duration model
  function solve3(A, b) {                               // Gaussian elimination with partial pivoting
    const M = A.map((row, i) => row.concat([b[i]])), n = 3;
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      if (Math.abs(M[c][c]) < 1e-12) return null;
      for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
    }
    return M.map((row, i) => row[n] / row[i]);
  }
  /* Trains one regression per task: duration ~ b0 + b1*passengers + b2*bags, on simulated aircraft drawn with
     a seed separate from the evaluation runs, and scores it on a further held-out simulated set. */
  function trainModel(tasks, cfg, nTrain, nTest) {
    nTrain = nTrain || 2000; nTest = nTest || 1000;
    const r = rng((cfg.seed * 7919 + 1000003) >>> 0);
    const one = Object.assign({}, cfg, { bankSize: 1, spacing: 0 });
    const sample = m => Array.from({ length: m }, () => drawRun(tasks, one, r)[0]);
    const train = sample(nTrain), test = sample(nTest), math = estimator(tasks, cfg, null);
    const model = [], scores = [];
    tasks.forEach((t, i) => {
      const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
      for (const a of train) { const x = [1, a.pax, a.bags]; for (let p = 0; p < 3; p++) { b[p] += x[p] * a.dur[i]; for (let q = 0; q < 3; q++) A[p][q] += x[p] * x[q]; } }
      let w = solve3(A, b);
      if (!w) { const m = train.reduce((s, a) => s + a.dur[i], 0) / train.length; w = [m, 0, 0]; }   // fixed-driver tasks
      model.push(w);
      let ym = 0; for (const a of test) ym += a.dur[i]; ym /= test.length;
      let sse = 0, sst = 0, aeM = 0, aeB = 0;
      for (const a of test) {
        const y = a.dur[i], f = w[0] + w[1] * a.pax + w[2] * a.bags;
        sse += (y - f) ** 2; sst += (y - ym) ** 2; aeM += Math.abs(y - f); aeB += Math.abs(y - math({}, i));
      }
      scores.push({ id: t.id, r2: sst > 0 ? 1 - sse / sst : 0, mae: aeM / test.length, maeMath: aeB / test.length, coef: w });
    });
    return { model, scores, nTrain, nTest };
  }

  // ------------------------------------------------------------------ the whole bank experiment
  const POLICIES = ['fcfs', 'opt', 'optml'];
  function bankContext(tasks, cfg) {
    const g = prepare(tasks);
    for (const res in RESOURCES)
      if (tasks.some(t => t.res === res) && !(cfg.resources[res] >= 1)) throw new Error(`${RESOURCES[res].label}: at least 1 is needed`);
    const ml = trainModel(tasks, cfg);
    return { tasks, cfg, g, ml, est: { opt: estimator(tasks, cfg, null), optml: estimator(tasks, cfg, ml.model) },
             r: rng(cfg.seed >>> 0), done: 0,
             out: Object.fromEntries(POLICIES.map(p => [p, { total: [], onTime15: 0, readyByStd: 0, travel: 0, aircraft: 0, perAc: [] }])) };
  }
  function bankChunk(ctx, upto) {
    const { tasks, cfg, g } = ctx;
    for (; ctx.done < upto; ctx.done++) {
      const run = drawRun(tasks, cfg, ctx.r);              // ONE draw, used by all three policies
      for (const p of POLICIES) {
        const s = simulateBank(tasks, g, cfg, run, p === 'fcfs' ? 'fcfs' : 'opt', ctx.est[p]);
        const o = ctx.out[p];
        o.total.push(s.totalDelay); o.onTime15 += s.onTime15; o.readyByStd += s.readyByStd; o.travel += s.travel; o.aircraft += run.length;
        for (const a of s.ac) o.perAc.push(a.delay);
      }
    }
    return ctx.done;
  }
  function paired(a, b) {                                  // a - b per run
    const d = a.map((x, i) => x - b[i]), s = describe(d);
    return Object.assign(s, { better: d.filter(x => x > 0.5).length / d.length, same: d.filter(x => Math.abs(x) <= 0.5).length / d.length,
                              worse: d.filter(x => x < -0.5).length / d.length, values: d });
  }
  function bankSummary(ctx) {
    const res = {};
    for (const p of POLICIES) {
      const o = ctx.out[p];
      res[p] = { total: describe(o.total), perAircraft: describe(o.perAc), onTime15: o.onTime15 / o.aircraft,
                 readyByStd: o.readyByStd / o.aircraft, travelPerRun: o.travel / ctx.done, totals: o.total };
    }
    res.saveOpt = paired(ctx.out.fcfs.total, ctx.out.opt.total);
    res.saveOptMl = paired(ctx.out.fcfs.total, ctx.out.optml.total);
    res.mlOverOpt = paired(ctx.out.opt.total, ctx.out.optml.total);
    res.runs = ctx.done; res.ml = ctx.ml;
    return res;
  }
  function exampleRun(tasks, cfg, runIndex) {            // the k-th run, traced, for the Gantt chart
    const ctx = { r: rng(cfg.seed >>> 0) }, g = prepare(tasks);
    let run; for (let i = 0; i <= runIndex; i++) run = drawRun(tasks, cfg, ctx.r);
    const ml = trainModel(tasks, cfg);
    return { run, g, fcfs: simulateBank(tasks, g, cfg, run, 'fcfs', null, true),
             optml: simulateBank(tasks, g, cfg, run, 'opt', estimator(tasks, cfg, ml.model), true) };
  }

  const api = { rng, triQuantile, triMean, triVar, triPdf, normPdf, normCdf, describe, histogram, quantileSorted,
                DEFAULT_TASKS, DEFAULT_CONFIG, RESOURCES, READY_IDS, POLICIES, prepare, clone, runSingle, hungarian,
                drawRun, estimator, simulateBank, trainModel, bankContext, bankChunk, bankSummary, paired, exampleRun,
                driverFactor };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.MC = api;
})(typeof self !== 'undefined' ? self : this);
