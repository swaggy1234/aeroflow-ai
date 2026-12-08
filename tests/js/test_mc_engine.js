// Checks for aeroflow/live/static/mc_engine.js. Run by tests/test_montecarlo.py (or: node tests/js/test_mc_engine.js).
'use strict';
const assert = require('assert');
const path = require('path');
const MC = require(path.join(__dirname, '..', '..', 'aeroflow', 'live', 'static', 'mc_engine.js'));
const T = MC.DEFAULT_TASKS;
const results = [];
function test(name, fn) {
  try { fn(); results.push(['ok', name]); } catch (e) { results.push(['FAIL', name + ': ' + e.message]); }
}
const close = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b} (tol ${tol})`);

test('triangular sampler matches the mean and variance formulas', () => {
  const r = MC.rng(7), xs = [];
  for (let i = 0; i < 200000; i++) xs.push(MC.triQuantile(r(), 4, 6, 15));
  const d = MC.describe(xs);
  close(d.mean, MC.triMean(4, 6, 15), 0.03, 'mean');
  close(d.variance, MC.triVar(4, 6, 15), 0.06, 'variance');
  assert.ok(d.min >= 4 && d.max <= 15);
});

test('sequential sum: Monte Carlo agrees with the professor formula', () => {
  const s = MC.runSingle(T, 20000, 3, 60);
  close(s.seqStats.mean, s.analytic.mean, 0.15, 'mean');
  close(s.seqStats.variance / s.analytic.variance, 1, 0.04, 'variance ratio');
  assert.ok(Math.abs(s.seqStats.skew) < 0.15, 'nearly symmetric (CLT)');
  assert.ok(s.seqStats.n === 20000 && s.seqStats.ci95[0] < s.seqStats.mean && s.seqStats.ci95[1] > s.seqStats.mean);
});

test('parallel turnaround never exceeds the sequential sum, on the same draws', () => {
  const s = MC.runSingle(T, 5000, 4, 60);
  for (let k = 0; k < 5000; k++) assert.ok(s.par[k] <= s.seq[k] + 1e-9);
  assert.ok(s.parStats.mean < s.seqStats.mean);
  close(s.paths.reduce((a, p) => a + p.share, 0), 1, 1e-9, 'critical path shares sum to 1');
});

test('deterministic durations give the hand-computed critical path', () => {
  const fixed = T.map(t => Object.assign({}, t, { min: t.mode, max: t.mode }));
  const s = MC.runSingle(fixed, 10, 1, 60);
  // DEPLANE 10 + CLEAN 12 + BOARD 22 + PUSH 4 = 48 (fuel 14 and inspect 10 finish before clean)
  close(s.par[0], 48, 1e-9, 'critical path');
  close(s.seq[0], T.reduce((a, t) => a + t.mode, 0), 1e-9, 'sum');
  assert.deepStrictEqual(s.paths[0].tasks, ['DEPLANE', 'CLEAN', 'BOARD', 'PUSH']);
});

test('Hungarian algorithm matches brute force on random rectangular matrices', () => {
  const r = MC.rng(11);
  const perms = (n, k) => { const out = []; const rec = (cur, used) => { if (cur.length === k) { out.push(cur.slice()); return; } for (let j = 0; j < n; j++) if (!used[j]) { used[j] = 1; cur.push(j); rec(cur, used); cur.pop(); used[j] = 0; } }; rec([], []); return out; };
  for (let trial = 0; trial < 300; trial++) {
    const R = 1 + Math.floor(r() * 4), C = 1 + Math.floor(r() * 5);
    const m = Array.from({ length: R }, () => Array.from({ length: C }, () => Math.round(r() * 40 - 10)));
    const a = MC.hungarian(m);
    const got = a.reduce((s, j, i) => s + (j >= 0 ? m[i][j] : 0), 0);
    assert.strictEqual(new Set(a.filter(j => j >= 0)).size, a.filter(j => j >= 0).length, 'no column used twice');
    assert.strictEqual(a.filter(j => j >= 0).length, Math.min(R, C), 'assigns min(R, C) pairs');
    let best = Infinity;
    if (R <= C) for (const p of perms(C, R)) best = Math.min(best, p.reduce((s, j, i) => s + m[i][j], 0));
    else for (const p of perms(R, C)) best = Math.min(best, p.reduce((s, i, j) => s + m[i][j], 0));
    assert.strictEqual(got, best, `trial ${trial}`);
  }
});

const cfg = Object.assign(MC.clone(MC.DEFAULT_CONFIG), { runs: 400 });
test('bank simulation respects precedence, capacity and no pushback before schedule', () => {
  const g = MC.prepare(T), r = MC.rng(5);
  for (let run = 0; run < 60; run++) {
    const draw = MC.drawRun(T, cfg, r);
    for (const pol of ['fcfs', 'opt']) {
      const s = MC.simulateBank(T, g, cfg, draw, pol, MC.estimator(T, cfg, null), true), tr = s.trace;
      draw.forEach((a, k) => {
        T.forEach((t, i) => {
          assert.ok(tr.start[k][i] >= a.arr - 1e-9, 'not before arrival');
          close(tr.fin[k][i] - tr.start[k][i], a.dur[i], 1e-9, 'duration is the drawn one');
          for (const p of g.preds[i]) assert.ok(tr.start[k][i] >= tr.fin[k][p] - 1e-9, `${t.id} after ${T[p].id}`);
        });
        assert.ok(tr.start[k][g.push] >= a.std - 1e-9, 'no pushback before scheduled departure');
        assert.ok(s.ac[k].delay >= -1e-9);
      });
      for (const res in MC.RESOURCES) {               // never more tasks at once than units of that resource
        const iv = [];
        draw.forEach((a, k) => T.forEach((t, i) => { if (t.res === res) iv.push([tr.start[k][i], 1], [tr.fin[k][i], -1]); }));
        iv.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
        let cur = 0; for (const [, d] of iv) { cur += d; assert.ok(cur <= cfg.resources[res], `${res} over capacity`); }
      }
    }
  }
});

test('unlimited crews with no driving: every method equals the critical path', () => {
  const big = Object.assign(MC.clone(cfg), { travelPerGate: 0, schedTurn: 0, resources: { baggage: 99, cleaning: 99, mechanic: 99, fuel: 99, catering: 99, tug: 99 } });
  const g = MC.prepare(T), draw = MC.drawRun(T, big, MC.rng(9));
  const a = MC.simulateBank(T, g, big, draw, 'fcfs', null), b = MC.simulateBank(T, g, big, draw, 'opt', MC.estimator(T, big, null));
  draw.forEach((ac, k) => {
    const fin = new Array(T.length).fill(0);
    for (const i of g.order) fin[i] = Math.max(0, ...g.preds[i].map(p => fin[p])) + ac.dur[i];
    close(a.ac[k].turn, fin[g.push], 1e-6, 'fcfs'); close(b.ac[k].turn, fin[g.push], 1e-6, 'opt');
  });
});

test('common random numbers: every policy sees identical draws, and results are reproducible', () => {
  const c1 = MC.bankContext(T, cfg); MC.bankChunk(c1, 200); const s1 = MC.bankSummary(c1);
  const c2 = MC.bankContext(T, cfg); MC.bankChunk(c2, 120); MC.bankChunk(c2, 200); const s2 = MC.bankSummary(c2);
  for (const p of MC.POLICIES) assert.deepStrictEqual(s1[p].totals, s2[p].totals, 'chunking and reruns do not change results');
  const a = MC.drawRun(T, cfg, MC.rng(42)), b = MC.drawRun(T, cfg, MC.rng(42));
  assert.deepStrictEqual(a, b);
  close(s1.saveOpt.mean, s1.fcfs.total.mean - s1.opt.total.mean, 1e-9, 'paired mean = difference of means');
});

test('optimized scheduling is not worse than conventional on tight crews (same draws)', () => {
  const tight = Object.assign(MC.clone(cfg), { resources: { baggage: 2, cleaning: 1, mechanic: 1, fuel: 1, catering: 1, tug: 1 } });
  const c = MC.bankContext(T, tight); MC.bankChunk(c, 1500); const s = MC.bankSummary(c);
  assert.ok(s.saveOpt.ci95[1] > 0, `optimized clearly worse: ${s.saveOpt.mean}`);
});

test('regression recovers a passenger effect and nothing for fixed tasks', () => {
  const m = MC.trainModel(T, cfg, 3000, 1500), id = x => T.findIndex(t => t.id === x);
  assert.ok(m.scores[id('BOARD')].coef[1] > 0.03, 'boarding grows with passengers');
  assert.ok(m.scores[id('BAG_LOAD')].coef[2] > 0.03, 'bag loading grows with bags');
  assert.ok(Math.abs(m.scores[id('FUEL')].r2) < 0.02, 'fuel does not depend on passengers');
  assert.ok(m.scores[id('BOARD')].mae <= m.scores[id('BOARD')].maeMath + 1e-9);
});

test('a resource type with zero units is refused, not silently ignored', () => {
  assert.throws(() => MC.bankContext(T, Object.assign(MC.clone(cfg), { resources: Object.assign({}, cfg.resources, { tug: 0 }) })), /tugs/i);
});

for (const [st, name] of results) console.log(st, name);
const failed = results.filter(r => r[0] !== 'ok').length;
console.log(`${results.length - failed}/${results.length} passed`);
process.exit(failed ? 1 : 0);
