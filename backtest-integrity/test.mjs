import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Audit, auditFile } from "./audit.mjs";
import { replay } from "./replay.mjs";
const fixture = new URL("demo.ndjson", import.meta.url);
const data = () =>
  readFileSync(fixture, "utf8").trim().split(/\r?\n/).map(JSON.parse);
const check = (rows) => {
  const a = new Audit();
  for (const r of rows) a.push(r);
  return a.finish();
};
const rejects = (fn, code) => assert.throws(fn, (e) => e.report?.code === code);
test("stream partial fills and round trip", async () =>
  assert.equal((await auditFile(fixture)).fills, 3));
for (const [code, i, change] of [
  ["BAD_NS", 1, { t: 1700000000000000000 }],
  ["TIME_REVERSED", 5, { t: "1" }],
  ["BAD_BOOK", 1, { ask: 98 }],
  ["SCHEMA", 3, { fees: "2" }],
  ["BAD_ORDER", 2, { qty: 0 }],
  ["BAD_FILL", 3, { qty: 1.5 }],
  ["FUTURE_DATA", 2, { dataNs: "1700000000000000002" }],
  ["LATENCY", 3, { t: "1700000000000000005" }],
  ["NO_FRESH_BOOK", 0, { maxAgeNs: "5" }],
  ["TOUCH_PRICE", 3, { price: 99 }],
  ["DEPTH_REUSED", 1, { askQty: 4 }],
  ["OVERFILL", 5, { qty: 4 }],
  ["INACTIVE_ORDER", 3, { id: "unknown" }],
  ["DUPLICATE_ID", 8, { id: "b" }],
  ["LIMIT", 8, { limit: 105 }],
  ["POSITION", 4, { positions: {} }],
  ["CASH", 4, { cash: "99798" }],
  ["NAV", 4, { nav: "100000" }],
  ["FEE", 9, { fee: "0" }],
  ["BAD_AMOUNT", 4, { cash: 99796 }],
  ["START", 0, { type: "cancel", id: "foo", t: "0" }],
])
  test(code, () => {
    const d = data();
    if (code === "START") d[i] = change;
    else Object.assign(d[i], change);
    rejects(() => check(d), code);
  });
test("cannot fill cancelled remainder", () => {
  const d = data();
  d.splice(5, 0, { type: "cancel", id: "b", t: d[4].t });
  rejects(() => check(d), "INACTIVE_ORDER");
});
test("missing reconciliation", () =>
  rejects(() => check(data().slice(0, -1)), "FINAL_ACCOUNT_REQUIRED"));
test("short marked at ask, open risk reported", () => {
  const d = data().slice(0, 5);
  Object.assign(d[2], { side: "sell", limit: 99 });
  d[3].price = 99;
  Object.assign(d[4], { positions: { X: -2 }, cash: "100196", nav: "99994" });
  assert.equal(check(d).openPositions, 1);
  d[4].t = "1700000000000000101";
  rejects(() => check(d), "STALE_MARK");
});
test("flat runs report missing coverage", () =>
  assert.equal(
    check([data()[0], { ...data()[10], cash: "100000", nav: "100000" }])
      .untested.length,
    2,
  ));
const p = [100, 110, 90, 93, 94, 100, 103, 101];
for (const [name, run, code] of [
  ["forward shift", (x) => x.map((v, i) => [x[i + 1] ?? v]), "FUTURE_PRICE"],
  [
    "full-window fit",
    (x) => x.map((v) => [v / Math.max(...x)]),
    "FUTURE_PRICE",
  ],
  ["end-of-sample leak", (x) => x.map(() => [x.length]), "FUTURE_LENGTH"],
  ["missing decisions", (x) => x.slice(1).map((v) => [v]), "TRACE_LENGTH"],
  ["NaN", (x) => x.map(() => [NaN]), "INVALID_DECISION"],
])
  test(name, () => rejects(() => replay(p, run, true), code));
test("state leakage", () => {
  let seed = 0;
  rejects(() => replay(p, (x) => x.map(() => [seed++])), "NONDETERMINISM");
});
test("inactive Hurst-style feature flagged", () =>
  assert.deepEqual(
    replay(p, (x) => x.map((v) => [v, 0.5]), true).constantColumns,
    [1],
  ));
import { reference, research } from "./policy.mjs";
const load = (f) =>
  JSON.parse(readFileSync(new URL(f, import.meta.url), "utf8"));
function validate(edit = () => {}) {
  const r = load("reference.json"),
    d = data();
  edit(r, d);
  const a = new Audit({ policy: reference(r), perFill: true });
  for (const e of d) a.push(e);
  return a.finish();
}
test("reference control", () => assert.equal(validate().pnl, "5"));
for (const [code, edit] of [
  ["LINEAGE", (r) => (r[2].inputs[0].available = r[8].event.t)],
  ["UNIVERSE", (r) => (r[2].membership.until = "1")],
  ["FEED_SEQUENCE", (r) => (r[7].seq = "1")],
  ["CASH", (r) => (r[3].impact = "1")],
  ["CASH", (r) => (r[4].borrow = "2")],
  ["CASH", (r) => (r[4].financing = "3")],
  ["REFERENCE_MISMATCH", (_, d) => (d[2].side = "sell")],
  ["CONFIG", (_, d) => (d[0].fee = "0")],
  ["FIFO_EVIDENCE", (r) => (r[3].mode = "passive")],
  ["INCOMPLETE_TAPE", (r) => r.push({})],
])
  test("mutation " + code, () => rejects(() => validate(edit), code));
test("mutation missing checkpoint", () =>
  rejects(
    () => check(data().filter((e) => e.nav !== "99985")),
    "MISSING_CHECKPOINT",
  ));
test("mutation cancel race", () =>
  rejects(
    () =>
      check([
        ...data().slice(0, 3),
        { type: "cancel", id: "b", t: data()[2].t },
      ]),
    "EARLY_CANCEL",
  ));
test("mutation duplicated liquidity", () => {
  const d = data();
  d[1].askQty = 3;
  d.splice(5, 0, { ...d[1], t: d[4].t });
  rejects(() => check(d), "DEPTH_REUSED");
});
test("mutation conditional lookahead", () =>
  rejects(
    () =>
      replay([100, 105, 103, 104, 97, 95, 98, 100, 97, 101, 102, 99], (x) =>
        x.map((v, i) => [v > 104 ? Math.sign((x[i + 1] ?? v) - v) : 0]),
      ),
    "FUTURE_PRICE",
  ));
test("mutation empty sparse trace", () =>
  rejects(() => replay(p, (x) => x.map(() => Array(2))), "INVALID_DECISION"));
test("mutation dummy", () =>
  rejects(() => replay(p, (x) => x.map(() => [0])), "INACTIVE_SIGNAL"));
test("mutation cross asset leak", () =>
  rejects(
    () =>
      replay(
        p.map((v) => [v, 2 * v]),
        (x) => x.map((r, i) => [r[0] - x.at(i + 1)?.[1] || 0]),
      ),
    "FUTURE_PRICE",
  ));
test("panel control", () =>
  assert.equal(
    replay(
      p.map((v) => [v, v + 1]),
      (x) => x.map((r) => [r[0] + r[1]]),
    ).status,
    "pass",
  ));
test("Holm control", () =>
  assert.deepEqual(
    research(load("plan.json")).holm.map((t) => t.adjusted),
    [0.06, 0.06],
  ));
test("purge and holdout violations accumulate", () => {
  const plan = load("plan.json");
  plan.folds[0].labelEnd = 80;
  plan.lockedAt = 100;
  assert.equal(research(plan).errors.length, 2);
});
test("mutation hidden trial", () => {
  const plan = load("plan.json");
  plan.trials.pop();
  assert.equal(research(plan).ok, false);
});
test("typed columns", () =>
  assert.equal(
    replay(Float64Array.from(p), ([x]) => Array.from(x, (v) => [v]), {
      typed: true,
    }).status,
    "pass",
  ));
test("passive bid with independent queue and cash costs", () => {
  const v = validate((r, d) => {
    for (const tape of [r.map((v) => v.event), d]) {
      tape[2].limit = 99;
      tape[3].price = 99;
      tape[5].price = 99;
    }
    for (const i of [3, 5])
      Object.assign(r[i], {
        mode: "passive",
        queue: {
          symbol: "X",
          t: d[i].t,
          price: 99,
          aggressor: "sell",
          ahead: 2,
          traded: 2 + d[i].qty,
          print: String(i),
        },
      });
    r[4].financing = "1";
    for (const [i, delta] of [
      [4, 3],
      [6, 9],
      [10, 9],
    ])
      for (const k of ["cash", "nav"]) d[i][k] = String(+d[i][k] + delta);
  });
  assert.equal(v.pnl, "14");
});
test("mutation reused holdout fold", () => {
  const plan = load("plan.json");
  plan.folds.push(plan.folds[0]);
  assert.equal(research(plan).errors[0].code, "REUSED_TEST_1");
});
test("mutation cancel message in flight", () =>
  rejects(
    () =>
      validate((r, d) => {
        const e = { type: "cancel", id: "b", t: d[4].t };
        d.splice(5, 0, e);
        r.splice(5, 0, { event: e, request: e.t, cancelLatencyNs: "1" });
      }),
    "CANCEL_LATENCY",
  ));
