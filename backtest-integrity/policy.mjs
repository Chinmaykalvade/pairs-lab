import { isDeepStrictEqual } from "node:util";
import { Violation } from "./audit.mjs";

// Independently sourced reference tape, one record per event. Account values
// are derived by Audit, never copied from this tape.
export function reference(records) {
  if (!Array.isArray(records)) throw Error("Expected reference array");
  let seq = -1n;
  const trades = new Set();
  return {
    start(e, row) {
      if (!isDeepStrictEqual(e, records[0]?.event))
        throw new Violation("CONFIG", row);
    },
    event(e, row, a) {
      const r = records[row - 1];
      const expected = e.type === "account" ? { type: e.type, t: e.t } : e;
      if (!isDeepStrictEqual(expected, r?.event)) a.fail("REFERENCE_MISMATCH");
      const t = a.ns(e.t);
      let cost = 0n,
        passive = false,
        refresh = false;
      if (e.type === "quote") {
        const next = a.ns(r.seq);
        if (next <= seq) a.fail("FEED_SEQUENCE");
        seq = next;
        refresh = r.replenished === true;
      }
      if (e.type === "order") {
        if (!Array.isArray(r.inputs) || !r.inputs.length) a.fail("NO_LINEAGE");
        let latest = 0n;
        for (const input of r.inputs) {
          const available = a.ns(input.available);
          if (!input.name || a.ns(input.observed) > available || available > t)
            a.fail("LINEAGE");
          if (available > latest) latest = available;
        }
        if (latest !== a.ns(e.dataNs)) a.fail("DATA_STAMP");
        const u = r.membership;
        if (
          !u ||
          u.symbol !== e.symbol ||
          a.ns(u.known) > t ||
          a.ns(u.from) > t ||
          a.ns(u.until) <= t
        )
          a.fail("UNIVERSE");
      }
      if (e.type === "cancel") {
        const submit = a.orders.get(e.id)?.ready;
        if (
          submit === undefined ||
          a.ns(r.request) < submit - a.latency ||
          a.ns(r.request) + a.ns(r.cancelLatencyNs) > t
        )
          a.fail("CANCEL_LATENCY");
      }
      if (e.type === "account") cost = a.money(r.borrow) + a.money(r.financing);
      if (e.type === "fill") {
        cost = a.money(r.impact);
        if (cost < 0n) a.fail("IMPACT");
        if (r.mode === "passive") {
          const o = a.orders.get(e.id),
            q = r.queue;
          if (
            !o ||
            !q ||
            !Number.isSafeInteger(q.ahead) ||
            q.ahead < 0 ||
            !Number.isSafeInteger(q.traded) ||
            q.traded - q.ahead < e.qty ||
            typeof q.print !== "string" ||
            !q.print ||
            trades.has(q.print) ||
            q.symbol !== o.s ||
            q.price !== e.price ||
            q.t !== e.t ||
            q.aggressor !== (o.buy ? "sell" : "buy") ||
            e.price !== o.limit
          )
            a.fail("FIFO_EVIDENCE");
          trades.add(q.print);
          passive = true;
        } else if (r.mode !== "aggressive") a.fail("EXECUTION_MODE");
      }
      return { cost, refresh, passive };
    },
    finish(row) {
      if (row !== records.length) throw new Violation("INCOMPLETE_TAPE", row);
    },
  };
}

// Each rule returns independent findings. Stop a ledger at the first broken
// invariant because later cash and position diagnostics would be contaminated.
export const rules = {
  folds({ folds, embargo }) {
    if (
      !Number.isSafeInteger(embargo) ||
      embargo < 0 ||
      !Array.isArray(folds) ||
      !folds.length
    )
      return ["FOLDS_REQUIRED"];
    let end = -1;
    return folds.flatMap(
      ({ trainStart, trainEnd, labelEnd, fitAt, testStart, testEnd }, i) => {
        const errors = [];
        if (
          ![trainStart, trainEnd, labelEnd, fitAt, testStart, testEnd].every(
            (v) => Number.isSafeInteger(v) && v >= 0,
          ) ||
          trainStart > trainEnd ||
          trainEnd > labelEnd ||
          fitAt < labelEnd ||
          testStart <= fitAt ||
          testStart - labelEnd <= embargo ||
          testEnd < testStart
        )
          errors.push("PURGE_OR_TIMING_" + i);
        if (testStart <= end) errors.push("REUSED_TEST_" + i);
        end = Math.max(end, testEnd);
        return errors;
      },
    );
  },
  selection({ trials, planned, chosen, lockedAt, holdoutStart }) {
    const errors = [];
    if (
      !Array.isArray(trials) ||
      !trials.length ||
      !Array.isArray(planned) ||
      new Set(planned).size !== planned.length ||
      trials.length !== planned.length ||
      new Set(trials.map((t) => t.id)).size !== trials.length ||
      !trials.every(
        (t) =>
          planned.includes(t.id) &&
          Number.isFinite(t.p) &&
          t.p >= 0 &&
          t.p <= 1,
      ) ||
      !planned.includes(chosen)
    )
      errors.push("TRIAL_REGISTRY");
    if (
      !Number.isSafeInteger(lockedAt) ||
      !Number.isSafeInteger(holdoutStart) ||
      lockedAt >= holdoutStart ||
      !Array.isArray(trials) ||
      trials.some(
        (t) => !Number.isSafeInteger(t.lastUsed) || t.lastUsed > lockedAt,
      )
    )
      errors.push("HOLDOUT_LEAK");
    return errors;
  },
};
export function research(plan, registry = rules) {
  const errors = Object.entries(registry).flatMap(([rule, fn]) =>
    fn(plan).map((code) => ({ rule, code })),
  );
  if (errors.length) return { ok: false, status: "fail", errors };
  const sorted = [...plan.trials].sort((a, b) => a.p - b.p);
  let running = 0;
  const holm = sorted.map(({ id, p }, i) => ({
    id,
    p,
    adjusted: (running = Math.min(
      1,
      Math.max(running, p * (sorted.length - i)),
    )),
  }));
  return { ok: true, status: "pass", holm };
}
