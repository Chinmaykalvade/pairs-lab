import { createInterface } from "node:readline";
import { createReadStream } from "node:fs";

export class Violation extends Error {
  constructor(code, row, detail) {
    super(code);
    this.report = { ok: false, code, row, detail };
  }
}
const fields = {
  start: "cash latencyNs maxAgeNs fee",
  quote: "t symbol bid ask bidQty askQty",
  order: "t symbol id side qty limit dataNs",
  cancel: "t id",
  fill: "t id qty price fee",
  account: "t cash nav positions",
};
const required = new Map(
  Object.entries(fields).map(([k, v]) => [k, v.split(" ")]),
);
const natural = /^(0|[1-9][0-9]{0,18})$/;
const signed = /^(0|-?[1-9][0-9]{0,37})$/;
const token = /^[A-Za-z0-9_.:-]{1,80}$/;
const validKey = (x) => typeof x === "string" && token.test(x);
const positive = (x) => Number.isSafeInteger(x) && x > 0;
export class Audit {
  constructor({ strict = true, perFill = false, policy = null } = {}) {
    this.strict = strict;
    this.perFill = perFill;
    this.policy = policy;
    this.seen = new Set();
    this.dirty = false;
    this.warnings = new Set();
    this.costs = 0n;
    this.fees = 0n;
    this.row = 0;
    this.last = -1n;
    this.books = new Map();
    this.orders = new Map();
    this.pos = new Map();
    this.fills = 0;
    this.checks = 0;
    this.buys = 0;
    this.sells = 0;
    this.final = false;
  }
  fail(code, detail) {
    throw new Violation(code, this.row, detail);
  }
  ns(x) {
    if (typeof x !== "string" || !natural.test(x))
      this.fail("BAD_NS", "Use decimal strings");
    return BigInt(x);
  }
  money(x) {
    if (typeof x !== "string" || !signed.test(x)) this.fail("BAD_AMOUNT", x);
    return BigInt(x);
  }
  push(e) {
    this.row++;
    const keys = required.get(e?.type);
    if (!keys || Object.keys(e).length !== keys.length + 1)
      this.fail("SCHEMA", e?.type);
    for (const k of keys) if (!Object.hasOwn(e, k)) this.fail("MISSING", k);
    if ((this.row === 1) !== (e.type === "start")) this.fail("START");
    if (e.type === "start") {
      this.initial = this.cash = this.money(e.cash);
      this.fee = this.money(e.fee);
      this.latency = this.ns(e.latencyNs);
      this.age = this.ns(e.maxAgeNs);
      this.policy?.start(e, this.row);
      if (this.fee < 0n) this.fail("BAD_FEE");
      return;
    }
    const t = this.ns(e.t);
    if (t < this.last) this.fail("TIME_REVERSED");
    this.last = t;
    this.final = false;
    const evidence = this.policy?.event(e, this.row, this);
    if (evidence?.cost !== undefined) {
      this.cash -= evidence.cost;
      this.costs += evidence.cost;
    }
    const s = e.symbol;
    if (keys.includes("symbol") && !validKey(s)) this.fail("SYMBOL");
    if (keys.includes("id") && !validKey(e.id)) this.fail("ORDER_ID");
    if (e.type === "quote") {
      if (
        !positive(e.bid) ||
        !positive(e.ask) ||
        e.bid > e.ask ||
        !positive(e.bidQty) ||
        !positive(e.askQty)
      )
        this.fail("BAD_BOOK", s);
      const old = this.books.get(s);
      const b = {
        t,
        bid: e.bid,
        ask: e.ask,
        bidQty: e.bidQty,
        askQty: e.askQty,
        bidSize: e.bidQty,
        askSize: e.askQty,
        bidTime: t,
        askTime: t,
      };
      if (old && !evidence?.refresh) {
        for (const side of ["bid", "ask"]) {
          if (old[side] !== b[side]) continue;
          const size = side + "Size",
            qty = side + "Qty";
          if (old[size] === b[size]) {
            if (old[qty] < old[size] && old.t === t)
              this.fail("DUPLICATE_QUOTE", s);
            b[side + "Time"] = old[side + "Time"];
          }
          // Carry simulated consumption across same-price size updates.
          b[qty] = Math.max(0, b[size] - (old[size] - old[qty]));
        }
      }
      this.books.set(s, b);
      return;
    }
    if (e.type === "account") {
      const p = e.positions;
      if (!p || typeof p !== "object" || Array.isArray(p))
        this.fail("POSITIONS");
      for (const k of Object.keys(p)) {
        if (
          !validKey(k) ||
          !Number.isSafeInteger(p[k]) ||
          BigInt(p[k]) !== (this.pos.get(k) ?? 0n)
        )
          this.fail("POSITION", k);
      }
      if (this.money(e.cash) !== this.cash)
        this.fail("CASH", String(this.cash));
      let nav = this.cash;
      for (const [k, q] of this.pos) {
        if (!Object.hasOwn(p, k)) this.fail("POSITION", k);
        const b = this.books.get(k);
        if (t - (q > 0n ? b.bidTime : b.askTime) > this.age)
          this.fail("STALE_MARK", k);
        nav += q * BigInt(q > 0n ? b.bid : b.ask);
      }
      if (this.money(e.nav) !== nav) this.fail("NAV", String(nav));
      this.nav = nav;
      this.dirty = false;
      this.checks++;
      this.final = true;
      return;
    }
    const o = this.orders.get(e.id);
    if (e.type === "order") {
      if (this.dirty) this.coverage("MISSING_CHECKPOINT");
      if (this.seen.has(e.id)) this.fail("DUPLICATE_ID", e.id);
      if (
        !positive(e.qty) ||
        !positive(e.limit) ||
        !["buy", "sell"].includes(e.side)
      )
        this.fail("BAD_ORDER");
      if (this.ns(e.dataNs) > t) this.fail("FUTURE_DATA", e.id);
      this.seen.add(e.id);
      this.orders.set(e.id, {
        s,
        ready: t + this.latency,
        left: e.qty,
        buy: e.side === "buy",
        limit: e.limit,
      });
      return;
    }
    if (!o || !o.left) this.fail("INACTIVE_ORDER", e.id);
    if (e.type === "cancel") {
      if (t < o.ready) this.fail("EARLY_CANCEL", e.id);
      this.orders.delete(e.id);
      return;
    }
    if (this.dirty && this.perFill) this.coverage("MISSING_CHECKPOINT");
    if (!positive(e.qty) || !positive(e.price)) this.fail("BAD_FILL");
    if (t < o.ready) this.fail("LATENCY", e.id);
    if (e.qty > o.left) this.fail("OVERFILL", e.id);
    const b = this.books.get(o.s);
    const useAsk = evidence?.passive ? !o.buy : o.buy;
    if (!b || t - (useAsk ? b.askTime : b.bidTime) > this.age)
      this.fail("NO_FRESH_BOOK", o.s);
    if (o.buy ? e.price > o.limit : e.price < o.limit) this.fail("LIMIT", e.id);
    const depth = o.buy ? "askQty" : "bidQty";
    if (evidence?.passive && (o.buy ? e.price !== b.bid : e.price !== b.ask))
      this.fail("PASSIVE_PRICE", e.id);
    if (!evidence?.passive && e.price !== (o.buy ? b.ask : b.bid))
      this.fail("TOUCH_PRICE", e.id);
    if (!evidence?.passive && e.qty > b[depth]) this.fail("DEPTH_REUSED", o.s);
    const cost = BigInt(e.qty) * this.fee;
    if (this.money(e.fee) !== cost) this.fail("FEE", String(cost));
    if (!evidence?.passive) b[depth] -= e.qty;
    o.left -= e.qty;
    if (!o.left) this.orders.delete(e.id);
    this.dirty = true;
    this.fees += cost;
    const signedQty = BigInt(o.buy ? e.qty : -e.qty);
    this.cash -= signedQty * BigInt(e.price) + cost;
    const q = (this.pos.get(o.s) ?? 0n) + signedQty;
    if (q) this.pos.set(o.s, q);
    else this.pos.delete(o.s);
    this.fills++;
    if (o.buy) this.buys++;
    else this.sells++;
  }
  coverage(code) {
    if (this.strict) this.fail(code);
    this.warnings.add(code);
  }
  finish() {
    if (!this.final) this.fail("FINAL_ACCOUNT_REQUIRED");
    this.policy?.finish(this.row);
    const open = this.orders.size;
    if (open) this.warnings.add("OPEN_ORDERS");
    if (this.pos.size) this.warnings.add("OPEN_POSITIONS");
    if (!this.policy) this.warnings.add("SELF_REPORTED_INPUTS");
    return {
      ok: true,
      rows: this.row,
      orders: this.seen.size,
      status: !this.fills
        ? "untested"
        : this.warnings.size
          ? "warning"
          : "pass",
      warnings: [...this.warnings],
      pnl: String(this.nav - this.initial),
      fees: String(this.fees),
      additionalCosts: String(this.costs),
      fills: this.fills,
      buys: this.buys,
      sells: this.sells,
      checks: this.checks,
      openOrders: open,
      openPositions: this.pos.size,
      untested: this.fills ? [] : ["execution", "trading P&L"],
    };
  }
}
export async function auditFile(file, options) {
  const a = new Audit(options);
  const input =
    file === "-" ? process.stdin : file?.pipe ? file : createReadStream(file);
  try {
    for await (const line of createInterface({ input, crlfDelay: Infinity })) {
      let e;
      try {
        e = JSON.parse(line);
      } catch {
        throw new Violation("BAD_JSON", a.row + 1);
      }
      a.push(e);
    }
    return a.finish();
  } finally {
    input.destroy();
  }
}
