import { spawnSync } from "node:child_process";
import { Violation } from "./audit.mjs";

export function replay(prices, run, options = {}) {
  if (typeof options === "boolean") options = { all: options };
  const {
    all = false,
    strict = true,
    seed = 431,
    limit = 32,
    required = [0],
    typed = false,
  } = options;
  const n = prices?.length,
    multi = Array.isArray(prices?.[0]),
    width = multi ? prices[0].length : 1;
  if (
    !(Array.isArray(prices) || prices instanceof Float64Array) ||
    n < 4 ||
    !width ||
    !Number.isInteger(limit) ||
    limit < 1 ||
    !Array.isArray(required) ||
    !required.length
  )
    throw new Error("Invalid replay input or settings");
  const columns = Array.from({ length: width }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    const row = multi ? prices[i] : [prices[i]];
    if (!Array.isArray(row) || row.length !== width)
      throw new Violation("PRICE_SHAPE", i + 1);
    for (let j = 0; j < width; j++) {
      const p = row[j];
      if (!Number.isSafeInteger(p) || p < 2 || p >= 1e12)
        throw new Violation("PRICE_RANGE", i + 1);
      columns[j][i] = p;
    }
  }
  let runs = 0,
    d = 0;
  function execute(size = n, cut = n, asset = 0, up = true) {
    runs++;
    const x = columns.map((c) => c.slice(0, size));
    for (let i = cut; i < size; i++) {
      const p = x[asset][i];
      x[asset][i] = up
        ? p < 5e11
          ? p * 2 + 1
          : p - 1
        : p > 3
          ? Math.floor(p / 2)
          : p + 1;
    }
    const trace = run(
      typed
        ? x
        : multi
          ? Array.from({ length: size }, (_, i) => x.map((c) => c[i]))
          : Array.from(x[0]),
    );
    if (!Array.isArray(trace) || trace.length !== size)
      throw new Violation("TRACE_LENGTH", 0);
    d ||= trace[0]?.length;
    if (!Number.isSafeInteger(d) || d < 1)
      throw new Violation("INVALID_DECISION", 1);
    const out = new Float64Array(size * d);
    for (let i = 0; i < size; i++) {
      const row = trace[i];
      if (!Array.isArray(row) || row.length !== d)
        throw new Violation("INVALID_DECISION", i + 1);
      for (let j = 0; j < d; j++) {
        if (!Object.hasOwn(row, j) || !Number.isFinite(row[j]))
          throw new Violation("INVALID_DECISION", i + 1);
        out[i * d + j] = row[j];
      }
    }
    return out;
  }
  const base = execute();
  function compare(got, end, code, asset) {
    for (let i = 0; i < end * d; i++)
      if (base[i] !== got[i])
        throw new Violation(code, Math.floor(i / d) + 1, {
          column: i % d,
          asset,
          unchangedRows: end,
          expected: base[i],
          got: got[i],
        });
  }
  compare(execute(), n, "NONDETERMINISM");
  const constants = new Set(Array.from({ length: d }, (_, i) => i));
  const cuts = new Set([1, n - 1, Math.floor(n / 2)]);
  for (let i = 1; i < n; i++)
    for (let j = 0; j < d; j++)
      if (base[i * d + j] !== base[(i - 1) * d + j]) {
        constants.delete(j);
        if (cuts.size < limit / 2) {
          cuts.add(i);
          if (i < n - 1) cuts.add(i + 1);
        }
      }
  let state = seed >>> 0;
  const budget = all ? n - 1 : Math.min(n - 1, limit);
  if (budget === n - 1) for (let i = 1; i < n; i++) cuts.add(i);
  else
    while (cuts.size < budget) {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      cuts.add(1 + Math.floor((state / 4294967296) * (n - 1)));
    }
  for (const c of cuts) {
    for (let j = 0; j < width; j++)
      for (const up of [true, false])
        compare(execute(n, c, j, up), c, "FUTURE_PRICE", j);
    compare(execute(c), c, "FUTURE_LENGTH");
  }
  for (const j of required) {
    if (!Number.isInteger(j) || j < 0 || j >= d)
      throw new Violation("MISSING_SIGNAL", 0, j);
    if (strict && constants.has(j))
      throw new Violation("INACTIVE_SIGNAL", 0, j);
  }
  const status =
    cuts.size < n - 1 ? "sampled" : constants.size ? "warning" : "pass";
  return {
    ok: true,
    status,
    runs,
    cuts: cuts.size,
    possibleCuts: n - 1,
    seed,
    rows: n,
    constantColumns: [...constants],
  };
}
export function adapter(command, args) {
  return (data) => {
    const r = spawnSync(command, args, {
      input: JSON.stringify(data),
      encoding: "utf8",
      timeout: 30000,
      maxBuffer: 64 * 1024 * 1024,
    });
    if (r.error || r.status !== 0)
      throw new Error(
        r.error?.message || r.stderr.slice(0, 500) || "Adapter failed",
      );
    return JSON.parse(r.stdout);
  };
}
