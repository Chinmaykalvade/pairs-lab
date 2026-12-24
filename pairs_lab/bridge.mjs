// Run the existing evaluator unchanged. Batch its synchronous requests so that
// Python imports pandas only once. All cuts are mandatory, in any order.
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { replay } from "../backtest-integrity/replay.mjs";
import { rules } from "../backtest-integrity/policy.mjs";

const input = JSON.parse(readFileSync(0, "utf8"));
const emit = x => process.stdout.write(JSON.stringify(x));
const options = {all:true, strict:true};
if (input.mode === "requests") {
  const requests = [];
  replay(input.prices, matrix => {
    requests.push(matrix);
    return matrix.map(row => [row[0]]);
  }, options);
  emit(requests);
} else if (input.mode === "folds") {
  const errors = rules.folds(input);
  const invalid = structuredClone(input);
  invalid.folds[0].fitAt = invalid.folds[0].testStart;
  assert(rules.folds(invalid).includes("PURGE_OR_TIMING_0"));
  if (input.folds.length > 1) {
    invalid.folds[1].testStart = invalid.folds[0].testEnd;
    assert(rules.folds(invalid).includes("REUSED_TEST_1"));
  }
  emit({ok:!errors.length, count:input.folds.length, errors});
} else if (input.mode === "compare") {
  const traces = new Map();
  for (const {matrix, trace} of input.responses) {
    const key = JSON.stringify(matrix);
    if (!traces.has(key)) traces.set(key, []);
    traces.get(key).push(trace);
  }
  const result = replay(input.prices, matrix => {
    const records = traces.get(JSON.stringify(matrix));
    assert(records?.length, "No matching engine replay");
    return records.shift();
  }, {...options, required:input.required});
  for (const queue of traces.values()) assert.equal(queue.length,0);
  // Canary adapters must fail for the intended reason.
  const detected = [];
  for (const [code, transform] of [
      ["FUTURE_PRICE", (m,i) => m[Math.min(i+1,m.length-1)][0]],
      ["FUTURE_LENGTH", m => m.length],
      ["INACTIVE_SIGNAL", () => 0],
  ]) {
    assert.throws(() => replay(input.prices, m => m.map((_,i)=>[transform(m,i)]), options),
      err => err.report?.code === code);
    detected.push(code);
  }
  emit({...result,detected});
} else throw Error("Unknown operation");
