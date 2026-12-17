// Parity test: the browser's own code (web/ecg.js, loaded unchanged) against Python, on every sample
// in both modes. Two levels of strictness:
//   - Preprocessing and the quality check are plain arithmetic, identical on every machine, so they
//     must match Python almost exactly (the fixture in tests/fixtures/preprocessed.json).
//   - The int8 model's output is itself 8-bit: probabilities come in steps of 1/255. Different CPUs
//     run int8 maths with different instructions and can land a few steps apart, so probabilities
//     are compared within PROB_TOLERANCE (about 8 steps). A real preprocessing bug moves far more.
//
// Run: npm test

import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";
import ort from "onnxruntime-node";

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PROB_TOLERANCE = 0.03;
const fixture = JSON.parse(fs.readFileSync(path.join(REPO, "tests", "fixtures", "preprocessed.json"), "utf8"));

// Load web/ecg.js exactly as the browser does: as a plain script with its own global scope.
const ecg = vm.createContext({});
vm.runInContext(fs.readFileSync(path.join(REPO, "web", "ecg.js"), "utf8"), ecg, { filename: "web/ecg.js" });
const js = name => vm.runInContext(name, ecg);
const CLASSES = js("CLASSES");
const N_SAMPLES = js("N_SAMPLES");

const manifest = JSON.parse(fs.readFileSync(path.join(REPO, "samples", "manifest.json"), "utf8"));
const session = await ort.InferenceSession.create(path.join(REPO, "web", "model", "ecg_int8.onnx"));

async function predict(signal, mode) {                     // the same steps as predict() in web/app.js
  const { result, signal: used } = js("checkQuality")(signal, mode);
  // ecg.js runs in its own sandbox, so copy its numbers into this realm's Float32Array
  const input = Float32Array.from(js("toModelInput")(used));
  if (!result.ok) return { ...result, input, probabilities: null };
  const probs = (await session.run({ ecg: new ort.Tensor("float32", input, [1, 12, N_SAMPLES]) })).probabilities.data;
  return { ...result, input, probabilities: Object.fromEntries(CLASSES.map((c, i) => [c, probs[i]])) };
}

function checkPreprocessing(input, expected) {             // strict: must match Python's arithmetic
  for (let lead = 0; lead < 12; lead++) {
    const values = input.subarray(lead * N_SAMPLES, (lead + 1) * N_SAMPLES);
    let sum = 0, sumSq = 0;
    for (const v of values) { sum += v; sumSq += v * v; }
    assert.ok(Math.abs(sum - expected.sum[lead]) <= 1e-3, `lead ${lead} sum ${sum} vs Python ${expected.sum[lead]}`);
    assert.ok(Math.abs(sumSq - expected.sum_sq[lead]) <= 1e-5 * Math.max(1, expected.sum_sq[lead]),
      `lead ${lead} sum of squares ${sumSq} vs Python ${expected.sum_sq[lead]}`);
    fixture.points.forEach((t, k) => {
      assert.ok(Math.abs(values[t] - expected.values[lead][k]) <= 1e-5,
        `lead ${lead}, sample ${t}: ${values[t]} vs Python ${expected.values[lead][k]}`);
    });
  }
}

for (const sample of manifest) {
  for (const mode of ["12-lead", "lead-I"]) {
    test(`record ${sample.ecg_id}, ${mode}`, async () => {
      const csv = fs.readFileSync(path.join(REPO, "samples", sample.file), "utf8");
      const got = await predict(js("parseCSV")(csv), mode);
      const expected = sample.expected[mode];

      assert.equal(got.ok, expected.ok, "read or abstain decision differs from Python");
      assert.equal(got.reason, expected.reason, "abstain reason differs from Python");
      assert.ok(Math.abs(got.noise_mv - expected.noise_mv) <= 1e-3, `noise ${got.noise_mv} vs ${expected.noise_mv}`);
      assert.deepEqual([...got.missing_leads], expected.missing_leads);
      checkPreprocessing(got.input, fixture.samples[sample.file][mode]);
      if (expected.ok) {
        for (const c of CLASSES) {
          const diff = Math.abs(got.probabilities[c] - expected.probabilities[c]);
          assert.ok(diff <= PROB_TOLERANCE, `${c}: JavaScript ${got.probabilities[c]} vs Python ${expected.probabilities[c]}`);
        }
      }
    });
  }
}

test("parseCSV rejects a file of the wrong shape", () => {
  assert.throws(() => js("parseCSV")("1,2,3\n4,5,6\n"), /1000 rows x 12 columns/);
});
