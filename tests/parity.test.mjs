// Parity test: the browser's own preprocessing (web/ecg.js, loaded unchanged) plus the committed
// model must reproduce what Python recorded in samples/manifest.json, for every sample, in both modes.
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
const TOLERANCE = 1e-4;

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
  if (!result.ok) return { ...result, probabilities: null };
  // ecg.js runs in its own sandbox, so copy its numbers into this realm's Float32Array
  const input = new ort.Tensor("float32", Float32Array.from(js("toModelInput")(used)), [1, 12, N_SAMPLES]);
  const probs = (await session.run({ ecg: input })).probabilities.data;
  return { ...result, probabilities: Object.fromEntries(CLASSES.map((c, i) => [c, probs[i]])) };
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
      if (expected.ok) {
        for (const c of CLASSES) {
          const diff = Math.abs(got.probabilities[c] - expected.probabilities[c]);
          assert.ok(diff <= TOLERANCE, `${c}: JavaScript ${got.probabilities[c]} vs Python ${expected.probabilities[c]}`);
        }
      }
    });
  }
}

test("parseCSV rejects a file of the wrong shape", () => {
  assert.throws(() => js("parseCSV")("1,2,3\n4,5,6\n"), /1000 rows x 12 columns/);
});
