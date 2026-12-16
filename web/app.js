// app.js - loads the model and sample list, runs predictions, shows results.
// Part 1: a plain results table that compares the browser with Python's expected output.

const SAMPLES_URL = "../samples/";
let session = null;
let manifest = [];

async function predict(signal, mode) {
  const { result, signal: used } = checkQuality(signal, mode);
  result.mode = mode;
  result.probabilities = null;
  if (!result.ok) return result;                          // abstain: don't run the model
  const tensor = new ort.Tensor("float32", toModelInput(used), [1, 12, N_SAMPLES]);
  const output = await session.run({ ecg: tensor });
  const probs = output.probabilities.data;
  result.probabilities = Object.fromEntries(CLASSES.map((c, i) => [c, probs[i]]));
  return result;
}

function currentMode() {
  return document.querySelector("input[name=mode]:checked").value;
}

function addRow(table, cells) {
  const row = table.insertRow();
  for (const text of cells) row.insertCell().textContent = text;
}

async function run() {
  const sample = manifest[document.getElementById("sample").value];
  const mode = currentMode();
  const text = await (await fetch(SAMPLES_URL + sample.file)).text();
  const result = await predict(parseCSV(text), mode);
  const expected = sample.expected[mode];

  document.getElementById("info").textContent =
    `${sample.note}  Labels: ${sample.labels.join(", ")}.  Cardiologist report: ${sample.report}`;

  const table = document.getElementById("results");
  table.innerHTML = "";
  addRow(table, ["", "Python (expected)", "Browser", "Difference"]);
  addRow(table, ["Decision", expected.ok ? "read" : "abstain", result.ok ? "read" : "abstain", ""]);
  addRow(table, ["Noise (mV)", expected.noise_mv.toFixed(3), result.noise_mv.toFixed(3), ""]);
  if (!result.ok || !expected.ok) {
    addRow(table, ["Reason", expected.reason, result.reason, ""]);
  }
  let maxDiff = 0;
  if (result.ok && expected.ok) {
    for (const c of CLASSES) {
      const diff = Math.abs(result.probabilities[c] - expected.probabilities[c]);
      maxDiff = Math.max(maxDiff, diff);
      addRow(table, [`${c} (${CLASS_NAMES[c]})`, expected.probabilities[c].toFixed(4),
                     result.probabilities[c].toFixed(4), diff.toExponential(1)]);
    }
  }
  const sameDecision = result.ok === expected.ok;
  document.getElementById("parity").textContent = sameDecision
    ? `Parity: same decision, largest probability difference ${maxDiff.toExponential(1)}`
    : "Parity: DIFFERENT DECISION - something does not match Python!";
}

async function main() {
  session = await ort.InferenceSession.create("model/ecg_int8.onnx");
  manifest = await (await fetch(SAMPLES_URL + "manifest.json")).json();

  const select = document.getElementById("sample");
  manifest.forEach((s, i) => select.add(new Option(`ECG ${s.ecg_id} - ${s.labels.join(", ")}`, i)));
  select.onchange = run;
  document.querySelectorAll("input[name=mode]").forEach(radio => (radio.onchange = run));

  const version = ort.env.versions ? ort.env.versions.web : "";
  document.getElementById("status").textContent = `Model loaded. ONNX Runtime Web ${version}`;
  await run();
}

main().catch(error => {
  document.getElementById("status").textContent = "Error: " + error.message;
  console.error(error);
});