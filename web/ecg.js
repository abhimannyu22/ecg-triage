// ecg.js - preprocessing and signal-quality checks for the browser.
// A line-for-line copy of src/ecg_triage/preprocess.py and quality.py.
// If you change one, change the other: the parity test (Step 28) checks they agree.

const LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];
const CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"];
const CLASS_NAMES = {
  NORM: "Normal ECG",
  MI: "Myocardial infarction",
  STTC: "ST/T change",
  CD: "Conduction disturbance",
  HYP: "Hypertrophy",
};
const N_SAMPLES = 1000;                                   // 10 seconds at 100 Hz

const FIXED_SCALE_MV = 0.224;                             // same as preprocess.py
const SATURATION_MV = 10.0;                               // same as quality.py
const FLAT_MV = 0.01;
const NOISE_LIMIT_MV = { "12-lead": 0.15, "lead-I": 0.075 };

// ---------- small maths helpers (numpy does these for us in Python) ----------

function mean(values) {
  let sum = 0;
  for (const v of values) sum += v;
  return sum / values.length;
}

function std(values) {                                    // population std, like np.std
  const m = mean(values);
  let sum = 0;
  for (const v of values) sum += (v - m) ** 2;
  return Math.sqrt(sum / values.length);
}

function median(values) {                                 // like np.median
  const sorted = Float64Array.from(values).sort();
  const n = sorted.length;
  const half = Math.floor(n / 2);
  return n % 2 === 1 ? sorted[half] : (sorted[half - 1] + sorted[half]) / 2;
}

// ---------- reading a CSV file ----------

// Returns 12 Float32Arrays (one per lead), each 1000 values long, in millivolts.
function parseCSV(text) {
  let rows = text.trim().split(/\r?\n/).filter(line => line.trim() !== "")
    .map(line => line.split(",").map(cell => cell.trim()));
  if (rows.length > 0 && Number.isNaN(parseFloat(rows[0][0]))) {
    rows = rows.slice(1);                                 // skip the header row
  }
  if (rows.length !== N_SAMPLES || rows.some(row => row.length !== 12)) {
    throw new Error(`Expected 1000 rows x 12 columns (leads I..V6), got ${rows.length} rows.`);
  }
  const signal = LEAD_NAMES.map(() => new Float32Array(N_SAMPLES));
  rows.forEach((row, t) => row.forEach((cell, lead) => {
    const value = Number(cell);
    if (!Number.isFinite(value)) throw new Error(`Not a number at row ${t + 1}: "${cell}"`);
    signal[lead][t] = value;
  }));
  return signal;
}

// ---------- quality.py: noise_level and check_quality ----------

function noiseLevel(lead) {
  const diffs = new Float64Array(lead.length - 1);
  for (let t = 0; t < diffs.length; t++) diffs[t] = lead[t + 1] - lead[t];
  const centre = median(diffs);
  const deviations = diffs.map(d => Math.abs(d - centre));
  return median(deviations) / 0.6745 / Math.SQRT2;
}

// Returns { result, signal }: result = {ok, reason, noise_mv, missing_leads},
// signal = the ECG to give the model (unused or disconnected leads set to 0).
function checkQuality(input, mode) {
  const signal = input.map(lead => Float32Array.from(lead));   // work on a copy
  let leads;
  if (mode === "lead-I") {
    for (let l = 1; l < 12; l++) signal[l].fill(0);
    leads = [0];
  } else {
    leads = [...Array(12).keys()];                       // [0, 1, ..., 11]
  }
  const result = { ok: true, reason: "", noise_mv: 0, missing_leads: [] };

  // Check 1: saturated or not an ECG
  let maxAbs = 0;
  for (const l of leads) for (const v of signal[l]) maxAbs = Math.max(maxAbs, Math.abs(v));
  if (maxAbs > SATURATION_MV) {
    result.ok = false;
    result.reason = `Signal out of range (over ${SATURATION_MV.toFixed(0)} mV): saturated or not an ECG.`;
    return { result, signal };
  }

  // Check 2: flat leads
  const flat = leads.map(l => std(signal[l]) < FLAT_MV);
  if (flat[0]) {
    result.ok = false;
    result.reason = "Lead I is flat: the electrode is probably disconnected.";
    return { result, signal };
  }
  leads.forEach((l, i) => {
    if (flat[i]) {
      signal[l].fill(0);
      result.missing_leads.push(LEAD_NAMES[l]);
    }
  });

  // Check 3: too noisy
  const good = leads.filter((l, i) => !flat[i]);
  const noise = median(good.map(l => noiseLevel(signal[l])));
  result.noise_mv = Math.round(noise * 1000) / 1000;
  const limit = NOISE_LIMIT_MV[mode];
  if (noise > limit) {
    result.ok = false;
    result.reason = `Too noisy: estimated noise ${noise.toFixed(2)} mV is above the ${limit} mV limit for ${mode} mode.`;
  }
  return { result, signal };
}

// ---------- preprocess.py: normalize_fixed, laid out as the model expects ----------

// Model input shape is (1, 12, 1000): lead 0's 1000 values, then lead 1's, and so on.
function toModelInput(signal) {
  const data = new Float32Array(12 * N_SAMPLES);
  signal.forEach((lead, l) => {
    const m = mean(lead);                                 // remove the baseline offset
    for (let t = 0; t < N_SAMPLES; t++) {
      data[l * N_SAMPLES + t] = (lead[t] - m) / FIXED_SCALE_MV;
    }
  });
  return data;
}