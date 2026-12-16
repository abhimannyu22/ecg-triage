// app.js - the ECG Triage page: loads the model, draws the monitor, runs predictions, animates results.
// Uses ecg.js (the JavaScript copy of the Python preprocessing and quality checks) and Motion for animation.
//
// Interaction thesis: the page moves like a monitor. A new ECG sweeps onto the grid in 1.6 s with a
// glowing write-head; everything else only answers the hand (bars on a 0.4 s spring with no bounce,
// the lead switch in 0.3 s, the trace redrawn live while the noise slider moves, a refusal cross-faded
// in 0.2 s). Nothing loops. With reduced motion, everything appears at once.

const SAMPLES_URL = "../samples/";
const MODE_TEXT = { "12-lead": "all 12 leads", "lead-I": "Lead I only" };
const MODE_HINT = {
  "12-lead": "A hospital ECG: twelve views of the heart.",
  "lead-I": "A handheld device: one view, Lead I.",
};
const OTHER_MODE = { "12-lead": "lead-I", "lead-I": "12-lead" };
const NOISE_MAX = 0.5;
const SWEEP_SECONDS = 1.6;

const ANIMATE = document.documentElement.classList.contains("animate");
const SPRING = { type: "spring", visualDuration: 0.4, bounce: 0 };
const SWITCH_SPRING = { type: "spring", visualDuration: 0.3, bounce: 0 };

const ICON_WARNING = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 2 21h20L12 3Z"/><path d="M12 10v5M12 18v.01"/></svg>';
const ICON_READ = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M2 12h4l2-5 4 10 3-8 2 3h5"/></svg>';
const ICON_LABEL = '<svg class="icon icon--inline" viewBox="0 0 24 24" role="img" aria-label="cardiologist’s label"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>';

let session = null;
let manifest = [];
let current = null;          // the ECG on screen: { signal, labels, expected, title, info, seed }
let noisePattern = null;     // a fixed random pattern per ECG; the slider sets its strength
let lastDrawn = null;
let sweepAnimation = null;
let lastOk = null;
let busy = false;
let pending = false;
let pendingSweep = false;

const $ = id => document.getElementById(id);
const rootStyle = () => getComputedStyle(document.documentElement);
const token = name => rootStyle().getPropertyValue(name).trim();

// ---------- noise ----------

// Seeded random numbers: the same ECG always gets the same noise pattern.
function mulberry32(seed) {
  return function () {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// 12 leads x 1000 values of bell-curve noise with standard deviation 1 (Box-Muller).
function makeNoise(seed) {
  const rand = mulberry32(seed);
  return LEAD_NAMES.map(() => {
    const lead = new Float32Array(N_SAMPLES);
    for (let t = 0; t < N_SAMPLES; t++) {
      const u = 1 - rand();
      const v = rand();
      lead[t] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    }
    return lead;
  });
}

function withNoise(signal, level) {
  if (level === 0) return signal;
  return signal.map((lead, l) => lead.map((value, t) => value + level * noisePattern[l][t]));
}

// ---------- model ----------

async function predict(signal, mode) {
  const { result, signal: used } = checkQuality(signal, mode);
  result.mode = mode;
  result.probabilities = null;
  if (!result.ok) return result;                          // abstain: the model does not run
  const tensor = new ort.Tensor("float32", toModelInput(used), [1, 12, N_SAMPLES]);
  const output = await session.run({ ecg: tensor });
  const probs = output.probabilities.data;
  result.probabilities = Object.fromEntries(CLASSES.map((c, i) => [c, probs[i]]));
  return result;
}

// ---------- the monitor ----------

function monitorLayout(width) {
  const cols = width < 560 ? 1 : 2;                       // 2 columns of 6 leads; 1 column on phones
  const rows = 12 / cols;
  const gap = 24;
  const labelW = 34;
  const colW = (width - gap * (cols - 1)) / cols;
  const traceW = colW - labelW;
  const pxPerSec = traceW / 10;                           // 10 seconds across each trace
  const box = pxPerSec * 0.2;                             // one large square: 0.2 s ...
  const pxPerMv = box / 0.5;                              // ... and 0.5 mV (25 mm/s, 10 mm/mV)
  const rowH = Math.max(box * 8, cols === 1 ? 56 : 0);    // 4 mV per lead, never too short to read
  return {
    width, cols, rows, gap, labelW, colW, traceW, pxPerSec, box, pxPerMv, rowH,
    height: rowH * rows,
    traceX: l => Math.floor(l / rows) * (colW + gap) + labelW,
    traceY: l => (l % rows) * rowH,
  };
}

function makeLayer(canvas, ratio) {
  const layer = document.createElement("canvas");
  layer.width = canvas.width;
  layer.height = canvas.height;
  const ctx = layer.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { canvas: layer, ctx };
}

function gridLines(ctx, x0, y0, w, h, step) {
  ctx.beginPath();
  for (let x = x0; x <= x0 + w + 0.1; x += step) {
    ctx.moveTo(Math.round(x) + 0.5, y0);
    ctx.lineTo(Math.round(x) + 0.5, y0 + h);
  }
  for (let y = y0; y <= y0 + h + 0.1; y += step) {
    ctx.moveTo(x0, Math.round(y) + 0.5);
    ctx.lineTo(x0 + w, Math.round(y) + 0.5);
  }
  ctx.stroke();
}

function drawPaper(ctx, L, mode, colors) {
  ctx.fillStyle = colors.monitor;
  ctx.fillRect(0, 0, L.width, L.height);
  ctx.font = `500 13px Geist, system-ui, sans-serif`;
  ctx.textBaseline = "middle";
  for (let l = 0; l < 12; l++) {
    const x0 = L.traceX(l);
    const y0 = L.traceY(l);
    if (L.box / 5 >= 3) {                                 // small squares only where they can be seen
      ctx.strokeStyle = colors.gridMinor;
      ctx.lineWidth = 1;
      gridLines(ctx, x0, y0, L.traceW, L.rowH, L.box / 5);
    }
    ctx.strokeStyle = colors.gridMajor;
    ctx.lineWidth = 1;
    gridLines(ctx, x0, y0, L.traceW, L.rowH, L.box);
    const used = mode === "12-lead" || l === 0;
    ctx.fillStyle = used ? colors.ink : colors.muted;
    ctx.fillText(LEAD_NAMES[l], x0 - L.labelW, y0 + L.rowH / 2);
  }
}

function drawTraces(ctx, L, signal, mode, colors) {
  for (let l = 0; l < 12; l++) {
    const x0 = L.traceX(l);
    const y0 = L.traceY(l);
    const used = mode === "12-lead" || l === 0;
    const centre = mean(signal[l]);
    ctx.save();
    ctx.beginPath();
    ctx.rect(x0, y0, L.traceW, L.rowH);
    ctx.clip();
    ctx.globalAlpha = used ? 1 : 0.16;
    ctx.strokeStyle = colors.trace;
    ctx.lineWidth = 1.4;
    ctx.lineJoin = "round";
    if (used) {                                           // a monitor's phosphor: the only glow on the page
      ctx.shadowColor = colors.glow;
      ctx.shadowBlur = 6;
    }
    ctx.beginPath();
    for (let t = 0; t < N_SAMPLES; t++) {
      const x = x0 + (t / 100) * L.pxPerSec;
      const y = y0 + L.rowH / 2 - (signal[l][t] - centre) * L.pxPerMv;
      if (t === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
    if (!used && L.rowH >= 40) {
      ctx.fillStyle = colors.muted;
      ctx.font = `400 12px Geist, system-ui, sans-serif`;
      ctx.textBaseline = "top";
      ctx.fillText("not recorded by a handheld device", x0 + 8, y0 + 6);
      ctx.textBaseline = "middle";
    }
  }
}

function drawWriteHead(ctx, L, signal, centres, mode, fraction, ratio, colors) {
  const t = Math.min(N_SAMPLES - 1, Math.floor(fraction * N_SAMPLES));
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.fillStyle = colors.trace;
  ctx.shadowColor = colors.trace;
  ctx.shadowBlur = 14;
  for (let l = 0; l < 12; l++) {
    if (mode === "lead-I" && l !== 0) continue;
    const x = L.traceX(l) + (t / 100) * L.pxPerSec;
    const y = L.traceY(l) + L.rowH / 2 - (signal[l][t] - centres[l]) * L.pxPerMv;
    if (y < L.traceY(l) || y > L.traceY(l) + L.rowH) continue;
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.shadowBlur = 0;
}

function renderMonitor(signal, mode, sweep) {
  const canvas = $("ecg");
  const L = monitorLayout(canvas.clientWidth);
  const ratio = window.devicePixelRatio || 1;
  const colors = {
    monitor: token("--color-monitor"), gridMajor: token("--color-grid-major"), gridMinor: token("--color-grid-minor"),
    trace: token("--color-trace"), glow: token("--color-trace-glow"), ink: token("--color-ink"), muted: token("--color-muted"),
  };
  canvas.style.height = `${L.height}px`;
  canvas.width = Math.round(L.width * ratio);
  canvas.height = Math.round(L.height * ratio);

  const paper = makeLayer(canvas, ratio);
  drawPaper(paper.ctx, L, mode, colors);
  const full = makeLayer(canvas, ratio);
  full.ctx.drawImage(paper.canvas, 0, 0, L.width, L.height);
  drawTraces(full.ctx, L, signal, mode, colors);

  const ctx = canvas.getContext("2d");
  const show = layer => { ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(layer, 0, 0); };
  if (sweepAnimation) { sweepAnimation.stop(); sweepAnimation = null; }
  lastDrawn = [signal, mode];
  canvas.setAttribute("aria-label", `ECG waveform, ${MODE_TEXT[mode]} used by the model.`);

  if (!sweep || !ANIMATE) { show(full.canvas); return; }

  // The sweep: reveal the traced layer left to right, with a write-head at the front
  const centres = signal.map(lead => mean(lead));
  sweepAnimation = Motion.animate(0, 1, {
    duration: SWEEP_SECONDS,
    ease: "linear",
    onUpdate: fraction => {
      show(paper.canvas);
      const revealW = fraction * L.traceW * ratio;
      if (revealW >= 1) {
        for (let c = 0; c < L.cols; c++) {
          const x = Math.round((c * (L.colW + L.gap) + L.labelW) * ratio);
          ctx.drawImage(full.canvas, x, 0, revealW, canvas.height, x, 0, revealW, canvas.height);
        }
      }
      if (fraction < 1) drawWriteHead(ctx, L, signal, centres, mode, fraction, ratio, colors);
      else show(full.canvas);
    },
  });
}

// ---------- controls ----------

function moveModePill(instant) {
  const label = document.querySelector("input[name=mode]:checked + label");
  const pill = $("seg-pill");
  const x = label.offsetLeft - pill.offsetLeft;
  if (!ANIMATE || instant) {
    if (ANIMATE) Motion.animate(pill, { x }, { duration: 0 });
    else pill.style.transform = `translateX(${x}px)`;
  } else {
    Motion.animate(pill, { x }, SWITCH_SPRING);
  }
  pill.parentElement.classList.add("ready");
}

function updateControls(mode, level) {
  $("mode-hint").textContent = MODE_HINT[mode];
  $("noise-value").textContent = `${level.toFixed(2)} mV`;
  $("noise").style.setProperty("--fill", `${(level / NOISE_MAX) * 100}%`);
  $("limit-lead-I").classList.toggle("active", mode === "lead-I");
  $("limit-12-lead").classList.toggle("active", mode === "12-lead");
}

// ---------- results ----------

function buildBars() {
  for (const c of CLASSES) {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.dataset.cls = c;
    row.innerHTML = '<span class="bar-name"></span>' +
      '<span class="bar-track"><span class="bar-fill"></span><span class="bar-other"></span></span>' +
      '<span class="bar-value"></span>';
    $("bars").append(row);
    if (ANIMATE) {
      Motion.animate(row.querySelector(".bar-fill"), { scaleX: 0 }, { duration: 0 });
      Motion.animate(row.querySelector(".bar-other"), { x: 0 }, { duration: 0 });
    }
  }
}

function setDecision(html, text, abstain) {
  const decision = $("decision");
  decision.className = abstain ? "decision abstain" : "decision";
  decision.innerHTML = html;
  const span = document.createElement("span");
  span.textContent = text;
  decision.append(span);
}

function renderResult(result, other, labels) {
  let text;
  if (result.ok) {
    text = `Read with ${MODE_TEXT[result.mode]}. Estimated noise ${result.noise_mv.toFixed(3)} mV, ` +
      `within the ${NOISE_LIMIT_MV[result.mode]} mV limit.`;
  } else {
    text = `Not read. ${result.reason} The model does not guess on a recording like this.`;
  }
  if (result.missing_leads.length > 0) text += ` Leads treated as missing: ${result.missing_leads.join(", ")}.`;
  setDecision(result.ok ? ICON_READ : ICON_WARNING, text, !result.ok);
  if (ANIMATE && lastOk !== null && lastOk !== result.ok) {
    Motion.animate($("decision"), { opacity: [0, 1] }, { duration: 0.2, ease: "easeOut" });
  }
  lastOk = result.ok;

  for (const row of $("bars").children) {
    const c = row.dataset.cls;
    const p = result.ok ? result.probabilities[c] : null;
    const q = result.ok && other.ok ? other.probabilities[c] : null;
    const fill = row.querySelector(".bar-fill");
    const tick = row.querySelector(".bar-other");
    const trackW = row.querySelector(".bar-track").clientWidth;
    const name = row.querySelector(".bar-name");

    row.classList.toggle("off", p === null);
    name.textContent = CLASS_NAMES[c];
    if (labels.includes(c)) name.insertAdjacentHTML("beforeend", ICON_LABEL);
    row.querySelector(".bar-value").textContent = p === null ? "–" : p.toFixed(2);
    tick.hidden = q === null;

    if (ANIMATE) {
      Motion.animate(fill, { scaleX: p ?? 0 }, SPRING);
      if (q !== null) Motion.animate(tick, { x: q * trackW }, SPRING);
    } else {
      fill.style.transform = `scaleX(${p ?? 0})`;
      tick.style.transform = `translateX(${(q ?? 0) * trackW}px)`;
    }
    row.title = p === null ? `${CLASS_NAMES[c]}: not read`
      : `${CLASS_NAMES[c]}: ${p.toFixed(3)} with ${MODE_TEXT[result.mode]}` +
        (q === null ? "" : `, ${q.toFixed(3)} with ${MODE_TEXT[other.mode]}`);
  }
}

function renderParity(result, level) {
  const expected = current.expected ? current.expected[result.mode] : null;
  if (!expected || level !== 0) {
    $("parity").textContent = "This check runs on the bundled sample ECGs with no added noise.";
    return;
  }
  let maxDiff = 0;
  if (result.ok && expected.ok) {
    for (const c of CLASSES) {
      maxDiff = Math.max(maxDiff, Math.abs(result.probabilities[c] - expected.probabilities[c]));
    }
  }
  $("parity").textContent = result.ok === expected.ok
    ? `Matches Python: same decision, largest probability difference ${maxDiff.toExponential(1)}.`
    : "Does not match Python: the decision is different.";
}

function showStatus(message) {
  $("status").textContent = message;
  $("status").hidden = message === "";
}

// ---------- main loop ----------

function currentMode() {
  return document.querySelector("input[name=mode]:checked").value;
}

async function run(sweep = false) {
  if (!current) return;
  if (busy) {                                             // the slider moves faster than we draw: catch up once
    pending = true;
    pendingSweep = pendingSweep || sweep;
    return;
  }
  busy = true;
  try {
    const mode = currentMode();
    const level = Number($("noise").value);
    updateControls(mode, level);
    const signal = withNoise(current.signal, level);
    const result = await predict(signal, mode);
    const other = await predict(signal, OTHER_MODE[mode]);
    $("trace-title").textContent = current.title;
    $("info").textContent = current.info;
    renderMonitor(signal, mode, sweep);
    renderResult(result, other, current.labels);
    renderParity(result, level);
  } catch (error) {
    showStatus("The reader stopped: " + error.message);
    console.error(error);
  } finally {
    busy = false;
    if (pending) {
      const sweepAgain = pendingSweep;
      pending = false;
      pendingSweep = false;
      run(sweepAgain);
    }
  }
}

async function loadSample(index) {
  const s = manifest[index];
  const text = await (await fetch(SAMPLES_URL + s.file)).text();
  const labelText = s.labels.map(c => CLASS_NAMES[c]).join(", ") || "none";
  current = {
    signal: parseCSV(text),
    labels: s.labels,
    expected: s.expected,
    title: `Record ${s.ecg_id}, labelled ${labelText}`,
    info: `${s.note} Patient aged ${s.age}, ${s.sex === "M" ? "male" : "female"}. ` +
          `The cardiologist’s report, often in German: “${s.report}”`,
  };
  $("sample").value = String(index);
  noisePattern = makeNoise(s.ecg_id);
  showStatus("");
  await run(true);
}

async function loadFile(file) {
  try {
    const signal = parseCSV(await file.text());
    current = {
      signal,
      labels: [],
      expected: null,
      title: `Your file, ${file.name}`,
      info: "Your own recording. It is read on this computer and never uploaded. " +
            "No label is known, and results on recordings from other devices are not validated.",
    };
    $("sample").selectedIndex = -1;
    noisePattern = makeNoise(1);
    showStatus("");
    await run(true);
  } catch (error) {
    showStatus(`${file.name} could not be read. ${error.message}`);
  }
}

async function loadMoment(button) {
  const index = manifest.findIndex(s => s.ecg_id === Number(button.dataset.ecg));
  if (index < 0) return;
  document.querySelector(`input[name=mode][value="${button.dataset.mode}"]`).checked = true;
  moveModePill(false);
  $("noise").value = "0";
  $("reader").scrollIntoView({ behavior: ANIMATE ? "smooth" : "auto", block: "start" });
  await loadSample(index);
}

// The bar hides while reading down the page and returns on the way up; the banner above it scrolls normally.
function watchBar() {
  const bar = $("bar");
  let lastY = window.scrollY;
  let ticking = false;
  window.addEventListener("scroll", () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => {
      const y = window.scrollY;
      bar.classList.toggle("is-hidden", y > lastY && y > 240);
      lastY = y;
      ticking = false;
    });
  }, { passive: true });
  bar.addEventListener("focusin", () => bar.classList.remove("is-hidden"));
}

async function main() {
  watchBar();
  buildBars();
  session = await ort.InferenceSession.create("model/ecg_int8.onnx");
  manifest = await (await fetch(SAMPLES_URL + "manifest.json")).json();

  manifest.forEach((s, i) => {
    const tag = s.note.startsWith("Known failure") ? ", a known failure"
      : s.note.startsWith("Real recording") ? ", a noise burst" : "";
    $("sample").add(new Option(`Record ${s.ecg_id}: ${s.labels.join(" and ")}${tag}`, String(i)));
  });
  $("sample").onchange = () => loadSample(Number($("sample").value));
  document.querySelectorAll("input[name=mode]").forEach(radio => {
    radio.onchange = () => { moveModePill(false); run(); };
  });
  $("noise").oninput = () => run();
  $("upload").onchange = () => { if ($("upload").files[0]) loadFile($("upload").files[0]); };
  document.querySelectorAll("[data-ecg]").forEach(button => {
    button.addEventListener("click", () => loadMoment(button));
  });
  const redraw = () => {
    moveModePill(true);
    if (lastDrawn) renderMonitor(lastDrawn[0], lastDrawn[1], false);
  };
  window.addEventListener("resize", redraw);
  document.fonts.ready.then(redraw);

  const version = ort.env.versions ? ort.env.versions.web : "";
  $("engine").textContent = `Runs in your browser with ONNX Runtime Web ${version}. No recording leaves this page.`;
  $("controls").disabled = false;
  moveModePill(true);
  await loadSample(0);
}

main().catch(error => {
  showStatus("The reader could not start. " + error.message);
  console.error(error);
});
