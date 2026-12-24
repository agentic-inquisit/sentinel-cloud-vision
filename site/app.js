(function () {
  "use strict";
  const { nms, IngestSim } = window.SentinelLib, DET = window.SENTINEL_DETECTOR, FT = window.SENTINEL_FINETUNE;
  const $ = id => document.getElementById(id), NS = "http://www.w3.org/2000/svg";
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const BLUE = css("--s1"), ACCENT = css("--s2"), RED = css("--crit"), GRAY = "#b7c8cc";
  const pct = v => Math.round(v * 100) + "%";
  const time = s => (s < 1 ? Math.round(s * 1000) + " ms" : s.toFixed(1) + " s");
  function el(tag, attrs, text, parent) {
    const e = document.createElement(tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.append(e);
    return e;
  }
  function svg(tag, attrs, parent, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    parent.append(e);
    return e;
  }
  function seg(host, items, current, onPick) {
    host.replaceChildren();
    items.forEach(([key, label]) => {
      const b = el("button", { type: "button", "aria-pressed": key === current }, label, host);
      b.onclick = () => { [...host.children].forEach(c => c.setAttribute("aria-pressed", c === b)); onPick(key); };
    });
  }
  const tip = $("tip");
  function showTip(x, y, text) {
    tip.textContent = text; tip.style.display = "block";
    tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - tip.offsetWidth - 8)) + "px";
    tip.style.top = Math.max(8, y - tip.offsetHeight - 10) + "px";
  }
  const hideTip = () => { tip.style.display = "none"; };

  /* ---------- pipeline ---------- */
  const NODES = [
    ["○ Planned", "Camera", "RTSP on the site network", "Video stays on the local network. The camera is never exposed to the internet."],
    ["○ Planned", "Edge agent", "Samples and filters", "A small computer on site will pick a few frames per second, drop those without motion and send the rest over an encrypted gRPC stream."],
    ["● Built", "Ingest", "Checks and limits", "Checks the device token and the image, keeps only the newest waiting frame per camera, and sets the routing headers itself. Runs locally; meant for Cloud Run."],
    ["○ Planned", "Gateway", "Picks the model version", "Will send each request to a detector version based on the headers that ingest sets, so a new model can be tried on some of the traffic."],
    ["● Built", "Detectors", "v1 and v2", "v1 is Faster R-CNN and v2 is YOLOv8n. Both have been tested through ingest on a CPU. They are meant for a GPU pool on GKE, which hasn't been deployed."],
    ["○ Planned", "Vision-language model", "Summarizes incidents", "Will describe selected frames in plain language and build an incident timeline for each camera. It gets frames through a queue, so a slow description never holds up detection."]];
  NODES.forEach((n, i) => {
    const b = el("button", { type: "button", class: "card node", "aria-pressed": "false" }, null, $("flow"));
    el("small", {}, n[0], b); el("strong", {}, n[1], b); el("small", {}, n[2], b);
    b.onclick = () => { [...$("flow").children].forEach(c => c.setAttribute("aria-pressed", c === b)); $("flowNote").textContent = n[3]; };
    if (i === 2) b.click();
  });

  /* ---------- simulation ---------- */
  const SPEEDS = [[2.19, "2.19 s"], [0.1, "100 ms"], [0.025, "25 ms"]], WINDOW = 30;
  let sim, inferS = 0.1, playing = !matchMedia("(prefers-reduced-motion:reduce)").matches, visible = false, last = 0, painted = 0;
  const val = id => +$(id).value;
  function restart() {
    sim = new IngestSim({ cameras: val("iC"), cameraFps: val("iF"), maxFps: val("iM"), pods: val("iP"), inferS });
    $("oC").textContent = val("iC"); $("oF").textContent = val("iF"); $("oM").textContent = val("iM") + " fps"; $("oP").textContent = val("iP");
    sim.advance(WINDOW);           // start from a settled state
    simStats(); drawSim();
  }
  seg($("infer"), SPEEDS, inferS, v => { inferS = v; restart(); });
  ["iC", "iF", "iM", "iP"].forEach(id => $(id).addEventListener("input", restart));
  function setPlay(on) { playing = on; $("play").textContent = on ? "Pause" : "Play"; }
  $("play").onclick = () => setPlay(!playing);
  $("reset").onclick = restart;
  setPlay(playing);

  let simBins = [];
  function simStats() {
    const from = sim.t - WINDOW;
    sim.log = sim.log.filter(e => e.t >= from - 1);
    const recent = sim.log.filter(e => e.t >= from), count = k => recent.filter(e => e.kind === k).length;
    const lat = recent.filter(e => e.kind === "detected").map(e => e.latency).sort((a, b) => a - b);
    const p = sim.p, timeouts = count("timeout"), wanted = p.cameras * Math.min(p.cameraFps, p.maxFps), capacity = p.pods / p.inferS;
    $("sD").textContent = (lat.length / WINDOW).toFixed(1);
    $("sL").textContent = lat.length ? time(lat[lat.length >> 1]) : "none";
    $("sS").textContent = recent.length ? pct(count("skipped") / recent.length) : "0%";
    $("sB").textContent = pct(Math.min(1, sim.busyShare()));
    const cap = capacity < 10 ? capacity.toFixed(1) : Math.round(capacity);
    const need = Math.ceil(wanted * p.inferS - 1e-9);
    $("simNote").textContent = wanted <= capacity + 1e-9
      ? `The detector keeps up: ${wanted} frames per second needed, ${cap} possible. Skipped frames come only from the rate limit.`
      : `The detector can't keep up: ${wanted} frames per second needed, ${cap} possible. ` +
        (timeouts ? "Some requests wait past the 5-second deadline and fail. " : "Ingest skips older frames, so the delay stays limited. ") +
        `Keeping up would take ${need} pods at this speed.`;
    const start = Math.floor(sim.t) - WINDOW;
    simBins = Array.from({ length: WINDOW }, (_, i) => ({ s: i - WINDOW, detected: 0, skipped: 0, timeout: 0 }));
    recent.forEach(e => { const b = simBins[Math.floor(e.t) - start]; if (b) b[e.kind]++; });
    drawBins();
  }
  function drawBins() {
    const s = $("simChart"), W = s.clientWidth || 600, H = 130, L = 34, B = 20, h = H - B - 8;
    s.replaceChildren(); s.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const top = Math.max(4, sim.p.cameras * sim.p.cameraFps * 1.1), y = v => 8 + h * (1 - v / top), bw = (W - L) / WINDOW;
    const step = [1, 2, 5, 10, 20, 50, 100, 200, 500].find(k => top / k <= 3.5);
    for (let v = 0; v <= top; v += step) {
      svg("line", { x1: L, x2: W, y1: y(v), y2: y(v), stroke: v ? "#dbe8ea" : "#9fb9bd" }, s);
      svg("text", { x: L - 7, y: y(v) + 4, "text-anchor": "end" }, s, v);
    }
    simBins.forEach((b, i) => {
      let acc = 0;
      [["detected", BLUE], ["timeout", RED], ["skipped", GRAY]].forEach(([k, c]) => {
        if (!b[k]) return;
        const height = y(acc) - y(acc + b[k]);
        svg("rect", { x: L + i * bw + 1, width: Math.max(1, bw - 2), y: y(acc + b[k]), height: Math.max(.8, height - (height > 4 ? 2 : 0)), fill: c }, s);
        acc += b[k];
      });
    });
    svg("text", { x: L, y: H - 4 }, s, "30 s ago"); svg("text", { x: W, y: H - 4, "text-anchor": "end" }, s, "now");
    s.onpointermove = e => {
      const b = simBins[Math.floor((e.clientX - s.getBoundingClientRect().left - L) / bw)];
      if (b) showTip(e.clientX, e.clientY, `${-b.s} s ago\nDetected ${b.detected}\nSkipped ${b.skipped}\nTimed out ${b.timeout}`); else hideTip();
    };
    s.onpointerleave = hideTip;
  }
  function drawSim() {
    const c = $("simCanvas"), W = c.clientWidth, H = 210, dpr = devicePixelRatio || 1;
    if (c.width !== Math.round(W * dpr)) { c.width = Math.round(W * dpr); c.height = H * dpr; c.style.height = H + "px"; }
    const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    g.font = "13px system-ui,sans-serif"; g.fillStyle = "#48636b";
    const xs = [W * .1, W * .47, W * .87], n = sim.p.cameras, m = sim.p.pods;
    const yy = (i, k) => 44 + (H - 58) * (i + .5) / k;
    g.textAlign = "center"; ["Cameras", "Ingest: newest frame", "Detector pods"].forEach((t, i) => g.fillText(t, Math.min(Math.max(xs[i], 40), W - 48), 18));
    const box = (x, y, w, h, fill, line) => { g.beginPath(); g.roundRect(x - w / 2, y - h / 2, w, h, 5); g.fillStyle = fill; g.fill(); g.strokeStyle = line; g.stroke(); };
    const dot = (x, y, r, fill) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = fill; g.fill(); };
    const size = Math.min(20, (H - 58) / Math.max(n, m) - 3);
    g.strokeStyle = "#dbe8ea";
    sim.streams.forEach((s, i) => { g.beginPath(); g.moveTo(xs[0], yy(i, n)); g.lineTo(xs[1], yy(i, n)); g.stroke(); });
    const travel = Math.min(.45, 3 / sim.p.cameraFps);
    sim.streams.forEach((s, i) => {
      const y = yy(i, n), job = s.job;
      if (job && job.live) {
        const k = sim.pods.indexOf(job.pod);
        g.strokeStyle = job.started === null ? "#d3e2e4" : BLUE;
        g.beginPath(); g.moveTo(xs[1], y); g.lineTo(xs[2], yy(k, m)); g.stroke();
      }
      const next = sim.events.find(e => e.kind === "frame" && e.ref === s);     // frames due soon are drawn on their way in
      for (let t = next.t; t < sim.t + travel; t += 1 / sim.p.cameraFps) dot(xs[1] - (xs[1] - xs[0]) * (t - sim.t) / travel, y, 3.2, "#7b969c");
      box(xs[0], y, size * 1.4, size, "#fff", "#9fb9bd");
      box(xs[1], y, size * 1.4, size, s.pending ? "#b9e3df" : "#fff", s.pending ? BLUE : "#9fb9bd");
    });
    sim.pods.forEach((p, k) => {
      const y = yy(k, m), hgt = Math.min(26, size * 1.5), w = Math.min(74, W * .2);
      box(xs[2], y, w, hgt, "#fff", p.job ? BLUE : "#9fb9bd");
      if (p.job) { g.fillStyle = "#b9e3df"; g.beginPath(); g.roundRect(xs[2] - w / 2 + 2, y - hgt / 2 + 2, Math.max(0, (w - 4) * Math.min(1, (sim.t - p.job.started) / sim.p.inferS)), hgt - 4, 3); g.fill(); }
      if (hgt > 15) { g.fillStyle = "#0c2b33"; g.fillText(p.queue.length ? `${p.queue.length} waiting` : p.job ? "busy" : "idle", xs[2], y + 4.5); }
    });
  }
  function frame(now) {
    const dt = Math.min(.1, (now - last) / 1000); last = now;
    if (playing && visible) {
      sim.advance(sim.t + dt); drawSim();
      if (now - painted > 500) { painted = now; simStats(); }
    }
    requestAnimationFrame(frame);
  }
  new IntersectionObserver(e => { visible = e[e.length - 1].isIntersecting; }).observe($("simCanvas"));
  restart(); requestAnimationFrame(frame);

  /* ---------- detector ---------- */
  const px = { c2: 200, c3: 100, c4: 50, c5: 25, p2: 200, p3: 100, p4: 50, p5: 25, p6: 13 };
  const STAGES = {
    input: ["1 Input", "The photo", "It is normalised and enlarged from 500×500 to 800×800 before it enters the network.", []],
    backbone: ["2 Backbone", "Features, from fine to coarse", "", ["c2", "c3", "c4", "c5"]],
    fpn: ["3 FPN", "Meaning flows back to the detailed maps", "", ["p2", "p3", "p4", "p5", "p6"]],
    rpn: ["4 Proposals", "Where might an object be?", "The heatmap shows how object-like each location looks at this level. P2 and P3 look for small objects and find almost none here. Boxes are the best proposals from all levels.", ["o2", "o3", "o4", "o5", "o6"]],
    final: ["5 Final boxes", "Filter the candidates yourself", "Boxes must beat a minimum score. Among boxes with the same label that overlap too much, only the best one stays.", []] };
  let stage = "final", level = null;
  const boxes = $("boxes");
  const rect = (b, attrs) => svg("rect", Object.assign({ x: b[0], y: b[1], width: b[2] - b[0], height: b[3] - b[1], fill: "none", "vector-effect": "non-scaling-stroke" }, attrs), boxes);
  function pickStage(k) {
    stage = k; const s = STAGES[k];
    level = s[3].length ? s[3][{ backbone: 0, fpn: 1, rpn: 3 }[k]] : null;
    $("stTitle").textContent = s[1];
    $("stLevels").hidden = !level; $("stLevels").style.display = level ? "" : "none";
    seg($("stLevels"), s[3].map(l => [l, l.replace("o", "p").toUpperCase()]), level, l => { level = l; drawStage(); });
    $("cHeat").style.display = level ? "" : "none";
    $("cProp").style.display = k === "rpn" ? "" : "none";
    $("cNms").style.display = k === "final" ? "" : "none";
    drawStage();
  }
  function drawStage() {
    const heat = $("heat"); boxes.replaceChildren(); heat.hidden = !level;
    $("oH").textContent = val("iH") + "%"; $("oN").textContent = val("iN");
    if (level) { heat.src = `img/${level}.webp`; heat.style.opacity = val("iH") / 100; }
    let text = STAGES[stage][2];
    if (stage === "backbone") text = `${level.toUpperCase()} is a ${px[level]}×${px[level]} map. C2 responds to texture almost everywhere. Deeper maps are coarser and respond to larger patterns.`;
    if (stage === "fpn") text = `${level.toUpperCase()} is a ${px[level]}×${px[level]} map with 256 channels. The feature pyramid adds the deepest layer's meaning to the finer maps, so the response gathers on the leaves.`;
    $("stText").textContent = text;
    if (stage === "rpn") DET.proposals.slice(0, val("iN")).forEach(b => rect(b, { stroke: "#fff", "stroke-width": 1.2, "stroke-opacity": .8 }));
    if (stage === "final") drawFinal();
  }
  function drawFinal() {
    const t = val("iT"), o = val("iI"), pass = DET.candidates.filter(c => c[1] >= t), kept = nms(DET.candidates, t, o);
    $("oT").textContent = t.toFixed(2); $("oI").textContent = o.toFixed(2);
    pass.forEach(c => rect(c[2], { stroke: "#fff", "stroke-width": .7, "stroke-opacity": .35 }));
    const best = DET.candidates[0];
    $("nmsMsg").textContent = `${pass.length} of ${DET.candidates.length} candidates pass the score, ${kept.length} remain after the overlap filter. ` +
      (kept.length ? "The labels are wrong: this model learned 80 everyday objects, and a bean leaf isn't one of them."
        : `Correctly so: the best guess was “${best[0]}” at only ${pct(best[1])}. Sentinel's default minimum is 0.50.`);
    const list = $("kept"); list.replaceChildren();
    kept.forEach(c => {
      const r = rect(c[2], { stroke: "#fff", "stroke-width": 3.6, "stroke-opacity": .75 }), q = rect(c[2], { stroke: ACCENT, "stroke-width": 2 });
      const li = el("li", { tabindex: 0 }, null, list);
      el("span", {}, c[0], li); el("span", {}, null, li).append(el("div", { class: "bar", style: `width:${Math.max(2, c[1] * 100)}%` })); el("span", { class: "num" }, c[1].toFixed(2), li);
      const on = () => { boxes.append(r, q); q.setAttribute("fill", "rgba(184,50,122,.3)"); q.setAttribute("stroke-width", 3); }, off = () => { q.setAttribute("fill", "none"); q.setAttribute("stroke-width", 2); };
      li.onpointerenter = li.onfocus = on; li.onpointerleave = li.onblur = off;
    });
  }
  seg($("stages"), Object.keys(STAGES).map(k => [k, STAGES[k][0]]), stage, pickStage);
  ["iH", "iN", "iT", "iI"].forEach(id => $(id).addEventListener("input", drawStage));
  pickStage(stage);
  [["159,882", "anchors"], ["4,507", "best per level"], ["1,000", "proposals"], ["67", "scored above 0.05"], ["11", "after overlap filter"], ["0", "above 0.50"]].forEach(f => {
    const d = el("div", {}, null, $("funnel")); el("b", {}, f[0], d); d.append(f[1]); });

  /* ---------- compute ---------- */
  const PARTS = ["Backbone", "FPN", "Proposals (RPN)", "Box head"], COST = {
    photo: ["500×500 photo", "Compute per part, 500×500 photo", "GFLOP", [104.3, 72.5, 63.3, 28.7], "The box head costs the same for any image size, because it always looks at 1,000 proposals."],
    large: ["Largest input", "Compute per part, 1333×800 input", "GFLOP", [175.2, 121.8, 106.3, 28.7], "A larger image makes everything more expensive except the box head."],
    params: ["Parameters", "Parameters per part", "M", [23.45, 3.34, .59, 14.36], "Size and cost differ: the box head holds a third of the parameters but does about a tenth of the compute on the photo."] };
  PARTS.forEach(p => { const r = el("div", { class: "hb", tabindex: 0 }, null, $("costBars")); el("span", {}, p, r); el("div", {}, null, r).append(el("div", { class: "bar" })); el("span", { class: "num" }, null, r); });
  function cost(k) {
    const [, title, unit, v, note] = COST[k], max = Math.max(...v), sum = v.reduce((a, b) => a + b, 0);
    $("costTitle").textContent = `${title} (${unit === "M" ? "millions" : unit})`; $("costNote").textContent = note;
    [...$("costBars").children].forEach((r, i) => {
      r.querySelector(".bar").style.width = v[i] / max * 100 + "%"; r.lastChild.textContent = v[i];
      const show = e => { const b = r.getBoundingClientRect(); showTip(e.clientX || b.left + 120, e.clientY || b.top, `${PARTS[i]}\n${v[i]} ${unit}, ${pct(v[i] / sum)} of the total`); };
      r.onpointermove = r.onfocus = show; r.onpointerleave = r.onblur = hideTip;
    });
  }
  seg($("costSeg"), Object.keys(COST).map(k => [k, COST[k][0]]), "photo", cost); cost("photo");

  /* ---------- training curves ---------- */
  let metric = "loss", at = null;
  function curve() {
    const s = $("curve"), W = s.clientWidth || 480, H = 220, L = 40, R = 14, T = 20, B = 40, tr = FT["train_" + metric], va = FT["val_" + metric], n = tr.length;
    $("curveTitle").textContent = metric === "loss" ? "Loss by epoch (lower is better)" : "Accuracy by epoch";
    s.replaceChildren(); s.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const peak = Math.max(...tr, ...va), step = metric === "acc" ? .25 : peak > 2 ? 1 : .5, max = metric === "acc" ? 1 : Math.ceil(peak / step) * step;
    const x = i => L + (W - L - R) * i / (n - 1), y = v => T + (H - T - B) * (1 - v / max);
    for (let i = 0; i * step <= max; i++) { const v = i * step; svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: i ? "#dbe8ea" : "#9fb9bd" }, s); svg("text", { x: L - 7, y: y(v) + 4, "text-anchor": "end" }, s, metric === "acc" ? pct(v) : +v.toFixed(2)); }
    [1, 10, 20, 30].forEach(e => svg("text", { x: x(e - 1), y: H - 22, "text-anchor": "middle" }, s, e));
    svg("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, s, "Epoch");
    const b = FT.best_epoch;
    svg("line", { x1: x(b - 1), x2: x(b - 1), y1: T, y2: H - B, stroke: "#48636b", "stroke-width": 1.5, "stroke-dasharray": "6 4" }, s);
    svg("text", { x: x(b - 1) + (b > n / 2 ? -7 : 7), y: T - 6, "text-anchor": b > n / 2 ? "end" : "start" }, s, `Saved model: epoch ${b}`);
    [[tr, BLUE], [va, ACCENT]].forEach(([d, c]) => {
      svg("polyline", { points: d.map((v, i) => `${x(i)},${y(v)}`).join(" "), fill: "none", stroke: c, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, s);
      svg("circle", { cx: x(n - 1), cy: y(d[n - 1]), r: 4, fill: c, stroke: "#fff", "stroke-width": 2 }, s);
    });
    const hover = svg("g", {}, s), f = v => (metric === "acc" ? pct(v) : v.toFixed(3));
    const read = i => {
      at = Math.max(0, Math.min(n - 1, i)); hover.replaceChildren();
      svg("line", { x1: x(at), x2: x(at), y1: T, y2: H - B, stroke: "#7b969c" }, hover);
      [[tr, BLUE], [va, ACCENT]].forEach(([d, c]) => svg("circle", { cx: x(at), cy: y(d[at]), r: 4.5, fill: c, stroke: "#fff", "stroke-width": 2 }, hover));
      const r = s.getBoundingClientRect(); showTip(r.left + x(at), r.top + 60, `Epoch ${at + 1}\nTraining ${f(tr[at])}\nValidation ${f(va[at])}`);
    };
    s.onpointermove = e => read(Math.round((e.clientX - s.getBoundingClientRect().left - L) / (W - L - R) * (n - 1)));
    s.onpointerleave = s.onblur = () => { hover.replaceChildren(); hideTip(); };
    s.onkeydown = e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); read(at === null ? 0 : at + d); } };
  }
  seg($("curveSeg"), [["loss", "Loss"], ["acc", "Accuracy"]], metric, m => { metric = m; curve(); });
  curve();
  const head = el("tr", {}, null, el("thead", {}, null, $("curveTable"))), tb = el("tbody", {}, null, $("curveTable"));
  ["Epoch", "Training loss", "Validation loss", "Training accuracy", "Validation accuracy"].forEach(h => el("th", { class: "n" }, h, head));
  FT.train_loss.forEach((v, i) => { const r = el("tr", {}, null, tb); [i + 1, v.toFixed(3), FT.val_loss[i].toFixed(3), pct(FT.train_acc[i]), pct(FT.val_acc[i])].forEach(t => el("td", { class: "n" }, t, r)); });

  /* ---------- test set ---------- */
  const CLS = ["angular_leaf_spot", "bean_rust", "healthy"], NAME = { angular_leaf_spot: "Angular leaf spot", bean_rust: "Bean rust", healthy: "Healthy" };
  let cell = null;
  const right = FT.test.filter(r => r[0] === r[1]).length;
  $("heroAcc").textContent = pct(right / FT.test.length);
  const cm = $("cm"); el("span", {}, "", cm); CLS.forEach(c => el("span", { class: "top" }, NAME[c], cm));
  CLS.forEach(a => {
    el("span", {}, NAME[a], cm); const total = FT.test.filter(r => r[0] === a).length;
    CLS.forEach(p => {
      const n = FT.test.filter(r => r[0] === a && r[1] === p).length, k = n / total;
      const shade = k > .6 ? "#005955" : k > .35 ? "#147f7a" : k > .15 ? "#9fd6d1" : "#e0f2f0";
      const b = el("button", { type: "button", "aria-pressed": "false", "aria-label": `${n} of ${total} ${NAME[a]} photos classified as ${NAME[p]}`, style: `background:${shade};color:${k > .35 ? "#fff" : "#0c2b33"}` }, n, cm);
      b.onclick = () => { const same = cell && cell[0] === a && cell[1] === p; cell = same ? null : [a, p]; cm.querySelectorAll("button").forEach(q => q.setAttribute("aria-pressed", q === b && !same)); test(); };
      b.onpointermove = e => showTip(e.clientX, e.clientY, `${n} of ${total} (${pct(k)})\nCorrect label: ${NAME[a]}\nModel's answer: ${NAME[p]}`); b.onpointerleave = hideTip;
    });
  });
  FT.test.forEach((r, i) => {
    const d = el("div", { class: r[0] === r[1] ? "" : "bad", role: "img", "aria-label": `${NAME[r[0]]}, model says ${NAME[r[1]]}, ${pct(r[2])}`, style: `background-position:${i % 16 / 15 * 100}% ${Math.floor(i / 16) / 7 * 100}%` }, null, $("tiles"));
    d.onpointermove = e => showTip(e.clientX, e.clientY, `Correct label: ${NAME[r[0]]}\nModel's answer: ${NAME[r[1]]}\nConfidence: ${pct(r[2])}`); d.onpointerleave = hideTip;
  });
  function test() {
    const t = val("iA"), ok = FT.test.filter(r => r[2] >= t), good = ok.filter(r => r[0] === r[1]).length;
    $("oA").textContent = pct(t);
    $("accNote").textContent = `${ok.length} of ${FT.test.length} answers accepted, ` + (ok.length ? `${good} of them correct (${pct(good / ok.length)}). ` : "so nothing to score. ") +
      (cell ? `Showing ${NAME[cell[0]].toLowerCase()} photos classified as ${NAME[cell[1]].toLowerCase()}.` : "Guessing would get about 33%.");
    [...$("tiles").children].forEach((d, i) => { const r = FT.test[i]; d.classList.toggle("off", r[2] < t || !!(cell && (r[0] !== cell[0] || r[1] !== cell[1]))); });
  }
  $("iA").addEventListener("input", test); test();

  addEventListener("resize", () => { curve(); drawBins(); drawSim(); });
  addEventListener("scroll", hideTip, { passive: true });
})();
