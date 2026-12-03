/* ==========================================================================
   Laptop GPT — frontend
   ========================================================================== */

(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ------------------------------------------------------------------ */
  /*  Cursor                                                             */
  /* ------------------------------------------------------------------ */

  const ring = $("#cursorRing");
  const dot = $("#cursorDot");
  let mouseX = window.innerWidth / 2;
  let mouseY = window.innerHeight / 2;
  let ringX = mouseX;
  let ringY = mouseY;

  window.addEventListener(
    "pointermove",
    (event) => {
      mouseX = event.clientX;
      mouseY = event.clientY;
      dot.style.transform = `translate(${mouseX}px, ${mouseY}px) translate(-50%, -50%)`;
    },
    { passive: true }
  );

  function cursorLoop() {
    ringX += (mouseX - ringX) * 0.18;
    ringY += (mouseY - ringY) * 0.18;
    ring.style.transform = `translate(${ringX}px, ${ringY}px) translate(-50%, -50%)`;
    requestAnimationFrame(cursorLoop);
  }
  if (!reduceMotion) cursorLoop();

  $$("a, button, input, select, textarea").forEach((el) => {
    el.addEventListener("pointerenter", () => ring.classList.add("hover"));
    el.addEventListener("pointerleave", () => ring.classList.remove("hover"));
  });

  /* ------------------------------------------------------------------ */
  /*  Liquid cursor reveal                                               */
  /* ------------------------------------------------------------------ */

  const hero = $("#hero");
  const canvas = $("#liquid");
  const ctx = canvas.getContext("2d");
  const reveal = document.createElement("canvas");
  const rctx = reveal.getContext("2d");
  // Blobs are composed here first, then applied to the reveal in one pass.
  // Applying each blob with `destination-in` directly would intersect the
  // masks and erase the whole reveal.
  const mask = document.createElement("canvas");
  const mctx = mask.getContext("2d");

  let W = 0;
  let H = 0;
  let DPR = 1;
  let trail = [];
  let lastFrame = 0;

  const pointer = { x: 0, y: 0, px: 0, py: 0, active: false, last: 0 };

  function buildReveal() {
    rctx.clearRect(0, 0, W, H);

    // A vivid, almost neon "hidden world" behind the calm hero.
    const base = rctx.createLinearGradient(0, 0, W, H);
    base.addColorStop(0.0, "#021a2b");
    base.addColorStop(0.18, "#06708f");
    base.addColorStop(0.4, "#3b2be0");
    base.addColorStop(0.62, "#a71f9a");
    base.addColorStop(0.82, "#ff5a3c");
    base.addColorStop(1.0, "#d8ff5a");
    rctx.fillStyle = base;
    rctx.fillRect(0, 0, W, H);

    const blobs = [
      [0.16, 0.22, 0.52, "rgba(94,242,255,0.9)"],
      [0.84, 0.16, 0.46, "rgba(255,78,205,0.8)"],
      [0.68, 0.82, 0.55, "rgba(139,92,246,0.9)"],
      [0.1, 0.88, 0.42, "rgba(200,255,77,0.6)"],
      // Concentrated color near the middle so the reveal stays vivid where
      // the cursor spends most of its time.
      [0.34, 0.42, 0.3, "rgba(94,242,255,0.55)"],
      [0.62, 0.38, 0.3, "rgba(255,78,205,0.5)"],
      [0.5, 0.62, 0.32, "rgba(255,140,60,0.45)"],
      [0.7, 0.6, 0.26, "rgba(200,255,77,0.4)"],
    ];
    for (const [bx, by, br, color] of blobs) {
      const grad = rctx.createRadialGradient(
        bx * W,
        by * H,
        0,
        bx * W,
        by * H,
        br * Math.max(W, H)
      );
      grad.addColorStop(0, color);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      rctx.fillStyle = grad;
      rctx.fillRect(0, 0, W, H);
    }

    // Diagonal light streaks add a glassy, liquid sheen.
    rctx.save();
    rctx.globalCompositeOperation = "screen";
    for (let i = 0; i < 5; i += 1) {
      const x = W * (0.08 + i * 0.22);
      const streak = rctx.createLinearGradient(x, 0, x + W * 0.22, H);
      streak.addColorStop(0, "rgba(255,255,255,0)");
      streak.addColorStop(0.5, `rgba(255,255,255,${0.05 + i * 0.012})`);
      streak.addColorStop(1, "rgba(255,255,255,0)");
      rctx.fillStyle = streak;
      rctx.fillRect(x, 0, W * 0.22, H);
    }
    rctx.restore();

    const vignette = rctx.createRadialGradient(
      W * 0.5,
      H * 0.48,
      Math.min(W, H) * 0.12,
      W * 0.5,
      H * 0.48,
      Math.max(W, H) * 0.8
    );
    vignette.addColorStop(0, "rgba(2,4,10,0)");
    vignette.addColorStop(0.78, "rgba(2,4,10,0.18)");
    vignette.addColorStop(1, "rgba(2,4,10,0.62)");
    rctx.fillStyle = vignette;
    rctx.fillRect(0, 0, W, H);

    const fontSize = Math.max(74, Math.min(W * 0.19, H * 0.34));
    rctx.save();
    rctx.textAlign = "center";
    rctx.textBaseline = "middle";
    rctx.font = `700 ${fontSize}px "Space Grotesk", sans-serif`;
    rctx.lineWidth = Math.max(1.2, fontSize * 0.014);
    rctx.strokeStyle = "rgba(255,255,255,0.72)";
    rctx.shadowColor = "rgba(255,255,255,0.45)";
    rctx.shadowBlur = fontSize * 0.08;
    rctx.strokeText("BUILT", W * 0.5, H * 0.36);
    rctx.strokeText("FROM", W * 0.5, H * 0.52);
    rctx.fillStyle = "rgba(255,255,255,0.22)";
    rctx.fillText("SCRATCH", W * 0.5, H * 0.68);
    rctx.restore();

    // Blueprint annotations scattered around the edges, revealed by the liquid.
    const labels = [
      ["n_layer = 6", 0.085, 0.13, 0.05],
      ["n_head = 8 · kv 4", 0.905, 0.12, 0.055],
      ["RMSNorm", 0.06, 0.47, 0.055],
      ["RoPE θ", 0.94, 0.44, 0.055],
      ["SwiGLU", 0.09, 0.78, 0.06],
      ["vocab 8192", 0.91, 0.75, 0.055],
      ["ctx 256", 0.18, 0.92, 0.05],
      ["0 GPUs · cpu only", 0.82, 0.93, 0.05],
      ["cross-entropy", 0.24, 0.22, 0.042],
      ["adamw · cosine", 0.76, 0.24, 0.042],
    ];
    rctx.save();
    rctx.textAlign = "center";
    rctx.textBaseline = "middle";
    for (const [text, lx, ly, scale] of labels) {
      const size = Math.max(11, W * scale * 0.3);
      rctx.font = `500 ${size}px "JetBrains Mono", ui-monospace, monospace`;
      rctx.fillStyle = "rgba(255,255,255,0.82)";
      rctx.shadowColor = "rgba(255,255,255,0.5)";
      rctx.shadowBlur = size * 0.5;
      rctx.fillText(text, W * lx, H * ly);
    }
    rctx.restore();

    rctx.save();
    const gap = 28;
    for (let y = gap; y < H; y += gap) {
      for (let x = gap; x < W; x += gap) {
        const d = Math.hypot(x - W * 0.5, y - H * 0.5) / Math.max(W, H);
        if (d < 0.62) {
          rctx.globalAlpha = 0.42 * (1 - d / 0.62);
          rctx.fillStyle = "#ffffff";
          rctx.fillRect(x, y, 1.5, 1.5);
        }
      }
    }
    rctx.restore();

    rctx.save();
    rctx.globalAlpha = 0.05;
    rctx.fillStyle = "#000000";
    for (let y = 0; y < H; y += 4) rctx.fillRect(0, y, W, 1);
    rctx.restore();
  }

  function resizeLiquid() {
    const rect = hero.getBoundingClientRect();
    W = Math.max(1, Math.round(rect.width));
    H = Math.max(1, Math.round(rect.height));
    DPR = Math.min(window.devicePixelRatio || 1, 1.6);

    canvas.width = Math.round(W * DPR);
    canvas.height = Math.round(H * DPR);
    canvas.style.width = `${W}px`;
    canvas.style.height = `${H}px`;
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);

    reveal.width = Math.round(W * DPR);
    reveal.height = Math.round(H * DPR);
    rctx.setTransform(DPR, 0, 0, DPR, 0, 0);

    mask.width = Math.round(W * DPR);
    mask.height = Math.round(H * DPR);
    mctx.setTransform(DPR, 0, 0, DPR, 0, 0);

    buildReveal();

    if (!pointer.active) {
      pointer.x = W / 2;
      pointer.y = H / 2;
      pointer.px = pointer.x;
      pointer.py = pointer.y;
    }
  }

  function spawn(x, y) {
    const dx = x - pointer.px;
    const dy = y - pointer.py;
    const speed = Math.hypot(dx, dy);
    pointer.px = x;
    pointer.py = y;
    trail.push({
      x,
      y,
      r: 30 + Math.min(speed * 0.95, 70),
      life: 1,
      decay: 0.026 + Math.random() * 0.014,
      phase: Math.random() * Math.PI * 2,
    });
    if (trail.length > 34) trail.shift();
  }

  function drawBlob(target, x, y, r, alpha) {
    if (r <= 0 || alpha <= 0) return;
    const grad = target.createRadialGradient(x, y, 0, x, y, r);
    grad.addColorStop(0, `rgba(255,255,255,${alpha})`);
    grad.addColorStop(0.52, `rgba(255,255,255,${alpha * 0.98})`);
    grad.addColorStop(0.76, `rgba(255,255,255,${alpha * 0.55})`);
    grad.addColorStop(1, "rgba(255,255,255,0)");
    target.fillStyle = grad;
    target.beginPath();
    target.arc(x, y, r, 0, Math.PI * 2);
    target.fill();
  }

  hero.addEventListener(
    "pointermove",
    (event) => {
      const rect = hero.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      if (!pointer.active) {
        pointer.px = x;
        pointer.py = y;
      }
      pointer.x = x;
      pointer.y = y;
      pointer.active = true;
      pointer.last = performance.now();
      spawn(x, y);
    },
    { passive: true }
  );

  function liquidFrame(now) {
    requestAnimationFrame(liquidFrame);
    if (document.hidden) return;
    if (now - lastFrame < 30) return; // ~33 fps
    lastFrame = now;

    const idle = now - pointer.last;
    if (!pointer.active || idle > 1800) {
      const ax =
        W * 0.5 +
        Math.sin(now * 0.00042) * W * 0.3 +
        Math.sin(now * 0.0011) * W * 0.05;
      const ay =
        H * 0.5 +
        Math.cos(now * 0.00055) * H * 0.26 +
        Math.cos(now * 0.0013) * H * 0.04;
      pointer.x = ax;
      pointer.y = ay;
      if (Math.hypot(pointer.x - pointer.px, pointer.y - pointer.py) > 1.5) {
        spawn(pointer.x, pointer.y);
      }
    }

    ctx.clearRect(0, 0, W, H);
    ctx.globalCompositeOperation = "source-over";
    ctx.drawImage(reveal, 0, 0, W, H);

    // Compose every blob into one mask, then punch it out of the reveal once.
    mctx.clearRect(0, 0, W, H);
    mctx.globalCompositeOperation = "source-over";
    drawBlob(mctx, pointer.x, pointer.y, 116 + Math.sin(now * 0.003) * 12, 1);

    for (const point of trail) {
      point.life -= point.decay;
      point.r += 0.55;
      if (point.life <= 0) continue;
      const wobbleX = Math.sin(now * 0.0022 + point.phase) * 9;
      const wobbleY = Math.cos(now * 0.0018 + point.phase) * 9;
      drawBlob(
        mctx,
        point.x + wobbleX,
        point.y + wobbleY,
        point.r,
        Math.min(1, point.life * 1.15)
      );
    }
    trail = trail.filter((point) => point.life > 0.02);

    ctx.globalCompositeOperation = "destination-in";
    ctx.drawImage(mask, 0, 0, W, H);
    ctx.globalCompositeOperation = "source-over";
  }

  resizeLiquid();
  window.addEventListener("resize", resizeLiquid);
  if (!reduceMotion) requestAnimationFrame(liquidFrame);
  else {
    // Static reveal for reduced-motion users.
    ctx.drawImage(reveal, 0, 0, W, H);
    mctx.clearRect(0, 0, W, H);
    drawBlob(mctx, W / 2, H / 2, Math.max(W, H) * 0.35, 1);
    ctx.globalCompositeOperation = "destination-in";
    ctx.drawImage(mask, 0, 0, W, H);
    ctx.globalCompositeOperation = "source-over";
  }

  // Subtle parallax on the ghost lettering.
  window.addEventListener(
    "pointermove",
    (event) => {
      if (reduceMotion) return;
      const ghost = $(".hero-ghost");
      if (!ghost) return;
      const nx = event.clientX / window.innerWidth - 0.5;
      const ny = event.clientY / window.innerHeight - 0.5;
      ghost.style.transform = `translate(${nx * -22}px, ${ny * -16}px)`;
    },
    { passive: true }
  );

  /* ------------------------------------------------------------------ */
  /*  Nav + reveal-on-scroll                                             */
  /* ------------------------------------------------------------------ */

  const nav = $("#nav");
  window.addEventListener(
    "scroll",
    () => nav.classList.toggle("scrolled", window.scrollY > 20),
    { passive: true }
  );

  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          entry.target.classList.add("in");
          observer.unobserve(entry.target);
        }
      }
    },
    { threshold: 0.12 }
  );
  $$(".reveal").forEach((el) => observer.observe(el));

  /* ------------------------------------------------------------------ */
  /*  Card sheen                                                        */
  /* ------------------------------------------------------------------ */

  $$(".card").forEach((card) => {
    card.addEventListener("pointermove", (event) => {
      const rect = card.getBoundingClientRect();
      card.style.setProperty("--mx", `${event.clientX - rect.left}px`);
      card.style.setProperty("--my", `${event.clientY - rect.top}px`);
    });
  });

  /* ------------------------------------------------------------------ */
  /*  Helpers                                                           */
  /* ------------------------------------------------------------------ */

  const setText = (id, value) => {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
  };

  function compact(value) {
    if (!value || !Number.isFinite(value)) return "—";
    if (value >= 1e9) return `${(value / 1e9).toFixed(2)}B`;
    if (value >= 1e6) return `${(value / 1e6).toFixed(2)}M`;
    if (value >= 1e3) return `${(value / 1e3).toFixed(1)}K`;
    return `${Math.round(value)}`;
  }

  function animateNumber(el) {
    const target = Number(el.dataset.target || 0);
    const decimals = Number(el.dataset.decimals || 0);
    const suffix = el.dataset.suffix || "";
    if (reduceMotion) {
      el.textContent = `${target.toFixed(decimals)}${suffix}`;
      return;
    }
    const started = performance.now();
    const duration = 1200;
    const tick = (now) => {
      const p = Math.min(1, (now - started) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = `${(target * eased).toFixed(decimals)}${suffix}`;
      if (p < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  const statObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        $$("[data-target]", entry.target).forEach(animateNumber);
        statObserver.unobserve(entry.target);
      }
    },
    { threshold: 0.3 }
  );
  const statGrid = $(".stat-grid");
  if (statGrid) statObserver.observe(statGrid);

  /* ------------------------------------------------------------------ */
  /*  API                                                               */
  /* ------------------------------------------------------------------ */

  async function getJSON(path) {
    const response = await fetch(path, { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    return response.json();
  }

  async function postJSON(path, body) {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    return response.json();
  }

  function setStatus(mode, text) {
    const status = $("#status");
    status.classList.remove("online", "offline");
    status.classList.add(mode);
    setText("statusText", text);
  }

  function updateInfo(info) {
    const model = info.model;
    const training = info.training;

    setText("heroParams", `${(model.params / 1e6).toFixed(1)}M`);
    setText("heroCtx", model.block_size);
    setText("heroVocab", `${Math.round(model.vocab_size / 1000)}k`);

    const statValues = {
      statParams: [model.params / 1e6, 2, "M"],
      statLayers: [model.n_layer, 0, ""],
      statCtx: [model.block_size, 0, ""],
      statVocab: [model.vocab_size, 0, ""],
    };
    for (const [id, [target, decimals, suffix]] of Object.entries(statValues)) {
      const el = document.getElementById(id);
      if (!el) continue;
      el.dataset.target = String(target);
      el.dataset.decimals = String(decimals);
      el.dataset.suffix = suffix;
      el.textContent = `${target.toFixed(decimals)}${suffix}`;
    }

    const rawLoss = training.best_val_loss;
    const loss = rawLoss === null || rawLoss === undefined ? NaN : Number(rawLoss);
    setText("valLoss", Number.isFinite(loss) ? loss.toFixed(3) : "—");
    setText(
      "perplexity",
      Number.isFinite(training.perplexity) ? training.perplexity.toFixed(1) : "—"
    );
    setText("tokensSeen", compact(training.tokens_seen));
    setText(
      "chartSub",
      `${training.dataset} · step ${training.step} / ${training.max_steps}`
    );
  }

  /* ------------------------------------------------------------------ */
  /*  Chart                                                             */
  /* ------------------------------------------------------------------ */

  function syntheticRows() {
    const rows = [];
    for (let i = 0; i <= 24; i += 1) {
      const train = 2.35 + 6.6 * Math.exp(-i * 0.16);
      const val = train + 0.14 + 0.05 * Math.sin(i * 0.7);
      rows.push({ step: i * 60, train_loss: train, val_loss: val });
    }
    return rows;
  }

  function smoothPath(points) {
    if (points.length < 2) return "";
    let d = `M ${points[0][0].toFixed(2)} ${points[0][1].toFixed(2)}`;
    for (let i = 0; i < points.length - 1; i += 1) {
      const p0 = points[i - 1] || points[i];
      const p1 = points[i];
      const p2 = points[i + 1];
      const p3 = points[i + 2] || p2;
      const cp1x = p1[0] + (p2[0] - p0[0]) / 6;
      const cp1y = p1[1] + (p2[1] - p0[1]) / 6;
      const cp2x = p2[0] - (p3[0] - p1[0]) / 6;
      const cp2y = p2[1] - (p3[1] - p1[1]) / 6;
      d += ` C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p2[0].toFixed(2)} ${p2[1].toFixed(2)}`;
    }
    return d;
  }

  function drawChart(inputRows, isDemo, animate = true) {
    const svg = $("#lossChart");
    if (!svg) return;

    let rows = (inputRows || []).filter(
      (row) =>
        Number.isFinite(row.step) &&
        Number.isFinite(row.train_loss) &&
        Number.isFinite(row.val_loss)
    );
    let demo = isDemo;
    if (rows.length < 2) {
      rows = syntheticRows();
      demo = true;
    }
    rows.sort((a, b) => a.step - b.step);

    const width = 1000;
    const height = 360;
    const pad = { left: 48, right: 20, top: 22, bottom: 38 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const xMin = 0;
    const xMax = Math.max(1, rows[rows.length - 1].step);
    let yMin = Math.min(...rows.map((r) => Math.min(r.train_loss, r.val_loss)));
    let yMax = Math.max(...rows.map((r) => Math.max(r.train_loss, r.val_loss)));
    const span = Math.max(0.4, yMax - yMin);
    yMin = Math.max(0, yMin - span * 0.08);
    yMax = yMax + span * 0.1;

    const x = (step) => pad.left + ((step - xMin) / (xMax - xMin)) * plotW;
    const y = (value) =>
      pad.top + (1 - (value - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

    const trainPoints = rows.map((r) => [x(r.step), y(r.train_loss)]);
    const valPoints = rows.map((r) => [x(r.step), y(r.val_loss)]);
    const trainPath = smoothPath(trainPoints);
    const valPath = smoothPath(valPoints);
    const baseline = pad.top + plotH;
    const areaPath = `${valPath} L ${x(xMax).toFixed(2)} ${baseline} L ${x(xMin).toFixed(2)} ${baseline} Z`;

    let grid = "";
    let labels = "";
    const ticks = 4;
    for (let i = 0; i <= ticks; i += 1) {
      const value = yMin + ((yMax - yMin) * i) / ticks;
      const py = y(value);
      grid += `<line x1="${pad.left}" y1="${py.toFixed(2)}" x2="${width - pad.right}" y2="${py.toFixed(2)}" />`;
      labels += `<text x="${pad.left - 10}" y="${(py + 3).toFixed(2)}" text-anchor="end">${value.toFixed(2)}</text>`;
    }
    const xTicks = 4;
    for (let i = 0; i <= xTicks; i += 1) {
      const step = (xMax * i) / xTicks;
      const px = x(step);
      labels += `<text x="${px.toFixed(2)}" y="${height - 12}" text-anchor="middle">${Math.round(step)}</text>`;
    }

    svg.innerHTML = `
      <defs>
        <linearGradient id="areaGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#ff4ecd" stop-opacity="0.16" />
          <stop offset="100%" stop-color="#ff4ecd" stop-opacity="0" />
        </linearGradient>
      </defs>
      <g class="chart-grid">${grid}</g>
      <g class="chart-axis">${labels}</g>
      <path class="chart-area" d="${areaPath}"></path>
      <path class="chart-line val" d="${valPath}"></path>
      <path class="chart-line train" d="${trainPath}"></path>
      <circle class="chart-dot train" cx="${trainPoints[trainPoints.length - 1][0].toFixed(2)}" cy="${trainPoints[trainPoints.length - 1][1].toFixed(2)}" r="4"></circle>
      <circle class="chart-dot val" cx="${valPoints[valPoints.length - 1][0].toFixed(2)}" cy="${valPoints[valPoints.length - 1][1].toFixed(2)}" r="4"></circle>
    `;

    if (animate && !reduceMotion) {
      requestAnimationFrame(() => {
        $$(".chart-line", svg).forEach((path) => {
          const length = path.getTotalLength();
          path.style.strokeDasharray = `${length}`;
          path.style.strokeDashoffset = `${length}`;
          path.style.transition = "stroke-dashoffset 1.5s cubic-bezier(.2,.7,.2,1)";
          requestAnimationFrame(() => {
            path.style.strokeDashoffset = "0";
          });
        });
      });
    }

    setText(
      "chartSub",
      demo
        ? "demo curve · start the server for live metrics"
        : `${rows.length} eval points · step ${Math.round(xMax)}`
    );
  }

  /* ------------------------------------------------------------------ */
  /*  Playground                                                        */
  /* ------------------------------------------------------------------ */

  const modeEl = $("#mode");
  const promptEl = $("#prompt");
  const outputEl = $("#output");
  const generateBtn = $("#generateBtn");
  const generateLabel = $("#generateLabel");
  let hasSft = false;
  const latencyEl = $("#latency");
  const tokenCountEl = $("#tokenCount");
  const modeNoteEl = $("#modeNote");
  const offlineBanner = $("#offlineBanner");

  const maxTokensEl = $("#maxTokens");
  const temperatureEl = $("#temperature");
  const topKEl = $("#topK");

  function bindSlider(input, outputId, formatter) {
    const output = document.getElementById(outputId);
    const update = () => {
      if (output) output.textContent = formatter(input.value);
    };
    input.addEventListener("input", update);
    update();
  }
  bindSlider(maxTokensEl, "maxTokensVal", (v) => v);
  bindSlider(temperatureEl, "temperatureVal", (v) => Number(v).toFixed(2));
  bindSlider(topKEl, "topKVal", (v) => v);

  modeEl.addEventListener("change", () => {
    const chat = modeEl.value === "chat";
    modeNoteEl.textContent = chat
      ? hasSft
        ? "chat mode · SFT checkpoint loaded"
        : "chat mode · needs an SFT checkpoint"
      : "base model · text completion";
    if (chat) promptEl.value = "Hello!";
  });

  $$("#chips button").forEach((chip) => {
    chip.addEventListener("click", () => {
      promptEl.value = chip.dataset.prompt || "";
      promptEl.focus();
    });
  });

  let typeToken = 0;
  function typeText(text, speed = 6) {
    const token = ++typeToken;
    outputEl.textContent = "";
    let index = 0;
    const step = () => {
      if (token !== typeToken) return;
      if (index >= text.length) return;
      outputEl.textContent += text.slice(index, index + 2);
      index += 2;
      outputEl.scrollTop = outputEl.scrollHeight;
      window.setTimeout(step, speed);
    };
    step();
  }

  function demoText(prompt) {
    const samples = [
      "But soft, what light through yonder window breaks? It is the east, and Juliet is the sun. Arise, fair sun, and kill the envious moon, who is already sick and pale with grief.",
      "Once upon a time, a small robot named Pip lived in a quiet workshop. Every morning Pip swept the floor and watched the sun rise through the window. One day a bird landed on the sill, and Pip learned that even a machine can make a friend.",
      "The future is not a place we arrive at. It is a thing we build, one small decision at a time, with whatever tools are already on the desk.",
      "To be, or not to be: that is the question. Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune, or to take arms against a sea of troubles.",
    ];
    if (prompt && prompt.length < 80) {
      const base = samples[Math.floor(Math.random() * samples.length)];
      return `${prompt} ${base}`;
    }
    return samples[Math.floor(Math.random() * samples.length)];
  }

  async function streamGenerate(path, body, onToken) {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(body),
    });
    if (!response.ok || !response.body) {
      throw new Error(`${response.status} ${response.statusText}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let done = null;

    for (;;) {
      const chunk = await reader.read();
      if (chunk.done) break;
      buffer += decoder.decode(chunk.value, { stream: true });

      let split = buffer.indexOf("\n\n");
      while (split !== -1) {
        const frame = buffer.slice(0, split);
        buffer = buffer.slice(split + 2);
        for (const line of frame.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const payload = JSON.parse(line.slice(5).trim());
          if (payload.token) onToken(payload.token);
          if (payload.done) done = payload;
        }
        split = buffer.indexOf("\n\n");
      }
    }

    if (!done) throw new Error("stream ended early");
    return done;
  }

  async function generate() {
    if (generateBtn.classList.contains("loading")) return;

    const mode = modeEl.value;
    const prompt = promptEl.value;
    const payload = {
      prompt,
      max_new_tokens: Number(maxTokensEl.value),
      temperature: Number(temperatureEl.value),
      top_k: Number(topKEl.value),
      top_p: 0.95,
    };

    generateBtn.classList.add("loading");
    generateLabel.textContent = "Generating";
    latencyEl.textContent = "…";
    tokenCountEl.textContent = "—";
    outputEl.textContent = "";

    let received = false;
    try {
      const body =
        mode === "chat"
          ? { messages: [{ role: "user", content: prompt }], ...payload }
          : payload;
      const path = mode === "chat" ? "/api/chat/stream" : "/api/generate/stream";

      const result = await streamGenerate(path, body, (token) => {
        received = true;
        outputEl.textContent += token;
        outputEl.scrollTop = outputEl.scrollHeight;
      });

      latencyEl.textContent = `${Math.round(result.latency_ms)} ms`;
      tokenCountEl.textContent = `${result.tokens ?? "—"} tokens`;
      offlineBanner.hidden = true;
    } catch (error) {
      if (received) {
        latencyEl.textContent = "interrupted";
      } else {
        try {
          const data =
            mode === "chat"
              ? await postJSON("/api/chat", {
                  messages: [{ role: "user", content: prompt }],
                  ...payload,
                })
              : await postJSON("/api/generate", payload);

          const text = data.text ?? data.response ?? "";
          latencyEl.textContent = `${Math.round(data.latency_ms)} ms`;
          tokenCountEl.textContent = `${data.tokens ?? "—"} tokens`;
          offlineBanner.hidden = true;
          typeText(text, 5);
        } catch (fallbackError) {
          offlineBanner.hidden = false;
          latencyEl.textContent = "demo";
          tokenCountEl.textContent = "demo";
          typeText(demoText(prompt), 4);
        }
      }
    } finally {
      generateBtn.classList.remove("loading");
      generateLabel.textContent = "Generate";
    }
  }

  generateBtn.addEventListener("click", generate);

  document.addEventListener("keydown", (event) => {
    const typing =
      document.activeElement &&
      ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName);

    if ((event.metaKey || event.ctlKey) && event.key === "Enter") {
      event.preventDefault();
      generate();
      return;
    }
    if (event.key === "/" && !typing) {
      event.preventDefault();
      promptEl.focus();
      promptEl.select();
    }
  });

  /* ------------------------------------------------------------------ */
  /*  Sidepanel                                                       */
/* ------------------------------------------------------------------ */

const sidepanelToggle = $("#sidepanelToggle");
const sidepanelClose = $("#sidepanelClose");
const sidepanel = $("#sidepanel");

// Minimal: start closed
sidepanel.style.transform = "translateX(-100%)";
sidepanel.classList.remove("open");
sidepanel.setAttribute("aria-hidden", "true");
sidepanelToggle.setAttribute("aria-label", "Open modality panel");

// Toggle open/close
sidepanelToggle.addEventListener("click", (e) => {
  e.stopPropagation();
  if (sidepanel.classList.contains("open")) {
    sidepanel.style.transform = "translateX(-100%)";
    sidepanel.classList.remove("open");
    sidepanel.setAttribute("aria-hidden", "true");
    sidepanelToggle.setAttribute("aria-label", "Open modality panel");
  } else {
    sidepanel.style.transform = "translateX(0)";
    sidepanel.classList.add("open");
    sidepanel.setAttribute("aria-hidden", "false");
    sidepanelToggle.setAttribute("aria-label", "Close modality panel");
  }
});

// Close on Escape key
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && sidepanel.classList.contains("open")) {
    sidepanel.style.transform = "translateX(-100%)";
    sidepanel.classList.remove("open");
    sidepanel.setAttribute("aria-hidden", "true");
    sidepanelToggle.setAttribute("aria-label", "Open modality panel");
  }
});

// Close button
sidepanelClose.addEventListener("click", (e) => {
  e.stopPropagation();
  sidepanel.style.transform = "translateX(-100%)";
  sidepanel.classList.remove("open");
  sidepanel.setAttribute("aria-hidden", "true");
  sidepanelToggle.setAttribute("aria-label", "Open modality panel");
});

// Click outside panel to close
sidepanel.addEventListener("click", (e) => {
  if (e.target === sidepanel) {
    sidepanel.style.transform = "translateX(-100%)";
    sidepanel.classList.remove("open");
    sidepanel.setAttribute("aria-hidden", "true");
    sidepanelToggle.setAttribute("aria-label", "Open modality panel");
  }
});

// Sidepanel tab switching
const sidepaneltabs = $$(".sidepanel-tab");
const sidepanelpanes = $$(".sidepanel-pane");

function switchSidepanelTab(tabName) {
  // Update tab buttons
  sidepaneltabs.forEach((btn) => btn.classList.remove("active"));
  const activeBtn = $$(`.sidepanel-tab[data-tab="${tabName}"]`)[0];
  if (activeBtn) activeBtn.classList.add("active");

  // Show/hide panes
  sidepanelpanes.forEach((pane) => (pane.style.display = "none"));
  const activePane = $$(`.sidepanel-pane#sidepanel${tabName.charAt(0).toUpperCase() + tabName.slice(1)}Pane`)[0];
  if (activePane) activePane.style.display = "block";

  // Reset output states
  ["sidepanelLatency", "sidepanelModeNote", "sidepanelTokenCount", "sidepanelCodeOutput", "sidepanelCodeNote",
   "sidepanelImageError", "sidepanelAudioError", "sidepanelResearchOutput"].forEach(id => {
     const el = $(id);
     if (el) { if (id.includes("ImageError") || id.includes("AudioError")) el.style.display = "none"; else el.textContent = "—"; }
   });
}

// Tab click handlers
sidepaneltabs.forEach((btn) => btn.addEventListener("click", () => {
  switchSidepanelTab(btn.dataset.tab);
}));

// Default to chat tab
switchSidepanelTab("chat");

/* ------------------------------------------------------------------ */
/*  API helpers                                                       */
/* ------------------------------------------------------------------ */

async function modPostJSON(path, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  return response.json();
}

async function modStreamGenerate(path, body, onToken) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
  });
  if (!response.ok || !response.body) throw new Error(`${response.status} ${response.statusText}`);

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let done = null;

  for (;;) {
    const chunk = await reader.read();
    if (chunk.done) break;
    buffer += decoder.decode(chunk.value, { stream: true });

    let split = buffer.indexOf("\n\n");
    while (split !== -1) {
      const frame = buffer.slice(0, split);
      buffer = buffer.slice(split + 2);
      for (const line of frame.split("\n")) {
        if (!line.startsWith("data:")) continue;
        const payload = JSON.parse(line.slice(5).trim());
        if (payload.token) onToken(payload.token);
        if (payload.done) done = payload;
      }
      split = buffer.indexOf("\n\n");
    }
  }

  if (!done) throw new Error("stream ended early");
  return done;
}

/* Chat / completion (existing functionality, accessible from sidepanel) */
async function modGenerate() {
  if (generateBtn.classList.contains("loading")) return;

  const mode = modeEl.value;
  const prompt = promptEl.value;
  const payload = {
    prompt,
    max_new_tokens: Number(maxTokensEl.value),
    temperature: Number(temperatureEl.value),
    top_k: Number(topKEl.value),
    top_p: 0.95,
  };

  generateBtn.classList.add("loading");
  generateLabel.textContent = "Generating";
  latencyEl.textContent = "…";
  tokenCountEl.textContent = "—";
  outputEl.textContent = "";

  let received = false;
  try {
    const body =
      mode === "chat"
        ? { messages: [{ role: "user", content: prompt }], ...payload }
        : payload;
    const path = mode === "chat" ? "/api/chat/stream" : "/api/generate/stream";

    const result = await streamGenerate(path, body, (token) => {
      received = true;
      outputEl.textContent += token;
      outputEl.scrollTop = outputEl.scrollHeight;
    });

    latencyEl.textContent = `${Math.round(result.latency_ms)} ms`;
    tokenCountEl.textContent = `${result.tokens ?? "—"} tokens`;
    offlineBanner.hidden = true;
  } catch (error) {
    if (received) {
      latencyEl.textContent = "interrupted";
    } else {
      try {
        const data =
          mode === "chat"
            ? await postJSON("/api/chat", {
                messages: [{ role: "user", content: prompt }],
                ...payload,
              })
            : await postJSON("/api/generate", payload);

        const text = data.text ?? data.response ?? "";
        latencyEl.textContent = `${Math.round(data.latency_ms)} ms`;
        tokenCountEl.textContent = `${data.tokens ?? "—"} tokens`;
        offlineBanner.hidden = true;
        typeText(text, 5);
      } catch (fallbackError) {
        offlineBanner.hidden = false;
        latencyEl.textContent = "demo";
        tokenCountEl.textContent = "demo";
        typeText(demoText(prompt), 4);
      }
    }
  } finally {
    generateBtn.classList.remove("loading");
    generateLabel.textContent = "Generate";
  }
}

generateBtn.addEventListener("click", generate);

document.addEventListener("keydown", (event) => {
  const typing =
    document.activeElement &&
    ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName);

  if ((event.metaKey || event.ctlKey) && event.key === "Enter") {
    event.preventDefault();
    generate();
    return;
  }
  if (event.key === "/" && !typing) {
    event.preventDefault();
    promptEl.focus();
    promptEl.select();
  }
});

/* ----- Modality-specific API functions (sidepanel) ----- */

async function sidepanelChatGenerate() {
  const prompt = $("#sidepanelPrompt").value;
  const maxTokens = Number($("#sidepanelMax").value);
  const temperature = Number($("#sidepanelTemp").value);
  const topK = Number($("#sidepanelTopK").value);

  const body = { prompt, max_new_tokens: maxTokens, temperature, top_k: topK, top_p: 0.95 };

  try {
    const result = await modStreamGenerate("/api/generate/stream", body, (token) => {
      $("#sidepanelOutput").textContent += token;
      $("#sidepanelOutput").scrollTop = $("#sidepanelOutput").scrollHeight;
    });

    $("#sidepanelLatency").textContent = `${Math.round(result.latency_ms)} ms`;
    $("#sidepanelTokenCount").textContent = `${result.tokens ?? "—"} tokens`;
    $("#sidepanelOfflineBanner").hidden = true;
  } catch (error) {
    $("#sidepanelOfflineBanner").hidden = false;
    $("#sidepanelLatency").textContent = "error";
    console.error(error);
  }
}

async function sidepanelCodeGenerate() {
  const prompt = $("#sidepanelCodePrompt").value;
  const body = { prompt, max_new_tokens: 120, temperature: 0.8, top_k: 50 };

  try {
    const result = await modPostJSON("/api/generate", body);
    $("#sidepanelCodeOutput").textContent = result.text || "// No code returned";
    $("#sidepanelCodeNote").textContent = "Generated successfully";
  } catch (error) {
    $("#sidepanelCodeOutput").textContent = `// Error: ${error.message}`;
    $("#sidepanelCodeNote").textContent = "Generation failed";
  }
}

async function sidepanelImageGenerate() {
  const prompt = $("#sidepanelImagePrompt").value;
  const steps = Number($("#sidepanelImageSteps").value);

  try {
    const result = await modPostJSON("/api/generate-image", { prompt, num_inference_steps: steps });

    if (result.error) {
      $("#sidepanelImageError").style.display = "block";
      $("#sidepanelImageError").textContent = result.error || "Image generation failed";
      return;
    }

    // Display the image in the canvas
    const img = new Image();
    img.onload = () => {
      const canvas = $("#sidepanelImageCanvas");
      const ctx = canvas.getContext("2d");
      const ratio = Math.min(canvas.width / img.width, canvas.height / img.height);
      ctx.drawImage(img, 0, 0, img.width * ratio, img.height * ratio);
      $("#sidepanelImageError").style.display = "none";
    };
    img.src = `data:image/png;base64,${result.image_base64}`;

  } catch (error) {
    $("#sidepanelImageError").style.display = "block";
    $("#sidepanelImageError").textContent = `Image generation error: ${error.message}`;
  }
}

async function sidepanelAudioGenerate() {
  const text = $("#sidepanelAudioText").value;

  try {
    const result = await modPostJSON("/api/tts", { text });

    if (result.error) {
      $("#sidepanelAudioError").style.display = "block";
      $("#sidepanelAudioError").textContent = result.error;
      return;
    }

    // Set audio source
    const audioPlayer = $("#sidepanelAudioPlayer");
    if (result.audio_base64) {
      audioPlayer.src = `data:audio/wav;base64,${result.audio_base64}`;
      audioPlayer.style.display = "block";
      $("#sidepanelAudioError").style.display = "none";
    } else if (result.audio_path && require('fs').existsSync(result.audio_path)) {
      audioPlayer.src = result.audio_path;
      audioPlayer.style.display = "block";
      $("#sidepanelAudioError").style.display = "none";
    } else {
      $("#sidepanelAudioError").style.display = "block";
      $("#sidepanelAudioError").textContent = "No audio data returned";
    }

    $("#sidepanelAudioError").style.display = "none";
  } catch (error) {
    $("#sidepanelAudioError").style.display = "block";
    $("#sidepanelAudioError").textContent = `TTS error: ${error.message}`;
  }
}

async function sidepanelResearchRun() {
  const topic = $("#sidepanelResearchTopic").value;

  try {
    const result = await modPostJSON("/api/research", { topic });

    if (result.error) {
      $("#sidepanelResearchOutput").textContent = `Error: ${result.error}`;
      return;
    }

    $("#sidepanelResearchOutput").textContent = result.summary || "No summary returned";
  } catch (error) {
    $("#sidepanelResearchOutput").textContent = `Error: ${error.message}`;
  }
}

// Close on escape key
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && sidepanel.classList.contains("open")) {
    sidepanel.style.transform = "translateX(-100%)";
    sidepanel.classList.remove("open");
    sidepanel.setAttribute("aria-hidden", "true");
    sidepanelToggle.setAttribute("aria-label", "Open modality panel");
  }
});

// Close on close button
sidepanelClose.addEventListener("click", (e) => {
  e.stopPropagation();
  sidepanel.style.transform = "translateX(-100%)";
  sidepanel.classList.remove("open");
  sidepanel.setAttribute("aria-hidden", "true");
  sidepanelToggle.setAttribute("aria-label", "Open modality panel");
});

// Click outside panel to close
sidepanel.addEventListener("click", (e) => {
  if (e.target === sidepanel) {
    sidepanel.style.transform = "translateX(-100%)";
    sidepanel.classList.remove("open");
    sidepanel.setAttribute("aria-hidden", "true");
    sidepanelToggle.setAttribute("aria-label", "Open modality panel");
  }
});

// Initialize sidepanel to closed state on page load
sidepanel.style.transform = "translateX(-100%)";
sidepanel.classList.remove("open");
sidepanel.setAttribute("aria-hidden", "true");
sidepanelToggle.setAttribute("aria-label", "Open modality panel");

/* ---- Keep existing chips working for the modality prompt ---- */
$$("#modChips button").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("#modPrompt").value = chip.dataset.prompt || "";
    $("#modPrompt").focus();
  });
});

/* ---- Reduced-motion check for modality animations ---- */
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
if (reduceMotion) {
  // Disable animated number counters for modality panes
  $$("[data-target]", "#modCodePane, #modImagePane").forEach((el) => {
    const val = el.dataset.target || "0";
    el.textContent = val;
  });
}

})();