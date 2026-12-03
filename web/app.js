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
  /*  Liquid distortion lens (WebGL)                                     */
  /* ------------------------------------------------------------------ */
  /* A fullscreen shader samples a second image through a noisy,          */
  /* cursor-driven mask. The mask warps the UVs and splits the channels,  */
  /* so the image looks like it is bending through liquid glass.          */

  const hero = $("#hero");
  const canvas = $("#liquid");
  const gl = canvas
    ? canvas.getContext("webgl", {
        alpha: true,
        antialias: false,
        premultipliedAlpha: false,
      })
    : null;

  const LIQUID_VERT = `
    attribute vec2 aPos;
    varying vec2 vUv;
    void main() {
      vUv = aPos * 0.5 + 0.5;
      gl_Position = vec4(aPos, 0.0, 1.0);
    }
  `;

  const LIQUID_FRAG = `
    precision highp float;
    varying vec2 vUv;
    uniform sampler2D uTex;
    uniform vec2 uRes;
    uniform vec2 uMouse;
    uniform vec3 uTrail[16];
    uniform float uTime;
    uniform float uTexAspect;
    uniform float uHasTex;

    float hash(vec2 p) {
      return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
    }

    float noise(vec2 p) {
      vec2 i = floor(p);
      vec2 f = fract(p);
      vec2 u = f * f * (3.0 - 2.0 * f);
      return mix(
        mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
        mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
        u.y
      );
    }

    float fbm(vec2 p) {
      float v = 0.0;
      float a = 0.5;
      for (int i = 0; i < 4; i++) {
        v += a * noise(p);
        p *= 2.03;
        a *= 0.5;
      }
      return v;
    }

    /* a metaball blob, aspect corrected so it stays round. The wobble
       field is sampled once per pixel and shared by every blob. */
    float blob(vec2 uv, vec2 c, float r, float wob) {
      vec2 d = uv - c;
      d.x *= uRes.x / uRes.y;
      return 1.0 - smoothstep(r * 0.42, r, length(d) + wob * r);
    }

    /* cover-fit the image to the canvas */
    vec2 coverUv(vec2 uv) {
      float canvasAspect = uRes.x / uRes.y;
      vec2 s = canvasAspect > uTexAspect
        ? vec2(1.0, uTexAspect / canvasAspect)
        : vec2(canvasAspect / uTexAspect, 1.0);
      return (uv - 0.5) * s + 0.5;
    }

    void main() {
      float wobble = (fbm(vUv * 5.5 + uTime * 0.22) - 0.5) * 0.42;
      float mask = blob(vUv, uMouse, 0.2, wobble);
      for (int i = 0; i < 16; i++) {
        vec3 p = uTrail[i];
        if (p.z > 0.0) mask = max(mask, blob(vUv, p.xy, p.z, wobble));
      }
      mask = clamp(mask, 0.0, 1.0);
      float edge = smoothstep(0.0, 0.45, mask) * (1.0 - smoothstep(0.62, 1.0, mask));

      /* liquid flow: the cursor pulls the image, noise ripples it */
      float n1 = fbm(vUv * 4.0 + vec2(uTime * 0.12, -uTime * 0.08));
      float n2 = fbm(vUv * 7.0 - vec2(uTime * 0.09, uTime * 0.11));
      vec2 flow = vUv
        + (vUv - uMouse) * mask * 0.05 * sin(n1 * 6.283 + uTime)
        + vec2(n1 - 0.5, n2 - 0.5) * mask * 0.1;
      vec2 uv = coverUv(flow);

      /* chromatic aberration grows toward the edge of the lens */
      vec2 off = vec2(0.0035, 0.0012) * mask * (0.5 + n2);
      vec3 col = vec3(
        texture2D(uTex, uv + off).r,
        texture2D(uTex, uv).g,
        texture2D(uTex, uv - off).b
      );

      if (uHasTex < 0.5) {
        col = 0.5 + 0.5 * cos(uTime * 0.25 + vUv.xyx * 6.0 + vec3(0.0, 1.8, 4.2));
      }

      float lum = dot(col, vec3(0.299, 0.587, 0.114));
      col = mix(vec3(lum), col, 1.22) * 1.1;
      col += vec3(0.4, 0.8, 1.0) * edge * 0.22;
      col += smoothstep(0.55, 0.95, fbm(uv * 9.0 + uTime * 0.3)) * mask * 0.1;

      gl_FragColor = vec4(col, smoothstep(0.04, 0.5, mask));
    }
  `;

  function buildLiquid() {
    if (!gl) return null;

    const makeShader = (type, source) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        gl.deleteShader(shader);
        return null;
      }
      return shader;
    };

    const vs = makeShader(gl.VERTEX_SHADER, LIQUID_VERT);
    const fs = makeShader(gl.FRAGMENT_SHADER, LIQUID_FRAG);
    if (!vs || !fs) return null;

    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null;
    gl.useProgram(program);

    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW
    );
    const aPos = gl.getAttribLocation(program, "aPos");
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    const loc = {
      tex: gl.getUniformLocation(program, "uTex"),
      res: gl.getUniformLocation(program, "uRes"),
      mouse: gl.getUniformLocation(program, "uMouse"),
      trail: gl.getUniformLocation(program, "uTrail"),
      time: gl.getUniformLocation(program, "uTime"),
      texAspect: gl.getUniformLocation(program, "uTexAspect"),
      hasTex: gl.getUniformLocation(program, "uHasTex"),
    };

    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
      new Uint8Array([18, 20, 34, 255])
    );
    gl.uniform1i(loc.tex, 0);
    gl.uniform1f(loc.hasTex, 0);
    gl.uniform1f(loc.texAspect, 16 / 9);

    const image = new Image();
    image.decoding = "async";
    image.onload = () => {
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.uniform1f(loc.hasTex, 1);
      gl.uniform1f(loc.texAspect, image.width / image.height);
    };
    image.src = "/static/assets/reveal.jpg";

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0, 0, 0, 0);

    return { loc };
  }

  const liquidState = buildLiquid();
  if (!liquidState && canvas) canvas.style.display = "none";

  let W = 1;
  let H = 1;
  let DPR = 1;
  let lastLiquidFrame = 0;
  let liquidVisible = true;
  let trail = [];
  const TRAIL_MAX = 16;
  const trailData = new Float32Array(TRAIL_MAX * 3);
  const pointer = { x: 0, y: 0, px: 0, py: 0, sx: 0, sy: 0, active: false, last: 0 };

  function resizeLiquid() {
    if (!hero || !canvas) return;
    const rect = hero.getBoundingClientRect();
    W = Math.max(1, Math.round(rect.width));
    H = Math.max(1, Math.round(rect.height));
    DPR = Math.min(window.devicePixelRatio || 1, 1.75);
    canvas.width = Math.round(W * DPR);
    canvas.height = Math.round(H * DPR);
    canvas.style.width = `${W}px`;
    canvas.style.height = `${H}px`;
    if (gl && liquidState) gl.viewport(0, 0, canvas.width, canvas.height);
    if (!pointer.active) {
      pointer.x = W / 2;
      pointer.y = H / 2;
      pointer.px = pointer.x;
      pointer.py = pointer.y;
      pointer.sx = pointer.x;
      pointer.sy = pointer.y;
    }
  }

  function spawnBlob(x, y) {
    const dx = x - pointer.px;
    const dy = y - pointer.py;
    const speed = Math.hypot(dx, dy);
    pointer.px = x;
    pointer.py = y;
    trail.push({
      x,
      y,
      r: 0.075 + Math.min((speed / H) * 0.9, 0.16),
      life: 1,
      decay: 0.028 + Math.random() * 0.012,
      phase: Math.random() * Math.PI * 2,
    });
    if (trail.length > TRAIL_MAX) trail.shift();
  }

  if (hero) {
    hero.addEventListener(
      "pointermove",
      (event) => {
        const rect = hero.getBoundingClientRect();
        const x = event.clientX - rect.left;
        const y = event.clientY - rect.top;
        if (!pointer.active) {
          pointer.px = x;
          pointer.py = y;
          pointer.sx = x;
          pointer.sy = y;
        }
        pointer.x = x;
        pointer.y = y;
        pointer.active = true;
        pointer.last = performance.now();
        spawnBlob(x, y);
      },
      { passive: true }
    );
  }

  function drawLiquid(now) {
    if (!gl || !liquidState) return;
    const idle = now - pointer.last;

    if (!pointer.active || idle > 1800) {
      const t = now * 0.001;
      const ax = W * (0.5 + Math.sin(t * 0.42) * 0.26);
      const ay = H * (0.5 + Math.cos(t * 0.55) * 0.22);
      if (Math.hypot(ax - pointer.px, ay - pointer.py) > 2) {
        spawnBlob(ax, ay);
      }
      pointer.x = ax;
      pointer.y = ay;
    }

    pointer.sx += (pointer.x - pointer.sx) * 0.16;
    pointer.sy += (pointer.y - pointer.sy) * 0.16;

    for (let i = trail.length - 1; i >= 0; i -= 1) {
      const blob = trail[i];
      blob.life -= blob.decay;
      blob.r += 0.0011;
      if (blob.life <= 0.02) trail.splice(i, 1);
    }

    trailData.fill(0);
    const count = Math.min(trail.length, TRAIL_MAX);
    for (let i = 0; i < count; i += 1) {
      const blob = trail[trail.length - count + i];
      const wobX = Math.sin(now * 0.002 + blob.phase) * 7;
      const wobY = Math.cos(now * 0.0017 + blob.phase) * 7;
      trailData[i * 3] = (blob.x + wobX) / W;
      trailData[i * 3 + 1] = 1 - (blob.y + wobY) / H;
      trailData[i * 3 + 2] = blob.r * (0.55 + Math.max(0, blob.life) * 0.45);
    }

    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(liquidState.loc.res, W, H);
    gl.uniform2f(liquidState.loc.mouse, pointer.sx / W, 1 - pointer.sy / H);
    gl.uniform1f(liquidState.loc.time, now * 0.001);
    gl.uniform3fv(liquidState.loc.trail, trailData);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  function liquidFrame(now) {
    requestAnimationFrame(liquidFrame);
    if (document.hidden || !liquidVisible) return;
    if (now - lastLiquidFrame < 28) return;
    lastLiquidFrame = now;
    drawLiquid(now);
  }

  if (hero && canvas) {
    resizeLiquid();
    window.addEventListener("resize", resizeLiquid);
    new IntersectionObserver(
      (entries) => {
        for (const entry of entries) liquidVisible = entry.isIntersecting;
      },
      { rootMargin: "120px" }
    ).observe(hero);

    if (!reduceMotion) {
      requestAnimationFrame(liquidFrame);
    } else {
      pointer.x = W / 2;
      pointer.y = H / 2;
      pointer.sx = W / 2;
      pointer.sy = H / 2;
      drawLiquid(performance.now());
    }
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

  /* ------------------------------------------------------------------ */
  /*  Scroll-driven rift between agents                                  */
  /* ------------------------------------------------------------------ */
  /* The agent stage is sticky inside a tall track. Scroll progress maps  */
  /* to a slot per agent; in the second half of a slot a jagged aperture  */
  /* opens over the current panel and reveals the next one.               */

  const rift = $("#agents");
  const riftTrack = $("#riftTrack");
  const riftStage = $("#riftStage");
  const riftPanels = $$(".rift-panel");
  const riftCanvas = $("#riftCanvas");
  const riftIndexEl = $("#riftIndex");
  const riftBar = $("#riftBar");
  const riftRail = $$("#riftRail button");

  if (rift && riftTrack && riftStage && riftCanvas && riftPanels.length) {
    if (reduceMotion) {
      rift.classList.add("rift--static");
    } else {
      const rctx = riftCanvas.getContext("2d");
      const state = {
        n: riftPanels.length,
        index: 0,
        t: 0,
        v: 0,
        vh: 0,
        trackH: 0,
        raf: 0,
      };
      const K = 24;
      const SEED = 4.137;
      const clamp01 = (value) => Math.min(1, Math.max(0, value));
      const smooth = (a, b, x) => {
        const p = clamp01((x - a) / (b - a));
        return p * p * (3 - 2 * p);
      };

      let sparks = [];
      let riftVisible = true;

      function riftSize() {
        const vh = riftStage.clientHeight || window.innerHeight;
        state.vh = vh;
        state.trackH = Math.round(vh * (1 + state.n * 0.86));
        riftTrack.style.height = `${state.trackH}px`;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        riftCanvas.width = Math.round(riftStage.clientWidth * dpr);
        riftCanvas.height = Math.round(vh * dpr);
      }

      /* one jagged edge of the tear; dir -1 is the left lip, +1 the right */
      function edgeX(y, t, dir) {
        const half = t * 0.56;
        const wobble =
          Math.sin(y * 21 + SEED * 9) * 0.55 +
          Math.sin(y * 47 - SEED * 4.7) * 0.3 +
          Math.sin(y * 9 + SEED * 2.1) * 0.5;
        const amp = 0.02 + t * 0.055;
        return clamp01(0.5 + dir * half + wobble * amp * (0.3 + t));
      }

      function drawSeam() {
        const w = riftCanvas.width;
        const h = riftCanvas.height;
        rctx.clearRect(0, 0, w, h);
        const t = state.t;
        if (t <= 0.01) {
          sparks = [];
          return;
        }

        const dpr = w / Math.max(1, riftStage.clientWidth);
        const glow = Math.sin(clamp01(t) * Math.PI);
        const alpha = glow * (0.72 + Math.sin(performance.now() * 0.01) * 0.18);

        if (sparks.length < 70) {
          for (let i = 0; i < 3; i += 1) {
            const dir = Math.random() < 0.5 ? -1 : 1;
            const y = Math.random();
            sparks.push({
              x: edgeX(y, t, dir) * w + (Math.random() - 0.5) * 26 * dpr,
              y: y * h,
              vx: (Math.random() - 0.5) * 1.5 * dpr,
              vy: (Math.random() - 0.5) * 1.6 * dpr,
              life: 1,
              r: (0.5 + Math.random() * 1.8) * dpr,
            });
          }
        }

        for (const dir of [-1, 1]) {
          rctx.beginPath();
          for (let i = 0; i <= K * 2; i += 1) {
            const y = i / (K * 2);
            const x = edgeX(y, t, dir) * w;
            if (i === 0) rctx.moveTo(x, y * h);
            else rctx.lineTo(x, y * h);
          }
          rctx.strokeStyle =
            dir < 0 ? `rgba(94,242,255,${0.85 * alpha})` : `rgba(255,78,205,${0.85 * alpha})`;
          rctx.lineWidth = 3.5 * dpr;
          rctx.shadowColor = dir < 0 ? "#5ef2ff" : "#ff4ecd";
          rctx.shadowBlur = 26 * dpr;
          rctx.stroke();
          rctx.shadowBlur = 0;
          rctx.lineWidth = 0.9 * dpr;
          rctx.strokeStyle = `rgba(255,255,255,${0.9 * alpha})`;
          rctx.stroke();
        }

        for (let i = sparks.length - 1; i >= 0; i -= 1) {
          const spark = sparks[i];
          spark.life -= 0.016;
          spark.x += spark.vx;
          spark.y += spark.vy;
          spark.vy += 0.008 * dpr;
          if (spark.life <= 0) {
            sparks.splice(i, 1);
            continue;
          }
          rctx.globalAlpha = spark.life * alpha;
          rctx.fillStyle = i % 3 === 0 ? "#5ef2ff" : "#ff4ecd";
          rctx.beginPath();
          rctx.arc(spark.x, spark.y, spark.r * (0.5 + spark.life), 0, Math.PI * 2);
          rctx.fill();
        }
        rctx.globalAlpha = 1;

        if (alpha > 0.2) {
          rctx.globalAlpha = alpha * 0.5;
          for (let i = 0; i < 3; i += 1) {
            const y = (0.2 + Math.random() * 0.6) * h;
            const x = edgeX(y / h, t, -1) * w;
            const len = (0.04 + Math.random() * 0.18) * w;
            rctx.fillStyle = i % 2 ? "rgba(255,255,255,0.6)" : "rgba(94,242,255,0.55)";
            rctx.fillRect(x - len * 0.5, y, len, 1 * dpr);
          }
          rctx.globalAlpha = 1;
        }
      }

      function applyRift() {
        const n = state.n;
        const slot = state.v * n;
        const index = Math.min(n - 1, Math.max(0, Math.floor(slot)));
        const local = slot - index;
        let t = index >= n - 1 ? 0 : smooth(0.42, 1, local);
        if (t > 0.999) t = 0.999;

        state.index = index;
        state.t = t;
        riftStage.style.setProperty("--rift", t.toFixed(3));

        riftPanels.forEach((panel, i) => {
          panel.classList.toggle("is-active", i === index);
          panel.classList.toggle("is-next", i === index + 1 && t > 0.002);
        });

        const next = riftPanels[index + 1];
        if (next) {
          if (t > 0.002) {
            const points = [];
            for (let i = 0; i <= K; i += 1) {
              const y = i / K;
              points.push(`${(edgeX(y, t, -1) * 100).toFixed(2)}% ${(y * 100).toFixed(2)}%`);
            }
            for (let i = K; i >= 0; i -= 1) {
              const y = i / K;
              points.push(`${(edgeX(y, t, 1) * 100).toFixed(2)}% ${(y * 100).toFixed(2)}%`);
            }
            next.style.clipPath = `polygon(${points.join(",")})`;
          } else {
            next.style.clipPath = "inset(0 50% 0 50%)";
          }
        }

        if (riftIndexEl) riftIndexEl.textContent = String(index + 1).padStart(2, "0");
        if (riftBar) riftBar.style.width = `${(state.v * 100).toFixed(1)}%`;
        riftRail.forEach((button, i) => {
          button.classList.toggle("is-on", i === index);
          button.setAttribute("aria-selected", i === index ? "true" : "false");
        });
      }

      function updateRift() {
        state.raf = 0;
        const rect = riftTrack.getBoundingClientRect();
        const total = Math.max(1, state.trackH - state.vh);
        const scrolled = Math.min(total, Math.max(0, -rect.top));
        state.v = scrolled / total;
        applyRift();
      }

      function requestRift() {
        if (state.raf) return;
        state.raf = requestAnimationFrame(updateRift);
      }

      function riftLoop() {
        if (!riftVisible || document.hidden) {
          requestAnimationFrame(riftLoop);
          return;
        }
        drawSeam();
        requestAnimationFrame(riftLoop);
      }

      riftSize();
      applyRift();
      requestAnimationFrame(riftLoop);

      window.addEventListener("scroll", requestRift, { passive: true });
      window.addEventListener("resize", () => {
        riftSize();
        requestRift();
      });

      new IntersectionObserver(
        (entries) => {
          for (const entry of entries) riftVisible = entry.isIntersecting;
        },
        { rootMargin: "240px" }
      ).observe(rift);

      riftRail.forEach((button, i) => {
        button.addEventListener("click", () => {
          const top = riftTrack.getBoundingClientRect().top + window.scrollY;
          const total = Math.max(1, state.trackH - state.vh);
          window.scrollTo({
            top: top + total * (i / state.n),
            behavior: "smooth",
          });
        });
      });
    }
  }
})();