/* ==========================================================================
   Studio core — the observation deck for the same checkpoints and agents the
   rest of the page uses. Every panel either shows a measured value or says it
   is unavailable. Where a visual is decorative it is labelled as such.
   ========================================================================== */

(() => {
  "use strict";

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const store = {
    get(key, fallback) {
      try {
        const raw = localStorage.getItem("laptopgpt.studio." + key);
        return raw ? JSON.parse(raw) : fallback;
      } catch {
        return fallback;
      }
    },
    set(key, value) {
      try {
        localStorage.setItem("laptopgpt.studio." + key, JSON.stringify(value));
      } catch {
        /* private mode: settings simply do not persist */
      }
    },
  };

  const esc = (value) =>
    String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const el = (html) => {
    const template = document.createElement("template");
    template.innerHTML = html.trim();
    return template.content.firstElementChild;
  };

  const nf = (value) => (value === null || value === undefined || Number.isNaN(value) ? "—" : Number(value).toLocaleString());
  const bytes = (value) => {
    if (!value && value !== 0) return "—";
    const units = ["B", "KB", "MB", "GB"];
    let index = 0;
    let size = Number(value);
    while (size >= 1024 && index < units.length - 1) {
      size /= 1024;
      index += 1;
    }
    return `${size.toFixed(index ? 1 : 0)} ${units[index]}`;
  };
  const ms = (value) => (value === null || value === undefined ? "—" : value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`);
  const pct = (value) => (value === null || value === undefined ? "—" : `${Math.round(value)}%`);
  const ago = (seconds) => {
    if (seconds === null || seconds === undefined) return "unknown";
    if (seconds < 90) return `${Math.round(seconds)} s ago`;
    if (seconds < 5400) return `${Math.round(seconds / 60)} min ago`;
    if (seconds < 172800) return `${Math.round(seconds / 3600)} h ago`;
    return `${Math.round(seconds / 86400)} d ago`;
  };

  async function api(path, body, method) {
    const options = { method: method || (body === undefined ? "GET" : "POST"), headers: {} };
    if (body !== undefined) {
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(body);
    }
    const response = await fetch(path, options);
    if (!response.ok) throw new Error(`${path} → HTTP ${response.status}`);
    return response.json();
  }

  async function streamSse(path, body, onFrame, signal) {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    if (!response.ok || !response.body) throw new Error(`${path} → HTTP ${response.status}`);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let split;
      while ((split = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, split);
        buffer = buffer.slice(split + 2);
        for (const line of frame.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload) continue;
          try {
            onFrame(JSON.parse(payload));
          } catch {
            /* partial frame; the next chunk completes it */
          }
        }
      }
    }
  }

  /* ------------------------------------------------------------------------
     Soundboard + soundtrack. Off by default, never autoplays, and silent when
     the OS asks for reduced motion.
     --------------------------------------------------------------------- */
  const AUDIO_KEY = "sound";
  const Sound = {
    config: store.get(AUDIO_KEY, { on: false, volume: 0.16, events: { start: true, first: true, done: true, handoff: true, error: true } }),
    ctx: null,
    ensure() {
      if (!this.ctx) {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (!Ctx) return null;
        this.ctx = new Ctx();
      }
      if (this.ctx.state === "suspended") this.ctx.resume().catch(() => {});
      return this.ctx;
    },
    save() {
      store.set(AUDIO_KEY, this.config);
      document.dispatchEvent(new CustomEvent("studio:sound", { detail: this.config }));
    },
    tone(frequency, duration, shape, gain) {
      const ctx = this.ensure();
      if (!ctx) return;
      const osc = ctx.createOscillator();
      const amp = ctx.createGain();
      osc.type = shape || "sine";
      osc.frequency.value = frequency;
      amp.gain.value = 0;
      osc.connect(amp);
      amp.connect(ctx.destination);
      const now = ctx.currentTime;
      const peak = Math.max(0.0005, (gain ?? 0.2) * this.config.volume);
      amp.gain.linearRampToValueAtTime(peak, now + 0.015);
      amp.gain.exponentialRampToValueAtTime(0.0001, now + duration);
      osc.start(now);
      osc.stop(now + duration + 0.02);
    },
    play(event) {
      if (!this.config.on || !this.config.events[event]) return;
      if (reduceMotion && event !== "done") return; // reduced motion asked for calm
      const map = { start: [330, 0.09, "triangle"], first: [494, 0.12, "sine"], done: [659, 0.22, "sine"], handoff: [392, 0.16, "triangle"], error: [196, 0.3, "sawtooth"] };
      const [frequency, duration, shape] = map[event] || map.start;
      this.tone(frequency, duration, shape, 0.18);
    },
  };

  /* ------------------------------------------------------------------------ */

  const views = new Map();
  let active = null;
  let activeLeave = null;

  function stage() {
    return document.getElementById("studioStage");
  }

  function register(name, view) {
    views.set(name, view);
  }

  function setLive(text) {
    const node = document.getElementById("stLive");
    if (node) node.textContent = text;
  }

  async function show(name, options) {
    const view = views.get(name);
    const host = stage();
    if (!view || !host) return;
    if (activeLeave) {
      try {
        activeLeave();
      } catch {
        /* a view's cleanup must not block the next view */
      }
      activeLeave = null;
    }
    active = name;
    document.querySelectorAll(".studio-rail [data-view]").forEach((button) => {
      button.classList.toggle("is-on", button.dataset.view === name);
      button.setAttribute("aria-selected", button.dataset.view === name ? "true" : "false");
    });
    host.innerHTML = "";
    host.scrollTop = 0;
    setLive(view.label ? view.label.toLowerCase() : name);
    try {
      activeLeave = await view.render(host, options || {});
    } catch (error) {
      host.innerHTML = `<div class="st-state is-error"><b>${esc(name)} could not start</b><p>${esc(error.message || error)}</p></div>`;
    }
  }

  function panel(title, subtitle, body, extra) {
    return `<article class="st-panel ${extra || ""}">
      <header class="st-panel-head"><h3>${title}</h3>${subtitle ? `<span>${subtitle}</span>` : ""}</header>
      ${body}
    </article>`;
  }

  function state(message, kind, hint) {
    return `<div class="st-state ${kind ? "is-" + kind : ""}"><b>${message}</b>${hint ? `<p>${hint}</p>` : ""}</div>`;
  }

  function busy(text) {
    return `<div class="st-state is-busy"><i class="st-spin" aria-hidden="true"></i>${esc(text || "working…")}</div>`;
  }

  /* ======================================================================
     Observatory — live readings from /api/observatory
     ====================================================================== */
  register("observatory", {
    label: "Observatory",
    async render(host) {
      host.innerHTML = `<div class="st-loading">${busy("reading this machine…")}</div>`;
      let timer = null;
      let disposed = false;

      const draw = (data) => {
        const ckpt = data.checkpoint || {};
        const cpu = data.cpu || {};
        const memory = data.memory || {};
        const proc = data.process || {};
        const labels = (data.agents && data.agents.labels) || {};
        const activeAgent = data.agents && data.agents.active;
        const history = (data.generation && data.generation.history) || [];
        const last = data.generation && data.generation.last;

        const bars = history.slice(-16).map((row, index) => {
          const height = Math.min(100, Math.max(6, Math.log10((row.ms || 1) + 1) * 26));
          return `<i style="height:${height}%" title="${esc(row.agent)} · ${esc(row.engine)} · ${ms(row.ms)}"></i>`;
        }).join("");

        host.innerHTML = `
          <div class="st-grid st-grid-4">
            ${panel("checkpoint", ckpt.name ? `${ckpt.name} · step ${nf(ckpt.step)}` : "unavailable", `
              <dl class="st-kv">
                <div><dt>parameters</dt><dd>${ckpt.params ? (ckpt.params / 1e6).toFixed(2) + "M" : "—"}</dd></div>
                <div><dt>layers · width</dt><dd>${nf(ckpt.n_layer)} · ${nf(ckpt.n_embd)}</dd></div>
                <div><dt>context</dt><dd>${nf(ckpt.block_size)} tokens</dd></div>
                <div><dt>vocab</dt><dd>${nf(ckpt.vocab_size)}</dd></div>
                <div><dt>dataset</dt><dd>${esc(ckpt.dataset || "—")}</dd></div>
                <div><dt>best val loss</dt><dd>${ckpt.best_val_loss === null || ckpt.best_val_loss === undefined ? "—" : ckpt.best_val_loss.toFixed(3)}</dd></div>
              </dl>
              ${ckpt.available ? "" : state("No checkpoint loaded", "error", esc(ckpt.error || ""))}
            `)}
            ${panel("this machine", data.cpu ? `${cpu.logical} logical · ${cpu.physical} physical` : "readings unavailable", `
              <dl class="st-kv">
                <div><dt>cpu load</dt><dd>${pct(cpu.percent)}</dd></div>
                <div><dt>memory used</dt><dd>${pct(memory.percent)} <small>${bytes(memory.used)} / ${bytes(memory.total)}</small></dd></div>
                <div><dt>server rss</dt><dd>${bytes(proc.rss)}</dd></div>
                <div><dt>threads</dt><dd>${nf(proc.threads)}</dd></div>
                <div><dt>uptime</dt><dd>${ago(data.server.uptime_s)}</dd></div>
                <div><dt>api requests</dt><dd>${nf(data.server.requests)}</dd></div>
              </dl>
              ${(data.notes || []).map((note) => `<p class="st-note">${esc(note)}</p>`).join("")}
            `)}
            ${panel("generation", last ? `last: ${esc(last.engine)}` : "no run yet this boot", `
              <div class="st-big">${nf(data.generation.tokens_total)}<small>tokens generated</small></div>
              <div class="st-bars" aria-hidden="true">${bars || "<i style='height:8%'></i><i style='height:8%'></i><i style='height:8%'></i>"}</div>
              <p class="st-fine">Each bar is one recorded request, height = log of its latency. ${history.length ? "" : "No requests yet."}</p>
            `)}
            ${panel("active agent", activeAgent ? esc(activeAgent.agent) : "idle", `
              <ul class="st-engines">
                ${Object.entries(labels).map(([name, label]) => `<li><span>${esc(name)}</span><b>${esc(label)}</b></li>`).join("")}
              </ul>
              <p class="st-fine">Backend: ${data.agents.cloud && data.agents.cloud.available ? "cloud provider keyed, local models on standby" : "local models only"}${
                data.vision && data.vision.available ? "" : " · no local vision model"
              }.</p>
            `)}
          </div>
          <p class="st-footnote">Readings refresh every 4 s. CPU is a 150 ms sample; memory is the whole machine. Nothing here is simulated.</p>
        `;
      };

      const tick = async () => {
        try {
          const data = await api("/api/observatory");
          if (!disposed) draw(data);
        } catch (error) {
          if (!disposed) host.innerHTML = state("The server is not answering", "error", esc(error.message));
        }
      };

      await tick();
      timer = setInterval(tick, 4000);
      return () => {
        disposed = true;
        if (timer) clearInterval(timer);
      };
    },
  });

  /* ======================================================================
     Replay — recorded metrics only, scrubber included
     ====================================================================== */
  register("replay", {
    label: "Training replay",
    async render(host) {
      host.innerHTML = busy("reading checkpoints/metrics.csv…");
      let data;
      try {
        data = await api("/api/replay");
      } catch (error) {
        host.innerHTML = state("Metrics could not be read", "error", esc(error.message));
        return;
      }
      if (!data.rows || !data.rows.length) {
        host.innerHTML = state("No recorded metrics yet", "empty", esc(data.note || "checkpoints/metrics.csv is missing or empty."));
        return;
      }

      const rows = data.rows;
      const width = 960;
      const height = 300;
      const pad = { left: 44, right: 18, top: 18, bottom: 34 };
      const losses = rows.flatMap((row) => [row.train_loss, row.val_loss]);
      const min = Math.min(...losses) - 0.2;
      const max = Math.max(...losses) + 0.2;
      const x = (index) => pad.left + (index / Math.max(1, rows.length - 1)) * (width - pad.left - pad.right);
      const y = (value) => pad.top + (1 - (value - min) / (max - min || 1)) * (height - pad.top - pad.bottom);
      const path = (key) => rows.map((row, index) => `${index ? "L" : "M"}${x(index).toFixed(1)},${y(row[key]).toFixed(1)}`).join(" ");

      host.innerHTML = `
        <div class="st-grid st-grid-2">
          ${panel("recorded loss", `${rows.length} logged points`, `
            <svg class="st-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Training and validation loss by step">
              <defs>
                <linearGradient id="stTrain" x1="0" x2="1"><stop offset="0" stop-color="#5ef2ff"/><stop offset="1" stop-color="#8b5cf6"/></linearGradient>
              </defs>
              ${[0, 0.25, 0.5, 0.75, 1].map((f) => `<line class="st-grid-line" x1="${pad.left}" x2="${width - pad.right}" y1="${y(min + (max - min) * f)}" y2="${y(min + (max - min) * f)}"/><text class="st-axis" x="8" y="${y(min + (max - min) * f) + 4}">${(min + (max - min) * f).toFixed(1)}</text>`).join("")}
              <path class="st-line st-line-train" d="${path("train_loss")}" stroke="url(#stTrain)"/>
              <path class="st-line st-line-val" d="${path("val_loss")}"/>
              <circle id="stReplayDot" r="4.5" fill="#c8ff4d"/>
            </svg>
            <div class="st-legend"><span><i class="swatch train"></i>train</span><span><i class="swatch val"></i>validation</span></div>
            <label class="st-field"><span>scrub recorded steps <b id="stReplayStep">${nf(rows[0].step)}</b></span>
              <input type="range" id="stReplayRange" min="0" max="${rows.length - 1}" step="1" value="0" />
            </label>
            <dl class="st-kv st-kv-inline" id="stReplayReadout"></dl>
            <p class="st-footnote">${esc(data.note)} · metrics file updated ${esc(ago(data.metrics_age_s))}.</p>
          `)}
          <div class="st-stack">
            ${panel("checkpoints on disk", `${(data.checkpoints || []).length} files`, `
              <ul class="st-ckpts">
                ${(data.checkpoints || []).map((c) => `<li><b>${esc(c.name)}</b><span>step ${nf(c.step)} · val ${c.best_val_loss === null ? "—" : c.best_val_loss.toFixed(3)}</span><time>${esc(ago(Math.max(0, (Date.now() / 1000) - (c.mtime || 0))))}</time></li>`).join("")}
              </ul>
            `)}
            ${panel("sample output", "generated now, not recorded", `
              <p class="st-fine">The training log stores no text samples. Ask a checkpoint for a completion and it will be labelled as a fresh run.</p>
              <div class="st-row">
                <button class="btn btn-ghost" id="stReplaySample" type="button">Generate from the nearest checkpoint</button>
              </div>
              <pre class="st-pre" id="stReplayOut" hidden></pre>
            `)}
          </div>
        </div>`;

      const range = host.querySelector("#stReplayRange");
      const dot = host.querySelector("#stReplayDot");
      const readout = host.querySelector("#stReplayReadout");
      const stepLabel = host.querySelector("#stReplayStep");

      const paint = () => {
        const index = Number(range.value);
        const row = rows[index];
        stepLabel.textContent = nf(row.step);
        dot.setAttribute("cx", x(index));
        dot.setAttribute("cy", y(row.val_loss));
        readout.innerHTML = `
          <div><dt>step</dt><dd>${nf(row.step)}</dd></div>
          <div><dt>train</dt><dd>${row.train_loss.toFixed(3)}</dd></div>
          <div><dt>val</dt><dd>${row.val_loss.toFixed(3)}</dd></div>
          <div><dt>lr</dt><dd>${row.lr.toExponential(2)}</dd></div>
          <div><dt>throughput</dt><dd>${nf(row.tok_per_s)} tok/s</dd></div>
          <div><dt>elapsed</dt><dd>${ms((row.elapsed_s || 0) * 1000)}</dd></div>`;
      };
      range.addEventListener("input", paint);
      paint();

      host.querySelector("#stReplaySample").addEventListener("click", async (event) => {
        const button = event.currentTarget;
        const out = host.querySelector("#stReplayOut");
        const index = Number(range.value);
        const row = rows[index];
        const nearest = (data.checkpoints || [])
          .filter((c) => c.step !== null && c.step !== undefined)
          .sort((a, b) => Math.abs(a.step - row.step) - Math.abs(b.step - row.step))[0];
        button.disabled = true;
        button.textContent = "running…";
        out.hidden = false;
        out.textContent = nearest ? `Loading ${nearest.name} …` : "No checkpoint matches this step.";
        if (!nearest) {
          button.disabled = false;
          button.textContent = "Generate from the nearest checkpoint";
          return;
        }
        try {
          const result = await api("/api/checkpoints/compare", { prompt: "ROMEO:", checkpoints: [nearest.name], max_new_tokens: 80, temperature: 0.8 });
          const entry = result.results[0];
          out.textContent = entry.ok
            ? `${entry.text}\n\n— ${nearest.name} (step ${nf(entry.step)}), generated now in ${ms(entry.ms)}`
            : `failed: ${entry.error}`;
        } catch (error) {
          out.textContent = `failed: ${error.message}`;
        }
        button.disabled = false;
        button.textContent = "Generate from the nearest checkpoint";
      });
    },
  });

  /* ======================================================================
     Checkpoint time machine
     ====================================================================== */
  register("timemachine", {
    label: "Time machine",
    async render(host) {
      host.innerHTML = busy("listing checkpoints…");
      let list;
      try {
        list = (await api("/api/checkpoints")).checkpoints || [];
      } catch (error) {
        host.innerHTML = state("Checkpoints could not be listed", "error", esc(error.message));
        return;
      }
      if (!list.length) {
        host.innerHTML = state("No checkpoints on disk", "empty", "Train one first: python -m gpt.train --preset shakespeare");
        return;
      }
      const preferred = list.filter((c) => ["best.pt", "final.pt"].includes(c.name)).map((c) => c.name);
      host.innerHTML = `
        <div class="st-grid st-grid-2">
          ${panel("pick checkpoints", `${list.length} on disk · up to 4 per run`, `
            <div class="st-check-list">
              ${list.map((c) => `<label class="st-check"><input type="checkbox" value="${esc(c.name)}" ${preferred.includes(c.name) ? "checked" : ""}/>
                <span><b>${esc(c.name)}</b><small>step ${nf(c.step)} · ${c.n_layer} layers · ${bytes(c.bytes)} · ${c.best_val_loss === null ? "no val loss" : "val " + c.best_val_loss.toFixed(3)}</small></span></label>`).join("")}
            </div>
            <label class="st-field"><span>prompt</span><textarea id="stTmPrompt" rows="3" spellcheck="false">ROMEO:</textarea></label>
            <label class="st-field"><span>tokens <b id="stTmTokensVal">60</b></span><input type="range" id="stTmTokens" min="20" max="120" step="10" value="60"/></label>
            <div class="st-row">
              <button class="btn btn-primary" id="stTmRun" type="button">Compare responses</button>
              <span class="st-fine">Each checkpoint loads from disk (~1 s for 78 MB) and generates on this CPU. Nothing is written back.</span>
            </div>
          `)}
          ${panel("results", "generated live, same prompt", `<div id="stTmResults">${state("Pick at least two checkpoints", "empty")}</div>`)}
        </div>`;

      const tokens = host.querySelector("#stTmTokens");
      tokens.addEventListener("input", () => (host.querySelector("#stTmTokensVal").textContent = tokens.value));

      host.querySelector("#stTmRun").addEventListener("click", async (event) => {
        const button = event.currentTarget;
        const chosen = Array.from(host.querySelectorAll(".st-check input:checked")).map((input) => input.value).slice(0, 4);
        const results = host.querySelector("#stTmResults");
        if (!chosen.length) {
          results.innerHTML = state("Pick at least one checkpoint", "empty");
          return;
        }
        button.disabled = true;
        const label = button.textContent;
        button.textContent = "loading + generating…";
        results.innerHTML = busy(`running ${chosen.length} checkpoint(s) one after another — expect a few seconds each`);
        try {
          const data = await api("/api/checkpoints/compare", {
            prompt: host.querySelector("#stTmPrompt").value || "ROMEO:",
            checkpoints: chosen,
            max_new_tokens: Number(tokens.value),
            temperature: 0.8,
          });
          results.innerHTML = data.results.map((row) => `
            <article class="st-result ${row.ok ? "" : "is-bad"}">
              <header><b>${esc(row.name)}</b><span>${row.ok ? `step ${nf(row.step)} · ${row.tokens} tokens · ${ms(row.ms)}` : "failed"}</span></header>
              <pre>${esc(row.ok ? row.text : row.error)}</pre>
            </article>`).join("");
        } catch (error) {
          results.innerHTML = state("Compare failed", "error", esc(error.message));
        }
        button.disabled = false;
        button.textContent = label;
      });
    },
  });

  /* ======================================================================
     Agent arena
     ====================================================================== */
  register("arena", {
    label: "Agent arena",
    async render(host) {
      host.innerHTML = `
        <div class="st-grid st-grid-2">
          ${panel("one prompt, several agents", "each failure isolated", `
            <label class="st-field"><span>prompt</span><textarea id="stArenaPrompt" rows="4" spellcheck="false">What does this checkpoint actually know about RoPE?</textarea></label>
            <div class="st-row st-checks" role="group" aria-label="Agents">
              <label class="st-chip"><input type="checkbox" value="chat" checked/> Chat</label>
              <label class="st-chip"><input type="checkbox" value="research" checked/> Research</label>
              <label class="st-chip"><input type="checkbox" value="code" checked/> Code</label>
            </div>
            <div class="st-row"><button class="btn btn-primary" id="stArenaRun" type="button">Run the arena</button>
            <span class="st-fine">Code results are proposed, never executed here.</span></div>
          `)}
          ${panel("scoreboard", "engine · latency · sources", `<div id="stArenaOut">${state("Nothing has run yet", "empty")}</div>`)}
        </div>`;

      host.querySelector("#stArenaRun").addEventListener("click", async (event) => {
        const button = event.currentTarget;
        const agents = Array.from(host.querySelectorAll(".st-checks input:checked")).map((input) => input.value);
        const out = host.querySelector("#stArenaOut");
        if (!agents.length) {
          out.innerHTML = state("Choose at least one agent", "empty");
          return;
        }
        button.disabled = true;
        button.textContent = "running…";
        out.innerHTML = busy("agents run one at a time on this machine");
        Sound.play("start");
        try {
          const data = await api("/api/arena", { prompt: host.querySelector("#stArenaPrompt").value, agents });
          out.innerHTML = data.results.map((row) => `
            <article class="st-result ${row.ok ? "" : "is-bad"}">
              <header><b>${esc(row.agent)}</b><span>${esc(row.engine)} · ${ms(row.ms)}</span></header>
              ${row.code ? `<pre>${esc(row.code)}</pre>` : `<p>${esc(row.error || row.text || "(empty)")}</p>`}
              ${row.sources && row.sources.length ? `<footer>sources: ${row.sources.map(esc).join(", ")}</footer>` : ""}
            </article>`).join("");
          Sound.play("done");
        } catch (error) {
          out.innerHTML = state("Arena failed", "error", esc(error.message));
          Sound.play("error");
        }
        button.disabled = false;
        button.textContent = "Run the arena";
      });
    },
  });

  /* ======================================================================
     Local knowledge map
     ====================================================================== */
  register("knowledge", {
    label: "Knowledge map",
    async render(host) {
      host.innerHTML = busy("reading project documents…");
      let data;
      try {
        data = await api("/api/knowledge");
      } catch (error) {
        host.innerHTML = state("The map could not be built", "error", esc(error.message));
        return;
      }
      if (!data.available) {
        host.innerHTML = state("The map could not be built", "error", esc(data.error || "unknown error"));
        return;
      }

      host.innerHTML = `
        <div class="st-map-wrap">
          <svg class="st-map" id="stMap" viewBox="0 0 900 470" role="img" aria-label="Map of project documents and topics"></svg>
          <aside class="st-inspector" id="stInspector">${state("Select a node", "empty", "Documents ring the outside; shared topics sit inside. Click any node to read its real excerpt.")}</aside>
        </div>
        <p class="st-footnote">${esc(data.note)} · ${data.sources.length} documents, ${data.topics.length} shared topics, ${data.chunks.length} passages.</p>`;

      const svg = host.querySelector("#stMap");
      const inspector = host.querySelector("#stInspector");
      const cx = 450;
      const cy = 230;
      const radius = 190;
      const sources = data.sources;
      const topics = data.topics;

      const sourceNode = sources.map((source, index) => {
        const angle = (index / sources.length) * Math.PI * 2 - Math.PI / 2;
        return { ...source, x: cx + Math.cos(angle) * (radius + 40), y: cy + Math.sin(angle) * (radius + 40), kind: "source" };
      });
      const topicNode = topics.map((topic, index) => {
        const ring = index < 8 ? 62 : 122;
        const angle = (index / Math.max(1, topics.length)) * Math.PI * 2.4 + index * 0.7;
        return { ...topic, x: cx + Math.cos(angle) * ring, y: cy + Math.sin(angle) * ring * 0.78, kind: "topic" };
      });

      const edges = topicNode.flatMap((topic) =>
        topic.sources.map((name) => {
          const source = sourceNode.find((node) => node.name === name);
          return source ? `<line class="st-edge" x1="${topic.x}" y1="${topic.y}" x2="${source.x}" y2="${source.y}"/>` : "";
        })
      ).join("");

      svg.innerHTML = `
        ${edges}
        ${sourceNode.map((node) => `<g class="st-node is-source" data-kind="source" data-name="${esc(node.name)}" tabindex="0" role="button">
            <circle cx="${node.x}" cy="${node.y}" r="7"/>
            <text x="${node.x}" y="${node.y + 22}" text-anchor="middle">${esc(node.name)}</text></g>`).join("")}
        ${topicNode.map((node) => `<g class="st-node is-topic" data-kind="topic" data-name="${esc(node.label)}" tabindex="0" role="button">
            <circle cx="${node.x}" cy="${node.y}" r="${4 + Math.min(6, node.count)}"/>
            <text x="${node.x}" y="${node.y - 12}" text-anchor="middle">${esc(node.label)}</text></g>`).join("")}`;

      const inspect = (kind, name) => {
        const chunks = data.chunks.filter((chunk) => (kind === "source" ? chunk.source === name : JSON.stringify(chunk).toLowerCase().includes(name) && chunk.excerpt.toLowerCase().includes(name)));
        const related = kind === "source" ? data.topics.filter((topic) => topic.sources.includes(name)) : data.topics.find((topic) => topic.label === name);
        inspector.innerHTML = `
          <h4>${esc(kind === "source" ? name : "#" + name)}</h4>
          <p class="st-fine">${kind === "source" ? `${chunks.length} passages on disk` : `appears in ${(related.sources || []).length} documents: ${(related.sources || []).map(esc).join(", ")}`}</p>
          ${chunks.slice(0, 4).map((chunk) => `<article class="st-excerpt"><header>${esc(chunk.source)} · ${nf(chunk.chars)} chars</header><p>${esc(chunk.excerpt)}…</p></article>`).join("") || state("No excerpt found", "empty", "This node has no passage in the first 160 chunks.")}`;
      };

      svg.querySelectorAll(".st-node").forEach((node) => {
        const run = () => {
          svg.querySelectorAll(".st-node").forEach((other) => other.classList.remove("is-on"));
          node.classList.add("is-on");
          inspect(node.dataset.kind, node.dataset.name);
        };
        node.addEventListener("click", run);
        node.addEventListener("keydown", (event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            run();
          }
        });
      });
    },
  });

  /* ======================================================================
     Model X-ray — real attention, or an explicit refusal
     ====================================================================== */
  register("xray", {
    label: "Model X-ray",
    async render(host) {
      host.innerHTML = `
        <div class="st-grid st-grid-2">
          ${panel("attention, measured", "one forward pass", `
            <label class="st-field"><span>prompt (max 64 tokens)</span><textarea id="stXrayText" rows="3" spellcheck="false">ROMEO: but soft</textarea></label>
            <div class="st-row"><button class="btn btn-primary" id="stXrayRun" type="button">Look inside</button></div>
            <p class="st-fine" id="stXrayNote">The checkpoint is 6.5M parameters; its attention is small enough to read directly. This is not a diagram of what attention “should” look like — it is the weights from a real pass.</p>
          `)}
          ${panel("layer", "mean over query heads", `<div id="stXrayOut">${state("Run it to see a layer", "empty")}</div><div id="stXrayLayers" class="st-layer-tabs"></div>`)}
        </div>`;

      const out = host.querySelector("#stXrayOut");
      const tabs = host.querySelector("#stXrayLayers");
      let layers = null;

      const paint = (index) => {
        const layer = layers[index];
        const matrix = layer.matrix;
        const size = matrix.length;
        const cell = Math.max(8, Math.floor(360 / size));
        out.innerHTML = `
          <div class="st-heat" style="grid-template-columns:repeat(${size}, ${cell}px)">
            ${matrix.flatMap((row, y) => row.map((value, x) => `<i style="width:${cell}px;height:${cell}px;--v:${value.toFixed(3)};background:rgba(94,242,255,${(Math.pow(value, 0.45)).toFixed(3)})" title="row ${y} → col ${x}: ${value.toFixed(3)}"></i>`)).join("")}
          </div>
          <div class="st-heat-axis">${layers.tokensMeta.map((token) => `<span>${esc(token)}</span>`).join("")}</div>
          <p class="st-fine">Layer ${index + 1} of ${layers.length}. Row = the token doing the looking, column = the token looked at. Causal: nothing looks forward.</p>`;
      };

      tabs.addEventListener("click", (event) => {
        const button = event.target.closest("button");
        if (!button) return;
        tabs.querySelectorAll("button").forEach((other) => other.classList.toggle("is-on", other === button));
        paint(Number(button.dataset.layer));
      });

      host.querySelector("#stXrayRun").addEventListener("click", async (event) => {
        const button = event.currentTarget;
        button.disabled = true;
        button.textContent = "reading weights…";
        out.innerHTML = busy("forward pass on this CPU");
        try {
          const data = await api("/api/xray", { text: host.querySelector("#stXrayText").value, max_tokens: 48 });
          if (!data.available) {
            out.innerHTML = state("Attention data is unavailable", "error", esc(data.error));
            tabs.innerHTML = "";
          } else {
            layers = data.layers;
            layers.tokensMeta = data.tokens;
            tabs.innerHTML = data.layers.map((layer, index) => `<button type="button" data-layer="${index}" class="${index === 0 ? "is-on" : ""}">L${index + 1}</button>`).join("");
            paint(0);
            host.querySelector("#stXrayNote").textContent = data.note;
          }
        } catch (error) {
          out.innerHTML = state("X-ray failed", "error", esc(error.message));
        }
        button.disabled = false;
        button.textContent = "Look inside";
      });
    },
  });

  /* ------------------------------------------------------------------------ */

  window.Studio = {
    api,
    streamSse,
    register,
    show,
    el,
    esc,
    nf,
    bytes,
    ms,
    pct,
    ago,
    panel,
    state,
    busy,
    store,
    Sound,
    reduceMotion,
    setLive,
    stage,
  };

  function boot() {
    const rail = document.querySelector(".studio-rail");
    if (!rail) return;
    rail.addEventListener("click", (event) => {
      const button = event.target.closest("[data-view]");
      if (button) show(button.dataset.view);
    });
    const first = rail.querySelector("[data-view]");
    if (first) show(first.dataset.view);

    const mute = document.getElementById("stSound");
    if (mute) {
      const sync = () => {
        mute.setAttribute("aria-pressed", Sound.config.on ? "true" : "false");
        mute.textContent = Sound.config.on ? "♪ sound on" : "♪ sound off";
      };
      sync();
      mute.addEventListener("click", () => {
        Sound.config.on = !Sound.config.on;
        if (Sound.config.on) {
          Sound.ensure();
          Sound.tone(523, 0.12, "sine", 0.18);
        }
        Sound.save();
        sync();
      });
      document.addEventListener("studio:sound", sync);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
