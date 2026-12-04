/* ==========================================================================
   Studio part two — the instruments that combine agents, sound and local
   state. Same rule as part one: measured values are labelled, decorative
   visuals say so, and nothing runs generated code without a click.
   ========================================================================== */

(() => {
  "use strict";

  const S = window.Studio;
  if (!S) return;
  const { esc, el, nf, panel, state, busy, api, streamSse, store, Sound, reduceMotion } = S;

  /* ======================================================================
     Signal — prompt waveform + token constellation + soundboard settings
     ====================================================================== */
  S.register("signal", {
    label: "Signal",
    async render(host) {
      host.innerHTML = `
        <div class="st-grid st-grid-2">
          ${panel("prompt waveform", "decorative, driven by measured token arrival", `
            <label class="st-field"><span>prompt</span><textarea id="stSigPrompt" rows="3" spellcheck="false">Explain grouped-query attention in two sentences.</textarea></label>
            <div class="st-row">
              <button class="btn btn-primary" id="stSigRun" type="button">Stream it</button>
              <button class="btn btn-ghost" id="stSigStop" type="button" disabled>Stop</button>
            </div>
            <canvas class="st-canvas" id="stWave" width="720" height="150" aria-label="Decorative waveform reacting to token arrival"></canvas>
            <p class="st-fine">The wave expands once per token that actually arrives, and its amplitude decays between tokens. It is an activity display, not a reading of hidden model state.</p>
          `)}
          ${panel("token constellation", "one particle per token, no probability claim", `
            <canvas class="st-canvas" id="stStars" width="720" height="240" aria-label="Decorative particle constellation, one particle per token"></canvas>
            <p class="st-fine" id="stSigNote">Particles are sized by the character length of the token that produced them. This backend streams text without per-token probabilities, so nothing here represents confidence.</p>
          `)}
        </div>
        ${panel("soundboard", "muted by default · never autoplays", `
          <div class="st-grid st-grid-3">
            <div>
              <label class="st-check"><input type="checkbox" id="stSndOn"/> Enable event tones</label>
              <label class="st-field"><span>volume <b id="stSndVolVal">${Math.round(Sound.config.volume * 100)}%</b></span><input type="range" id="stSndVol" min="0" max="100" step="5" value="${Math.round(Sound.config.volume * 100)}"/></label>
            </div>
            <div class="st-checks" role="group" aria-label="Which events make a sound">
              ${Object.keys(Sound.config.events).map((key) => `<label class="st-chip"><input type="checkbox" data-snd="${key}" ${Sound.config.events[key] ? "checked" : ""}/> ${key}</label>`).join("")}
            </div>
            <div class="st-fine">
              <p>request start → a low triangle; first token → a sine; completed → a higher note; error → a short saw. Handoffs get their own tone.</p>
              <p>${reduceMotion ? "Reduced motion is on in this browser, so only completion tones play." : "Reduced motion is off, so every enabled event plays."} Sounds are skipped when the tab is hidden.</p>
            </div>
          </div>
        `)}`;

      const wave = host.querySelector("#stWave");
      const stars = host.querySelector("#stStars");
      const wctx = wave.getContext("2d");
      const sctx = stars.getContext("2d");
      const particles = [];
      let energy = 0;
      let raf = null;
      let reading = 0;
      let tokens = 0;
      let startedAt = 0;
      let controller = null;

      const draw = () => {
        const width = wave.width;
        const height = wave.height;
        wctx.clearRect(0, 0, width, height);
        wctx.strokeStyle = "rgba(94,242,255,0.85)";
        wctx.lineWidth = 1.6;
        wctx.beginPath();
        const phase = performance.now() / 260;
        for (let x = 0; x <= width; x += 3) {
          const taper = Math.sin((x / width) * Math.PI);
          const y = height / 2 + Math.sin(x * 0.028 + phase) * 8 * (0.35 + energy * 1.8) * taper + Math.sin(x * 0.09 - phase * 1.7) * 4 * energy * taper;
          if (x === 0) wctx.moveTo(x, y);
          else wctx.lineTo(x, y);
        }
        wctx.stroke();
        wctx.strokeStyle = "rgba(139,92,246,0.35)";
        wctx.beginPath();
        for (let x = 0; x <= width; x += 3) {
          const y = height / 2 + Math.sin(x * 0.02 - phase * 0.8) * 5 * (0.4 + energy) * Math.sin((x / width) * Math.PI);
          if (x === 0) wctx.moveTo(x, y);
          else wctx.lineTo(x, y);
        }
        wctx.stroke();

        energy *= 0.94;
        const cx = stars.width / 2;
        const cy = stars.height / 2;
        sctx.clearRect(0, 0, stars.width, stars.height);
        for (const star of particles) {
          star.life -= 0.0045;
          star.r += 0.12;
          star.a += 0.01;
          if (star.life <= 0) continue;
          const x = cx + Math.cos(star.a) * star.r;
          const y = cy + Math.sin(star.a) * star.r * 0.55;
          sctx.beginPath();
          sctx.fillStyle = `rgba(${star.color},${Math.max(0, star.life).toFixed(3)})`;
          sctx.arc(x, y, star.size, 0, Math.PI * 2);
          sctx.fill();
        }
        for (let index = particles.length - 1; index >= 0; index -= 1) if (particles[index].life <= 0) particles.splice(index, 1);
        raf = requestAnimationFrame(draw);
      };
      draw();

      const spawn = (text) => {
        particles.push({
          r: 16 + Math.random() * 40,
          a: Math.random() * Math.PI * 2,
          size: Math.max(1, Math.min(4.2, String(text).trim().length * 0.55)),
          color: tokens % 3 === 0 ? "200,255,77" : tokens % 3 === 1 ? "94,242,255" : "139,92,246",
          life: 1,
        });
      };

      host.querySelector("#stSigRun").addEventListener("click", async (event) => {
        const runButton = event.currentTarget;
        const stopButton = host.querySelector("#stSigStop");
        const note = host.querySelector("#stSigNote");
        tokens = 0;
        startedAt = performance.now();
        controller = new AbortController();
        runButton.disabled = true;
        stopButton.disabled = false;
        Sound.play("start");
        let text = "";
        try {
          await streamSse(
            "/api/agent/stream",
            { agent: "chat", message: host.querySelector("#stSigPrompt").value, history: [] },
            (frame) => {
              if (frame.token) {
                tokens += 1;
                text += frame.token;
                energy = Math.min(1.4, energy + 0.5);
                spawn(frame.token);
                Sound.play("first");
              } else if (frame.meta) {
                note.textContent = `Engine: ${frame.meta.engine}. ` + (frame.meta.sources ? `Sources: ${frame.meta.sources.join(", ")}. ` : "") + "Particles are sized by token character length; probabilities are not streamed.";
              } else if (frame.done) {
                const seconds = (performance.now() - startedAt) / 1000;
                note.textContent = `${tokens} tokens in ${seconds.toFixed(1)} s (${(tokens / Math.max(0.1, seconds)).toFixed(1)} tok/s) · ${frame.engine || ""} · aesthetic display only.`;
                Sound.play("done");
              } else if (frame.fallback) {
                note.textContent = "The streaming endpoint fell back to the local library: " + (frame.error || "no cloud key and no local model");
              }
            },
            controller.signal
          );
        } catch (error) {
          if (error.name !== "AbortError") note.textContent = `Stopped: ${error.message}`;
          else note.textContent = `Stopped after ${tokens} tokens by you.`;
        }
        runButton.disabled = false;
        stopButton.disabled = true;
      });

      host.querySelector("#stSigStop").addEventListener("click", () => controller && controller.abort());

      const onToggle = host.querySelector("#stSndOn");
      onToggle.checked = Sound.config.on;
      onToggle.addEventListener("change", () => {
        Sound.config.on = onToggle.checked;
        if (onToggle.checked) {
          Sound.ensure();
          Sound.tone(523, 0.12);
        }
        Sound.save();
      });
      host.querySelectorAll("[data-snd]").forEach((input) =>
        input.addEventListener("change", () => {
          Sound.config.events[input.dataset.snd] = input.checked;
          Sound.save();
        })
      );
      const volume = host.querySelector("#stSndVol");
      volume.addEventListener("input", () => {
        Sound.config.volume = Number(volume.value) / 100;
        host.querySelector("#stSndVolVal").textContent = `${volume.value}%`;
        Sound.save();
      });

      document.addEventListener("studio:sound", () => {
        onToggle.checked = Sound.config.on;
      });

      return () => {
        if (raf) cancelAnimationFrame(raf);
        if (controller) controller.abort();
        reading = 0;
      };
    },
  });

  /* ======================================================================
     Model weather
     ====================================================================== */
  S.register("weather", {
    label: "Model weather",
    async render(host) {
      host.innerHTML = `
        <div class="st-grid st-grid-2">
          ${panel("forecast", "signals, not confidence", `
            <label class="st-field"><span>prompt</span><textarea id="stWxPrompt" rows="4" spellcheck="false">What is the best validation loss this run reached?</textarea></label>
            <div class="st-row"><button class="btn btn-primary" id="stWxRun" type="button">Read the conditions</button></div>
            <div id="stWxOut">${state("Nothing read yet", "empty")}</div>
          `)}
          ${panel("how to read it", "each row names its source", `
            <ul class="st-legend-list">
              <li><b>Local source coverage</b> — cosine similarity between your prompt and the nearest project passage (bge-small). Low coverage means the Research agent has little to stand on.</li>
              <li><b>Context fit</b> — tokens in the prompt against the checkpoint's block size.</li>
              <li><b>Last generation</b> — whether the previous request on this server produced tokens.</li>
              <li><b>Fiction guard</b> — the site refuses stories before any model runs.</li>
            </ul>
            <p class="st-fine">No score is combined into a single percentage. A number like “82% confident” would be invented here, because no calibration set exists.</p>
          `)}
        </div>`;

      host.querySelector("#stWxRun").addEventListener("click", async (event) => {
        const button = event.currentTarget;
        const out = host.querySelector("#stWxOut");
        button.disabled = true;
        out.innerHTML = busy("measuring…");
        try {
          const data = await api("/api/weather", { prompt: host.querySelector("#stWxPrompt").value });
          out.innerHTML = `
            <ul class="st-signals">
              ${data.signals.map((signal) => `<li class="is-${esc(signal.state)}"><span>${esc(signal.label)}</span><b>${esc(signal.value)}</b><small>${esc(signal.detail)}</small></li>`).join("")}
            </ul>
            <p class="st-footnote">${esc(data.disclaimer)}</p>`;
        } catch (error) {
          out.innerHTML = state("Forecast failed", "error", esc(error.message));
        }
        button.disabled = false;
      });
    },
  });

  /* ======================================================================
     Missions
     ====================================================================== */
  S.register("missions", {
    label: "Missions",
    async render(host) {
      const missions = [
        {
          id: "checkpoint",
          name: "Explore a checkpoint",
          detail: "Loads best.pt and final.pt and asks both to continue “ROMEO:”. Shows each file's step, loss and generation time, side by side.",
          run: async () => {
            const data = await api("/api/checkpoints/compare", { prompt: "ROMEO:", checkpoints: ["best.pt", "final.pt"], max_new_tokens: 60, temperature: 0.8 });
            return data.results.map((row) => `${row.name}: ${row.ok ? row.text.slice(0, 260) : "failed — " + row.error}`).join("\n\n");
          },
        },
        {
          id: "fact",
          name: "Find a fact in the docs",
          detail: "Asks the Research agent what the shipped checkpoint's validation loss was, using only local passages, and prints the sources it cited.",
          run: async () => {
            const data = await api("/api/arena", { prompt: "What was the best validation loss of this run?", agents: ["research"] });
            const row = data.results[0];
            return `${row.ok ? row.text : row.error}\n\nsources: ${(row.sources || []).join(", ") || "none"}`;
          },
        },
        {
          id: "compare",
          name: "Compare two agents",
          detail: "Sends “What does RoPE do?” to Chat and Research at once and puts the answers next to each other, with engines and timings.",
          run: async () => {
            const data = await api("/api/arena", { prompt: "What does RoPE do?", agents: ["chat", "research"] });
            return data.results.map((row) => `${row.agent} (${row.engine}, ${S.ms(row.ms)}): ${row.ok ? row.text : row.error}`).join("\n\n");
          },
        },
        {
          id: "code",
          name: "Generate a code example",
          detail: "Asks the Code agent for a tiny program and shows it for review. Nothing is executed by this mission.",
          run: async () => {
            const data = await api("/api/codelab/generate", { prompt: "Print the first ten Fibonacci numbers." });
            return data.error ? `failed — ${data.error}` : `${data.code}\n\n(${data.engine}, ${S.ms(data.ms)}) — not executed. Open Code Lab to review and run.`;
          },
        },
      ];

      host.innerHTML = `
        <div class="st-missions">
          ${missions.map((mission) => `<article class="st-mission" data-mission="${mission.id}">
            <header><h3>${esc(mission.name)}</h3><span>uses real endpoints</span></header>
            <p>${esc(mission.detail)}</p>
            <div class="st-row"><button class="btn btn-ghost" type="button" data-run="${mission.id}">Start</button><button class="btn btn-ghost" type="button" data-reset="${mission.id}" hidden>Reset</button></div>
            <pre class="st-pre" hidden></pre>
          </article>`).join("")}
        </div>
        <p class="st-footnote">Missions only call endpoints the page already exposes. Cancel a running mission by pressing Reset; it stops showing results and does not cancel a request already in flight on the server.</p>`;

      const controllers = new Map();
      host.querySelectorAll("[data-run]").forEach((button) =>
        button.addEventListener("click", async () => {
          const mission = missions.find((item) => item.id === button.dataset.run);
          const card = host.querySelector(`[data-mission="${mission.id}"]`);
          const out = card.querySelector("pre");
          const reset = card.querySelector(`[data-reset="${mission.id}"]`);
          const cancelled = { value: false };
          controllers.set(mission.id, cancelled);
          button.disabled = true;
          button.textContent = "running…";
          out.hidden = false;
          out.textContent = "working…";
          reset.hidden = false;
          try {
            const text = await mission.run();
            if (!cancelled.value) out.textContent = text;
          } catch (error) {
            if (!cancelled.value) out.textContent = `failed — ${error.message}`;
          }
          if (!cancelled.value) {
            button.disabled = false;
            button.textContent = "Run again";
          }
        })
      );
      host.querySelectorAll("[data-reset]").forEach((button) =>
        button.addEventListener("click", () => {
          const id = button.dataset.reset;
          const card = host.querySelector(`[data-mission="${id}"]`);
          if (controllers.has(id)) controllers.get(id).value = true;
          card.querySelector("pre").hidden = true;
          card.querySelector("pre").textContent = "";
          const run = card.querySelector(`[data-run="${id}"]`);
          run.disabled = false;
          run.textContent = "Start";
          button.hidden = true;
        })
      );
    },
  });

  /* ======================================================================
     Live agent handoff
     ====================================================================== */
  S.register("handoff", {
    label: "Agent handoff",
    async render(host) {
      host.innerHTML = `
        <div class="st-grid st-grid-2">
          ${panel("research → chat → code", "code is proposed, never run", `
            <label class="st-field"><span>topic</span><textarea id="stHoPrompt" rows="3" spellcheck="false">How is the tokenizer trained for this model?</textarea></label>
            <div class="st-row"><button class="btn btn-primary" id="stHoRun" type="button">Run the handoff</button><button class="btn btn-ghost" id="stHoStop" type="button" disabled>Stop</button></div>
            <p class="st-fine">Step 1 retrieves local passages. Step 2 drafts from that summary. Step 3 proposes a small program for review — nothing executes.</p>
          `)}
          ${panel("the chain", "one step at a time", `<div id="stHoOut">${state("Not started", "empty")}</div>`)}
        </div>`;

      const out = host.querySelector("#stHoOut");
      let controller = null;

      host.querySelector("#stHoRun").addEventListener("click", async (event) => {
        const runButton = event.currentTarget;
        const stopButton = host.querySelector("#stHoStop");
        controller = new AbortController();
        runButton.disabled = true;
        stopButton.disabled = false;
        Sound.play("start");
        const cards = {};
        const ensure = (step) => {
          if (!cards[step]) {
            const card = el(`<article class="st-step" data-step="${step}"><header><b>${esc(step)}</b><span>queued</span></header><div class="st-step-body"></div></article>`);
            out.appendChild(card);
            cards[step] = card;
          }
          return cards[step];
        };
        out.innerHTML = "";
        try {
          await streamSse(
            "/api/handoff",
            { topic: host.querySelector("#stHoPrompt").value },
            (frame) => {
              if (frame.error) {
                out.appendChild(el(`<p class="st-note">${esc(frame.error)}</p>`));
                return;
              }
              if (!frame.step) return;
              const card = ensure(frame.step);
              const head = card.querySelector("header span");
              head.textContent = frame.status;
              head.className = "is-" + frame.status;
              const body = card.querySelector(".st-step-body");
              if (frame.status === "running") {
                body.innerHTML = busy("running…");
                if (frame.step === "chat") Sound.play("handoff");
              } else if (frame.status === "done") {
                body.innerHTML = `<p>${esc(frame.output)}</p>${frame.sources && frame.sources.length ? `<footer>sources: ${frame.sources.map(esc).join(", ")}</footer>` : ""}<small>${esc(frame.engine || "")} · ${S.ms(frame.ms)}</small>`;
                Sound.play("done");
              } else if (frame.status === "review") {
                body.innerHTML = `<pre class="st-pre">${esc(frame.output)}</pre><footer>${esc(frame.note || "")} · ${esc(frame.engine || "")} · ${S.ms(frame.ms)}</footer><button class="btn btn-ghost" type="button" data-open-lab>Open in Code Lab</button>`;
                body.querySelector("[data-open-lab]").addEventListener("click", () => S.show("codelab", { code: frame.output }));
              } else if (frame.status === "error") {
                body.innerHTML = `<p class="st-note is-error">${esc(frame.error)}</p>`;
                Sound.play("error");
              }
              if (frame.done && frame.aborted) body.appendChild(el(`<p class="st-note">Chain stopped at the first failed step.</p>`));
            },
            controller.signal
          );
        } catch (error) {
          if (error.name === "AbortError") out.appendChild(el(`<p class="st-note">Stopped by you.</p>`));
          else out.appendChild(el(`<p class="st-note is-error">${esc(error.message)}</p>`));
        }
        runButton.disabled = false;
        stopButton.disabled = true;
      });

      host.querySelector("#stHoStop").addEventListener("click", () => controller && controller.abort());
    },
  });

  /* ======================================================================
     Code Lab — generate, review, then run
     ====================================================================== */
  S.register("codelab", {
    label: "Code Lab",
    async render(host, options) {
      host.innerHTML = `
        <div class="st-grid st-grid-2">
          ${panel("ask for a program", "generated, then reviewed", `
            <label class="st-field"><span>what should it do?</span><textarea id="stLabPrompt" rows="3" spellcheck="false">Compute the mean of [2, 4, 9, 17] and print it.</textarea></label>
            <div class="st-row"><button class="btn btn-primary" id="stLabGen" type="button">Write the code</button></div>
            <p class="st-fine" id="stLabEngine">Nothing is executed until you press Run below.</p>
            <ul class="st-legend-list">
              <li>Runs in a separate Python process with <code>-I</code>, a temp working directory and a 15 s timeout.</li>
              <li>Refuses non-allowlisted imports, <code>open</code>, <code>exec</code>, <code>eval</code> and dunder access before starting.</li>
              <li>That is a timeout plus an import allowlist — <b>not an OS sandbox</b>. It cannot confine network or filesystem access on its own, so only run code you have read.</li>
            </ul>
          `)}
          ${panel("review", "edit before running", `
            <textarea class="st-code" id="stLabCode" rows="14" spellcheck="false" aria-label="Generated code, editable"></textarea>
            <div class="st-row"><button class="btn btn-primary" id="stLabRun" type="button">Run reviewed code</button><span class="st-fine" id="stLabStatus"></span></div>
            <pre class="st-pre" id="stLabOut" hidden></pre>
          `)}
        </div>`;

      const code = host.querySelector("#stLabCode");
      const out = host.querySelector("#stLabOut");
      const status = host.querySelector("#stLabStatus");

      if (options && options.code) code.value = options.code;

      host.querySelector("#stLabGen").addEventListener("click", async (event) => {
        const button = event.currentTarget;
        button.disabled = true;
        button.textContent = "writing…";
        status.textContent = "generating (nothing runs)";
        try {
          const data = await api("/api/codelab/generate", { prompt: host.querySelector("#stLabPrompt").value });
          if (data.error) {
            status.textContent = data.error;
          } else {
            code.value = data.code;
            host.querySelector("#stLabEngine").textContent = `${data.engine} · ${S.ms(data.ms)} · review before running`;
            status.textContent = "review the code, then run";
          }
        } catch (error) {
          status.textContent = error.message;
        }
        button.disabled = false;
        button.textContent = "Write the code";
      });

      host.querySelector("#stLabRun").addEventListener("click", async (event) => {
        const button = event.currentTarget;
        button.disabled = true;
        status.textContent = "running in a separate process…";
        out.hidden = false;
        out.textContent = "…";
        try {
          const data = await api("/api/codelab/run", { code: code.value });
          out.textContent = data.refused
            ? `Refused before execution:\n- ${(data.reasons || []).join("\n- ")}`
            : `exit ${data.exit_code} · ${S.ms(data.ms)}\n\n${data.stdout || "(no stdout)"}${data.stderr ? "\n\nstderr:\n" + data.stderr : ""}\n\nlimits: ${data.limits || ""}`;
        } catch (error) {
          out.textContent = `failed: ${error.message}`;
        }
        status.textContent = "";
        button.disabled = false;
      });
    },
  });

  /* ======================================================================
     Image prompt remix wall
     ====================================================================== */
  S.register("remix", {
    label: "Remix wall",
    async render(host) {
      host.innerHTML = `
        <div class="st-grid st-grid-2">
          ${panel("prompt", "four variations on this CPU", `
            <label class="st-field"><span>base prompt</span><textarea id="stRemPrompt" rows="3" spellcheck="false">a mint nebula over black water</textarea></label>
            <div class="st-row"><button class="btn btn-primary" id="stRemRun" type="button">Render four</button><span class="st-fine" id="stRemStatus">SD-Turbo, 3 steps each — a few seconds per tile.</span></div>
            <div class="st-row st-checks" role="group" aria-label="Remix controls">
              <label class="st-field"><span>palette</span><select id="stRemColor"><option value="">keep</option><option value="monochrome, deep charcoal">monochrome</option><option value="mint and violet on black">mint / violet</option><option value="warm amber and rust">amber</option></select></label>
              <label class="st-field"><span>style</span><select id="stRemStyle"><option value="">keep</option><option value="brutalist, hard edges">brutalist</option><option value="soft film grain, analog">film grain</option><option value="isometric vector">isometric</option></select></label>
              <label class="st-field"><span>composition</span><select id="stRemComp"><option value="">keep</option><option value="extreme close-up">close-up</option><option value="wide symmetrical frame">symmetrical</option><option value="low angle">low angle</option></select></label>
            </div>
            <div class="st-row"><button class="btn btn-ghost" id="stRemMix" type="button" disabled>Remix the selected tile</button></div>
          `)}
          ${panel("wall", "click a tile to select it", `<div class="st-wall" id="stRemWall">${state("Nothing rendered yet", "empty")}</div>`)}
        </div>`;

      const wall = host.querySelector("#stRemWall");
      let selected = null;
      const styleSuffix = () => {
        const bits = [host.querySelector("#stRemColor").value, host.querySelector("#stRemStyle").value, host.querySelector("#stRemComp").value].filter(Boolean);
        return bits.length ? ", " + bits.join(", ") : "";
      };

      const render = async (prompt, grid) => {
        const status = host.querySelector("#stRemStatus");
        const data = await api("/api/generate-image", { prompt, num_inference_steps: 3, width: 384, height: 384 });
        if (data.error) throw new Error(data.error);
        return data;
      };

      host.querySelector("#stRemRun").addEventListener("click", async (event) => {
        const button = event.currentTarget;
        const base = host.querySelector("#stRemPrompt").value.trim();
        const status = host.querySelector("#stRemStatus");
        if (!base) return;
        button.disabled = true;
        wall.innerHTML = busy("rendering four tiles one at a time…");
        const shots = [
          base,
          `${base}, ${styleSuffix() || "alternate palette, cooler tones"}`,
          `${base}, ${host.querySelector("#stRemStyle").value || "different composition, closer crop"}`,
          `${base}, ${host.querySelector("#stRemComp").value || "wider, softer light"}`,
        ];
        const tiles = [];
        for (let index = 0; index < shots.length; index += 1) {
          status.textContent = `tile ${index + 1} of 4 — SD-Turbo on CPU…`;
          try {
            const data = await render(shots[index]);
            tiles.push({ src: data.image_base64, prompt: shots[index], engine: data.engine });
          } catch (error) {
            tiles.push({ error: error.message, prompt: shots[index] });
          }
        }
        wall.innerHTML = tiles.map((tile, index) => tile.error
          ? `<article class="st-tile is-bad"><div class="st-tile-empty">unavailable</div><footer>${esc(tile.prompt)}<small>${esc(tile.error)}</small></footer></article>`
          : `<article class="st-tile" data-index="${index}" tabindex="0" role="button" aria-label="Select tile ${index + 1}">
              <img src="data:image/png;base64,${tile.src}" alt="${esc(tile.prompt)}"/>
              <footer>${esc(tile.prompt)}<small>${esc(tile.engine || "")}</small></footer></article>`).join("");
        wall.querySelectorAll(".st-tile[data-index]").forEach((node) => {
          const choose = () => {
            wall.querySelectorAll(".st-tile").forEach((other) => other.classList.remove("is-on"));
            node.classList.add("is-on");
            selected = tiles[Number(node.dataset.index)];
            host.querySelector("#stRemMix").disabled = false;
          };
          node.addEventListener("click", choose);
          node.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              choose();
            }
          });
        });
        status.textContent = "done — select a tile and remix it";
        button.disabled = false;
      });

      host.querySelector("#stRemMix").addEventListener("click", async (event) => {
        const button = event.currentTarget;
        if (!selected || !selected.src) return;
        button.disabled = true;
        const status = host.querySelector("#stRemStatus");
        status.textContent = "remixing…";
        try {
          const prompt = selected.prompt.split(",")[0] + styleSuffix();
          const data = await render(prompt);
          wall.insertAdjacentHTML("afterbegin", `<article class="st-tile is-new"><img src="data:image/png;base64,${data.image_base64}" alt="${esc(prompt)}"/><footer>${esc(prompt)}<small>remix · ${esc(data.engine || "")}</small></footer></article>`);
          status.textContent = "remix added at the front of the wall";
        } catch (error) {
          status.textContent = `remix failed: ${error.message}`;
        }
        button.disabled = false;
      });
    },
  });

  /* ======================================================================
     Prompt DJ
     ====================================================================== */
  S.register("promptdj", {
    label: "Prompt DJ",
    async render(host) {
      host.innerHTML = `
        <div class="st-grid st-grid-2">
          ${panel("mixer", "two styles, one prompt", `
            <label class="st-field"><span>prompt A</span><textarea id="stDjA" rows="3" spellcheck="false">Explain rotary position embeddings to a beginner.</textarea></label>
            <label class="st-field"><span>prompt B</span><textarea id="stDjB" rows="3" spellcheck="false">Write a rigorous technical note on RoPE, with the rotation matrix.</textarea></label>
            <label class="st-field"><span>blend <b id="stDjVal">50</b>% toward B</span><input type="range" id="stDjBlend" min="0" max="100" step="5" value="50"/></label>
            <div class="st-row"><button class="btn btn-ghost" id="stDjAgain" type="button">Reshuffle</button><button class="btn btn-primary" id="stDjSend" type="button">Send to Chat</button></div>
            <p class="st-fine">The blend swaps clauses and phrases between the two prompts in proportion to the slider. It is a text mixer, not a model embedding interpolation — no vectors are blended.</p>
          `)}
          ${panel("preview", "what will be sent", `
            <div class="st-mix" id="stDjPreview"></div>
            <div id="stDjOut">${state("Nothing sent yet", "empty")}</div>
          `)}
        </div>`;

      const preview = host.querySelector("#stDjPreview");
      const blend = host.querySelector("#stDjBlend");
      let mixSeed = 0;

      const build = () => {
        const a = host.querySelector("#stDjA").value.trim();
        const b = host.querySelector("#stDjB").value.trim();
        const ratio = Number(blend.value) / 100;
        host.querySelector("#stDjVal").textContent = blend.value;
        if (!a && !b) return "";
        if (!a) return b;
        if (!b) return a;
        const clausesA = a.split(/(?<=[.;])\s+/);
        const clausesB = b.split(/(?<=[.;])\s+/);
        const out = [];
        const length = Math.max(clausesA.length, clausesB.length);
        for (let index = 0; index < length; index += 1) {
          const pickB = ((index + mixSeed) % 4) / 4 < ratio;
          const source = pickB ? clausesB : clausesA;
          const clause = source[Math.min(index, source.length - 1)];
          if (clause && !out.includes(clause)) out.push(clause);
        }
        return out.join(" ");
      };

      const paint = () => {
        const text = build();
        preview.textContent = text || "Type in one or both prompts.";
        preview.dataset.mixed = text;
      };
      blend.addEventListener("input", paint);
      host.querySelectorAll("#stDjA, #stDjB").forEach((node) => node.addEventListener("input", paint));
      host.querySelector("#stDjAgain").addEventListener("click", () => {
        mixSeed += 1;
        paint();
      });
      paint();

      host.querySelector("#stDjSend").addEventListener("click", async (event) => {
        const button = event.currentTarget;
        const out = host.querySelector("#stDjOut");
        const text = preview.dataset.mixed;
        if (!text) return;
        button.disabled = true;
        out.innerHTML = busy("streaming from the chat agent…");
        let reply = "";
        let engine = "";
        try {
          await streamSse("/api/agent/stream", { agent: "chat", message: text, history: [] }, (frame) => {
            if (frame.meta) engine = frame.meta.engine || engine;
            if (frame.token) {
              reply += frame.token;
              out.innerHTML = `<p>${esc(reply)}</p><small>${esc(engine)}</small>`;
            }
            if (frame.fallback) out.innerHTML = state("No model answered", "error", esc(frame.error || "local fallback"));
          });
        } catch (error) {
          out.innerHTML = state("Send failed", "error", esc(error.message));
        }
        button.disabled = false;
      });
    },
  });

  /* ======================================================================
     Branching conversations (localStorage)
     ====================================================================== */
  const BRANCH_KEY = "branches.v1";
  const branchStore = () => {
    const initial = { branches: [{ id: "main", name: "Main", parent: null, forkAt: null, messages: [] }], active: "main" };
    const data = store.get(BRANCH_KEY, initial);
    if (!data || !Array.isArray(data.branches) || !data.branches.length) return initial;
    return data;
  };

  S.register("branches", {
    label: "Branches",
    async render(host) {
      let data = branchStore();
      let renaming = null;
      const save = () => store.set(BRANCH_KEY, data);
      const activeBranch = () => data.branches.find((branch) => branch.id === data.active) || data.branches[0];

      host.innerHTML = `
        <div class="st-branches">
          <aside class="st-branch-rail">
            <header><h3>Branches</h3><button class="st-mini" type="button" id="stBrNew" title="Start a fresh branch">+</button></header>
            <ul id="stBrList"></ul>
            <p class="st-fine">Saved in this browser only (localStorage). Forking copies the conversation up to the message you choose; the original stays untouched.</p>
          </aside>
          <div class="st-branch-main">
            <div class="st-branch-head"><b id="stBrName">Main</b><span id="stBrMeta"></span></div>
            <div class="st-branch-log" id="stBrLog" aria-live="polite"></div>
            <form class="st-branch-form" id="stBrForm">
              <textarea id="stBrInput" rows="2" placeholder="Ask the chat agent…" spellcheck="false"></textarea>
              <button class="btn btn-primary" type="submit">Send</button>
            </form>
          </div>
        </div>`;

      const list = host.querySelector("#stBrList");
      const log = host.querySelector("#stBrLog");

      const paintList = () => {
        list.innerHTML = data.branches.map((branch) => `<li class="${branch.id === data.active ? "is-on" : ""}">
          <button type="button" data-open="${branch.id}" class="st-branch-pick">${renaming === branch.id ? `<input class="st-branch-name" data-name="${branch.id}" value="${esc(branch.name)}" aria-label="Branch name"/>` : `<b>${esc(branch.name)}</b>`}<small>${branch.messages.length} messages${branch.parent ? " · fork of " + esc(data.branches.find((b) => b.id === branch.parent)?.name || "") : ""}</small></button>
          <span class="st-branch-tools">
            <button type="button" class="st-mini" data-rename="${branch.id}" title="Rename">✎</button>
            <button type="button" class="st-mini" data-delete="${branch.id}" title="Delete" ${data.branches.length === 1 ? "disabled" : ""}>✕</button>
          </span></li>`).join("");
      };

      const paintLog = () => {
        const branch = activeBranch();
        host.querySelector("#stBrName").textContent = branch.name;
        host.querySelector("#stBrMeta").textContent = branch.parent ? `fork of ${data.branches.find((b) => b.id === branch.parent)?.name || "?"}` : "root branch";
        log.innerHTML = branch.messages.length
          ? branch.messages.map((message, index) => `<article class="st-msg is-${message.role}">
              <header><b>${message.role === "user" ? "you" : "agent"}</b><button class="st-mini" type="button" data-fork="${index}" title="Fork here">fork</button></header>
              <p>${esc(message.content)}</p></article>`).join("")
          : state("Empty branch", "empty", "Ask something to start it.");
        log.scrollTop = log.scrollHeight;
      };

      paintList();
      paintLog();

      list.addEventListener("click", (event) => {
        const open = event.target.closest("[data-open]");
        if (open) {
          data.active = open.dataset.open;
          save();
          paintList();
          paintLog();
          return;
        }
        const rename = event.target.closest("[data-rename]");
        if (rename) {
          renaming = rename.dataset.rename;
          paintList();
          const field = list.querySelector(`[data-name="${renaming}"]`);
          if (field) {
            field.focus();
            field.select();
          }
          return;
        }
        const remove = event.target.closest("[data-delete]");
        if (remove) {
          if (data.branches.length === 1) return;
          data.branches = data.branches.filter((item) => item.id !== remove.dataset.delete);
          if (!data.branches.some((item) => item.id === data.active)) data.active = data.branches[0].id;
          save();
          paintList();
          paintLog();
        }
      });

      list.addEventListener("keydown", (event) => {
        if (!event.target.matches("[data-name]")) return;
        if (event.key === "Enter") event.target.blur();
        if (event.key === "Escape") {
          renaming = null;
          paintList();
        }
      });

      list.addEventListener("change", (event) => {
        if (!event.target.matches("[data-name]")) return;
        const branch = data.branches.find((item) => item.id === event.target.dataset.name);
        if (branch) branch.name = (event.target.value || branch.name).trim().slice(0, 40) || branch.name;
        renaming = null;
        save();
        paintList();
        paintLog();
      });

      log.addEventListener("click", (event) => {
        const fork = event.target.closest("[data-fork]");
        if (!fork) return;
        const source = activeBranch();
        const index = Number(fork.dataset.fork) + 1;
        const copy = source.messages.slice(0, index);
        const id = "b" + Date.now().toString(36);
        data.branches.push({
          id,
          name: `${source.name} · fork ${data.branches.length}`,
          parent: source.id,
          forkAt: index,
          messages: copy,
        });
        data.active = id;
        save();
        paintList();
        paintLog();
        host.querySelector("#stBrInput").focus();
      });

      host.querySelector("#stBrNew").addEventListener("click", () => {
        const id = "b" + Date.now().toString(36);
        data.branches.push({ id, name: `Branch ${data.branches.length}`, parent: null, forkAt: null, messages: [] });
        data.active = id;
        save();
        paintList();
        paintLog();
      });

      host.querySelector("#stBrForm").addEventListener("submit", async (event) => {
        event.preventDefault();
        const input = host.querySelector("#stBrInput");
        const text = input.value.trim();
        if (!text) return;
        const branch = activeBranch();
        branch.messages.push({ role: "user", content: text });
        input.value = "";
        save();
        paintLog();
        const history = branch.messages.slice(-7, -1).map((message) => ({ role: message.role, content: message.content }));
        const placeholder = { role: "assistant", content: "…" };
        branch.messages.push(placeholder);
        paintLog();
        let reply = "";
        try {
          await streamSse("/api/agent/stream", { agent: "chat", message: text, history }, (frame) => {
            if (frame.token) {
              reply += frame.token;
              placeholder.content = reply;
              const nodes = log.querySelectorAll(".st-msg p");
              if (nodes.length) nodes[nodes.length - 1].textContent = reply;
            }
            if (frame.fallback) placeholder.content = reply || "(the local library answered instead)";
          });
        } catch (error) {
          placeholder.content = `(error: ${error.message})`;
        }
        if (!reply) placeholder.content = placeholder.content === "…" ? "(no answer)" : placeholder.content;
        save();
        paintLog();
      });
    },
  });

  /* ======================================================================
     Agent circuit builder
     ====================================================================== */
  const CIRCUIT_KEY = "circuits.v1";
  const CIRCUIT_EXAMPLES = [
    {
      id: "research-chat",
      name: "Research → Chat",
      steps: [
        { agent: "research", instruction: "Gather the local passages about: {{input}}" },
        { agent: "chat", instruction: "Draft a short answer from this research:\n{{input}}" },
      ],
    },
    {
      id: "research-chat-code",
      name: "Research → Chat → Code (review)",
      steps: [
        { agent: "research", instruction: "What do the project docs say about: {{input}}" },
        { agent: "chat", instruction: "Explain it plainly using only this:\n{{input}}" },
        { agent: "code", instruction: "Write a tiny Python demo that prints one number related to this:\n{{input}}" },
      ],
    },
    {
      id: "chat-code",
      name: "Chat → Code",
      steps: [
        { agent: "chat", instruction: "Describe an approach to: {{input}}" },
        { agent: "code", instruction: "Turn this description into runnable Python:\n{{input}}" },
      ],
    },
  ];

  S.register("circuit", {
    label: "Circuit builder",
    async render(host) {
      const saved = store.get(CIRCUIT_KEY, null);
      const circuit = saved && Array.isArray(saved.steps) ? saved : JSON.parse(JSON.stringify(CIRCUIT_EXAMPLES[0]));
      const save = () => store.set(CIRCUIT_KEY, circuit);

      host.innerHTML = `
        <div class="st-grid st-grid-2">
          ${panel("circuit", "steps run one at a time", `
            <div class="st-row">
              <label class="st-field"><span>load an example</span><select id="stCiExample">
                ${CIRCUIT_EXAMPLES.map((example) => `<option value="${example.id}">${esc(example.name)}</option>`).join("")}
              </select></label>
              <button class="btn btn-ghost" id="stCiLoad" type="button">Load</button>
            </div>
            <div class="st-circuit" id="stCiSteps"></div>
            <div class="st-row">
              <button class="btn btn-ghost" id="stCiAdd" type="button">+ Add step</button>
              <button class="btn btn-ghost" id="stCiSave" type="button">Save</button>
            </div>
            <label class="st-field"><span>input for step one</span><textarea id="stCiInput" rows="2" spellcheck="false">How does RoPE work in this model?</textarea></label>
            <div class="st-row"><button class="btn btn-primary" id="stCiRun" type="button">Run next step</button><button class="btn btn-ghost" id="stCiReset" type="button">Reset run</button></div>
            <p class="st-fine">Use <code>{{input}}</code> to pass the previous step's output in. Code steps are proposed only; open them in Code Lab to execute.</p>
          `)}
          ${panel("run", "input · output · status", `<div id="stCiOut">${state("Not started", "empty")}</div>`)}
        </div>`;

      const stepsHost = host.querySelector("#stCiSteps");
      const out = host.querySelector("#stCiOut");
      let cursor = 0;
      let lastOutput = "";
      const runState = new Map();

      const paintSteps = () => {
        stepsHost.innerHTML = circuit.steps.map((step, index) => `<article class="st-circuit-step ${runState.get(index) ? "is-" + runState.get(index).status : ""}" data-step="${index}">
          <header><b>${index + 1}</b>
            <select data-agent="${index}" aria-label="Agent for step ${index + 1}">
              ${["research", "chat", "code"].map((agent) => `<option value="${agent}" ${step.agent === agent ? "selected" : ""}>${agent}</option>`).join("")}
            </select>
            <span class="st-mini-tools"><button class="st-mini" type="button" data-up="${index}" ${index === 0 ? "disabled" : ""}>↑</button><button class="st-mini" type="button" data-down="${index}" ${index === circuit.steps.length - 1 ? "disabled" : ""}>↓</button><button class="st-mini" type="button" data-remove="${index}" ${circuit.steps.length === 1 ? "disabled" : ""}>✕</button></span>
          </header>
          <textarea rows="2" data-instruction="${index}" spellcheck="false">${esc(step.instruction)}</textarea>
          ${index ? `<i class="st-connector" aria-hidden="true"></i>` : ""}
        </article>`).join("");
      };
      paintSteps();

      const sync = () => {
        circuit.steps = Array.from(stepsHost.querySelectorAll("[data-instruction]")).map((node) => ({
          agent: stepsHost.querySelector(`[data-agent="${node.dataset.instruction}"]`).value,
          instruction: node.value,
        }));
      };

      stepsHost.addEventListener("input", sync);
      stepsHost.addEventListener("change", sync);
      stepsHost.addEventListener("click", (event) => {
        const remove = event.target.closest("[data-remove]");
        if (remove) {
          sync();
          circuit.steps.splice(Number(remove.dataset.remove), 1);
          paintSteps();
          return;
        }
        const up = event.target.closest("[data-up]");
        if (up) {
          sync();
          const index = Number(up.dataset.up);
          [circuit.steps[index - 1], circuit.steps[index]] = [circuit.steps[index], circuit.steps[index - 1]];
          paintSteps();
          return;
        }
        const down = event.target.closest("[data-down]");
        if (down) {
          sync();
          const index = Number(down.dataset.down);
          [circuit.steps[index + 1], circuit.steps[index]] = [circuit.steps[index], circuit.steps[index + 1]];
          paintSteps();
        }
      });

      host.querySelector("#stCiAdd").addEventListener("click", () => {
        sync();
        circuit.steps.push({ agent: "chat", instruction: "Continue from:\n{{input}}" });
        paintSteps();
      });
      host.querySelector("#stCiSave").addEventListener("click", () => {
        sync();
        save();
        out.innerHTML = state("Circuit saved in this browser", "ok", "localStorage only — nothing is sent to the server until a step runs.");
      });
      host.querySelector("#stCiLoad").addEventListener("click", () => {
        const example = CIRCUIT_EXAMPLES.find((item) => item.id === host.querySelector("#stCiExample").value);
        circuit.steps = JSON.parse(JSON.stringify(example.steps));
        runState.clear();
        cursor = 0;
        lastOutput = "";
        paintSteps();
        out.innerHTML = state(`Loaded “${example.name}”`, "ok");
      });
      host.querySelector("#stCiReset").addEventListener("click", () => {
        runState.clear();
        cursor = 0;
        lastOutput = "";
        paintSteps();
        out.innerHTML = state("Run reset", "empty");
      });

      host.querySelector("#stCiRun").addEventListener("click", async (event) => {
        const button = event.currentTarget;
        sync();
        if (cursor >= circuit.steps.length) {
          out.innerHTML = state("Every step has run", "ok", "Reset to run the circuit again.");
          return;
        }
        const step = circuit.steps[cursor];
        const input = cursor === 0 ? host.querySelector("#stCiInput").value : lastOutput;
        const prompt = step.instruction.replace(/\{\{input\}\}/g, input);
        runState.set(cursor, { status: "running" });
        paintSteps();
        button.disabled = true;
        out.innerHTML = busy(`${step.agent} is working on step ${cursor + 1}…`);
        Sound.play("start");
        try {
          const data = await api("/api/arena", { prompt, agents: [step.agent] });
          const row = data.results[0];
          if (!row || !row.ok) throw new Error((row && (row.error || "no output")) || "no result");
          const output = row.code || row.text || "";
          runState.set(cursor, { status: "done", row, input, output });
          lastOutput = output;
          out.innerHTML = `
            <article class="st-result">
              <header><b>Step ${cursor + 1} · ${esc(step.agent)}</b><span>${esc(row.engine)} · ${S.ms(row.ms)}</span></header>
              <h4>input</h4><pre>${esc(prompt)}</pre>
              <h4>output</h4><pre>${esc(output)}</pre>
              ${row.code ? `<footer><button class="btn btn-ghost" type="button" id="stCiLab">Review in Code Lab</button></footer>` : ""}
              ${row.sources && row.sources.length ? `<footer>sources: ${row.sources.map(esc).join(", ")}</footer>` : ""}
            </article>`;
          const lab = out.querySelector("#stCiLab");
          if (lab) lab.addEventListener("click", () => S.show("codelab", { code: output }));
          cursor += 1;
          Sound.play("done");
        } catch (error) {
          runState.set(cursor, { status: "error", error: error.message });
          out.innerHTML = state(`Step ${cursor + 1} failed`, "error", `${esc(error.message)} — you can fix the step and run it again, or skip it.`);
          Sound.play("error");
        }
        paintSteps();
        button.disabled = false;
        button.textContent = cursor >= circuit.steps.length ? "Circuit complete" : "Run next step";
      });
    },
  });

  /* ======================================================================
     The big wave finale
     ====================================================================== */
  const finale = () => document.getElementById("stFinale");

  S.register("finale", {
    label: "Finale",
    async render(host) {
      host.innerHTML = `
        ${panel("the big wave", "a full-screen run with real numbers", `
          <p class="st-fine">Opens a full-screen sequence: the recorded loss curve, then a live chat completion with its tokens and engine. Everything shown is measured; the wave itself is decoration.</p>
          <div class="st-row"><button class="btn btn-primary" id="stFinOpen" type="button">Start the finale</button></div>
          <p class="st-fine">Press Esc or the close button at any time. On a CPU the text streams slowly — that is the model, not a loading animation.</p>
        `)}`;

      host.querySelector("#stFinOpen").addEventListener("click", async () => {
        const overlay = finale();
        if (!overlay) return;
        const body = overlay.querySelector(".finale-stage");
        overlay.hidden = false;
        document.body.classList.add("is-finale");
        body.innerHTML = `<p class="finale-kicker">laptopgpt · live model show</p><h2 class="finale-title">Reading the run…</h2>`;
        const close = () => {
          overlay.hidden = true;
          document.body.classList.remove("is-finale");
          document.removeEventListener("keydown", onKey);
        };
        const onKey = (event) => {
          if (event.key === "Escape") close();
        };
        document.addEventListener("keydown", onKey);
        overlay.querySelector(".finale-close").onclick = close;

        let replay;
        try {
          replay = await api("/api/replay");
        } catch {
          replay = { rows: [] };
        }
        const rows = replay.rows || [];
        const svg = `<svg viewBox="0 0 900 220" class="finale-chart" aria-hidden="true">
          ${rows.map((row, index) => {
            const x = 20 + (index / Math.max(1, rows.length - 1)) * 860;
            const maxLoss = Math.max(...rows.map((r) => r.train_loss)) + 0.5;
            return `<circle cx="${x}" cy="${200 - (1 - row.train_loss / maxLoss) * 170}" r="3.5" style="animation-delay:${index * 90}ms"/>`;
          }).join("")}
        </svg>`;
        body.innerHTML = `
          <p class="finale-kicker">step 1 · the recorded run</p>
          <h2 class="finale-title">${rows.length} logged points, ${rows.length ? rows[rows.length - 1].train_loss.toFixed(3) : "—"} train loss</h2>
          ${svg}
          <p class="finale-sub">${esc((replay.note || "").slice(0, 120))}</p>`;
        await new Promise((resolve) => setTimeout(resolve, 1800));
        body.innerHTML += `<p class="finale-kicker">step 2 · a live answer</p><div class="finale-stream" id="stFinStream"></div><p class="finale-sub" id="stFinMeta"></p>`;
        const streamNode = body.querySelector("#stFinStream");
        const metaNode = body.querySelector("#stFinMeta");
        let text = "";
        let tokens = 0;
        const started = performance.now();
        try {
          await streamSse("/api/agent/stream", { agent: "chat", message: "In three sentences, what is this project actually running on this machine?", history: [] }, (frame) => {
            if (frame.meta) metaNode.textContent = frame.meta.engine || "";
            if (frame.token) {
              tokens += 1;
              text += frame.token;
              streamNode.textContent = text;
            }
            if (frame.done) {
              const seconds = ((performance.now() - started) / 1000).toFixed(1);
              metaNode.textContent = `${frame.engine || ""} · ${tokens} tokens in ${seconds} s`;
            }
          });
        } catch (error) {
          streamNode.textContent = `(stopped: ${error.message})`;
        }
        body.insertAdjacentHTML("beforeend", `<p class="finale-sub">Esc closes · nothing was written to disk</p>`);
      });
    },
  });
})();
