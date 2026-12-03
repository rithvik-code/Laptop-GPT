/* ==========================================================================
   Agent consoles
   One console per rift panel. Each agent answers in place: no navigation,
   no playground detour. Chat/code/image/research go through /api/agent;
   audio speaks with the browser's on-device voice.
   ========================================================================== */

(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const AGENTS = {
    chat: {
      name: "Chat",
      engine: "local · rules + retrieval",
      placeholder: "Ask about the model, the run, or the code…",
      greet:
        "Hi — I'm the Chat agent. I answer from a local library about this checkpoint and the ideas behind it. No cloud call, and no fiction.",
      chips: ["What can you do?", "How big is the model?", "What is RoPE?", "Tell me a story"],
      send: "Send",
    },
    code: {
      name: "Code",
      engine: "snippet library · executed",
      placeholder: "Describe the function you need…",
      greet:
        "I keep a library of Python snippets and run them before showing you the output. Ask for sorting, primes, binary search, a stack, files, CSV, JSON — I'll say so if it isn't there.",
      chips: ["Sort a list", "Binary search", "FizzBuzz", "Read a file"],
      send: "Run",
    },
    image: {
      name: "Image",
      engine: "procedural renderer · PIL",
      placeholder: "Describe a picture…",
      greet:
        "Describe a picture and I'll render it here. I'm the local procedural renderer — the prompt chooses the palette and composition, and diffusion weights aren't installed on this machine.",
      chips: [
        "a mint nebula over black water",
        "sunset over a brutalist skyline",
        "minimal mono logo, sharp edges",
      ],
      send: "Render",
    },
    audio: {
      name: "Audio",
      engine: "browser speech · on-device",
      placeholder: "Type the text you want spoken…",
      greet:
        "Type anything and I'll speak it with this computer's own voice. Pick a voice below; nothing leaves the machine.",
      chips: ["Hello from the audio agent", "Read the LaptopGPT headline"],
      send: "Speak",
    },
    research: {
      name: "Research",
      engine: "local topic library",
      placeholder: "Topic to summarise…",
      greet:
        "Give me a topic and I'll pull the structured notes I have locally. If it isn't in the library I'll tell you instead of inventing a summary.",
      chips: ["Transformer", "RoPE", "SFT", "Diffusion models"],
      send: "Research",
    },
  };

  const panels = $$(".rift-panel[data-agent]");
  if (!panels.length) return;

  /* ------------------------------------------------------------------ */
  /*  Helpers                                                            */
  /* ------------------------------------------------------------------ */

  async function agentPost(body) {
    const response = await fetch("/api/agent", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    return response.json();
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function typeInto(node, text) {
    if (reduceMotion || !text) {
      node.textContent = text;
      return;
    }
    node.textContent = "";
    let index = 0;
    const step = () => {
      if (!node.isConnected) return;
      index = Math.min(text.length, index + 2);
      node.textContent = text.slice(0, index);
      if (index < text.length) window.setTimeout(step, 8);
    };
    step();
  }

  /* ------------------------------------------------------------------ */
  /*  Speech                                                             */
  /* ------------------------------------------------------------------ */

  const synth = window.speechSynthesis || null;
  let voices = [];

  function refreshVoices() {
    if (!synth) return;
    const list = synth.getVoices() || [];
    if (list.length) voices = list;
  }
  if (synth) {
    refreshVoices();
    if (typeof synth.addEventListener === "function") {
      synth.addEventListener("voiceschanged", refreshVoices);
    } else {
      synth.onvoiceschanged = refreshVoices;
    }
  }

  function pickVoice(select) {
    if (!voices.length) return null;
    const wanted = select && select.value;
    if (wanted) {
      const exact = voices.find((v) => v.name === wanted);
      if (exact) return exact;
    }
    const english = voices.filter((v) => /^en(-|_)?/i.test(v.lang));
    const preferred = english.find((v) =>
      /(samantha|aria|jenny|zira|female|google uk english female|google us english)/i.test(v.name)
    );
    return preferred || english[0] || voices[0];
  }

  function speak(text, consoleEl) {
    if (!synth || typeof SpeechSynthesisUtterance === "undefined") {
      return { ok: false, reason: "This browser has no speech synthesis." };
    }
    synth.cancel();
    const say = new SpeechSynthesisUtterance(text);
    const select = $(".ac-voice", consoleEl);
    const voice = pickVoice(select);
    if (voice) say.voice = voice;
    say.lang = (voice && voice.lang) || "en-US";
    say.rate = 0.98;
    say.pitch = 1;
    say.onstart = () => consoleEl.classList.add("is-speaking");
    say.onend = () => consoleEl.classList.remove("is-speaking");
    say.onerror = () => consoleEl.classList.remove("is-speaking");
    synth.speak(say);
    return { ok: true };
  }

  /* ------------------------------------------------------------------ */
  /*  Console construction                                               */
  /* ------------------------------------------------------------------ */

  function buildConsole(key, config) {
    const wrap = el("section", "agent-console");
    wrap.dataset.console = key;
    wrap.hidden = true;
    wrap.setAttribute("aria-label", `${config.name} agent console`);

    const head = el("header", "ac-head");
    const dot = el("span", "ac-dot");
    const id = el("div", "ac-id");
    id.append(el("b", null, config.name), el("small", null, config.engine));
    const close = el("button", "ac-close", "✕");
    close.type = "button";
    close.setAttribute("aria-label", "Close console");
    head.append(dot, id, close);

    const log = el("div", "ac-log");
    log.setAttribute("role", "log");
    log.setAttribute("aria-live", "polite");

    const chips = el("div", "ac-chips");

    const form = el("form", "ac-form");
    const input = el("input", "ac-input");
    input.type = "text";
    input.autocomplete = "off";
    input.placeholder = config.placeholder;
    input.setAttribute("aria-label", config.placeholder);
    const send = el("button", "ac-send", config.send);
    send.type = "submit";
    form.append(input, send);

    wrap.append(head, log, chips, form);

    if (key === "audio") {
      const bar = el("div", "ac-audio-bar");
      const select = el("select", "ac-voice");
      select.setAttribute("aria-label", "Voice");
      if (voices.length) {
        voices.forEach((voice) => {
          const option = el("option", null, `${voice.name} · ${voice.lang}`);
          option.value = voice.name;
          select.append(option);
        });
      } else {
        const option = el("option", null, "system default voice");
        option.value = "";
        select.append(option);
      }
      const stop = el("button", "ac-mini", "Stop");
      stop.type = "button";
      stop.addEventListener("click", () => {
        if (synth) synth.cancel();
        wrap.classList.remove("is-speaking");
      });
      bar.append(select, stop);
      wrap.insertBefore(bar, form);
    }

    return { wrap, log, chips, form, input, send, close, head };
  }

  function addBubble(consoleEl, role, text) {
    const bubble = el("div", `ac-msg ac-${role}`);
    const body = el("div", "ac-text");
    bubble.append(body);
    consoleEl.log.append(bubble);
    consoleEl.log.scrollTop = consoleEl.log.scrollHeight;
    if (role === "agent") typeInto(body, text);
    else body.textContent = text;
    return bubble;
  }

  function addCode(consoleEl, code, output) {
    const block = el("pre", "ac-code");
    block.textContent = code;
    const run = el("div", "ac-run");
    run.append(el("span", "ac-run-label", "run"), el("pre", "ac-out", output));
    consoleEl.log.append(block, run);
    consoleEl.log.scrollTop = consoleEl.log.scrollHeight;
  }

  function addImage(consoleEl, dataUrl, note) {
    const figure = el("figure", "ac-shot");
    const img = new Image();
    img.alt = "Generated image";
    img.src = dataUrl;
    figure.append(img);
    if (note) figure.append(el("figcaption", null, note));
    consoleEl.log.append(figure);
    consoleEl.log.scrollTop = consoleEl.log.scrollHeight;
  }

  function addReplay(consoleEl, text) {
    const row = el("div", "ac-replay");
    const replay = el("button", "ac-mini", "Speak again");
    replay.type = "button";
    replay.addEventListener("click", () => speak(text, consoleEl.wrap));
    row.append(replay);
    consoleEl.log.append(row);
    consoleEl.log.scrollTop = consoleEl.log.scrollHeight;
  }

  function setChips(consoleEl, items) {
    consoleEl.chips.textContent = "";
    (items || []).forEach((label) => {
      const chip = el("button", "ac-chip", label);
      chip.type = "button";
      chip.addEventListener("click", () => {
        consoleEl.input.value = label;
        consoleEl.form.requestSubmit();
      });
      consoleEl.chips.append(chip);
    });
  }

  /* ------------------------------------------------------------------ */
  /*  The conversation                                                   */
  /* ------------------------------------------------------------------ */

  async function handleSend(consoleEl, key, message) {
    const text = message.trim();
    if (!text || consoleEl.wrap.classList.contains("is-busy")) return;

    consoleEl.input.value = "";
    addBubble(consoleEl, "user", text);
    setChips(consoleEl, []);

    if (key === "audio") {
      const result = speak(text, consoleEl.wrap);
      addBubble(
        consoleEl,
        "agent",
        result.ok
          ? `Speaking it now — ${text.split(/\s+/).length} words with the on-device voice.`
          : "This browser has no speech synthesis, so I can't play it here."
      );
      if (result.ok) addReplay(consoleEl, text);
      return;
    }

    consoleEl.wrap.classList.add("is-busy");
    consoleEl.send.disabled = true;

    try {
      const data = await agentPost({ agent: key, message: text });
      addBubble(consoleEl, "agent", data.reply || "…");
      if (data.code) addCode(consoleEl, data.code, data.output || "");
      if (data.image_base64) {
        addImage(consoleEl, `data:image/png;base64,${data.image_base64}`, data.note);
      } else if (data.note && key !== "code") {
        const note = el("p", "ac-note", data.note);
        consoleEl.log.append(note);
      }
      if (data.speak) {
        speak(data.speak, consoleEl.wrap);
        addReplay(consoleEl, data.speak);
      }
      setChips(consoleEl, data.chips);
    } catch (error) {
      addBubble(
        consoleEl,
        "agent",
        "The local server didn't answer. Start it with `python server.py --port 8000` and try again."
      );
      setChips(consoleEl, AGENTS[key].chips);
      consoleEl.log.scrollTop = consoleEl.log.scrollHeight;
    } finally {
      consoleEl.wrap.classList.remove("is-busy");
      consoleEl.send.disabled = false;
      consoleEl.input.focus({ preventScroll: true });
    }
  }

  /* ------------------------------------------------------------------ */
  /*  Wiring                                                             */
  /* ------------------------------------------------------------------ */

  const consoles = new Map();

  function closeAll(except) {
    consoles.forEach((entry) => {
      if (entry.wrap === except) return;
      entry.wrap.classList.remove("is-open");
      entry.wrap.hidden = true;
      entry.panel.classList.remove("has-console");
      if (entry.trigger) {
        entry.trigger.classList.remove("is-on");
        entry.trigger.textContent = entry.trigger.dataset.label;
      }
    });
    if (synth && (!except || except.dataset.console !== "audio")) synth.cancel();
  }

  function openConsole(entry) {
    if (entry.wrap.classList.contains("is-open")) {
      closeAll();
      return;
    }
    closeAll(entry.wrap);
    entry.wrap.hidden = false;
    entry.panel.classList.add("has-console");
    requestAnimationFrame(() => entry.wrap.classList.add("is-open"));
    entry.trigger.classList.add("is-on");
    entry.trigger.textContent = "Close console";
    if (!entry.started) {
      entry.started = true;
      addBubble(entry, "agent", AGENTS[entry.key].greet);
      setChips(entry, AGENTS[entry.key].chips);
    }
    entry.input.focus({ preventScroll: true });
  }

  panels.forEach((panel) => {
    const key = panel.dataset.agent;
    const config = AGENTS[key];
    if (!config) return;
    const inner = $(".rift-panel-inner", panel);
    const trigger = $(`[data-agent-open="${key}"]`, panel);
    if (!inner || !trigger) return;

    const consoleEl = buildConsole(key, config);
    const entry = {
      ...consoleEl,
      key,
      panel,
      trigger,
      started: false,
    };
    entry.wrap = consoleEl.wrap;
    inner.append(entry.wrap);
    consoles.set(key, entry);

    trigger.dataset.label = trigger.textContent.trim();
    trigger.addEventListener("click", () => openConsole(entry));
    consoleEl.close.addEventListener("click", () => closeAll());
    consoleEl.form.addEventListener("submit", (event) => {
      event.preventDefault();
      handleSend(entry, key, consoleEl.input.value);
    });
  });

  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    const open = Array.from(consoles.values()).find((entry) => entry.wrap.classList.contains("is-open"));
    if (open) closeAll();
  });

  /* header button: jump to the agents and open the chat console there */
  const navConsole = $("#navConsole");
  if (navConsole) {
    navConsole.addEventListener("click", () => {
      const entry = consoles.get("chat");
      if (!entry) return;
      document.getElementById("agents")?.scrollIntoView({
        behavior: reduceMotion ? "auto" : "smooth",
        block: "start",
      });
      if (!entry.wrap.classList.contains("is-open")) {
        window.setTimeout(() => openConsole(entry), reduceMotion ? 0 : 520);
      }
    });
  }
})();
