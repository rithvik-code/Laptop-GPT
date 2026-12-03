/* ==========================================================================
   Agent consoles
   One console per rift panel. Chat and research stream from the local models,
   code runs the code it wrote, image renders on this CPU, audio speaks with
   Piper and can listen with faster-whisper. Nothing navigates away.
   ========================================================================== */

(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const AGENTS = {
    chat: {
      name: "Chat",
      engine: "Groq or Gemini · free tiers, or local",
      placeholder: "Ask about the model, the run, or the code…",
      greet:
        "Hi — I'm the Chat agent. With a free Groq key I answer with gpt-oss-120b; with a Gemini key, Gemini 3.8 Flash. Without either, the Qwen checkpoint on this laptop, then a local library. No fiction either way.",
      chips: ["What can you do?", "How big is the model?", "What is RoPE?", "Tell me a story"],
      send: "Send",
      stream: true,
    },
    code: {
      name: "Code",
      engine: "Groq, Gemini or Qwen2.5-Coder · runs the result",
      placeholder: "Describe the function you need…",
      greet:
        "I write Python with Groq's qwen3.8-27b or Gemini's free tier when a key is set, otherwise a local coder model — then I run it here and show you the actual output.",
      chips: ["Sort a list", "Binary search", "FizzBuzz", "Read a file"],
      send: "Run",
    },
    image: {
      name: "Image",
      engine: "SD-Turbo · CPU",
      placeholder: "Describe a picture…",
      greet:
        "Describe a picture and I'll render it here. Stable Diffusion Turbo, a few steps on this CPU — expect a handful of seconds, and the panel tells you how long it took.",
      chips: [
        "a mint nebula over black water",
        "sunset over a brutalist skyline",
        "minimal mono logo, sharp edges",
      ],
      send: "Render",
    },
    audio: {
      name: "Audio",
      engine: "Piper in · faster-whisper out",
      placeholder: "Type the text you want spoken…",
      greet:
        "Type anything and I'll speak it with Piper on this machine. Hit listen and I'll transcribe your voice with faster-whisper — both stay on the laptop.",
      chips: ["Hello from the audio agent", "Read the LaptopGPT headline"],
      send: "Speak",
    },
    research: {
      name: "Research",
      engine: "bge-small + Groq or Gemini",
      placeholder: "Ask about this project…",
      greet:
        "I search this repo's docs with bge-small embeddings, then answer from the passages I found, with sources — Groq or Gemini's free tier when a key is set, else the local Qwen model. If retrieval turns up nothing, I say so rather than invent it.",
      chips: ["How does RoPE work here?", "What is SweGLU?", "How was the model trained?"],
      send: "Research",
      stream: true,
    },
  };

  const panels = $$(".rift-panel[data-agent]");
  if (!panels.length) return;

  /* ------------------------------------------------------------------ */
  /*  Helpers                                                            */
  /* ------------------------------------------------------------------ */

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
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

  async function readSSE(path, body, onEvent) {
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
          try {
            onEvent(JSON.parse(line.slice(5).trim()));
          } catch (error) {
            console.error("bad agent frame", line, error);
          }
        }
        split = buffer.indexOf("\n\n");
      }
    }
  }

  function setEngine(consoleEl, label) {
    if (!label) return;
    consoleEl.engine.textContent = label;
  }

  function bubble(consoleEl, role, text) {
    const wrap = el("div", `ac-msg ac-${role}`);
    const body = el("div", "ac-text", text);
    wrap.append(body);
    consoleEl.log.append(wrap);
    consoleEl.log.scrollTop = consoleEl.log.scrollHeight;
    return body;
  }

  function thinking(consoleEl) {
    const wrap = el("div", "ac-msg ac-agent ac-thinking");
    wrap.append(el("div", "ac-text"));
    const dots = el("span", "ac-dots");
    dots.append(el("i"), el("i"), el("i"));
    wrap.firstChild.append(dots);
    consoleEl.log.append(wrap);
    consoleEl.log.scrollTop = consoleEl.log.scrollHeight;
    return wrap;
  }

  function addCode(consoleEl, code, output) {
    const block = el("pre", "ac-code");
    block.textContent = code;
    const run = el("div", "ac-run");
    run.append(el("span", "ac-run-label", "ran on this machine"), el("pre", "ac-out", output));
    consoleEl.log.append(block, run);
    consoleEl.log.scrollTop = consoleEl.log.scrollHeight;
  }

  function addImage(consoleEl, dataUrl, note) {
    const figure = el("figure", "ac-shot");
    const img = new Image();
    img.alt = "Rendered image";
    img.src = dataUrl;
    figure.append(img);
    if (note) figure.append(el("figcaption", null, note));
    consoleEl.log.append(figure);
    consoleEl.log.scrollTop = consoleEl.log.scrollHeight;
  }

  function addNote(consoleEl, text) {
    const note = el("p", "ac-note", text);
    consoleEl.log.append(note);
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
  /*  Speech: Piper over HTTP, browser voice as the fallback              */
  /* ------------------------------------------------------------------ */

  const synth = window.speechSynthesis || null;
  let browserVoices = [];

  function refreshVoices() {
    if (!synth) return;
    const list = synth.getVoices() || [];
    if (list.length) browserVoices = list;
  }
  if (synth) {
    refreshVoices();
    if (typeof synth.addEventListener === "function") {
      synth.addEventListener("voiceschanged", refreshVoices);
    } else {
      synth.onvoiceschanged = refreshVoices;
    }
  }

  function browserSpeak(text, consoleEl) {
    if (!synth || typeof SpeechSynthesisUtterance === "undefined") {
      addNote(consoleEl, "This browser has no speech synthesis and the Piper voice isn't ready.");
      return;
    }
    synth.cancel();
    const say = new SpeechSynthesisUtterance(text);
    const english = browserVoices.filter((voice) => /^en(-|_)?/i.test(voice.lang));
    say.voice = english[0] || browserVoices[0] || null;
    say.lang = (say.voice && say.voice.lang) || "en-US";
    say.onstart = () => consoleEl.wrap.classList.add("is-speaking");
    say.onend = () => consoleEl.wrap.classList.remove("is-speaking");
    synth.speak(say);
    addNote(consoleEl, "Spoken with the browser voice (Piper voice not downloaded yet).");
  }

  function playWav(consoleEl, base64) {
    const audio = new Audio(`data:audio/wav;base64,${base64}`);
    consoleEl.wrap.classList.add("is-speaking");
    audio.addEventListener("ended", () => consoleEl.wrap.classList.remove("is-speaking"));
    audio.addEventListener("error", () => consoleEl.wrap.classList.remove("is-speaking"));
    audio.play().catch(() => {
      consoleEl.wrap.classList.remove("is-speaking");
      addNote(consoleEl, "The browser blocked playback — press play on the clip below.");
    });
    const row = el("div", "ac-audio");
    const player = new Audio(`data:audio/wav;base64,${base64}`);
    player.controls = true;
    player.className = "ac-wav";
    row.append(player);
    consoleEl.log.append(row);
    consoleEl.log.scrollTop = consoleEl.log.scrollHeight;
  }

  /* ------------------------------------------------------------------ */
  /*  Microphone (speech to text)                                        */
  /* ------------------------------------------------------------------ */

  let recorder = null;
  let chunks = [];

  function blobToBase64(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result).split(",")[1] || "");
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });
  }

  async function toggleMic(consoleEl) {
    const mic = consoleEl.mic;
    if (recorder && recorder.state === "recording") {
      recorder.stop();
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      addNote(consoleEl, "This browser has no microphone access.");
      return;
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (error) {
      addNote(consoleEl, "Microphone permission was refused, so I can't listen.");
      return;
    }
    chunks = [];
    recorder = new MediaRecorder(stream);
    recorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size) chunks.push(event.data);
    });
    recorder.addEventListener("start", () => {
      mic.classList.add("is-recording");
      mic.textContent = "Stop listening";
    });
    recorder.addEventListener("stop", async () => {
      mic.classList.remove("is-recording");
      mic.textContent = "Listen";
      stream.getTracks().forEach((track) => track.stop());
      if (!chunks.length) return;
      const blob = new Blob(chunks, { type: chunks[0].type || "audio/webm" });
      chunks = [];
      bubble(consoleEl, "user", "(voice note)");
      const dots = thinking(consoleEl);
      try {
        const audio = await blobToBase64(blob);
        const data = await postJSON("/api/stt", { audio_base64: audio });
        dots.remove();
        if (data.error) {
          bubble(consoleEl, "agent", `I couldn't transcribe that: ${data.error}`);
          return;
        }
        const text = (data.text || "").trim();
        bubble(consoleEl, "agent", text ? `I heard: “${text}”` : "That clip was silent.");
        if (text) consoleEl.input.value = text;
      } catch (error) {
        dots.remove();
        bubble(consoleEl, "agent", `Transcription failed: ${error.message}`);
      } finally {
        consoleEl.input.focus({ preventScroll: true });
      }
    });
    recorder.start();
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
    const strong = el("b", null, config.name);
    const engine = el("small", "ac-engine", config.engine);
    id.append(strong, engine);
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
    const consoleEl = { key, wrap, head, log, chips, form, input, send, close, engine };

    if (key === "audio") {
      const bar = el("div", "ac-audio-bar");
      const mic = el("button", "ac-mic", "Listen");
      mic.type = "button";
      mic.addEventListener("click", () => toggleMic(consoleEl));
      const hist = el("span", "ac-glance", "Piper speaks · whisper listens");
      bar.append(mic, hist);
      wrap.insertBefore(bar, form);
      consoleEl.mic = mic;
    }

    return consoleEl;
  }

  /* ------------------------------------------------------------------ */
  /*  The conversation                                                   */
  /* ------------------------------------------------------------------ */

  async function streamReply(consoleEl, key, text, body) {
    let live = null;
    let engine = null;
    let sources = null;
    let fallback = false;

    try {
      await readSSE("/api/agent/stream", { agent: key, message: text, history: [] }, (event) => {
        if (event.meta) {
          if (event.meta.engine) engine = event.meta.engine;
          if (event.meta.sources) sources = event.meta.sources;
          if (engine) setEngine(consoleEl, engine);
        }
        if (event.token) {
          if (!live) {
            live = bubble(consoleEl, "agent", "");
            live.textContent = "";
          }
          live.textContent += event.token;
          consoleEl.log.scrollTop = consoleEl.log.scrollHeight;
        }
        if (event.done) {
          if (event.engine) engine = event.engine;
          if (event.sources) sources = event.sources;
        }
        if (event.fallback) fallback = true;
      });
    } catch (error) {
      fallback = true;
      console.warn("agent stream failed", error);
    }

    if (fallback || !live || !live.textContent.trim()) {
      if (live) live.parentElement.remove();
      const data = await postJSON("/api/agent", { agent: key, message: text, history: [] });
      bubble(consoleEl, "agent", data.reply || "…");
      if (data.engine) setEngine(consoleEl, data.engine);
      return data;
    }
    if (sources && sources.length) {
      addNote(consoleEl, `grounded in: ${sources.join(", ")}`);
    }
    return { reply: live.textContent, engine, sources };
  }

  async function handleSend(consoleEl, key, message) {
    const text = message.trim();
    if (!text || consoleEl.wrap.classList.contains("is-busy")) return;

    consoleEl.input.value = "";
    bubble(consoleEl, "user", text);
    setChips(consoleEl, []);
    consoleEl.wrap.classList.add("is-busy");
    consoleEl.send.disabled = true;

    try {
      if (key === "audio") {
        const dots = thinking(consoleEl);
        try {
          const data = await postJSON("/api/agent", { agent: "audio", message: text });
          dots.remove();
          bubble(consoleEl, "agent", data.reply || "Said it.");
          if (data.engine) setEngine(consoleEl, data.engine);
          if (data.audio_base64) playWav(consoleEl, data.audio_base64);
          else if (data.speak || text) browserSpeak(data.speak || text, consoleEl);
        } catch (error) {
          dots.remove();
          bubble(consoleEl, "agent", "Serving audio needs the local server: `python server.py`.");
          browserSpeak(text, consoleEl);
        }
        return;
      }

      if (key === "chat" || key === "research") {
        const dots = thinking(consoleEl);
        try {
          const data = await streamReply(consoleEl, key, text, null);
          dots.remove();
          if (data && data.chips) setChips(consoleEl, data.chips);
          else if (data && data.engine && /rules/.test(data.engine)) {
            setChips(consoleEl, AGENTS[key].chips);
          }
        } catch (error) {
          dots.remove();
          bubble(
            consoleEl,
            "agent",
            "The local server didn't answer. Start it with `python server.py --port 8000` and try again."
          );
          setChips(consoleEl, AGENTS[key].chips);
        }
        return;
      }

      const dots = thinking(consoleEl);
      try {
        const data = await postJSON("/api/agent", { agent: key, message: text });
        dots.remove();
        bubble(consoleEl, "agent", data.reply || "…");
        if (data.engine) setEngine(consoleEl, data.engine);
        if (data.code) addCode(consoleEl, data.code, data.output || "");
        if (data.image_base64) {
          addImage(consoleEl, `data:image/png;base64,${data.image_base64}`, data.note);
        } else if (data.note && key !== "code") {
          addNote(consoleEl, data.note);
        }
        setChips(consoleEl, data.chips);
      } catch (error) {
        dots.remove();
        bubble(
          consoleEl,
          "agent",
          "The local server didn't answer. Start it with `python server.py --port 8000` and try again."
        );
        setChips(consoleEl, AGENTS[key].chips);
      }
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
      bubble(entry, "agent", AGENTS[entry.key].greet);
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
    const entry = Object.assign(consoleEl, {
      key,
      panel,
      trigger,
      started: false,
    });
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
    const open = Array.from(consoles.values()).find((entry) =>
      entry.wrap.classList.contains("is-open")
    );
    if (open) closeAll();
  });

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
