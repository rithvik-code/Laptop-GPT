"""Best free local models, one per modality, all on this CPU.

Text      Qwen3.5-0.8B (Apache-2.0) -- chat, research answers
Code      Qwen2.5-Coder-0.5B-Instruct (Apache-2.0)
Search    BAAI/bge-small-en-v1.5 (MIT) + cosine over this repo's docs
Speech    Piper (VITS) en_US-lessac-medium -- text to wav, on device
Hearing   faster-whisper small (MIT) -- wav to text, on device
Image     Stable Diffusion Turbo (SD-Turbo) -- 1-4 steps on CPU

Weights live in ./models and are downloaded by `python _fetch_models.py`.
Everything is lazy: an agent never fails because a model is missing -- the
server falls back to the rule-based brain in `gpt.agents`.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Iterable, Iterator

from . import cloud

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

_lock = threading.Lock()
_cache: dict[str, Any] = {}

TEXT_CANDIDATES = (
    # Newer first, as the module docstring says: Qwen3.5-0.8B is the better
    # model and is Apache-2.0, and it beats Qwen3-0.6B on every published
    # benchmark. The older folder stays as a fallback if the class will not load.
    ("qwen3.5-0.8b", "Qwen3.5-0.8B", "Qwen3_5ForConditionalGeneration"),
    ("qwen3-0.6b", "Qwen3-0.6B", "Qwen3ForCausalLM"),
)

FICTION_RE = re.compile(
    r"\b(story|stories|poem|poetry|fiction|novel|tale|tales|screenplay|once upon|"
    r"write a scene|short film|fairy ?tale|bedtime story)\b",
    re.I,
)


def wants_fiction(text: str) -> bool:
    """True when the prompt asks for fiction, which this site never writes."""
    return bool(FICTION_RE.search(text or ""))
CODE_CANDIDATES = (
    ("qwen2.5-coder-0.5b", "Qwen2.5-Coder-0.5B-Instruct", "Qwen2ForCausalLM"),
)


def _n_threads() -> int:
    return max(2, min(8, (os.cpu_count() or 4) // 2))


def _ready(folder: str) -> Path | None:
    path = MODELS / folder
    return path if (path / "config.json").exists() else None


# ---------------------------------------------------------------------------
# Text + code models
# ---------------------------------------------------------------------------


def _load_causal(candidates, key: str):
    if key in _cache:
        return _cache[key]
    with _lock:
        if key in _cache:
            return _cache[key]
        import torch
        from transformers import AutoTokenizer

        torch.set_num_threads(_n_threads())
        torch.set_grad_enabled(False)

        errors = []
        for folder, label, class_name in candidates:
            path = _ready(folder)
            if path is None:
                errors.append(f"{folder}: not downloaded")
                continue
            try:
                tokenizer = AutoTokenizer.from_pretrained(str(path))
                klass = getattr(__import__("transformers"), class_name, None)
                if klass is None:
                    klass = __import__("transformers").AutoModelForCausalLM
                model = klass.from_pretrained(str(path), dtype=torch.float32)
                model.eval()
                _cache[key] = (model, tokenizer, label)
                return _cache[key]
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{folder}: {exc}")
        raise RuntimeError("; ".join(errors))


def text_model():
    """Qwen3.5-0.8B, or Qwen3-0.6B if the newer one will not load."""
    return _load_causal(TEXT_CANDIDATES, "text")


def code_model():
    return _load_causal(CODE_CANDIDATES, "code")


def _chat_prompt(tokenizer, messages: list[dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _stream(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
) -> Iterator[str]:
    import torch
    from transformers import TextIteratorStreamer

    prompt = _chat_prompt(tokenizer, messages)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=180
    )
    kwargs: dict[str, Any] = {
        "streamer": streamer,
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "temperature": max(temperature, 0.01),
        "top_p": 0.95,
        "repetition_penalty": 1.05,
    }
    if "attention_mask" in inputs:
        kwargs["attention_mask"] = inputs["attention_mask"]
    kwargs["input_ids"] = inputs["input_ids"]

    error: list[BaseException] = []

    def run() -> None:
        try:
            with torch.no_grad():
                model.generate(**kwargs)
        except BaseException as exc:  # noqa: BLE001
            error.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    for chunk in streamer:
        if error:
            raise error[0]
        if chunk:
            yield chunk


# ---------------------------------------------------------------------------
# Retrieval over this repo's docs (bge-small + cosine)
# ---------------------------------------------------------------------------

DOCS = (
    "README.md",
    "SCALING.md",
    "server.py",
    "web/index.html",
    "gpt/config.py",
    "gpt/model.py",
    "gpt/tokenizer.py",
    "gpt/train.py",
    "gpt/router.py",
    "gpt/agents.py",
)


def _facts() -> list[dict[str, str]]:
    """Authoritative statements about the shipped checkpoint, from its config."""
    path = ROOT / "checkpoints" / "config.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    model = data.get("model", {})
    train = data.get("train", {})
    best = ""
    metrics = ROOT / "checkpoints" / "metrics.csv"
    if metrics.exists():
        rows = []
        for line in metrics.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
            parts = line.split(",")
            if len(parts) >= 5:
                try:
                    rows.append((int(float(parts[0])), float(parts[4])))
                except ValueError:
                    continue
        if rows:
            step, value = min(rows, key=lambda row: row[1])
            best = (
                f" The loss log in checkpoints/metrics.csv bottoms out at validation loss "
                f"{value:.2f} on step {step} and rises afterwards, so best.pt is that checkpoint."
            )

    text = (
        "CURRENT CHECKPOINT FACTS - authoritative, read from checkpoints/config.json. "
        f"The model that ships here has {model.get('n_layer')} transformer layers, an embedding "
        f"width of {model.get('n_embd')}, {model.get('n_head')} attention heads with "
        f"{model.get('n_kv_head')} shared key/value heads (grouped-query attention: "
        f"{model.get('n_head')} query heads over {model.get('n_kv_head')} KV heads), a "
        f"{model.get('block_size')}-token context and a {model.get('vocab_size')}-token BPE "
        f"vocabulary, with tied embeddings. It was trained on the "
        f"{train.get('dataset')} dataset for {train.get('max_steps')} steps on CPU with AdamW "
        f"(learning rate {train.get('lr')}, betas {train.get('beta1')}/{train.get('beta2')}, "
        f"weight decay {train.get('weight_decay')}, gradient clip {train.get('grad_clip')}), "
        f"batch size {train.get('batch_size')} times gradient accumulation "
        f"{train.get('grad_accum')}.{best} It is a 6.5M-parameter model: a small-scale "
        "reproduction, not a frontier model. Larger datasets or mixture-of-experts runs are "
        "plans in SCALING.md, not what this checkpoint was trained on."
    )
    return [{"text": text, "source": "checkpoints/config.json"}]


def _chunks() -> list[dict[str, str]]:
    out: list[dict[str, str]] = _facts()
    for name in DOCS:
        path = ROOT / name
        if not path.exists():
            continue
        raw = path.read_text(encoding="utf-8", errors="ignore")
        if name.endswith(".html"):
            raw = re.sub(r"<script.*?</script>", " ", raw, flags=re.S)
            raw = re.sub(r"<style.*?</style>", " ", raw, flags=re.S)
            raw = re.sub(r"<[^>]+>", " ", raw)
        raw = re.sub(r"[ \t]+", " ", raw)
        if name == "SCALING.md":
            raw = (
                "[PLANNING DOC - describes future larger runs, never the current training]\n"
                + raw
            )
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\r\n\s*\r\n", raw) if p.strip()]
        buffer = ""
        for paragraph in paragraphs:
            if len(buffer) + len(paragraph) > 900 and buffer:
                out.append({"text": buffer.strip(), "source": name})
                buffer = ""
            buffer += paragraph + "\n"
        if buffer.strip():
            out.append({"text": buffer.strip(), "source": name})
    return out


def _index():
    if "index" in _cache:
        return _cache["index"]
    with _lock:
        if "index" in _cache:
            return _cache["index"]
        import numpy as np
        from sentence_transformers import SentenceTransformer

        path = MODELS / "bge-small"
        if not (path / "config.json").exists():
            raise RuntimeError("embedding model not downloaded: models/bge-small")
        pieces = _chunks()
        if not pieces:
            raise RuntimeError("no documents to index")
        digest = hashlib.sha256(
            "".join(p["text"] for p in pieces).encode("utf-8", "ignore")
        ).hexdigest()[:16]
        cache_file = MODELS / f"rag-{digest}.npz"

        model = SentenceTransformer(str(path), device="cpu")
        texts = [p["text"] for p in pieces]
        dimensions = None
        if cache_file.exists():
            try:
                stored = np.load(cache_file)
                matrix = stored["matrix"]
                if matrix.shape[0] == len(texts):
                    dimensions = matrix
            except Exception:  # noqa: BLE001
                dimensions = None
        if dimensions is None:
            dimensions = model.encode(
                texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False
            )
            dimensions = np.asarray(dimensions, dtype="float32")
            try:
                np.savez_compressed(cache_file, matrix=dimensions)
            except Exception:  # noqa: BLE001
                pass
        _cache["index"] = (model, pieces, dimensions)
        return _cache["index"]


def retrieve(query: str, top: int = 3) -> list[dict[str, str]]:
    import numpy as np

    model, pieces, matrix = _index()
    vector = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
    vector = np.asarray(vector, dtype="float32")[0]
    scores = matrix @ vector
    order = scores.argsort()[::-1][:top]
    return [
        {"text": pieces[i]["text"], "source": pieces[i]["source"], "score": float(scores[i])}
        for i in order
        if scores[i] > 0.18
    ]


# ---------------------------------------------------------------------------
# Speech
# ---------------------------------------------------------------------------


def speech_available() -> bool:
    return (MODELS / "piper" / "en_US-lessac-medium.onnx").exists()


def _piper():
    if "piper" in _cache:
        return _cache["piper"]
    with _lock:
        if "piper" in _cache:
            return _cache["piper"]
        from piper import PiperVoice

        voice_path = MODELS / "piper" / "en_US-lessac-medium.onnx"
        if not voice_path.exists():
            raise RuntimeError("piper voice not downloaded: models/piper")
        voice = PiperVoice.load(str(voice_path))
        _cache["piper"] = voice
        return voice


def speak(text: str, rate: float = 1.0) -> bytes:
    """Synthesize a wav file on this machine. Returns wav bytes."""
    import numpy as np

    voice = _piper()
    started = time.perf_counter()
    chunks: list[np.ndarray] = []
    sample_rate = 22050
    for chunk in voice.synthesize(text):
        audio = getattr(chunk, "audio_int16_array", None)
        if audio is None:
            audio = getattr(chunk, "audio_float_array", None)
            if audio is not None:
                audio = (audio * 32767).clip(-32768, 32767).astype("int16")
        if audio is None:
            audio = np.frombuffer(chunk.audio_int16_bytes, dtype="int16")
        chunks.append(audio)
        sample_rate = int(getattr(chunk, "sample_rate", sample_rate))
    if not chunks:
        raise RuntimeError("piper produced no audio")
    samples = np.concatenate(chunks)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    print(f"piper: {len(samples) / sample_rate:.2f}s wav in {time.perf_counter() - started:.2f}s", flush=True)
    return buffer.getvalue()


def whisper_model():
    if "whisper" in _cache:
        return _cache["whisper"]
    with _lock:
        if "whisper" in _cache:
            return _cache["whisper"]
        from faster_whisper import WhisperModel

        path = MODELS / "whisper-small"
        candidates = sorted(path.glob("models--*/snapshots/*"), key=lambda p: len(str(p)))
        target = str(candidates[0]) if candidates else str(path)
        model = WhisperModel(target, device="cpu", compute_type="int8", cpu_threads=_n_threads())
        _cache["whisper"] = model
        return model


def _av_compat() -> None:
    """PyAV 19 dropped ``metadata_errors``; faster-whisper still passes it."""
    import av

    if getattr(av, "_laptop_gpt_patched", False):
        return
    original = av.open

    def open_compat(*args, **kwargs):
        kwargs.pop("metadata_errors", None)
        return original(*args, **kwargs)

    av.open = open_compat
    av._laptop_gpt_patched = True


def transcribe(audio_path: str) -> dict[str, Any]:
    _av_compat()
    model = whisper_model()
    segments, info = model.transcribe(audio_path, vad_filter=True, beam_size=1)
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return {"text": text, "language": getattr(info, "language", "en")}


# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------


def _image_pipe():
    if "image" in _cache:
        return _cache["image"]
    with _lock:
        if "image" in _cache:
            return _cache["image"]
        import torch
        from diffusers import AutoPipelineForText2Image

        path = MODELS / "sd-turbo"
        if not (path / "model_index.json").exists():
            raise RuntimeError("image model not downloaded: models/sd-turbo")
        torch.set_num_threads(_n_threads())
        pipe = AutoPipelineForText2Image.from_pretrained(str(path), dtype=torch.float32)
        pipe.set_progress_bar_config(disable=True)
        try:
            pipe.enable_attention_slicing()
        except Exception:  # noqa: BLE001
            pass
        pipe.to("cpu")
        _cache["image"] = pipe
        return pipe


def paint(prompt: str, steps: int = 3) -> tuple[str, float]:
    """Render a 512x512 image with SD-Turbo. Returns (png base64, seconds)."""
    import base64

    pipe = _image_pipe()
    started = time.perf_counter()
    result = pipe(
        prompt=prompt,
        num_inference_steps=max(1, min(steps, 4)),
        guidance_scale=0.0,
        width=512,
        height=512,
    )
    image = result.images[0]
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii"), time.perf_counter() - started


# ---------------------------------------------------------------------------
# Prompts + agent entry points
# ---------------------------------------------------------------------------

CHAT_SYSTEM = (
    "You are Scotch, the local assistant Rithvik built on LaptopGPT. You work for Rithvik, "
    "and the person typing is Rithvik. Answer only what he asked, in one or two short "
    "sentences, then stop. Do not introduce yourself, list your abilities or describe your "
    "architecture unless he asks. The page's own checkpoint is a 6.5M-parameter transformer "
    "trained from scratch on one laptop CPU, but you may be answering on a larger model "
    "through the server, so never state your own size, benchmarks or internals as fact -- if "
    "asked, say you are not sure. Never write stories, poems or fiction, never invent facts or "
    "sources, and never claim to browse the web."
)

# Short social turns go to the rule brain, not the model: a 0.8B checkpoint invents an
# identity when asked "hey" (it has claimed to be a 6.5B model trained on LLaMA data) and
# takes tens of seconds to do it. These replies are cheap, instant and true.
QUICK_CHAT: tuple[tuple[str, str], ...] = (
    (
        r"^(?:hi|hey+|hello+|yo|hiya|howdy|sup|good (?:morning|afternoon|evening))[!. ]*$",
        "Hey Rithvik. What do you need?",
    ),
    (
        r"\bwho (?:made|built|created) (?:you|this)|\byour (?:maker|creator)\b|\bwho do you work for\b",
        "Rithvik built me. I'm Scotch, and I work for him.",
    ),
    (
        r"\bwho am i\b|\bwhat(?:'s| is) my name\b|\bdo you know me\b",
        "You're Rithvik. You built me, and I work for you.",
    ),
        (
        r"\bwho are you\b|\bwhat are you\b|\byour name\b",
        "I'm Scotch, a small local assistant Rithvik built to run on this laptop.",
    ),
    (
        r"\bthanks\b|\bthank you\b|\bcheers\b", "Anytime, Rithvik."
    ),
    (r"\bhow are you\b", "Running fine. What do you need?"),
)


def quick_chat(message: str) -> str | None:
    """A true one-liner for short social turns, or None to use the model."""
    text = (message or "").strip().lower()
    if not text or len(text) > 60:
        return None
    for pattern, reply in QUICK_CHAT:
        if re.search(pattern, text):
            return reply
    return None

CODE_SYSTEM = (
    "You write small, complete, runnable Python 3. Reply with exactly one ```python code "
    "block and at most one short sentence before it. The code must print its own result so it "
    "can be executed and verified, and must not need network access or extra packages."
)

RESEARCH_SYSTEM = (
    "You answer questions about this project using only the numbered context passages. Cite "
    "them as [1], [2] inline. Passage [1] is authoritative for the current checkpoint; prefer "
    "it over anything marked PLANNING DOC, which describes future larger runs and "
    "must never be described as the current training. If the passages do not cover the "
    "question, say what is missing instead of guessing. Keep the answer under 140 words and "
    "never write fiction."
)


def agent_messages(agent: str, message: str, history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    history = history or []
    system = {"chat": CHAT_SYSTEM, "code": CODE_SYSTEM, "research": RESEARCH_SYSTEM}[agent]
    messages = [{"role": "system", "content": system}]
    for item in history[-6:]:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": message})
    return messages


def _split_system(messages: list[dict[str, str]]) -> tuple[str, list[dict[str, str]]]:
    system = "\n\n".join(item["content"] for item in messages if item["role"] == "system")
    turns = [item for item in messages if item["role"] != "system"]
    return system, turns


_ENGINE: dict[str, str] = {}


def last_engine(agent: str) -> str | None:
    """Engine that actually produced the most recent answer for an agent."""
    return _ENGINE.get(agent)


def engine_label(agent: str = "chat") -> str:
    """Name the engine a call would use right now."""
    if cloud.available():
        return cloud.label(agent) or "local library (rules)"
    if agent == "code":
        return "Qwen2.5-Coder-0.5B · local"
    try:
        return text_model()[2] + " · local"
    except Exception:  # noqa: BLE001
        return "local library (rules)"


def research_label() -> str:
    if cloud.available():
        return f"bge-small + {cloud.label('research')}"
    return "bge-small + Qwen3.5-0.8B · local"


def cloud_status() -> dict[str, Any]:
    return cloud.status()


def stream_chat(agent: str, message: str, history=None) -> Iterator[str]:
    """Yield answer tokens: a free cloud provider when keyed, else the local model."""
    if agent == "chat":
        quick = quick_chat(message)
        if quick:
            _ENGINE["chat"] = "local library (rules)"
            yield quick
            return
    messages = agent_messages(agent, message, history)
    if cloud.available():
        system, turns = _split_system(messages)
        sent = 0
        try:
            for piece in cloud.stream("chat", system, turns, max_tokens=4096, temperature=0.6):
                sent += 1
                yield piece
        except Exception as exc:  # noqa: BLE001
            print(f"cloud chat unavailable: {exc}", flush=True)
            if sent:
                raise
        if sent:
            _ENGINE["chat"] = str(cloud.label("chat"))
            return

    model, tokenizer, _label = text_model()
    _ENGINE["chat"] = f"{_label} · local"
    yield from _stream(model, tokenizer, messages, max_new_tokens=220, temperature=0.6)


def stream_research(message: str, history=None) -> tuple[list[dict[str, str]], Iterator[str] | None]:
    """Return the retrieved passages and a token stream (None when retrieval fails)."""
    try:
        passages = retrieve(message)
    except Exception:  # noqa: BLE001
        passages = []
    facts = _facts()
    if facts:
        passages = facts + [item for item in passages if item["source"] != "checkpoints/config.json"][:3]
    if not passages:
        return [], None

    def _body(item: dict[str, str]) -> str:
        if item["source"] == "checkpoints/config.json":
            return item["text"]
        return item["text"][:600]

    context = "\n\n".join(
        f"[{index + 1}] ({item['source']})\n{_body(item)}"
        for index, item in enumerate(passages)
    )
    question = f"Context passages:\n\n{context}\n\nQuestion: {message}"
    messages = [
        {"role": "system", "content": RESEARCH_SYSTEM},
        {"role": "user", "content": question},
    ]
    if cloud.available():
        system, turns = _split_system(messages)
        pieces: list[str] = []
        try:
            pieces = list(cloud.stream("research", system, turns, max_tokens=2048, temperature=0.4))
        except Exception as exc:  # noqa: BLE001
            print(f"cloud research unavailable: {exc}", flush=True)
        if pieces:
            # Research answers are short; buffering lets a silent cloud failure
            # fall through to the local model instead of returning nothing.
            _ENGINE["research"] = f"bge-small + {cloud.label('research')}"
            return passages, iter(pieces)
    model, tokenizer, _label = text_model()
    _ENGINE["research"] = f"bge-small + {_label} · local"
    return passages, _stream(model, tokenizer, messages, max_new_tokens=240, temperature=0.4)


BLOCK_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.S)


def clean_code(reply: str) -> str:
    match = BLOCK_RE.search(reply)
    return (match.group(1) if match else reply).strip()


def run_python(code: str) -> str:
    try:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                cwd=tmp,
            )
    except subprocess.TimeoutExpired:
        return "(timed out after 30s)"
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip().splitlines()
    if out:
        return out
    return f"(error) {err[-1]}" if err else "(no output)"


def write_code(message: str, history=None) -> tuple[str, str, str]:
    """Generate code, run it, and return (code, output, label)."""
    if cloud.available():
        system, turns = _split_system(agent_messages("code", message, history))
        try:
            code = clean_code(
                cloud.complete("code", system, turns, max_tokens=4096, temperature=0.2)
            )
            if code:
                _ENGINE["code"] = str(cloud.label("code"))
                return code, run_python(code), _ENGINE["code"]
        except Exception as exc:  # noqa: BLE001
            print(f"cloud code unavailable: {exc}", flush=True)

    model, tokenizer, label = code_model()
    messages = agent_messages("code", message, history)
    parts = list(_stream(model, tokenizer, messages, max_new_tokens=420, temperature=0.2))
    code = clean_code("".join(parts))
    output = run_python(code)
    name = label if "Coder" in label else "Qwen2.5-Coder-0.5B"
    _ENGINE["code"] = f"{name} · local"
    return code, output, _ENGINE["code"]


def write_code_only(message: str, history=None) -> tuple[str, str]:
    """Generate Python without running it, for a review step before execution."""
    if cloud.available():
        system, turns = _split_system(agent_messages("code", message, history))
        try:
            code = clean_code(
                cloud.complete("code", system, turns, max_tokens=4096, temperature=0.2)
            )
            if code:
                _ENGINE["code"] = str(cloud.label("code"))
                return code, _ENGINE["code"]
        except Exception as exc:  # noqa: BLE001
            print(f"cloud code unavailable: {exc}", flush=True)

    model, tokenizer, label = code_model()
    parts = list(
        _stream(model, tokenizer, agent_messages("code", message, history), max_new_tokens=420, temperature=0.2)
    )
    name = label if "Coder" in label else "Qwen2.5-Coder-0.5B"
    _ENGINE["code"] = f"{name} · local"
    return clean_code("".join(parts)), _ENGINE["code"]


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------


def status() -> dict[str, Any]:
    return {
        "text": _ready("qwen3.5-0.8b") is not None or _ready("qwen3-0.6b") is not None,
        "code": _ready("qwen2.5-coder-0.5b") is not None,
        "search": (MODELS / "bge-small" / "config.json").exists(),
        "speech": speech_available(),
        "hearing": (MODELS / "whisper-small").exists(),
        "image": (MODELS / "sd-turbo" / "model_index.json").exists(),
        "cloud": cloud.available(),
    }


def warm() -> None:
    """Load the text model, the index and the voice in the background."""
    def run() -> None:
        for label, loader in (
            ("text model", text_model),
            ("search index", _index),
            ("speech voice", _piper),
            ("hearing model", whisper_model),
        ):
            try:
                loader()
                print(f"warm: {label} loaded", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"warm: {label} unavailable ({exc})", flush=True)

    threading.Thread(target=run, daemon=True).start()
