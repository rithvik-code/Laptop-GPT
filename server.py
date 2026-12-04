"""Web server for the Laptop GPT UI.

Serves the static frontend in `web/` and exposes JSON endpoints that run the
trained checkpoint:

    GET  /api/info       model + training metadata
    GET  /api/metrics    loss curve rows from checkpoints/metrics.csv
    POST /api/generate   raw text completion
    POST /api/chat       chat-template completion (for SFT checkpoints)

Run:
    python server.py --port 8000
    python server.py --checkpoint checkpoints/best.pt
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from gpt import gemini as vision
from gpt.config import GPTConfig
from gpt.model import GPT, capture_attention
from gpt.tokenizer import load_tokenizer
from gpt.router import route_intent, generate_image, transcribe_audio, synthesize_speech, research_topic  # noqa: F401
from gpt.agents import AGENT_NAMES, run_agent

try:  # optional: CPU and memory readouts for the observatory
    import psutil
except ImportError:  # pragma: no cover
    psutil = None
from gpt import models as local


def _history(items):
    return [{"role": item.role, "content": item.content} for item in items]


def _engine(agent: str) -> str:
    # What actually answered last (rules, local model or cloud), not what would answer now.
    return local.last_engine(agent) or local.engine_label(agent)

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
CHECKPOINT_DIR = ROOT / "checkpoints"

app = FastAPI(title="Laptop GPT", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_state: dict[str, Any] = {
    "model": None,
    "tokenizer": None,
    "ckpt": None,
    "path": None,
    "chat_model": None,
    "chat_tokenizer": None,
    "chat_path": None,
}
_load_lock = threading.Lock()
_generate_lock = threading.Lock()


def checkpoint_path() -> Path:
    env = os.environ.get("GPT_CHECKPOINT")
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    for name in ("best.pt", "final.pt", "ckpt.pt", "sft.pt"):
        candidates.append(CHECKPOINT_DIR / name)
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "no checkpoint found. Train one first: python -m gpt.train --preset shakespeare"
    )


def chat_checkpoint_path() -> Path | None:
    """Optional SFT checkpoint used for /api/chat."""
    env = os.environ.get("GPT_SFT_CHECKPOINT")
    if env:
        path = Path(env)
        if path.exists():
            return path
    for name in ("sft.pt", "sft_final.pt"):
        path = CHECKPOINT_DIR / name
        if path.exists():
            return path
    return None


def _load_checkpoint(path: Path) -> tuple[GPT, Any, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["gpt_config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tokenizer = load_tokenizer(ckpt["tokenizer"])
    return model, tokenizer, ckpt


def load_model() -> None:
    if _state["model"] is not None:
        return
    with _load_lock:
        if _state["model"] is not None:
            return
        path = checkpoint_path()
        model, tokenizer, ckpt = _load_checkpoint(path)
        _state.update(model=model, tokenizer=tokenizer, ckpt=ckpt, path=path)


def load_chat_model() -> bool:
    """Load the SFT checkpoint if one exists. Returns True when chat is SFT."""
    if _state["chat_model"] is not None:
        return True
    path = chat_checkpoint_path()
    if path is None:
        return False
    with _load_lock:
        if _state["chat_model"] is not None:
            return True
        model, tokenizer, _ = _load_checkpoint(path)
        _state.update(chat_model=model, chat_tokenizer=tokenizer, chat_path=path)
    return True


def _read_metrics() -> list[dict[str, float]]:
    path = CHECKPOINT_DIR / "metrics.csv"
    if not path.exists():
        return []
    rows: list[dict[str, float]] = []
    try:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    rows.append(
                        {
                            "step": float(row["step"]),
                            "train_loss": float(row["train_loss"]),
                            "val_loss": float(row["val_loss"]),
                        }
                    )
                except (KeyError, TypeError, ValueError):
                    continue
    except OSError:
        return []
    return rows


@app.get("/api/info")
def api_info() -> dict[str, Any]:
    try:
        load_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    model: GPT = _state["model"]
    ckpt = _state["ckpt"]
    cfg = model.cfg
    train_cfg = ckpt.get("train_config", {})
    step = int(ckpt.get("step", 0))
    batch = int(train_cfg.get("batch_size", 0))
    accum = int(train_cfg.get("grad_accum", 0))
    block = int(cfg.block_size)
    tokens_seen = step * batch * accum * block if step and batch and accum else 0
    best_val = ckpt.get("best_val_loss", float("nan"))
    try:
        best_val = float(best_val)
    except (TypeError, ValueError):
        best_val = float("nan")

    return {
        "ready": True,
        "checkpoint": str(_state["path"]),
        "sft": chat_checkpoint_path() is not None,
        "engines": local.status(),
        "cloud": local.cloud_status(),
        "chat_checkpoint": str(chat_checkpoint_path()) if chat_checkpoint_path() else None,
        "model": {
            "params": sum(p.numel() for p in model.parameters()),
            "n_layer": cfg.n_layer,
            "n_embd": cfg.n_embd,
            "n_head": cfg.n_head,
            "block_size": cfg.block_size,
            "vocab_size": cfg.vocab_size,
        },
        "training": {
            "dataset": train_cfg.get("dataset", "unknown"),
            "step": step,
            "max_steps": int(train_cfg.get("max_steps", 0)),
            "best_val_loss": best_val,
            "perplexity": math.exp(best_val) if math.isfinite(best_val) and best_val < 20 else None,
            "tokens_seen": tokens_seen,
        },
    }


@app.get("/api/metrics")
def api_metrics() -> dict[str, Any]:
    return {"rows": _read_metrics()}


class GenerateRequest(BaseModel):
    prompt: str = ""
    max_new_tokens: int = Field(120, ge=1, le=400)
    temperature: float = Field(0.8, ge=0.01, le=2.0)
    top_k: int = Field(50, ge=0, le=500)
    top_p: float = Field(0.95, ge=0.0, le=1.0)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(GenerateRequest):
    messages: list[ChatMessage] = Field(default_factory=list)
    system: str = "You are a helpful assistant."


class ImageRequest(BaseModel):
    prompt: str = ""
    negative_prompt: str = ""
    width: int = Field(512, ge=64, le=1024)
    height: int = Field(512, ge=64, le=1024)
    num_inference_steps: int = Field(25, ge=1, le=50)


class STTRequest(BaseModel):
    audio_base64: str = ""  # base64-encoded WAV/MP3 audio


class TTSRequest(BaseModel):
    text: str = ""


class ResearchRequest(BaseModel):
    topic: str = ""


def _generate(prompt: str, req: GenerateRequest, chat: bool = False) -> tuple[str, int]:
    load_model()
    if chat:
        use_chat = load_chat_model()
    else:
        use_chat = False
    tokenizer = _state["chat_tokenizer"] if use_chat else _state["tokenizer"]
    model: GPT = _state["chat_model"] if use_chat else _state["model"]
    eos_id = tokenizer.get_vocab().get("<|endoftext|>")

    ids = tokenizer.encode(prompt).ids
    if not ids:
        ids = [eos_id]
    x = torch.tensor([ids], dtype=torch.long)

    with _generate_lock, torch.no_grad():
        out = model.generate(
            x,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k or None,
            top_p=req.top_p,
            eos_token_id=eos_id,
        )
    text = tokenizer.decode(out[0].tolist())
    return text, int(out.shape[1] - len(ids))


@app.post("/api/generate")
def api_generate(req: GenerateRequest) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        text, tokens = _generate(req.prompt, req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    _note_generation("checkpoint", str(_state["path"].name), tokens, (time.perf_counter() - started) * 1000)
    return {
        "text": text,
        "prompt": req.prompt,
        "tokens": tokens,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def _chat_prompt(req: ChatRequest) -> str:
    system = req.system or "You are a helpful assistant."
    prompt = f"<|system|>\n{system}\n"
    for message in req.messages:
        role = message.role if message.role in {"user", "assistant", "system"} else "user"
        prompt += f"<|{role}|>\n{message.content}\n"
    prompt += "<|assistant|>\n"
    return prompt


def _clean_chat_response(text: str, prompt: str) -> str:
    response = text[len(prompt) :] if text.startswith(prompt) else text
    for stop in ("<|endoftext|>", "<|user|>", "<|system|>", "<|assistant|>"):
        response = response.split(stop)[0]
    return response.strip()


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _stream_tokens(prompt: str, req: GenerateRequest, chat: bool = False):
    load_model()
    use_chat = chat and load_chat_model()
    tokenizer = _state["chat_tokenizer"] if use_chat else _state["tokenizer"]
    model: GPT = _state["chat_model"] if use_chat else _state["model"]
    eos_id = tokenizer.get_vocab().get("<|endoftext|>")

    ids = tokenizer.encode(prompt).ids
    if not ids:
        ids = [eos_id]
    x = torch.tensor([ids], dtype=torch.long)
    started = time.perf_counter()
    sent = ""
    count = 0

    with _generate_lock:
        for token in model.generate_stream(
            x,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k or None,
            top_p=req.top_p,
            eos_token_id=eos_id,
        ):
            count += 1
            ids.append(token)
            text = tokenizer.decode(ids)
            visible = text[len(prompt) :] if chat and text.startswith(prompt) else text
            if visible.startswith(sent):
                delta = visible[len(sent) :]
            else:
                delta = visible
            sent = visible
            if delta:
                yield _sse({"token": delta})

    if chat:
        final = _clean_chat_response(sent, "")
    else:
        final = sent
    _note_generation("checkpoint", str(_state["path"].name), count, (time.perf_counter() - started) * 1000)
    yield _sse(
        {
            "done": True,
            "tokens": count,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "text": final,
        }
    )


@app.post("/api/generate/stream")
def api_generate_stream(req: GenerateRequest) -> StreamingResponse:
    return StreamingResponse(
        _stream_tokens(req.prompt, req, chat=False),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        _stream_tokens(_chat_prompt(req), req, chat=True),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/chat")
def api_chat(req: ChatRequest) -> dict[str, Any]:
    prompt = _chat_prompt(req)

    started = time.perf_counter()
    try:
        text, tokens = _generate(prompt, req, chat=True)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    _note_generation("chat", _engine("chat"), tokens, (time.perf_counter() - started) * 1000)
    return {
        "response": _clean_chat_response(text, prompt),
        "prompt": prompt,
        "tokens": tokens,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    }


@app.post("/api/generate-image")
def api_generate_image(req: ImageRequest) -> dict[str, Any]:
    """Render an image with SD-Turbo on this CPU."""
    prompt = (req.prompt or "").strip()
    if not prompt:
        return {"image_base64": None, "prompt": prompt, "error": "no prompt", "engine": None}
    try:
        encoded, seconds = local.paint(prompt, steps=req.num_inference_steps)
        return {
            "image_base64": encoded,
            "prompt": prompt,
            "error": None,
            "engine": f"SD-Turbo · {seconds:.1f}s on CPU",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "image_base64": None,
            "prompt": prompt,
            "error": f"image model unavailable: {exc}",
            "engine": None,
        }


@app.post("/api/stt")
def api_stt(req: STTRequest) -> dict[str, Any]:
    """Transcribe recorded audio with faster-whisper (small, int8) on this CPU."""
    if not req.audio_base64:
        return {"text": "", "language": "en", "error": "No audio data provided"}
    import base64 as _base64
    import os as _os
    import tempfile as _tempfile

    try:
        data = _base64.b64decode(req.audio_base64)
    except Exception as exc:  # noqa: BLE001
        return {"text": "", "language": "en", "error": f"bad base64: {exc}"}

    handle = _tempfile.NamedTemporaryFile(prefix="stt_", suffix=".webm", delete=False)
    try:
        handle.write(data)
        handle.close()
        result = local.transcribe(handle.name)
        return {
            "text": result["text"],
            "language": result["language"],
            "error": None,
            "engine": "faster-whisper small · on device",
        }
    except Exception as exc:  # noqa: BLE001
        return {"text": "", "language": "en", "error": f"STT error: {exc}", "engine": None}
    finally:
        try:
            _os.unlink(handle.name)
        except OSError:
            pass


@app.post("/api/tts")
def api_tts(req: TTSRequest) -> dict[str, Any]:
    """Speak text with Piper on this CPU; returns wav base64."""
    import base64 as _base64

    text = (req.text or "").strip()
    if not text:
        return {"audio_base64": None, "text": text, "error": "No text provided", "engine": None}
    try:
        wav = local.speak(text)
        return {
            "audio_base64": _base64.b64encode(wav).decode("ascii"),
            "text": text,
            "error": None,
            "engine": "Piper · on device",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "audio_base64": None,
            "text": text,
            "error": f"TTS unavailable: {exc}",
            "engine": None,
        }


@app.post("/api/research")
def api_research(req: ResearchRequest) -> dict[str, Any]:
    """Answer from this repo's docs: bge-small retrieval, then Qwen3.5."""
    topic = (req.topic or "").strip()
    if not topic:
        return {"summary": "", "error": "No topic provided", "engine": None}
    if local.wants_fiction(topic):
        fallback = run_agent("research", topic, [], model_stats())
        fallback["engine"] = "local library (rules)"
        return {"summary": fallback.get("reply", ""), "error": None, **fallback}
    try:
        passages, stream = local.stream_research(topic)
        if stream is not None:
            summary = "".join(stream).strip()
            if summary:
                return {
                    "summary": summary,
                    "error": None,
                    "engine": local.last_engine("research") or local.research_label(),
                    "sources": sorted({item["source"] for item in passages}),
                }
    except Exception as exc:  # noqa: BLE001
        print(f"research model unavailable: {exc}", flush=True)

    fallback = run_agent("research", topic, [], model_stats())
    fallback["engine"] = "local library (rules)"
    return {"summary": fallback.get("reply", ""), "error": None, **fallback}


class AgentRequest(BaseModel):
    agent: str = "chat"
    message: str = ""
    history: list[ChatMessage] = Field(default_factory=list)


class AgentStreamRequest(AgentRequest):
    pass


def model_stats() -> dict[str, Any]:
    """Facts about the loaded checkpoint, used by the chat agent's model card."""
    model = _state.get("model")
    ckpt = _state.get("ckpt") or {}
    cfg = getattr(model, "cfg", None)
    train_cfg = ckpt.get("train_config", {}) or {}
    return {
        "params": sum(p.numel() for p in model.parameters()) if model is not None else None,
        "n_layer": getattr(cfg, "n_layer", None),
        "n_head": getattr(cfg, "n_head", None),
        "n_kv_head": getattr(cfg, "n_kv_head", None),
        "n_embd": getattr(cfg, "n_embd", None),
        "block_size": getattr(cfg, "block_size", None),
        "vocab_size": getattr(cfg, "vocab_size", None),
        "step": ckpt.get("step"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "dataset": train_cfg.get("dataset") or "shakespeare",
        "sft": chat_checkpoint_path() is not None,
    }


def _fallback(agent: str, message: str, history) -> dict[str, Any]:
    payload = run_agent(agent, message, history, model_stats())
    payload.setdefault("engine", "local library (rules)")
    return payload


@app.post("/api/agent")
def api_agent(req: AgentRequest) -> dict[str, Any]:
    """Run one of the in-page agents. Local models first, rules as a fallback."""
    agent = (req.agent or "chat").strip().lower()
    _note_agent(agent)
    if agent not in AGENT_NAMES:
        raise HTTPException(status_code=404, detail=f"unknown agent: {agent}")
    message = req.message or ""
    history = _history(req.history)

    if agent == "chat":
        if local.wants_fiction(message):
            return {"agent": agent, **_fallback("chat", message, history)}
        try:
            reply = "".join(local.stream_chat("chat", message, history)).strip()
            if reply:
                return {"agent": agent, "reply": reply, "chips": [], "engine": _engine("chat")}
        except Exception as exc:  # noqa: BLE001
            print(f"chat model unavailable: {exc}", flush=True)
        return {"agent": agent, **_fallback("chat", message, history)}

    if agent == "code":
        try:
            code, output, label = local.write_code(message, history)
            if code:
                return {
                    "agent": agent,
                    "reply": "Wrote it, then ran it -- the output below is from this machine.",
                    "code": code,
                    "output": output,
                    "engine": label,
                    "chips": [],
                }
        except Exception as exc:  # noqa: BLE001
            print(f"code model unavailable: {exc}", flush=True)
        return {"agent": agent, **_fallback("code", message, history)}

    if agent == "image":
        prompt = message.strip() or "liquid chrome, violet and cyan"
        try:
            encoded, seconds = local.paint(prompt, steps=3)
            return {
                "agent": agent,
                "reply": f'Rendered "{prompt}" on this CPU.',
                "image_base64": encoded,
                "note": f"SD-Turbo, 3 steps, {seconds:.1f}s on this machine",
                "engine": f"SD-Turbo · {seconds:.1f}s",
                "chips": [],
            }
        except Exception as exc:  # noqa: BLE001
            print(f"image model unavailable: {exc}", flush=True)
        return {"agent": agent, **_fallback("image", prompt, history)}

    if agent == "audio":
        text = message.strip()
        try:
            import base64 as _base64

            wav = local.speak(text)
            return {
                "agent": agent,
                "reply": f"Speaking it now with the local Piper voice -- {len(text.split())} words.",
                "audio_base64": _base64.b64encode(wav).decode("ascii"),
                "note": "Piper en_US-lessac-medium · on device",
                "engine": "Piper · on device",
                "chips": [],
                "speak": text,
            }
        except Exception as exc:  # noqa: BLE001
            print(f"speech model unavailable: {exc}", flush=True)
        return {"agent": agent, **_fallback("audio", text, history)}

    try:
        passages, stream = local.stream_research(message)
        if stream is not None:
            summary = "".join(stream).strip()
            if summary:
                return {
                    "agent": agent,
                    "reply": summary,
                    "note": "grounded in: " + ", ".join(sorted({p["source"] for p in passages})),
                    "engine": local.last_engine("research") or local.research_label(),
                    "chips": [],
                }
    except Exception as exc:  # noqa: BLE001
        print(f"research model unavailable: {exc}", flush=True)
    return {"agent": agent, **_fallback("research", message, history)}


@app.post("/api/agent/stream")
def api_agent_stream(req: AgentStreamRequest) -> StreamingResponse:
    """Token stream for chat and research. Sends {"fallback": true} if no model."""
    agent = (req.agent or "chat").strip().lower()
    _note_agent(agent)
    if agent not in {"chat", "research"}:
        raise HTTPException(status_code=400, detail="stream supports chat and research")
    message = req.message or ""
    history = _history(req.history)

    def frames():
        if local.wants_fiction(message):
            yield _sse({"fallback": True})
            return
        try:
            if agent == "research":
                passages, stream = local.stream_research(message, history)
                if stream is None:
                    yield _sse({"fallback": True})
                    return
                sources = sorted({p["source"] for p in passages})
                engine = local.research_label()
                yield _sse({"meta": {"engine": engine, "sources": sources}})
                started = time.perf_counter()
                for token in stream:
                    yield _sse({"token": token})
                engine = local.last_engine("research") or engine
                yield _sse(
                    {
                        "done": True,
                        "engine": engine,
                        "sources": sources,
                        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    }
                )
                return

            # A quick rule reply must not be labelled with the cloud model that never ran.
            engine = "local library (rules)" if local.quick_chat(message) else _engine("chat")
            yield _sse({"meta": {"engine": engine}})
            started = time.perf_counter()
            for token in local.stream_chat("chat", message, history):
                yield _sse({"token": token})
            engine = local.last_engine("chat") or engine
            yield _sse(
                {
                    "done": True,
                    "engine": engine,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                }
            )
        except Exception as exc:  # noqa: BLE001
            print(f"stream unavailable: {exc}", flush=True)
            yield _sse({"fallback": True, "error": str(exc)})

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Studio — every reading below is measured on this machine. When a reading is
# unavailable the payload says so; nothing here invents a number, a probability
# or a model internal it does not have.
# ---------------------------------------------------------------------------

_BOOT = time.time()
_TRAFFIC: dict[str, Any] = {
    "requests": 0,
    "tokens": 0,
    "last": None,
    "history": [],
    "active": None,
}
_TRAFFIC_LOCK = threading.Lock()
_KNOWLEDGE: dict[str, Any] = {"at": 0.0, "payload": None}


def _note_agent(name: str) -> None:
    if name not in {"chat", "code", "image", "audio", "research", "checkpoint"}:
        return
    with _TRAFFIC_LOCK:
        _TRAFFIC["active"] = {"agent": name, "at": round(time.time(), 1)}


def _note_generation(agent: str, engine: str, tokens: int, ms: float) -> None:
    entry = {
        "agent": agent,
        "engine": engine,
        "tokens": int(tokens),
        "ms": round(float(ms), 1),
        "at": round(time.time(), 1),
    }
    with _TRAFFIC_LOCK:
        _TRAFFIC["tokens"] += int(tokens)
        _TRAFFIC["last"] = entry
        _TRAFFIC["history"] = (_TRAFFIC["history"] + [entry])[-40:]


@app.middleware("http")
async def _count_traffic(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        with _TRAFFIC_LOCK:
            _TRAFFIC["requests"] += 1
    return response


def _checkpoint_meta(path: Path) -> dict[str, Any]:
    """Read a checkpoint's own metadata without keeping it in memory."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001
        return {"name": path.name, "error": f"could not read: {exc}"}
    cfg = ckpt.get("gpt_config", {}) or {}
    train = ckpt.get("train_config", {}) or {}
    best = ckpt.get("best_val_loss")
    try:
        best = float(best)
    except (TypeError, ValueError):
        best = None
    return {
        "name": path.name,
        "step": int(ckpt.get("step", 0) or 0),
        "best_val_loss": best,
        "dataset": train.get("dataset"),
        "preset": train.get("preset"),
        "params": int(sum(v.numel() for v in (ckpt.get("model") or {}).values() if hasattr(v, "numel"))),
        "n_layer": cfg.get("n_layer"),
        "n_embd": cfg.get("n_embd"),
        "block_size": cfg.get("block_size"),
        "vocab_size": cfg.get("vocab_size"),
        "bytes": path.stat().st_size,
        "mtime": round(path.stat().st_mtime, 1),
    }


@app.get("/api/observatory")
def api_observatory() -> dict[str, Any]:
    notes: list[str] = []
    payload: dict[str, Any] = {
        "server": {
            "uptime_s": round(time.time() - _BOOT, 1),
            "requests": _TRAFFIC["requests"],
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "cpu": None,
        "memory": None,
        "process": None,
        "checkpoint": None,
        "generation": {
            "tokens_total": _TRAFFIC["tokens"],
            "last": _TRAFFIC["last"],
            "history": list(_TRAFFIC["history"]),
        },
        "agents": {
            "active": _TRAFFIC["active"],
            "engines": local.status(),
            "cloud": local.cloud_status(),
            "labels": {
                "chat": local.engine_label("chat"),
                "code": local.engine_label("code"),
                "research": local.research_label(),
                "image": "SD-Turbo · CPU",
                "audio": "Piper · on device",
            },
        },
        "vision": {"available": vision.vision_available(), "engine": vision.label() if vision.available() else None},
        "notes": notes,
    }

    if psutil is None:
        notes.append("psutil is not installed — CPU and memory readings are unavailable (pip install psutil).")
    else:
        try:
            payload["cpu"] = {
                "percent": psutil.cpu_percent(interval=0.15),
                "logical": psutil.cpu_count(),
                "physical": psutil.cpu_count(logical=False),
            }
        except Exception as exc:  # noqa: BLE001
            notes.append(f"CPU reading failed: {exc}")
        try:
            vm = psutil.virtual_memory()
            payload["memory"] = {
                "total": vm.total,
                "used": vm.total - vm.available,
                "available": vm.available,
                "percent": vm.percent,
            }
            proc = psutil.Process()
            payload["process"] = {
                "rss": proc.memory_info().rss,
                "cpu_percent": proc.cpu_percent(interval=None),
                "threads": proc.num_threads(),
            }
        except Exception as exc:  # noqa: BLE001
            notes.append(f"memory reading failed: {exc}")

    try:
        load_model()
        model: GPT = _state["model"]
        cfg = model.cfg
        ckpt = _state["ckpt"]
        train = ckpt.get("train_config", {}) or {}
        step = int(ckpt.get("step", 0) or 0)
        batch = int(train.get("batch_size", 0) or 0)
        accum = int(train.get("grad_accum", 0) or 0)
        best = ckpt.get("best_val_loss")
        try:
            best = float(best)
        except (TypeError, ValueError):
            best = None
        payload["checkpoint"] = {
            "available": True,
            "name": _state["path"].name,
            "path": str(_state["path"]),
            "step": step,
            "best_val_loss": best,
            "dataset": train.get("dataset"),
            "params": int(sum(p.numel() for p in model.parameters())),
            "n_layer": cfg.n_layer,
            "n_embd": cfg.n_embd,
            "n_head": cfg.n_head,
            "block_size": cfg.block_size,
            "vocab_size": cfg.vocab_size,
            "tokens_seen": step * batch * accum * cfg.block_size if step and batch and accum else 0,
            "sft": chat_checkpoint_path() is not None,
        }
    except Exception as exc:  # noqa: BLE001
        payload["checkpoint"] = {"available": False, "error": str(exc)}
        notes.append(f"checkpoint metadata unavailable: {exc}")

    return payload


@app.get("/api/checkpoints")
def api_checkpoints() -> dict[str, Any]:
    items = []
    for path in sorted(CHECKPOINT_DIR.glob("*.pt")):
        items.append(_checkpoint_meta(path))
    return {"checkpoints": items, "directory": str(CHECKPOINT_DIR)}


class CompareRequest(BaseModel):
    prompt: str = "ROMEO:"
    checkpoints: list[str] = Field(default_factory=list)
    max_new_tokens: int = Field(60, ge=1, le=120)
    temperature: float = Field(0.8, ge=0.01, le=2.0)


def _checkpoint_by_name(name: str) -> Path:
    path = CHECKPOINT_DIR / Path(name).name
    if path.suffix != ".pt" or not path.exists():
        raise HTTPException(status_code=404, detail=f"no checkpoint named '{name}' in checkpoints/")
    return path


@app.post("/api/checkpoints/compare")
def api_checkpoint_compare(req: CompareRequest) -> dict[str, Any]:
    """Run one prompt through up to four checkpoints, one after another."""
    names = [n for n in req.checkpoints][:4] or [p.name for p in sorted(CHECKPOINT_DIR.glob("*.pt"))[:2]]
    results = []
    for name in names:
        started = time.perf_counter()
        try:
            path = _checkpoint_by_name(name)
            model, tokenizer, ckpt = _load_checkpoint(path)
            ids = tokenizer.encode(req.prompt).ids or [tokenizer.get_vocab().get("<|endoftext|>")]
            x = torch.tensor([ids], dtype=torch.long)
            with _generate_lock, torch.no_grad():
                out = model.generate(
                    x,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    top_k=50,
                    top_p=0.95,
                    eos_token_id=tokenizer.get_vocab().get("<|endoftext|>"),
                )
            text = tokenizer.decode(out[0].tolist())
            step = int(ckpt.get("step", 0) or 0)
            del model
            results.append(
                {
                    "name": name,
                    "ok": True,
                    "text": text,
                    "tokens": int(out.shape[1] - len(ids)),
                    "step": step,
                    "ms": round((time.perf_counter() - started) * 1000, 1),
                }
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                {
                    "name": name,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "ms": round((time.perf_counter() - started) * 1000, 1),
                }
            )
    return {"prompt": req.prompt, "results": results, "checked_at": round(time.time(), 1)}


@app.get("/api/replay")
def api_replay() -> dict[str, Any]:
    """Recorded training rows plus the checkpoint each step belongs to."""
    rows: list[dict[str, Any]] = []
    path = CHECKPOINT_DIR / "metrics.csv"
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    try:
                        rows.append(
                            {
                                "step": float(row["step"]),
                                "elapsed_s": float(row.get("elapsed_s") or 0),
                                "lr": float(row.get("lr") or 0),
                                "train_loss": float(row["train_loss"]),
                                "val_loss": float(row["val_loss"]),
                                "tok_per_s": float(row.get("tok_per_s") or 0),
                            }
                        )
                    except (KeyError, TypeError, ValueError):
                        continue
        except OSError as exc:
            return {"rows": [], "error": f"could not read metrics.csv: {exc}", "samples": [], "checkpoints": []}
    checkpoints = []
    for item in sorted(CHECKPOINT_DIR.glob("*.pt")):
        meta = _checkpoint_meta(item)
        checkpoints.append({"name": meta.get("name"), "step": meta.get("step"), "best_val_loss": meta.get("best_val_loss"), "mtime": meta.get("mtime")})
    stale_s = round(time.time() - path.stat().st_mtime, 0) if path.exists() else None
    return {
        "rows": rows,
        "checkpoints": checkpoints,
        "samples": [],
        "metrics_age_s": stale_s,
        "note": (
            "metrics.csv stores step/elapsed/lr/loss/throughput only — it holds no sample text. "
            "Sample output on this page is generated live by the Time Machine, not replayed from training."
        )
        if rows
        else "No recorded metrics yet: checkpoints/metrics.csv is missing or empty.",
    }


class ArenaRequest(BaseModel):
    prompt: str = ""
    agents: list[str] = Field(default_factory=lambda: ["chat", "research", "code"])


@app.post("/api/arena")
def api_arena(req: ArenaRequest) -> dict[str, Any]:
    """Run the same prompt through several agents; each failure is isolated."""
    prompt = (req.prompt or "").strip()
    if not prompt:
        return {"prompt": prompt, "results": [], "error": "no prompt"}
    wanted = [a for a in dict.fromkeys(req.agents) if a in {"chat", "research", "code"}][:3]
    results = []
    for agent in wanted:
        started = time.perf_counter()
        entry: dict[str, Any] = {"agent": agent, "engine": _engine(agent)}
        try:
            if agent == "chat":
                entry["text"] = "".join(local.stream_chat("chat", prompt, [])).strip()
                entry["sources"] = []
            elif agent == "research":
                passages, stream = local.stream_research(prompt)
                if stream is None:
                    raise RuntimeError("retrieval found no passages above the similarity floor")
                entry["text"] = "".join(stream).strip()
                entry["sources"] = sorted({p["source"] for p in passages})
                entry["engine"] = local.research_label()
            else:
                code, label = local.write_code_only(prompt)
                entry["text"] = "Not executed — review the code before running it."
                entry["code"] = code
                entry["engine"] = label
                entry["sources"] = []
            entry["ok"] = bool(entry.get("text") or entry.get("code"))
        except Exception as exc:  # noqa: BLE001
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["engine"] = local.last_engine(agent) or entry.get("engine")
        entry["ms"] = round((time.perf_counter() - started) * 1000, 1)
        _note_generation(agent, str(entry.get("engine")), 0, entry["ms"])
        results.append(entry)
    return {"prompt": prompt, "results": results}


_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "than", "then",
    "when", "what", "which", "your", "have", "has", "are", "was", "were", "will", "would",
    "there", "their", "them", "they", "you", "not", "but", "its", "all", "any", "can",
    "one", "two", "about", "only", "also", "more", "most", "such", "each", "here",
}


@app.get("/api/knowledge")
def api_knowledge() -> dict[str, Any]:
    """Documents and topics from the same chunks the Research agent retrieves."""
    now = time.time()
    if _KNOWLEDGE["payload"] is not None and now - float(_KNOWLEDGE["at"]) < 60:
        return _KNOWLEDGE["payload"]
    try:
        pieces = local._chunks()  # same extraction the bge index uses
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"could not read project documents: {exc}", "nodes": [], "topics": [], "chunks": []}

    sources: dict[str, int] = {}
    topic_sources: dict[str, set[str]] = {}
    chunks = []
    for index, piece in enumerate(pieces[:160]):
        source = piece["source"]
        sources[source] = sources.get(source, 0) + 1
        text = piece["text"]
        for word in set(re.findall(r"[A-Za-z][A-Za-z0-9_-]{4,}", text.lower())):
            if word in _STOP:
                continue
            topic_sources.setdefault(word, set()).add(source)
        chunks.append(
            {
                "id": f"c{index}",
                "source": source,
                "chars": len(text),
                "excerpt": text[:240].strip(),
            }
        )
    topics = [
        {"label": word, "sources": sorted(files), "count": len(files)}
        for word, files in topic_sources.items()
        if len(files) >= 2
    ]
    topics.sort(key=lambda item: (-item["count"], item["label"]))
    payload = {
        "available": True,
        "sources": [{"name": name, "chunks": count} for name, count in sorted(sources.items())],
        "topics": topics[:28],
        "chunks": chunks,
        "note": "Built from the text the Research agent retrieves; excerpts are verbatim file slices.",
    }
    _KNOWLEDGE.update(at=now, payload=payload)
    return payload


class XrayRequest(BaseModel):
    text: str = "ROMEO:"
    max_tokens: int = Field(40, ge=2, le=64)


@app.post("/api/xray")
def api_xray(req: XrayRequest) -> dict[str, Any]:
    """Real attention weights from the shipped checkpoint, one forward pass."""
    try:
        load_model()
        tokenizer = _state["tokenizer"]
        model: GPT = _state["model"]
        ids = tokenizer.encode(req.text).ids[: min(req.max_tokens, model.cfg.block_size)]
        if len(ids) < 2:
            return {"available": False, "error": "Enter at least two tokens so attention has something to look at."}
        with _generate_lock:
            layers = capture_attention(model, ids)
        tokens = []
        for token_id in ids:
            piece = tokenizer.decode([token_id])
            tokens.append(piece if piece.strip() else repr(piece))
        return {
            "available": True,
            "tokens": tokens,
            "layers": [
                {"layer": index, "matrix": [[round(float(v), 5) for v in row] for row in layer.tolist()]}
                for index, layer in enumerate(layers)
            ],
            "note": (
                "Causal attention, averaged over the query heads of each layer, from one forward pass "
                f"of {_state['path'].name}. Brighter cells mean that token attended more to the token below it."
            ),
        }
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


class WeatherRequest(BaseModel):
    prompt: str = ""


@app.post("/api/weather")
def api_weather(req: WeatherRequest) -> dict[str, Any]:
    """Signals, not a confidence score. Each indicator names what it measured."""
    prompt = (req.prompt or "").strip()
    signals: list[dict[str, Any]] = []
    if not prompt:
        return {"signals": [], "error": "no prompt"}

    coverage = None
    try:
        passages = local.retrieve(prompt, top=3)
        coverage = max([p["score"] for p in passages], default=0.0)
        signals.append(
            {
                "key": "sources",
                "label": "Local source coverage",
                "value": f"{len(passages)} passage(s), best cosine {coverage:.2f}",
                "state": "good" if coverage >= 0.45 else "thin" if passages else "none",
                "detail": "Cosine similarity between your prompt and the nearest project passage (bge-small).",
            }
        )
    except Exception as exc:  # noqa: BLE001
        signals.append(
            {
                "key": "sources",
                "label": "Local source coverage",
                "value": "unavailable",
                "state": "unknown",
                "detail": f"Retrieval could not run: {exc}",
            }
        )

    try:
        load_model()
        cfg = _state["model"].cfg
        used = len(_state["tokenizer"].encode(prompt).ids)
        state = "good" if used <= cfg.block_size * 0.6 else "thin" if used <= cfg.block_size else "bad"
        signals.append(
            {
                "key": "context",
                "label": "Checkpoint context fit",
                "value": f"{used} / {cfg.block_size} tokens",
                "state": state,
                "detail": "The 6.5M checkpoint truncates at its block size; a longer prompt loses its beginning.",
            }
        )
    except Exception as exc:  # noqa: BLE001
        signals.append({"key": "context", "label": "Checkpoint context fit", "value": "unavailable", "state": "unknown", "detail": str(exc)})

    last = _TRAFFIC["last"]
    signals.append(
        {
            "key": "last",
            "label": "Last generation",
            "value": f"{last['agent']} · {last['engine']} · {last['tokens']} tokens" if last else "no generation yet this boot",
            "state": "good" if last and last["tokens"] else "unknown",
            "detail": "Whether the previous run on this server produced tokens at all — the only completion evidence kept.",
        }
    )
    signals.append(
        {
            "key": "fiction",
            "label": "Fiction guard",
            "value": "would refuse" if local.wants_fiction(prompt) else "would answer",
            "state": "thin" if local.wants_fiction(prompt) else "good",
            "detail": "The site never writes stories; prompts matching that pattern are declined before a model runs.",
        }
    )
    return {
        "signals": signals,
        "disclaimer": (
            "These are descriptive signals from this machine, not a calibrated probability of a good answer. "
            "No confidence score is shown because none is measured."
        ),
    }


class CodeLabRequest(BaseModel):
    prompt: str = ""


class CodeRunRequest(BaseModel):
    code: str = ""


_SAFE_IMPORTS = {
    "math", "random", "json", "re", "collections", "itertools", "statistics", "datetime",
    "string", "functools", "decimal", "fractions", "heapq", "bisect", "textwrap", "csv",
    "io", "typing", "dataclasses", "enum", "operator", "unicodedata", "string", "copy",
}
_FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "input", "__import__", "breakpoint", "globals", "locals"}


def _audit_code(code: str) -> list[str]:
    """Refuse the obvious escapes before running anything. Not a sandbox."""
    problems: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error on line {exc.lineno}: {exc.msg}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _SAFE_IMPORTS:
                    problems.append(f"import {alias.name} is not on the Code Lab allowlist")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _SAFE_IMPORTS:
                problems.append(f"from {node.module} import … is not on the Code Lab allowlist")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
            problems.append(f"{node.func.id}() is refused in Code Lab")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"dunder attribute {node.attr} is refused in Code Lab")
    return problems


@app.post("/api/codelab/generate")
def api_codelab_generate(req: CodeLabRequest) -> dict[str, Any]:
    prompt = (req.prompt or "").strip()
    if not prompt:
        return {"code": "", "error": "no prompt", "engine": None}
    started = time.perf_counter()
    try:
        code, label = local.write_code_only(prompt)
        _note_generation("code", label, 0, (time.perf_counter() - started) * 1000)
        return {
            "code": code,
            "engine": label,
            "ms": round((time.perf_counter() - started) * 1000, 1),
            "error": None,
            "review_required": True,
        }
    except Exception as exc:  # noqa: BLE001
        return {"code": "", "engine": None, "error": f"{type(exc).__name__}: {exc}"}


@app.post("/api/codelab/run")
def api_codelab_run(req: CodeRunRequest) -> dict[str, Any]:
    """Run reviewed code with a 15s timeout in an isolated Python process."""
    code = (req.code or "").strip()
    if not code:
        return {"ok": False, "error": "no code to run", "stdout": "", "stderr": ""}
    problems = _audit_code(code)
    if problems:
        return {"ok": False, "refused": True, "error": "Refused before execution", "reasons": problems, "stdout": "", "stderr": ""}
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                cwd=tmp,
            )
        return {
            "ok": proc.returncode == 0,
            "stdout": (proc.stdout or "").strip()[:8000],
            "stderr": (proc.stderr or "").strip()[-4000:],
            "exit_code": proc.returncode,
            "ms": round((time.perf_counter() - started) * 1000, 1),
            "limits": "15s wall clock, isolated interpreter (-I), temp working directory. This is a process timeout and an import allowlist, not an OS sandbox: it does not confine network or the filesystem on its own.",
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timed out after 15s", "stdout": "", "stderr": "", "ms": 15000}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "stdout": "", "stderr": ""}


class HandoffRequest(BaseModel):
    topic: str = ""


@app.post("/api/handoff")
def api_handoff(req: HandoffRequest) -> StreamingResponse:
    """Research → Chat → Code proposal. The code step never executes."""
    topic = (req.topic or "").strip()

    def frames():
        if not topic:
            yield _sse({"error": "no topic"})
            return
        overall = time.perf_counter()
        contexts: dict[str, Any] = {}

        yield _sse({"step": "research", "status": "running", "input": topic})
        started = time.perf_counter()
        try:
            passages, stream = local.stream_research(topic)
            if stream is None:
                raise RuntimeError("no passage in the project docs matched this topic")
            summary = "".join(stream).strip()
            sources = sorted({p["source"] for p in passages})
            contexts["research"] = summary
            _note_generation("research", local.research_label(), 0, (time.perf_counter() - started) * 1000)
            yield _sse(
                {
                    "step": "research",
                    "status": "done",
                    "output": summary,
                    "sources": sources,
                    "engine": local.research_label(),
                    "ms": round((time.perf_counter() - started) * 1000, 1),
                }
            )
        except Exception as exc:  # noqa: BLE001
            yield _sse({"step": "research", "status": "error", "error": f"{type(exc).__name__}: {exc}", "ms": round((time.perf_counter() - started) * 1000, 1)})
            yield _sse({"done": True, "aborted": True})
            return

        yield _sse({"step": "chat", "status": "running", "input": "draft from the research summary"})
        started = time.perf_counter()
        draft_prompt = (
            "Using the research summary below, write a short answer for the user. "
            "Stay on what the summary supports and say when it is thin.\n\n" + contexts["research"]
        )
        try:
            draft = "".join(local.stream_chat("chat", draft_prompt, [])).strip()
            if not draft:
                raise RuntimeError("the chat model returned nothing")
            contexts["chat"] = draft
            _note_generation("chat", _engine("chat"), 0, (time.perf_counter() - started) * 1000)
            yield _sse({"step": "chat", "status": "done", "output": draft, "engine": _engine("chat"), "ms": round((time.perf_counter() - started) * 1000, 1)})
        except Exception as exc:  # noqa: BLE001
            yield _sse({"step": "chat", "status": "error", "error": f"{type(exc).__name__}: {exc}"})

        yield _sse({"step": "code", "status": "running", "input": "a small demo that prints one measured fact"})
        started = time.perf_counter()
        try:
            code, label = local.write_code_only(
                "Write a tiny Python demo related to this explanation. It must print its result."
            )
            if not code:
                raise RuntimeError("the code model returned nothing")
            yield _sse(
                {
                    "step": "code",
                    "status": "review",
                    "output": code,
                    "engine": label,
                    "ms": round((time.perf_counter() - started) * 1000, 1),
                    "note": "Proposed only. Nothing ran; review it in Code Lab to execute.",
                }
            )
        except Exception as exc:  # noqa: BLE001
            yield _sse({"step": "code", "status": "error", "error": f"{type(exc).__name__}: {exc}"})

        yield _sse({"done": True, "total_ms": round((time.perf_counter() - overall) * 1000, 1)})

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class VisionRequest(BaseModel):
    image_base64: str = ""
    question: str = "What is on this screen? Be specific and brief."


@app.post("/api/vision")
def api_vision(req: VisionRequest) -> dict[str, Any]:
    """Describe one explicitly captured PNG. No capture happens here."""
    if not req.image_base64:
        return {"text": "", "error": "no image supplied", "engine": None}
    started = time.perf_counter()
    try:
        text = vision.describe_image(req.image_base64, req.question)
        return {
            "text": text,
            "engine": vision.label(),
            "cloud": True,
            "error": None,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "text": "",
            "engine": None,
            "error": str(exc),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "hint": (
                "Screen descriptions need a vision model. This build has none locally; add GEMINI_API_KEY "
                "to .env to send the capture to Google's free tier, which means the image leaves this machine."
            ),
        }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=str(WEB)), name="static")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Laptop GPT UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", default=None, help="base model checkpoint")
    parser.add_argument(
        "--sft-checkpoint",
        default=None,
        help="optional SFT checkpoint used for chat (default: checkpoints/sft.pt)",
    )
    args = parser.parse_args()
    if args.checkpoint:
        os.environ["GPT_CHECKPOINT"] = args.checkpoint
    if args.sft_checkpoint:
        os.environ["GPT_SFT_CHECKPOINT"] = args.sft_checkpoint
    print(f"checkpoint: {checkpoint_path()}")
    chat = chat_checkpoint_path()
    print(f"chat:       {chat if chat else 'none (chat mode uses the base model)'}")
    print(f"open:       http://{args.host}:{args.port}")
    local.warm()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
