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
import csv
import json
import math
import os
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

from gpt.config import GPTConfig
from gpt.model import GPT
from gpt.tokenizer import load_tokenizer
from gpt.router import route_intent, generate_image, transcribe_audio, synthesize_speech, research_topic  # noqa: F401
from gpt.agents import AGENT_NAMES, run_agent
from gpt import models as local


def _history(items):
    return [{"role": item.role, "content": item.content} for item in items]


def _engine(agent: str) -> str:
    return local.engine_label(agent)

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
                    "engine": local.research_label(),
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
                    "engine": local.research_label(),
                    "chips": [],
                }
    except Exception as exc:  # noqa: BLE001
        print(f"research model unavailable: {exc}", flush=True)
    return {"agent": agent, **_fallback("research", message, history)}


@app.post("/api/agent/stream")
def api_agent_stream(req: AgentStreamRequest) -> StreamingResponse:
    """Token stream for chat and research. Sends {"fallback": true} if no model."""
    agent = (req.agent or "chat").strip().lower()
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
                yield _sse(
                    {
                        "done": True,
                        "engine": engine,
                        "sources": sources,
                        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    }
                )
                return

            engine = _engine("chat")
            yield _sse({"meta": {"engine": engine}})
            started = time.perf_counter()
            for token in local.stream_chat("chat", message, history):
                yield _sse({"token": token})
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
