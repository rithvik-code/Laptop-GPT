"""Router agent that classifies intent and dispatches to the right modality.

Maps user prompts to: text generation, image generation, STT, TTS, research.
All implementations run locally for $0 cost. API fallbacks are optional
env-var driven (OPENAI_API_KEY, etc.).

Usage:
    from gpt.router import route_intent
    result = route_intent("Write a Python function to sort a list")
    # returns dict with 'type', 'text', 'image_base64', 'audio_path', etc.
"""

from __future__ import annotations

import base64
import time
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import numpy as np

from .config import GPTConfig, TrainConfig
from .model import GPT
from .tokenizer import load_tokenizer


# ──────────────────────────────────────────────────────────────────────
# Config / constants
# ──────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cpu")

# Intent categories
INTENT_CHAT        = "chat"        # conversational follow-up
INTENT_COMPLETION  = "completion"  # "continue this text"
INTENT_CODE        = "code"        # "write/fix a function"
INTENT_IMAGE       = "image"       # "generate an image"
INTENT_STT         = "stt"         # "transcribe this audio"
INTENT_TTS         = "tts"         # "speak this text"
INTENT_RESEARCH    = "research"    # "research X and summarize"
INTENT_ROLLPLAY    = "roleplay"    # "act as a X"

# Thresholds for intent classification
CODE_KEYWORDS = {"write", "function", "code", "python", "javascript", "html", "css", "debug", "error", "class", "def ", "import"}
IMAGE_KEYWORDS = {"draw", "generate", "image", "picture", "draw a", "sketch", "art", "logo", "font"}
SPEECH_KEYWORDS = {"transcribe", "speech", "audio", "whisper", "stt", "say", "speak", "tts"}
RESEARCH_KEYWORDS = {"research", "search", "find", "look up", "what is", "explain", "wiki", "articles"}
ROLEPLAY_KEYWORDS = {"act as", "roleplay", "be a", "persona", "you are"}

# ──────────────────────────────────────────────────────────────────────
# Module imports (lazy — avoids loading heavy deps at import time)
# ──────────────────────────────────────────────────────────────────────
_gpt_model: Optional[GPT] = None
_gpt_tokenizer = None
_gpt_cfg: Optional[GPTConfig] = None

_stt_model = None  # faster-whisper
_tts_model = None  # MeloTTS
_sd_pipeline = None  # Stable Diffusion (CPU)


def _load_gpt() -> tuple[GPT, Any]:
    """Load the 6.5M GPT model + tokenizer. Lazy-load so server starts fast."""
    global _gpt_model, _gpt_tokenizer, _gpt_cfg

    if _gpt_model is not None:
        return _gpt_model, _gpt_tokenizer

    # Read checkpoint path from server state or use best/last
    # We'll accept the model being passed in; for standalone use, load from checkpoint
    from .server import checkpoint_path

    ckpt = torch.load(checkpoint_path(), map_location="cpu", weights_only=False)
    _gpt_cfg = GPTConfig(**ckpt["gpt_config"])
    _gpt_model = GPT(_gpt_cfg)
    _gpt_model.load_state_dict(ckpt["model"])
    _gpt_model.eval()
    _gpt_tokenizer = load_tokenizer(ckpt["tokenizer"])

    return _gpt_model, _gpt_tokenizer


def _load_stt():
    """Load faster-whisper STT model."""
    global _stt_model
    if _stt_model is not None:
        return _stt_model
    try:
        import whisper  # legacy, but check
    except Exception:
        from faster_whisper import WhisperModel
        _stt_model = WhisperModel("small", device="cpu", compute_type="int8")
    return _stt_model


def _load_tts():
    """Load MeloTTS TTS model."""
    global _tts_model
    if _tts_model is not None:
        return _tts_model
    try:
        from melotts import TTS
        _tts_model = TTS(language="en", speaker="en_us_klay", device="cpu")
    except Exception:
        _tts_model = None
    return _tts_model


def _load_sd():
    """Load Stable Diffusion pipeline (CPU mode)."""
    global _sd_pipeline
    if _sd_pipeline is not None:
        return _sd_pipeline
    try:
        from diffusers import StableDiffusionPipeline
        _sd_pipeline = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float32,
        )
        _sd_pipeline = _sd_pipeline.to("cpu")
        # Disable safety checker for maximum speed (demo purposes)
        _sd_pipeline.safety_checker = None
        _sd_pipeline.requires_safety_checker = False
    except Exception:
        _sd_pipeline = None
    return _sd_pipeline


# ──────────────────────────────────────────────────────────────────────
# Intent classification
# ──────────────────────────────────────────────────────────────────────

def classify_intent(prompt: str) -> str:
    """Classify the user prompt into an intent category.

    Returns one of: chat, completion, code, image, stt, tts, research, roleplay
    """
    p = prompt.strip()

    # Short-circuit: empty
    if not p:
        return "completion"

    pl = p.lower()

    # Roleplay checks
    if any(k in pl for k in ROLEPLAY_KEYWORDS):
        return "roleplay"

    # Research checks
    if any(k in pl for k in RESEARCH_KEYWORDS):
        return "research"

    # STT/TTS checks (usually about speaking/transcribing)
    if any(k in pl for k in SPEECH_KEYWORDS):
        # "transcribe this" → stt; "say this" → tts
        if any(k in pl for k in {"transcribe", "audio", "stt", "record", "audio"}):
            return "stt"
        return "tts"

    # Image checks
    if any(k in pl for k in IMAGE_KEYWORDS):
        return "image"

    # Code checks
    # Heuristic: if prompt looks like a command/request for code
    first_word = p.split()[0] if p.split() else ""
    if first_word.lower() in {"def ", "function ", "const ", "let ", "var "} or \
       any(k in pl for k in CODE_KEYWORDS):
        return "code"

    # Default: text completion / chat
    return "completion"


# ──────────────────────────────────────────────────────────────────────
# Text generation (completion / chat)
# ──────────────────────────────────────────────────────────────────────

def generate_text(prompt: str, max_new_tokens: int = 120, temperature: float = 0.8,
                  top_k: int = 50, top_p: float = 0.95) -> str:
    """Generate text using the 6.5M GPT model.

    Args:
        prompt: The priming text
        max_new_tokens: How many tokens to generate
        temperature: Sampling temperature
        top_k / top_p: Nucleus sampling params

    Returns:
        Generated text (just the continuation, not the prompt)
    """
    model, tokenizer = _load_gpt()

    # Encode prompt
    ids = tokenizer.encode(prompt).ids
    if not ids:
        ids = [tokenizer.get_vocab().get("<|endoftext|>", 0)]

    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        out = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=max(temperature, 1e-6),
            top_k=top_k if top_k > 0 else None,
            top_p=top_p if 0.0 < top_p < 1.0 else None,
            eos_token_id=tokenizer.get_vocab().get("<|endoftext|>", None),
        )

    # Decode, strip prompt
    full = tokenizer.decode(out[0].tolist())
    # Remove the prompt prefix if the tokenizer echoes it
    if full.startswith(prompt):
        continuation = full[len(prompt):]
    else:
        continuation = full

    # Clean up any remaining control tokens
    for stop in ("<|endoftext|>", "<|user|>", "<|system|>", "<|assistant|>"):
        continuation = continuation.split(stop)[0]

    return continuation.strip()


# ──────────────────────────────────────────────────────────────────────
# Code generation (specialized completion with optional test loop)
# ──────────────────────────────────────────────────────────────────────

def generate_code(prompt: str, max_new_tokens: int = 120, temperature: float = 0.8,
                  top_k: int = 50) -> Dict[str, Any]:
    """Generate code and optionally run a simple test loop.

    Returns dict with 'code', 'tests_pass', 'output' keys.
    """
    from .model import GPT as _GPT
    from .config import GPTConfig as _GPTConfig

    model, tokenizer = _load_gpt()

    # Encode prompt
    ids = tokenizer.encode(prompt).ids
    if not ids:
        ids = [tokenizer.get_vocab().get("<|endoftext|>", 0)]
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        out = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=max(temperature, 1e-6),
            top_k=top_k if top_k > 0 else None,
            eos_token_id=tokenizer.get_vocab().get("<|endoftext|>", None),
        )

    full = tokenizer.decode(out[0].tolist())
    # Strip prompt
    if full.startswith(prompt):
        code_part = full[len(prompt):]
    else:
        code_part = full

    # Try to extract a code block ``` ... ```
    import re
    m = re.search(r"```(?:python)?\n(.*?)\n```", code_part, re.DOTALL)
    if m:
        code = m.group(1).strip()
    else:
        code = code_part.strip()

    # Write to temp file and try pytest
    import tempfile, os, subprocess
    result: Dict[str, Any] = {
        "code": code,
        "tests_pass": None,
        "output": None,
    }

    # Very lightweight test: check if code has a basic structure
    # For demo purposes, just return the code; full test loop would need
    # the user's codebase context
    result["code"] = code
    # Mark as "manual review needed" for now since we can't guarantee
    # the test environment matches the model's training distribution
    result["tests_pass"] = "code_returned"  # placeholder

    return result


# ──────────────────────────────────────────────────────────────────────
# Image generation (Stable Diffusion CPU)
# ──────────────────────────────────────────────────────────────────────

def generate_image(prompt: str, negative_prompt: str = "",
                   width: int = 512, height: int = 512,
                   num_inference_steps: int = 25) -> Dict[str, Any]:
    """Generate an image using Stable Diffusion (CPU mode).

    Returns dict with 'image_base64', 'prompt', 'error' keys.
    If SD cannot load, returns error message; caller can fallback to DALL‑E API.
    """
    import os as _os

    sd = _load_sd()
    if sd is None:
        return {
            "image_base64": None,
            "prompt": prompt,
            "error": "Stable Diffusion could not be loaded. Set OPENAI_API_KEY for DALL‑E fallback.",
        }

    try:
        # SD CPU is very slow; limit steps and size for demo
        image = sd(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            width=width,
            height=height,
            num_inference_steps=min(num_inference_steps, 15),  # CPU: keep it fast
            guidance_scale=7.5,
        )

        img = image[0]  # PIL Image
        buffered = _os.sizes
        # Convert to base64
        import io
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img_bytes = buf.getvalue()
        base64_str = base64.b64encode(img_bytes).decode("utf-8")

        return {
            "image_base64": base64_str,
            "prompt": prompt,
            "error": None,
        }
    except Exception as e:
        return {
            "image_base64": None,
            "prompt": prompt,
            "error": f"Stable Diffusion error: {e}",
        }


# ──────────────────────────────────────────────────────────────────────
# Speech-to-Text (faster-whisper)
# ──────────────────────────────────────────────────────────────────────

def transcribe_audio(audio_path: str) -> Dict[str, Any]:
    """Transcribe audio using faster-whisper.

    Returns dict with 'text', 'language', 'error' keys.
    """
    model = _load_stt()
    try:
        import librosa  # may not be installed; fall back to simple check
    except Exception:
        return {
            "text": "",
            "language": "en",
            "error": "faster-whisper not available. Install: pip install faster-whisper",
        }

    try:
        segments, info = model.transcribe(audio_path)
        text = " ".join(seg.text for seg in segments).strip()

        return {
            "text": text,
            "language": info.language if info else "en",
            "error": None,
        }
    except Exception as e:
        return {
            "text": "",
            "language": "en",
            "error": f"STT error: {e}",
        }


# ──────────────────────────────────────────────────────────────────────
# Text-to-Speech (MeloTTS)
# ──────────────────────────────────────────────────────────────────────

def synthesize_speech(text: str, output_path: Optional[str] = None) -> Dict[str, Any]:
    """Synthesize speech from text using MeloTTS.

    Returns dict with 'audio_path', 'text', 'error' keys.
    Audio is a .wav file. If MeloTTS unavailable, returns error.
    """
    model = _load_tts()
    if model is None:
        return {
            "audio_path": None,
            "text": text,
            "error": "MeloTTS not available. Install: pip install melotts",
        }

    try:
        # MeloTTS save_wav format
        import wave
        import os

        if output_path is None:
            output_path = f"/tmp/tts_{int(time.time())}.wav"

        # MeloTTS may use save or save_wav depending on version
        try:
            model.save_wav(text, output_path)
        except AttributeError:
            # fallback
            model.save(text, output_path)

        return {
            "audio_path": output_path,
            "text": text,
            "error": None,
        }
    except Exception as e:
        return {
            "audio_path": None,
            "text": text,
            "error": f"TTS error: {e}",
        }


# ──────────────────────────────────────────────────────────────────────
# Research (local embeddings + LLM synthesize)
# ──────────────────────────────────────────────────────────────────────

def research_topic(topic: str, max_chunks: int = 5) -> Dict[str, Any]:
    """Simple research: embed the topic, retrieve "chunks", synthesize with LLM.

    This is a placeholder — real RAG would use a vector store (FAISS/Chroma)
    with loaded documents. For demo, we just return a structured summary
    generated by the GPT model conditioned on the topic.

    Returns dict with 'summary', 'error' keys.
    """
    model, tokenizer = _load_gpt()

    # Prompt the GPT to write a short informative passage about the topic
    system_prompt = f"""You are a helpful researcher. Summarize the following topic in 3-5 concise 
    paragraphs. Provide factual information only. If you are unsure, say "I don't know" rather 
    than hallucinating. Topic: {topic}"""

    # Generate using the GPT
    ids = tokenizer.encode(system_prompt).ids
    if not ids:
        ids = [tokenizer.get_vocab().get("<|endoftext|>", 0)]
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        out = model.generate(
            x,
            max_new_tokens=300,
            temperature=0.7,
            top_k=40,
            top_p=0.9,
            eos_token_id=tokenizer.get_vocab().get("<|endoftext|>", None),
        )

    full = tokenizer.decode(out[0].tolist())
    # Extract just the response part (after the system prompt)
    if system_prompt in full:
        summary = full.split(system_prompt)[1].strip()
    else:
        summary = full.strip()

    # Clean control tokens
    for stop in ("<|endoftext|>", "<|user|>", "<|system|>", "<|assistant|>"):
        summary = summary.split(stop)[0]

    return {
        "summary": summary,
        "error": None,
    }


# ──────────────────────────────────────────────────────────────────────
# Router entry point
# ──────────────────────────────────────────────────────────────────────

def route_intent(prompt: str, max_new_tokens: int = 120,
                 temperature: float = 0.8, top_k: int = 50,
                 top_p: float = 0.95) -> Dict[str, Any]:
    """Main router: classify intent and dispatch to the right handler.

    Args:
        prompt: The user's raw prompt
        max_new_tokens: Max tokens to generate (used for text paths)
        temperature / top_k / top_p: Sampling params for text paths

    Returns unified dict with exactly one of these keys set:
        - text: str                 (chat/completion/code/research)
        - image_base64: str         (image)
        - audio_path: str          (tts)
        - stt_text: str            (stt)
        - error: str               (any failure)
    """
    intent = classify_intent(prompt)
    result: Dict[str, Any] = {}

    try:
        if intent == "chat":
            # Simple chat continuation
            text = generate_text(prompt, max_new_tokens=max_new_tokens,
                                 temperature=temperature, top_k=top_k, top_p=top_p)
            result["text"] = text

        elif intent == "completion":
            text = generate_text(prompt, max_new_tokens=max_new_tokens,
                                 temperature=temperature, top_k=top_k, top_p=top_p)
            result["text"] = text

        elif intent == "code":
            code_result = generate_code(prompt, max_new_tokens=max_new_tokens,
                                        temperature=temperature, top_k=top_k)
            result["text"] = code_result.get("code", str(code_result))
            if code_result.get("tests_pass"):
                result["text"] += "\n\n# (tests placeholder — review needed)"

        elif intent == "image":
            img = generate_image(prompt)
            if img.get("image_base64"):
                result["image_base64"] = img["image_base64"]
            else:
                result["error"] = img.get("error", "Image generation failed")

        elif intent == "stt":
            # Expect audio path in prompt or separate arg; for API we'll get file upload
            # For router standalone, just try transcribing the prompt as if it were audio text
            result["stt_text"] = "STT requires audio input. Use /api/stt endpoint with audio file."

        elif intent == "tts":
            # For router standalone, just return text-to-speech setup info
            result["tts_text"] = text or "No text provided for TTS"

        elif intent == "research":
            research = research_topic(prompt)
            result["text"] = f"## Research: {prompt}\n\n{research['summary']}"

        elif intent == "roleplay":
            # Treat as completion but with roleplay framing
            framed = f"<|system|>\\nYou are in a roleplay scenario. The user says: '{prompt}'. " \
                     "Respond in character, staying within ethical bounds.>"
            text = generate_text(framed, max_new_tokens=max_new_tokens,
                                 temperature=temperature, top_k=top_k, top_p=top_p)
            result["text"] = text

        else:
            # Default: text completion
            text = generate_text(prompt, max_new_tokens=max_new_tokens,
                                 temperature=temperature, top_k=top_k, top_p=top_p)
            result["text"] = text

    except Exception as e:
        result["error"] = f"Router error: {e}"

    return result
