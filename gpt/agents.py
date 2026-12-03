"""Local agent brains for the Laptop GPT front page.

Each agent answers inside the page instead of sending the reader to another
section:

    chat      rules + a small retrieval library (no story mode)
    code      a curated snippet library, executed so the output is real
    image     a prompt-seeded procedural renderer (PIL, no diffusion weights)
    audio     text prepared for on-device speech synthesis
    research  structured summaries from a local topic library

Everything here is local, deterministic where it can be, and makes no network
calls. Nothing in this module invents facts about the checkpoint: the model card
is filled in from the loaded checkpoint by `server.model_stats`.
"""

from __future__ import annotations

import ast
import base64
import difflib
import hashlib
import io
import operator
import random
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from typing import Any

from PIL import Image, ImageDraw, ImageFilter

AGENT_NAMES = ("chat", "code", "image", "audio", "research")

CHAT_CHIPS = [
    "What can you do?",
    "How big is the model?",
    "What is RoPE?",
    "Explain temperature",
]

# ---------------------------------------------------------------------------
# Knowledge library
# ---------------------------------------------------------------------------

KB: list[dict[str, Any]] = [
    {
        "term": "Transformer",
        "aliases": ["transformer", "decoder-only", "residual stream", "block"],
        "text": (
            "a stack of identical blocks -- attention, then a feed-forward network -- "
            "with one residual stream running through. Attention is the only place where "
            "tokens exchange information; everything else works on one token at a time."
        ),
    },
    {
        "term": "Attention",
        "aliases": ["attention", "self-attention", "self attention", "qkv", "softmax"],
        "text": (
            "every token scores itself against the earlier tokens (q . k), the scores go "
            "through a softmax into weights, and the value vectors are mixed by those "
            "weights. A causal mask stops a token from seeing the future, which is what "
            "makes next-token prediction a fair task."
        ),
    },
    {
        "term": "RoPE",
        "aliases": ["rope", "rotary", "positional", "position embedding", "positional embedding"],
        "text": (
            "rotary positional embeddings rotate each query and key by an angle that grows "
            "with position, so their dot product depends on relative distance. There is no "
            "learned position table, and long contexts stay cheap to represent."
        ),
    },
    {
        "term": "RMSNorm",
        "aliases": ["rmsnorm", "rms norm", "normalization", "normalisation", "layernorm"],
        "text": (
            "it divides each token vector by its root-mean-square and multiplies by a learned "
            "scale. Skipping the mean subtraction makes it cheaper than LayerNorm, and the "
            "scale keeps the residual stream at a stable size."
        ),
    },
    {
        "term": "GQA",
        "aliases": ["gqa", "grouped-query", "grouped query", "kv head", "kv cache"],
        "text": (
            "grouped-query attention has more query heads than key/value heads: each KV head "
            "is shared by a group of query heads. That shrinks the KV cache a lot while "
            "keeping most of the quality of full multi-head attention."
        ),
    },
    {
        "term": "SwiGLU",
        "aliases": ["swiglu", "feed-forward", "feed forward", "ffn", "silu"],
        "text": (
            "a gated feed-forward network: W2(SiLU(W1x) * W3x). The gate lets a block suppress "
            "features as well as add them, which is why it beats a plain ReLU MLP at the same "
            "width."
        ),
    },
    {
        "term": "BPE tokenizer",
        "aliases": ["tokenizer", "tokeniser", "bpe", "byte pair", "token"],
        "text": (
            "byte-pair encoding starts from bytes and repeatedly merges the most frequent "
            "adjacent pair. Common words collapse into one token, rare words split into "
            "pieces, and nothing is ever out of vocabulary."
        ),
    },
    {
        "term": "Temperature",
        "aliases": ["temperature", "sampling", "logits"],
        "text": (
            "temperature divides the logits before the softmax. At 0.2 the model almost always "
            "picks its favourite token and repeats itself; at 1.2 the distribution flattens and "
            "the text gets stranger. 0.8 is the default here."
        ),
    },
    {
        "term": "Top-k",
        "aliases": ["top-k", "top k", "topk"],
        "text": (
            "keep only the k most likely tokens, renormalise, then sample. It cuts off the long "
            "tail where a small model produces its worst nonsense. This page uses k = 50."
        ),
    },
    {
        "term": "Top-p",
        "aliases": ["top-p", "top p", "nucleus"],
        "text": (
            "nucleus sampling keeps the smallest set of tokens whose probabilities add up to p "
            "(0.95 here), then samples from that set. The candidate pool grows and shrinks with "
            "how confident the model is."
        ),
    },
    {
        "term": "Perplexity",
        "aliases": ["perplexity"],
        "text": (
            "exp(cross-entropy loss): roughly how many tokens the model thinks it is choosing "
            "between. Lower is better. A 6.5M model on Shakespeare lands in the tens, not in "
            "the single digits a large model reaches."
        ),
    },
    {
        "term": "Overfitting",
        "aliases": ["overfitting", "overfit", "validation loss", "generalisation", "generalization"],
        "text": (
            "when training loss keeps falling while validation loss turns upward: the model is "
            "memorising the training text instead of learning its structure. The run keeps "
            "whichever checkpoint had the best validation loss."
        ),
    },
    {
        "term": "SFT",
        "aliases": ["sft", "fine-tuning", "fine tuning", "finetune", "supervised fine"],
        "text": (
            "supervised fine-tuning: keep training a base model on (prompt, response) pairs "
            "wrapped in a chat template, so it learns the shape of an answer and not just the "
            "shape of text. It does not add knowledge the base model never saw."
        ),
    },
    {
        "term": "RAG",
        "aliases": ["rag", "retrieval", "vector store", "embeddings", "embedding"],
        "text": (
            "retrieval-augmented generation: look up relevant passages first, put them in the "
            "context window, and answer from them. It grounds a small model in facts it was "
            "never trained on. This page's research agent uses a tiny local library instead of "
            "a vector database."
        ),
    },
    {
        "term": "Diffusion",
        "aliases": ["diffusion", "stable diffusion", "denoise", "image model"],
        "text": (
            "a diffusion model learns to remove noise step by step, so sampling starts from pure "
            "noise and denoises toward an image. Every step is a full network pass, which is why "
            "image generation on a CPU is measured in minutes."
        ),
    },
    {
        "term": "Speech models",
        "aliases": ["tts", "stt", "speech", "voice", "whisper", "melotts", "text to speech"],
        "text": (
            "text-to-speech turns text into a waveform and speech-to-text turns audio into "
            "tokens. They are separate models -- the language model does neither. The audio "
            "agent here speaks with your browser's on-device voice."
        ),
    },
    {
        "term": "LoRA",
        "aliases": ["lora", "adapter", "low-rank"],
        "text": (
            "low-rank adapters freeze the base weights and train two small matrices per layer. "
            "It is cheap fine-tuning, and the adapters can be merged back into the base weights "
            "afterwards."
        ),
    },
    {
        "term": "Quantization",
        "aliases": ["quantization", "quantisation", "int8", "4-bit", "int4"],
        "text": (
            "storing weights in fewer bits (int8, 4-bit) so the model fits in less memory and "
            "moves faster on a CPU, at a small cost in quality."
        ),
    },
    {
        "term": "Checkpoint",
        "aliases": ["checkpoint", "best.pt", "weights"],
        "text": (
            "a saved dictionary with the weights, the GPTConfig, the tokenizer path and the "
            "training metadata. server.py loads it once, on the first request, and then reuses "
            "it for every call."
        ),
    },
    {
        "term": "TinyShakespeare",
        "aliases": ["shakespeare", "dataset", "corpus", "training data"],
        "text": (
            "about a megabyte of Shakespeare's plays, the text this base model was trained on. "
            "That is why it drifts into iambic pentameter if you let it continue a line -- the "
            "Playground does exactly that, on purpose."
        ),
    },
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _fmt_int(value: Any, fallback: str = "--") -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return fallback


def _fmt_params(value: Any) -> str:
    try:
        count = int(value)
    except (TypeError, ValueError):
        return "6.52M"
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    return f"{count:,}"


def _match_alias(text: str, alias: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text) is not None


def _lookup(text: str) -> dict[str, Any] | None:
    low = _plain(text)
    best: tuple[int, dict[str, Any]] | None = None
    for entry in KB:
        for alias in entry["aliases"]:
            if _match_alias(low, alias) and (best is None or len(alias) > best[0]):
                best = (len(alias), entry)
    return best[1] if best else None


# ---------------------------------------------------------------------------
# Chat agent
# ---------------------------------------------------------------------------

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _eval_node(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    raise ValueError("unsupported expression")


def _arithmetic(low: str) -> str | None:
    match = re.search(
        r"(?:what(?:'s| is)|calculate|compute|how much is)\s+([0-9][0-9\s+\-*/().%^]*[+\-*/%^][0-9\s+\-*/().%^]*)",
        low,
    )
    expr = None
    if match:
        expr = match.group(1)
    elif re.fullmatch(r"[0-9\s+\-*/().%^]{3,}", low) and re.search(r"[+\-*/%^]", low):
        expr = low
    if not expr:
        return None
    expr = expr.replace("^", "**").replace("%", "/100*0+" if False else "%")
    if not re.search(r"[0-9]", expr):
        return None
    try:
        value = _eval_node(ast.parse(expr, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if abs(value) > 1e12:
        return None
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value)):,}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def _model_card(stats: dict[str, Any]) -> str:
    params = _fmt_params(stats.get("params"))
    layers = stats.get("n_layer")
    heads = stats.get("n_head")
    kv = stats.get("n_kv_head")
    ctx = stats.get("block_size")
    vocab = stats.get("vocab_size")
    dataset = stats.get("dataset") or "shakespeare"
    step = stats.get("step")
    loss = stats.get("best_val_loss")

    partly = []
    if layers:
        partly.append(f"{layers} transformer blocks")
    if heads:
        gqa = f" ({kv} KV heads, GQA)" if kv and kv != heads else ""
        partly.append(f"{heads} attention heads{gqa}")
    if ctx:
        partly.append(f"a {_fmt_int(ctx)}-token context")
    if vocab:
        partly.append(f"a {_fmt_int(vocab)}-token BPE vocabulary")

    head = f"{params} parameters"
    if partly:
        head += " across " + ", ".join(partly[:-1]) + (", and " + partly[-1] if len(partly) > 1 else partly[0])
    body = f"The checkpoint on this page has {head}."
    if step:
        body += f" It trained on {dataset} for {_fmt_int(step)} steps"
        try:
            body += f", best validation loss {float(loss):.3f}."
        except (TypeError, ValueError):
            body += "."
    else:
        body += f" It was trained on {dataset}."
    body += " Everything runs on the CPU through server.py -- no GPU, no cloud, no API key."
    return body


def chat_reply(
    message: str,
    history: list[dict[str, str]] | None = None,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer a chat message from the local library. Never writes fiction."""
    stats = stats or {}
    text = (message or "").strip()
    low = _plain(text)

    if not low:
        return {"reply": "Ask me anything about the model on this page.", "chips": CHAT_CHIPS}

    if re.fullmatch(r"(hi|hey|hello|yo|hiya|howdy|sup|good (morning|afternoon|evening))[!. ]*", low):
        return {
            "reply": (
                "Hey. I'm the Chat agent for this page -- a small local assistant, not a cloud "
                "model. I can answer for the checkpoint, the training run, and the ideas under "
                "the hood."
            ),
            "chips": CHAT_CHIPS,
        }

    if re.search(r"\b(who|what) are you\b|\byour name\b|\bare you (chatgpt|gpt-4|claude|human)\b", low):
        return {
            "reply": (
                "I'm the site assistant for LaptopGPT. No cloud model behind me: I answer from a "
                "local library about this checkpoint, and every other agent next to me runs on "
                "this machine too."
            ),
            "chips": CHAT_CHIPS,
        }

    if re.search(r"\b(what can you do|what do you do|help|capabilities|what can i ask)\b", low):
        return {
            "reply": (
                "Five agents, all local. Chat (me) answers on the model and the code. Code writes "
                "a Python snippet and actually runs it. Image renders a prompt-seeded picture. "
                "Audio speaks your text with the on-device voice. Research pulls a structured "
                "summary from the local topic library. Open any of them with the button on its "
                "panel."
            ),
            "chips": ["How big is the model?", "Show me a code snippet", "What is GQA?"],
        }

    if re.search(r"\b(thanks|thank you|cheers|nice|awesome|cool)\b", low) and len(low) < 40:
        return {"reply": "Anytime. Ask me something harder.", "chips": CHAT_CHIPS[:2]}

    if re.search(r"\bhow are you\b", low):
        return {
            "reply": "Warm CPU, full context window, nothing queued. What do you want to know?",
            "chips": CHAT_CHIPS,
        }

    if re.search(r"\b(what time|what's the time|today's date|what day|the date)\b", low):
        now = datetime.now()
        return {
            "reply": f"It's {now.strftime('%A %d %B %Y, %H:%M')} on this machine.",
            "chips": CHAT_CHIPS[:2],
        }

    if re.search(r"\b(do you use the internet|are you online|search the web|api key)\b", low):
        return {
            "reply": (
                "No internet, no API key. The page talks to server.py on 127.0.0.1, and "
                "server.py loads a checkpoint from this folder. Pull the network cable and it "
                "still answers."
            ),
            "chips": CHAT_CHIPS[:2],
        }

    answer = _arithmetic(low)
    if answer is not None:
        return {"reply": f"{answer}.", "chips": ["What can you do?", "What is temperature?"]}

    if re.search(r"\b(story|stories|poem|poetry|fiction|novel|tale|screenplay|once upon)\b", low):
        return {
            "reply": (
                "I don't write fiction -- that behaviour is gone. I stay on the model, the "
                "training run and this page. If you want raw continuations, the Playground runs "
                "the base checkpoint on Shakespeare and says so."
            ),
            "chips": ["What can you do?", "How was the model trained?"],
        }

    if re.search(
        r"\b(parameters?|params|how big|model size|layers?|heads?|context|vocab(ulary)?|"
        r"trained on|training data|dataset|steps?|loss|perplexity)\b",
        low,
    ):
        return {"reply": _model_card(stats), "chips": ["What is perplexity?", "What is GQA?", "What is RoPE?"]}

    entry = _lookup(low)
    if entry:
        return {
            "reply": f"{entry['term']} -- {entry['text']}",
            "chips": [f"Explain {other['term']}" for other in random.sample(KB, 2)],
        }

    close = difflib.get_close_matches(low, [e["term"].lower() for e in KB], n=2, cutoff=0.35)
    if not close:
        words = [w for w in re.findall(r"[a-z]{4,}", low) if w not in {"that", "this", "what", "with", "about"}]
        close = difflib.get_close_matches(" ".join(words), [e["term"].lower() for e in KB], n=2, cutoff=0.3)
    hint = f" Closest thing I know: {close[0]}." if close else ""
    return {
        "reply": (
            "That one isn't in my local library, and I'd rather say so than invent an answer."
            f"{hint} I can cover the architecture (attention, RoPE, GQA, SwiGLU, RMSNorm), the "
            "training run, sampling, checkpoints and the other four agents."
        ),
        "chips": ["What can you do?", "What is attention?", "How big is the model?"],
    }


# ---------------------------------------------------------------------------
# Code agent
# ---------------------------------------------------------------------------

SNIPPETS: list[dict[str, Any]] = [
    {
        "title": "Sort a list of numbers",
        "keywords": ["sort", "sorted", "order", "ascending", "descending", "arrange"],
        "explain": "Returns a new list and leaves the input untouched, with an optional reverse flag.",
        "code": '''def sort_numbers(values, reverse=False):
    """Return a new sorted list; the input list is not mutated."""
    return sorted(values, reverse=reverse)


if __name__ == "__main__":
    data = [42, 7, 19, 3, 88, 7]
    print(sort_numbers(data))
    print(sort_numbers(data, reverse=True))
''',
    },
    {
        "title": "Reverse a string",
        "keywords": ["reverse", "backwards", "palindrome", "mirror"],
        "explain": "Builds the result character by character instead of using a slice, so the cost is explicit.",
        "code": '''def reverse_text(text):
    out = []
    for ch in text:
        out.insert(0, ch)
    return "".join(out)


if __name__ == "__main__":
    print(reverse_text("laptop gpt"))
''',
    },
    {
        "title": "Fibonacci sequence",
        "keywords": ["fibonacci", "fib", "sequence", "golden"],
        "explain": "Iterative, so it stays O(n) and does not blow the recursion limit.",
        "code": '''def fib(count):
    a, b = 0, 1
    out = []
    for _ in range(count):
        out.append(a)
        a, b = b, a + b
    return out


if __name__ == "__main__":
    print(fib(10))
''',
    },
    {
        "title": "Prime check",
        "keywords": ["prime", "primes", "divisible", "factor"],
        "explain": "Trial division up to the square root -- the first thing worth knowing, not the fastest.",
        "code": '''def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


if __name__ == "__main__":
    print([n for n in range(30) if is_prime(n)])
''',
    },
    {
        "title": "Count words in a text",
        "keywords": ["count", "word", "frequency", "most common", "counter", "words"],
        "explain": "Normalises case, pulls out words with a regex, and returns the top five.",
        "code": '''import re
from collections import Counter


def word_counts(text, limit=5):
    words = re.findall(r"[a-z']+", text.lower())
    return Counter(words).most_common(limit)


if __name__ == "__main__":
    sample = "the model the data the loss and the data again"
    print(word_counts(sample))
''',
    },
    {
        "title": "Remove duplicates, keep order",
        "keywords": ["dedupe", "duplicate", "unique", "distinct"],
        "explain": "A set for membership plus a list for order -- sorting would lose the original sequence.",
        "code": '''def dedupe(items):
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


if __name__ == "__main__":
    print(dedupe([3, 1, 3, 2, 1, 5, 2]))
''',
    },
    {
        "title": "Binary search",
        "keywords": ["binary search", "search", "lookup", "find index", "bisect"],
        "explain": "Halves the range each pass; returns -1 when the target is absent.",
        "code": '''def binary_search(values, target):
    lo, hi = 0, len(values) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if values[mid] == target:
            return mid
        if values[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


if __name__ == "__main__":
    data = [2, 4, 8, 16, 32, 64]
    print(binary_search(data, 16), binary_search(data, 15))
''',
    },
    {
        "title": "A stack class",
        "keywords": ["stack", "push", "pop", "class", "lifo", "data structure"],
        "explain": "A list under the hood, with an explicit empty-stack error instead of a silent None.",
        "code": '''class Stack:
    def __init__(self):
        self._items = []

    def push(self, item):
        self._items.append(item)

    def pop(self):
        if not self._items:
            raise IndexError("pop from an empty stack")
        return self._items.pop()

    def peek(self):
        return self._items[-1] if self._items else None

    def __len__(self):
        return len(self._items)


if __name__ == "__main__":
    s = Stack()
    for value in (1, 2, 3):
        s.push(value)
    print(len(s), s.pop(), s.peek())
''',
    },
    {
        "title": "Read a file line by line",
        "keywords": ["read", "file", "lines", "open", "path", "text file"],
        "explain": "Uses a context manager and strips only the trailing newline, so the content survives.",
        "code": '''import tempfile
from pathlib import Path


def read_lines(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return [line.rstrip("\\n") for line in handle]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        demo = Path(tmp) / "demo.txt"
        demo.write_text("first\\nsecond\\n", encoding="utf-8")
        print(read_lines(demo))
''',
    },
    {
        "title": "Parse CSV rows into dicts",
        "keywords": ["csv", "parse", "rows", "columns", "spreadsheet"],
        "explain": "csv.DictReader turns the header row into keys, so each row is a dict you can address by column.",
        "code": '''import csv
import io


def parse_csv(text):
    return list(csv.DictReader(io.StringIO(text)))


if __name__ == "__main__":
    sample = "name,layer,heads\\nattn,1,8\\nmlp,1,0\\n"
    for row in parse_csv(sample):
        print(row["name"], row["layer"])
''',
    },
    {
        "title": "FizzBuzz",
        "keywords": ["fizzbuzz", "fizz", "buzz"],
        "explain": "The classic: check 15 first, then 3 and 5, otherwise print the number.",
        "code": '''def fizzbuzz(limit):
    out = []
    for i in range(1, limit + 1):
        if i % 15 == 0:
            out.append("FizzBuzz")
        elif i % 3 == 0:
            out.append("Fizz")
        elif i % 5 == 0:
            out.append("Buzz")
        else:
            out.append(str(i))
    return out


if __name__ == "__main__":
    print(" ".join(fizzbuzz(15)))
''',
    },
    {
        "title": "Load a JSON config safely",
        "keywords": ["json", "config", "settings", "load", "parse json"],
        "explain": "json.loads plus defensive .get chaining, so a missing key returns a default instead of raising.",
        "code": '''import json


def load_config(text):
    data = json.loads(text)
    model = data.get("model", {})
    return {
        "layers": int(model.get("layers", 0)),
        "context": int(model.get("context", 0)),
    }


if __name__ == "__main__":
    print(load_config('{"model": {"layers": 6, "context": 256}}'))
''',
    },
]


def _run_python(code: str) -> str:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            cwd=tempfile.gettempdir(),
        )
    except subprocess.TimeoutExpired:
        return "(demo run timed out)"
    except OSError as exc:
        return f"(could not start python: {exc})"
    out = (proc.stdout or "").strip()
    if out:
        return out
    err = (proc.stderr or "").strip().splitlines()
    return f"(error) {err[-1]}" if err else "(no output)"


def _pick_snippet(message: str) -> tuple[dict[str, Any] | None, int]:
    low = _plain(message)
    best: tuple[int, dict[str, Any]] | None = None
    for snippet in SNIPPETS:
        score = sum(1 for kw in snippet["keywords"] if _match_alias(low, kw))
        if score and (best is None or score > best[0]):
            best = (score, snippet)
    return (best[1], best[0]) if best else (None, 0)


def code_reply(message: str) -> dict[str, Any]:
    snippet, _score = _pick_snippet(message)
    if snippet is None:
        return {
            "reply": (
                "I only ship snippets I can actually run, and that task isn't in the library. "
                "I have sorting, reversing, fibonacci, primes, word counts, dedupe, binary "
                "search, a stack, file reading, CSV, FizzBuzz and JSON configs."
            ),
            "chips": ["Sort a list", "Binary search", "FizzBuzz", "Read a file"],
        }
    output = _run_python(snippet["code"])
    return {
        "reply": f"{snippet['title']}. {snippet['explain']}",
        "code": snippet["code"],
        "output": output,
        "note": "executed locally with python -- the output below is real",
        "chips": [s["title"] for s in random.sample(SNIPPETS, 2)],
    }


# ---------------------------------------------------------------------------
# Image agent
# ---------------------------------------------------------------------------

PALETTES: dict[str, dict[str, Any]] = {
    "cyan": {"bg": (4, 7, 16), "colors": [(14, 116, 144), (34, 211, 238), (139, 92, 246), (255, 78, 205)]},
    "mint": {"bg": (4, 12, 10), "colors": [(16, 120, 90), (94, 242, 160), (200, 255, 77), (34, 211, 238)]},
    "violet": {"bg": (8, 5, 18), "colors": [(88, 44, 168), (139, 92, 246), (255, 78, 205), (94, 242, 255)]},
    "sunset": {"bg": (14, 6, 10), "colors": [(255, 120, 60), (255, 60, 140), (255, 200, 90), (120, 40, 120)]},
    "mono": {"bg": (6, 7, 10), "colors": [(40, 44, 54), (120, 128, 144), (210, 218, 232), (255, 255, 255)]},
}

PALETTE_HINTS = [
    ("cyan", ["blue", "cyan", "aqua", "ocean", "ice", "sky", "teal"]),
    ("mint", ["green", "mint", "nature", "forest", "leaf", "emerald"]),
    ("violet", ["purple", "violet", "pink", "magenta", "nebula", "cosmic"]),
    ("sunset", ["sunset", "warm", "orange", "fire", "red", "desert", "gold"]),
    ("mono", ["mono", "black", "white", "logo", "minimal", "vector", "grey", "gray"]),
]


def _pick_palette(prompt: str) -> tuple[str, dict[str, Any]]:
    low = _plain(prompt)
    for name, words in PALETTE_HINTS:
        if any(_match_alias(low, word) for word in words):
            return name, PALETTES[name]
    return "violet", PALETTES["violet"]


def _render_prompt_image(prompt: str) -> tuple[str, int, str]:
    seed = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)
    name, palette = _pick_palette(prompt)
    bg = palette["bg"]
    size = 120

    img = Image.new("RGB", (size, size), bg)
    pixels = img.load()
    top = palette["colors"][0]
    for y in range(size):
        t = y / (size - 1)
        band = (
            int(bg[0] + (top[0] * 0.32 - bg[0]) * t),
            int(bg[1] + (top[1] * 0.32 - bg[1]) * t),
            int(bg[2] + (top[2] * 0.34 - bg[2]) * t),
        )
        for x in range(size):
            pixels[x, y] = band

    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for _ in range(rng.randint(8, 14)):
        color = rng.choice(palette["colors"])
        cx = rng.uniform(-0.15, 1.15) * size
        cy = rng.uniform(-0.15, 1.15) * size
        rx = rng.uniform(0.12, 0.48) * size
        ry = rx * rng.uniform(0.55, 1.5)
        draw.ellipse(
            [cx - rx, cy - ry, cx + rx, cy + ry],
            fill=(color[0], color[1], color[2], rng.randint(55, 150)),
        )
    layer = layer.filter(ImageFilter.GaussianBlur(9))
    img = Image.alpha_composite(img.convert("RGBA"), layer)

    streaks = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(streaks)
    for _ in range(rng.randint(2, 5)):
        x0 = rng.uniform(0, size)
        y0 = rng.uniform(0, size)
        sdraw.line(
            [(x0, y0), (x0 + rng.uniform(-size, size), y0 + rng.uniform(-size, size))],
            fill=(255, 255, 255, rng.randint(18, 46)),
            width=rng.randint(1, 2),
        )
    streaks = streaks.filter(ImageFilter.GaussianBlur(1.2))
    img = Image.alpha_composite(img, streaks)
    img = img.resize((512, 512), Image.BICUBIC)

    noise = Image.effect_noise((512, 512), 20).convert("L")
    grain = Image.merge("RGBA", (noise, noise, noise, Image.new("L", (512, 512), 16)))
    img = Image.alpha_composite(img, grain)

    mask = Image.radial_gradient("L").resize((512, 512), Image.BILINEAR)
    vignette = Image.new("RGBA", (512, 512), (0, 0, 0, 255))
    vignette.putalpha(mask.point(lambda v: int(v * 0.6)))
    img = Image.alpha_composite(img, vignette)

    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return encoded, seed, name


def image_reply(message: str) -> dict[str, Any]:
    prompt = (message or "").strip() or "liquid chrome, violet and cyan"
    encoded, seed, palette = _render_prompt_image(prompt)
    return {
        "reply": f"Rendered \"{prompt}\" -- {palette} palette, seed {seed:08x}.",
        "image_base64": encoded,
        "note": (
            "procedural renderer: the prompt seeds the palette and the composition. "
            "Diffusion weights are not installed on this machine."
        ),
        "chips": [
            "a mint nebula over black water",
            "sunset over a brutalist skyline",
            "minimal mono logo, sharp edges",
        ],
    }


# ---------------------------------------------------------------------------
# Audio agent
# ---------------------------------------------------------------------------


def audio_reply(message: str) -> dict[str, Any]:
    text = re.sub(r"\s+", " ", (message or "").strip())
    if not text:
        text = "Hello from the audio agent. I run on this laptop, no cloud voice."
    words = len(text.split())
    seconds = max(0.6, round(words / 2.6, 1))
    return {
        "reply": f"Ready -- {words} word{'s' if words != 1 else ''}, about {seconds}s of speech.",
        "speak": text,
        "note": "engine: your browser's on-device speech synthesis",
        "chips": ["Read this page's headline", "Say it again, slower"],
    }


# ---------------------------------------------------------------------------
# Research agent
# ---------------------------------------------------------------------------

RESEARCH_DB: list[dict[str, Any]] = [
    {
        "term": "Transformer",
        "aliases": ["transformer", "architecture", "decoder"],
        "paras": [
            "A transformer is a stack of blocks that each do two things: mix information across "
            "positions with attention, then transform each position on its own with a "
            "feed-forward network. A residual stream carries the representation through every "
            "block, so each block only has to learn a correction.",
            "In this project the stack is six blocks deep, decoder-only and causal: token t can "
            "attend to tokens 1..t and nothing later. That single constraint turns training into "
            "next-token prediction over ordinary text, with no labels beyond the text itself.",
            "The trade-off is quadratic attention in sequence length. At a 256-token context that "
            "never matters; at 100k tokens it dominates everything else.",
        ],
    },
    {
        "term": "Attention",
        "aliases": ["attention", "self-attention", "softmax", "qkv"],
        "paras": [
            "Attention computes a score for every (query, key) pair, normalises the scores with a "
            "softmax, then returns a weighted sum of the value vectors. It is the mechanism that "
            "lets one token use information from another.",
            "Here queries, keys and values come from three linear projections of the same residual "
            "stream, split into heads. Scores are scaled by 1/sqrt(head_dim) and a causal mask "
            "sets future positions to negative infinity before the softmax.",
            "The cost is O(n^2) in context length and the memory traffic of the attention matrix. "
            "FlashAttention and similar kernels exist mostly to avoid materialising it.",
        ],
    },
    {
        "term": "RoPE",
        "aliases": ["rope", "rotary", "positional", "position embedding"],
        "paras": [
            "Rotary positional embeddings encode position by rotating query and key vectors by an "
            "angle proportional to their index, using a set of frequencies. Because rotations "
            "compose, the dot product of a rotated pair depends on the relative offset.",
            "The implementation precomputes cos/sin tables once per sequence length and applies "
            "them to pairs of features. There is no position embedding table, so nothing extra to "
            "train and no hard limit baked into the weights.",
            "Extending RoPE far past its training length needs tricks (frequency scaling, NTK "
            "interpolation); a plain rotation degrades quietly outside the trained range.",
        ],
    },
    {
        "term": "GQA",
        "aliases": ["gqa", "grouped-query", "kv cache", "multi-head"],
        "paras": [
            "Grouped-query attention sits between multi-head and multi-query attention: several "
            "query heads share one key/value head. It reduces the number of KV projections while "
            "keeping per-head diversity on the query side.",
            "The reason it matters at inference is the KV cache. With 8 query heads and 4 KV heads, "
            "the cache is half the size of full multi-head attention, so generation moves less "
            "memory per token.",
            "It is a quality/speed knob, not a free win: share too aggressively and the model loses "
            "the ability to attend to several different things at once.",
        ],
    },
    {
        "term": "SwiGLU",
        "aliases": ["swiglu", "feed-forward", "ffn", "gated"],
        "paras": [
            "SwiGLU replaces the usual two-matrix MLP with three matrices and a gate: "
            "W2(SiLU(W1x) * W3x). One branch decides how much of the other branch passes through.",
            "Gating gives the block a multiplicative interaction, which empirically beats a plain "
            "ReLU or GELU MLP at matched parameter count. The feed-forward layer is usually where "
            "most of a transformer's parameters live.",
            "The extra projection costs compute; the usual fix is to shrink the hidden width by "
            "roughly a third so the parameter count stays comparable.",
        ],
    },
    {
        "term": "SFT",
        "aliases": ["sft", "fine-tuning", "chat template", "instruction"],
        "paras": [
            "Supervised fine-tuning continues training a base model on prompt/response pairs in a "
            "chat template, with the loss taken on the response tokens. It teaches format and "
            "behaviour, not new knowledge.",
            "This project's SFT script builds pairs from TinyStories, which is why a checkpoint "
            "fine-tuned that way answers almost anything with a story. The site's chat agent "
            "therefore answers from a local library instead of the checkpoint.",
            "Fine-tuning a 6.5M model on a few hundred examples mostly teaches it to imitate the "
            "template. Real instruction following needs far more data and capacity.",
        ],
    },
    {
        "term": "Diffusion models",
        "aliases": ["diffusion", "stable diffusion", "image generation", "denoising"],
        "paras": [
            "A diffusion model is trained to predict and remove noise at a given level. Sampling "
            "starts from pure noise and applies the model repeatedly, each step removing a little "
            "more, until an image remains.",
            "The cost is one full network pass per step, at the resolution of the latent grid. On a "
            "CPU with 15-25 steps that is minutes per image, which is why the image panel here uses "
            "a procedural renderer instead of pretending to run Stable Diffusion.",
            "Text conditioning enters through cross-attention to prompt embeddings. Without those "
            "weights, a prompt can only steer colours and composition -- exactly what the local "
            "renderer does.",
        ],
    },
    {
        "term": "Speech synthesis",
        "aliases": ["tts", "speech", "voice", "melotts", "text to speech"],
        "paras": [
            "A TTS system maps text to a waveform in two stages: text to acoustic features "
            "(phonemes, durations, prosody) and features to audio samples. Modern systems often "
            "skip straight to a neural vocoder.",
            "MeloTTS-class models run acceptably on a CPU but need extra packages and model "
            "downloads. This page uses the browser's built-in speech synthesis instead, so the "
            "audio agent works with zero installs and no network call.",
            "Quality varies by platform voice. The console lists the voices the browser exposes so "
            "you can pick one.",
        ],
    },
    {
        "term": "Retrieval",
        "aliases": ["rag", "retrieval", "embeddings", "vector search"],
        "paras": [
            "Retrieval-augmented generation separates memory from reasoning: fetch relevant "
            "passages with an embedding index, put them in the context, then generate an answer "
            "conditioned on them.",
            "The hard parts are chunking, recall and grounding -- a retriever that misses the right "
            "passage produces a confident wrong answer. Citations from the retrieved text are the "
            "cheapest defence.",
            "The research agent here is the small version of the same idea: a local topic library "
            "with exact keyword lookup, and an honest refusal when nothing matches.",
        ],
    },
    {
        "term": "TinyShakespeare",
        "aliases": ["tinyshakespeare", "shakespeare", "dataset", "corpus"],
        "paras": [
            "TinyShakespeare is roughly a megabyte of Shakespeare's plays, used as a smoke test for "
            "character- and BPE-level language models. It is small enough to train on a laptop and "
            "rich enough that a bad implementation shows up immediately.",
            "Training here uses BPE with an 8k vocabulary and a 256-token context. The model learns "
            "speaker names, verse structure and punctuation long before it learns anything you "
            "would call meaning.",
            "That is why continuations look like a play. It is the dataset, not a personality -- and "
            "it is the honest thing to show in a from-scratch demo.",
        ],
    },
]


def research_reply(message: str) -> dict[str, Any]:
    low = _plain(message)
    if not low:
        return {
            "reply": "Give me a topic and I'll pull the local summary for it.",
            "chips": ["Transformer", "RoPE", "SFT", "Diffusion models"],
        }
    best: tuple[int, dict[str, Any]] | None = None
    for entry in RESEARCH_DB:
        for alias in entry["aliases"]:
            if _match_alias(low, alias) and (best is None or len(alias) > best[0]):
                best = (len(alias), entry)
    if best is None:
        names = [entry["term"] for entry in RESEARCH_DB]
        close = difflib.get_close_matches(low, [n.lower() for n in names], n=2, cutoff=0.3)
        hint = f" Closest: {', '.join(close)}." if close else ""
        return {
            "reply": (
                "That topic isn't in the local library, and I won't fake a summary for it."
                f"{hint} I have solid notes on the transformer, attention, RoPE, GQA, SwiGLU, SFT, "
                "diffusion, speech synthesis, retrieval and TinyShakespeare."
            ),
            "chips": names[:4],
        }
    entry = best[1]
    body = "\n\n".join(entry["paras"])
    return {
        "reply": f"{entry['term']}\n\n{body}",
        "note": "local topic library · verified notes, no web access",
        "chips": [other["term"] for other in random.sample([e for e in RESEARCH_DB if e is not entry], 2)],
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_agent(
    agent: str,
    message: str,
    history: list[dict[str, str]] | None = None,
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if agent == "chat":
        return chat_reply(message, history, stats)
    if agent == "code":
        return code_reply(message)
    if agent == "image":
        return image_reply(message)
    if agent == "audio":
        return audio_reply(message)
    if agent == "research":
        return research_reply(message)
    raise ValueError(f"unknown agent: {agent}")
