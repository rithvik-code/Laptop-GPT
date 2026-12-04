# Laptop GPT — a GPT built from scratch on a CPU

A complete, readable implementation of a decoder-only Transformer language
model: tokenizer training, data pipeline, pretraining, checkpointing,
sampling, and optional chat fine-tuning. Everything runs on a normal laptop
CPU with no GPU and no cloud spend.

This is **Track A** of the build plan: the smallest honest version of "a GPT
from scratch". It uses the same architectural ideas as modern open models
(RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings), just at a
size a CPU can actually train.

> **What this is not.** Claude Opus 5.5 and Claude Fable 5.2 are closed
> frontier models trained on tens of thousands of GPUs with proprietary data
> and post-training pipelines. Their weights and architectures are not
> public, and reproducing them costs $100M+. This project is a faithful
> small-scale GPT, not a replica of those systems. See `SCALING.md` for the
> path from here to a cloud-trained model.

---

## Results

<!-- RESULTS:START -->
_Training run in progress; this section is filled in with the measured loss
and sample output once the run completes._
<!-- RESULTS:END -->

---

## Quickstart

### 1. Install

```bash
python -m pip install -r requirements.txt
```

Requires Python 3.10+ and PyTorch. CPU-only PyTorch is fine. On a machine with
an NVIDIA GPU, install the CUDA build and pass `--device cuda`.

### 2. Prepare data

TinyShakespeare (fast, ~1 MB, good for a first run):

```bash
python prepare_data.py --dataset shakespeare
```

TinyStories (better small-model quality; use `--max-bytes` to keep it
laptop-sized):

```bash
python prepare_data.py --dataset tinystories --max-bytes 200000000
```

Your own text file:

```bash
python prepare_data.py --dataset text --input my_corpus.txt --name mycorpus
```

This trains a byte-level BPE tokenizer (8,192 tokens by default), encodes the
corpus to `uint16` binary files, and writes `data/<name>_meta.json`.

### 3. Train

```bash
# ~6.5M params, quick Shakespeare run
python -m gpt.train --preset shakespeare --dataset shakespeare

# ~14M params, the default laptop model
python -m gpt.train --preset laptop --dataset tinystories --max-minutes 240
```

Training is resumable: stop at any time and rerun the same command. Checkpoints
go to `checkpoints/` (`ckpt.pt`, `best.pt`, `final.pt`), and metrics are
appended to `checkpoints/metrics.csv`.

### 4. Sample

```bash
python -m gpt.sample --checkpoint checkpoints/final.pt --prompt "ROMEO:"
python -m gpt.sample --checkpoint checkpoints/final.pt --max-new-tokens 300
```

### 5. Optional: chat fine-tuning

```bash
# Build story-request examples from TinyStories
python make_sft_data.py --source data/tinystories_train.txt --num 1000

python -m gpt.sft --checkpoint checkpoints/final.pt --data data/sft_tinystories.jsonl
python -m gpt.sample --checkpoint checkpoints/sft.pt --chat
```

A tiny hand-written demo dataset is included at `data/sft_demo.jsonl` so the
SFT path can be exercised without TinyStories. Twenty examples need many more
epochs than a real dataset to leave a mark:

```bash
python -m gpt.sft --checkpoint checkpoints/final.pt --data data/sft_demo.jsonl \
  --epochs 40 --lr 2e-4 --out checkpoints/sft.pt
```

### 6. Optional: web UI

A self-contained frontend with a liquid cursor-reveal hero and a live
playground wired to the checkpoint:

```bash
python server.py --port 8000
# open http://127.0.0.1:8000
```

`server.py` picks the newest usable checkpoint automatically (`best.pt`,
`final.pt`, `ckpt.pt`, `sft.pt`). Point it at a specific one with
`--checkpoint`, or `GPT_CHECKPOINT=checkpoints/sft.pt`. If `checkpoints/sft.pt`
exists it is used for chat mode while the base model handles completion; set it
explicitly with `--sft-checkpoint`.

The page reads real training data — `/api/info` for the model summary and
`/api/metrics` for the loss curve from `checkpoints/metrics.csv` — and streams
completions token-by-token from `/api/generate/stream` and `/api/chat/stream`
(falling back to the non-streaming endpoints if needed). If the server is not
running it falls back to a demo curve and sample text, so the static page still
works.

The hero is a canvas: an offscreen layer holds a vivid "blueprint" of the model
(gradient, grid, annotations), and the cursor paints a liquid mask over it with
a fading trail. It is built from plain HTML/CSS/JS with no framework or build
step.

---

## How it works

### Training objective

The model is trained on next-token prediction. For a token sequence
`x_1 ... x_T`, it minimizes the cross-entropy loss

```
L = - (1/T) * sum_t log P(x_{t+1} | x_1 ... x_t)
```

which is equivalent to maximizing the likelihood of the training text. The
reported **perplexity** is `exp(loss)`: roughly, how many equally likely
tokens the model is choosing between at each step.

### Architecture

| Component | Choice |
|---|---|
| Type | Decoder-only Transformer |
| Normalization | Pre-norm RMSNorm |
| Positional encoding | Rotary embeddings (RoPE) |
| Attention | Causal grouped-query attention (GQA) via `scaled_dot_product_attention` |
| Feed-forward | SwiGLU (gated) |
| Embeddings | Token embedding, optionally tied to the output head |
| Dropout | 0 by default (small data, short runs) |
| Context | 256–512 tokens (preset-dependent) |
| Vocabulary | 8,192 BPE tokens |

The `laptop` preset is roughly 13.8M parameters:

```
6 layers x (attention + SwiGLU) + token embedding
n_embd = 384, n_head = 6, head_dim = 64, block_size = 256
```

### Presets

| Preset | Layers | Width | Heads | Context | Params | Intended run |
|---|---|---|---|---|---|---|
| `debug` | 2 | 64 | 2 | 128 | 0.6M | seconds, pipeline check |
| `shakespeare` | 6 | 256 | 8 (4 KV) | 256 | ~6.5M | 1–2 hours |
| `laptop` | 6 | 384 | 6 | 256 | ~13.8M | several hours / overnight |

Override anything from the command line, for example:

```bash
python -m gpt.train --preset laptop --dataset tinystories \
  --n-layer 8 --n-embd 512 --block-size 384 --batch-size 4 --max-minutes 300
```

### Training loop

- AdamW with decoupled weight decay (no decay on norms and biases)
- Linear warmup followed by cosine decay
- Gradient accumulation for a larger effective batch
- Gradient clipping at 1.0
- Periodic validation loss and sample generation
- Atomic checkpoints with optimizer state, so runs resume exactly

---

## Project layout

```
GPT/
├── gpt/
│   ├── config.py      # hyper-parameters and presets
│   ├── tokenizer.py   # BPE training + encode/decode
│   ├── data.py        # memmap dataset and batching
│   ├── model.py       # Transformer (RMSNorm, RoPE, GQA, SwiGLU)
│   ├── train.py       # pretraining loop
│   ├── sample.py      # generation / chat CLI
│   └── sft.py         # supervised fine-tuning
├── prepare_data.py    # download, tokenize, encode
├── make_sft_data.py   # build chat data from TinyStories
├── server.py          # FastAPI server for the web UI
├── web/               # liquid-reveal frontend (index.html, style.css, app.js)
├── data/              # corpus, tokenizer, .bin files
├── checkpoints/       # model checkpoints and metrics
└── requirements.txt
```

---

## Time and size guide

CPU throughput depends heavily on the machine. On the reference laptop
(10-core i7-13620H, 16 GB RAM, no GPU), expect roughly:

| Run | Tokens seen | Approx. wall time |
|---|---|---|
| `debug`, 50 steps | 51K | < 1 minute |
| `shakespeare`, 100 steps | 819K | ~6 minutes (measured) |
| `shakespeare`, 1,000 steps | 8.2M | ~45–60 minutes |
| `shakespeare`, 1,500 steps | 12.3M | ~1.5 hours |
| `laptop`, 1,000 steps | 8.2M | ~2–3 hours |
| `laptop`, overnight (8 h) | 25–35M | overnight |

More tokens is almost always better than a bigger model at this scale. If you
only have a few hours, prefer the `shakespeare` preset on TinyStories over a
larger model trained briefly.

---

## Scaling up

The same code is structured so the model definition does not change when you
move to a GPU. For the next tracks:

- **Track B (GPT-2 class, ~$50–$400):** keep this architecture, raise width
  and depth (`n_layer=12–24`, `n_embd=768`, `block_size=1024`), train on
  FineWeb-Edu or ClimbMix for 2.5B–10B tokens on one rented A100/H100.
- **Track D (2026-style MoE, ~$1K–$20K):** replace the dense SwiGLU with a
  mixture of experts (shared + routed experts, top-k routing, auxiliary-loss-free
  balancing) and consider MLA or hybrid linear attention for long context.

See `SCALING.md` for the concrete recipe, costs, and data sources.

---

## Studio — the observation deck

The page ends in a studio (`#studio`) that exposes the parts the marketing
sections summarise. Every panel reads a real endpoint; when a reading is not
available it says so.

| Instrument | What it reads | Honesty note |
|---|---|---|
| Observatory | `/api/observatory` — checkpoint, step, params, CPU %, memory, request count, tokens generated, active agent, engine labels | CPU is a 150 ms `psutil` sample; memory is the whole machine |
| Training replay | `/api/replay` — `metrics.csv` rows with a scrubber | The log stores no sample text; samples are generated live and labelled as such |
| Time machine | `/api/checkpoints`, `/api/checkpoints/compare` | Loads each `.pt` from disk; never writes to them |
| Arena | `/api/arena` | Each agent fails independently; code is proposed, never executed |
| Knowledge map | `/api/knowledge` — the chunks the Research agent retrieves | Excerpts are verbatim file slices |
| X-ray | `/api/xray` — real attention weights from the shipped checkpoint | Mean over query heads, one forward pass |
| Signal | `/api/agent/stream` token arrivals | Waveform and particles are decorative; probabilities are not streamed |
| Weather | `/api/weather` — cosine coverage, context fit, last run, fiction guard | Descriptive signals, not a calibrated confidence score |
| Handoff | `/api/handoff` (SSE) — research → chat → code | The code step is proposed only |
| Code lab | `/api/codelab/generate`, `/api/codelab/run` | 15 s timeout, isolated interpreter, import allowlist — **not an OS sandbox** |
| Remix wall | `/api/generate-image` (SD-Turbo) | Four CPU renders, then an optional remix |
| Prompt DJ | pure text mixing | No embedding interpolation |
| Branches | `localStorage` | Fork, rename, delete; server keeps nothing |
| Circuit builder | `/api/arena`, one step at a time | Steps are inspectable, retryable, skippable |
| Storefront of sound | WebAudio | Muted by default, never autoplays, respects reduced motion |
| Finale | `/api/replay` + a live chat stream | Full screen, Esc closes |

Cloud engines (Groq, then Gemini) are optional: put `GROQ_API_KEY` and/or
`GEMINI_API_KEY` in `.env` (see `.env.example`). Without keys everything runs on
the local checkpoints. `/api/vision` describes a screenshot only when Gemini is
keyed — there is no local vision model in this checkout, and the endpoint says
so instead of guessing.

## Limitations

- A 7–14M parameter model trained on a laptop has very limited knowledge. It
  can learn spelling, grammar, style, and simple story structure; it cannot
  answer open-domain questions reliably.
- The base model is **not** instruction-tuned. `--chat` works best after SFT.
- Training on TinyShakespeare will overfit if run far beyond a few thousand
  steps; watch validation loss.
- The tokenizer is trained per corpus. A checkpoint only works with the
  tokenizer it was trained with (the path is stored in the checkpoint).
"# Laptop-GPT" 
