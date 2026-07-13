# Defensive Architect — Local Fine-Tuning Workbench

A complete, **fully local** workbench for fine-tuning language models on Apple Silicon Macs. Describe what you want in plain English, the workbench uses your local model to generate a dataset for that goal, you train it with MLX LoRA, and export the result as a **GGUF file** you can drop straight into Ollama.

**No API keys. No cloud. Your data never leaves your machine.**

---

## Table of Contents

- [What This Project Does](#what-this-project-does)
- [Quick Start](#quick-start)
- [The Six-Step Workflow](#the-six-step-workflow)
- [Architecture](#architecture)
- [What to Expect](#what-to-expect)
- [Using Your Trained Model](#using-your-trained-model)
- [Module Reference](#module-reference)
- [Troubleshooting](#troubleshooting)
- [File Structure](#file-structure)

---

> [!TIP]
> Looking for a detailed, screen-by-screen walkthrough with input examples? Check out the [Wizard User Manual](file:///Users/joshua.giles/ZCodeProject/defensive-architect/WIZARD_GUIDE.md).

## What This Project Does

This is a **self-contained fine-tuning workbench** that runs entirely on your Mac. You give it a goal in natural language ("I want a model that writes terse Rust for game dev"), and it:

1. **Parses your goal** into a structured training spec using your local model
2. **Generates a dataset** of diverse, validated training examples for that goal
3. **Lets you review, edit, or import your own data**
4. **Fine-tunes a base model** with MLX LoRA — real training, real loss curve, on your GPU
5. **Exports the result** as both MLX (fastest on Mac) and GGUF (universal — Ollama, LM Studio, anywhere)
6. **Hands you a download** plus a ready-to-use Ollama Modelfile

### Supported goal types

| Type | What it's for | Example prompt |
|------|---------------|----------------|
| **instruction** | Chat / helpful assistant | "a model that answers coding questions helpfully" |
| **domain** | Specialized knowledge | "an expert on my company's internal API" |
| **style** | Voice / format consistency | "writes in the terse style of our tech lead" |
| **code** | Structured output | "produces SQL schemas from natural-language specs" |

The wizard auto-detects the goal type from your description, but you can override it.

### What makes it "defensive"

Every layer has fail-safes so bad data never silently propagates:
- Model returns malformed JSON? It's repaired or regenerated, never kept broken
- An example fails validation? It's retried, then dropped if still bad
- Generation producing >70% garbage? It stops and tells you, rather than burning hours
- Every model call retries 3× with exponential backoff

---

## Quick Start

```bash
cd defensive-architect
pip install -r requirements.txt

# One-time: build llama.cpp so you can export to GGUF (~5 min)
bash setup_llamacpp.sh

# Launch the workbench
python wizard.py
# → open http://127.0.0.1:7860 in your browser
```

**Prerequisites:** macOS on Apple Silicon (M1/M2/M3/M4), Python 3.10+, ~20GB free disk. A local model installed in Ollama (e.g. `ollama pull nemotron3:33b`) OR a `.gguf` file on disk.

---

## The Six-Step Workflow

### Step 1 — Setup

**What you do:** Pick the model that will *generate* your dataset (Ollama / a `.gguf` file / HuggingFace), and pick the *training model* size (3B / 7B / 14B).

**What happens:** The wizard probes your system — checks if Ollama is running, if `llama-cpp-python` and `huggingface_hub` are installed, if llama.cpp is built. Health badges show what's ready.

**Capabilities:** Three generation backends, all optional (only install the one you'll use). Three training presets with honest memory/time estimates.

### Step 2 — Describe Your Goal

**What you do:** Type what you want the trained model to do, in plain English.

**What happens:** Your local model parses the description into a structured spec — goal type, domain, a system prompt for the trained model, style notes, and 8–15 diverse example "seeds" that will drive dataset generation.

**Capabilities:** The spec is shown for your review before any data is generated. You can go back and refine your description. If the model returns a sparse spec, fallback seeds are synthesized.

### Step 3 — Generate Dataset

**What you do:** Set how many samples (default from the spec, 20–200). Hit Generate.

**What happens:** The local model creates training examples one at a time. Each example is validated (correct schema, non-empty, reasonable length). Bad ones are regenerated once, then skipped. Near-duplicates are removed by content hash. Live progress streams to the browser: `[3/50] ✓`, `[4/50] ✗ missing assistant role`, etc.

**Capabilities:** Diversity is enforced via temperature variation across seed cycles. A safety valve stops generation if >70% of attempts fail. Output is normalized to `{"messages": [...]}` format.

### Step 4 — Review & Import

**What you do:** Preview the generated dataset (first 50 rows). Optionally import your own `.jsonl`/`.json` file or paste rows. Edit the system prompt. Approve.

**What happens:** Imported data merges with (or replaces) generated data. All formats accepted: `{"messages": [...]}`, `{"prompt", "completion"}`, `{"input", "output"}`, `{"question", "answer"}`. Dedup runs on the combined set.

**Capabilities:** Full manual override — you can skip generation entirely and train on 100% your own data. The wizard validates the final dataset and warns if quality is low.

### Step 5 — Train

**What you do:** Set LoRA hyperparameters (rank, iters, batch size — sensible defaults pre-filled). Hit Start Training.

**What happens:** The wizard converts your dataset into the directory layout MLX requires (`train.jsonl` + `valid.jsonl`, each line `{"text": "<chat-templated conversation>"}`), writes the LoRA YAML config, and runs `mlx_lm.lora` locally. A live loss chart and per-iteration log stream to the browser.

**Capabilities:** Real Apple Silicon training via the unified memory fabric. No cloud, no remote GPU. Adapters are saved to disk for the export step.

### Step 6 — Export & Download

**What you do:** Pick a GGUF quantization (Q4_K_M recommended). Hit Export.

**What happens:**
1. **Fuse** — LoRA adapters are merged back into the base model (`mlx_lm.fuse`)
2. **MLX output** — the merged model is saved as a directory (`.safetensors` + tokenizer)
3. **GGUF conversion** — MLX → HuggingFace format → `.gguf` via llama.cpp's `convert_hf_to_gguf.py`
4. **Quantization** — `llama-quantize` produces a 4-bit/5-bit/8-bit GGUF
5. **Modelfile** — an Ollama Modelfile is generated next to the GGUF

**Capabilities:** Three download buttons — GGUF (universal), MLX (fastest on Mac), Modelfile. If llama.cpp isn't set up, GGUF is gracefully skipped and you still get the MLX model + a clear "run setup_llamacpp.sh" message.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                    LOCAL FINE-TUNING WORKBENCH                       │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Browser UI (templates/wizard.html)                                  │
│  ┌────────────────────────────────────────────────────────────────┐  │
│  │  Single-file HTML/CSS/JS · dark theme · live WebSocket stream   │  │
│  │  Six-step stepper · per-step forms · loss chart · download cards│  │
│  └────────────────────────────────────────────────────────────────┘  │
│          │  REST (setup, parse, generate, review, train, export)      │
│          │  WebSocket (live progress: per-topic, per-iter loss)       │
│          ▼                                                            │
│  FastAPI backend (wizard.py)                                          │
│  ┌────────────────────────────────────────────────────────────────┐  │
│  │  lifespan context · 25 routes · thread-pool workers · WS hub   │  │
│  │  Persists state to wizard_work/state.json across restarts      │  │
│  └────────────────────────────────────────────────────────────────┘  │
│          │                                                           │
│          ├── intent.py ──────── Goal parsing + dataset generation    │
│          │     ├── parse_goal()  English → GoalSpec (JSON)           │
│          │     └── generate_dataset()  Spec → validated examples     │
│          │                                                           │
│          ├── gemini_distill.py ── Pluggable local backends           │
│          │     ├── OllamaBackend    ollama.chat()                     │
│          │     ├── LlamaCppBackend  loads .gguf directly              │
│          │     └── HuggingFaceBackend free remote Inference API      │
│          │                                                           │
│          ├── robustness.py ────── Fail-safe foundation               │
│          │     ├── parse_json_lenient()  repair model JSON output    │
│          │     ├── validate_example()    schema + length checks      │
│          │     ├── retry_with_backoff()  3× exponential backoff     │
│          │     ├── dedup_examples()      content-hash deduplication  │
│          │     └── normalize_dataset()   → {"messages": [...]}       │
│          │                                                           │
│          ├── mlx_train.py ─────── Local MLX LoRA training            │
│          │     ├── prepare_data_dir()   → train.jsonl/valid.jsonl    │
│          │     ├── build_lora_config()  → MLX YAML                   │
│          │     ├── run_training()       streams per-iter loss        │
│          │     └── merge_and_export()   fuses adapters into base     │
│          │                                                           │
│          └── gguf_export.py ───── Format conversion + packaging      │
│                ├── mlx_to_hf()        MLX safetensors → HF format    │
│                ├── hf_to_gguf()       HF → GGUF (llama.cpp script)   │
│                ├── quantize_gguf()    Q4_K_M / Q5_K_M / Q8_0         │
│                └── write_modelfile()  ready for `ollama create`      │
│                                                                      │
│  setup_llamacpp.sh ── One-time build of llama.cpp (Metal-enabled)    │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

### Data flow

```
Your English goal
    │
    ▼  intent.parse_goal() [local model]
GoalSpec {goal_type, domain, system_prompt, seeds[]}
    │
    ▼  intent.generate_dataset() [local model, per-seed]
Raw examples [{"messages":[...]}, ...]   ← validated, deduped
    │
    ▼  (optional) manual import merges in
    ▼  robustness.normalize_dataset()
Final dataset.jsonl (messages format)
    │
    ▼  mlx_train.prepare_data_dir()
mlx_data/train.jsonl + valid.jsonl  ({"text": "<chat-templated>"})
    │
    ▼  mlx_train.run_training()  [mlx_lm.lora]
adapters/  (LoRA weights)
    │
    ▼  mlx_train.merge_and_export()  [mlx_lm.fuse]
merged_model/  (full MLX model, .safetensors)
    │
    ├─▶ MLX download (.tar.gz) ───────▶ server.py / mlx_lm.generate
    │
    ▼  gguf_export.mlx_to_hf() → hf_to_gguf() → quantize_gguf()
final_model-Q4_K_M.gguf  +  Modelfile
    │
    └─▶ GGUF download ─────────▶ ollama create / LM Studio / llama.cpp
```

---

## What to Expect

### Training time on a 64GB Mac

| Model | Dataset size | Time/epoch | Memory |
|-------|-------------|------------|--------|
| **3B** | 50 samples | 5–10 min | ~8 GB |
| **7B–8B** (recommended) | 50 samples | 20–60 min | ~18–24 GB |
| **14B** | 50 samples | 1–3 hr | ~32–40 GB |

### Quality expectations (honest)

- **LoRA on 7B will not rival GPT-4.** It's a 4-bit base with adapter layers.
- **For a specific niche, it will clearly outperform the base model.** A 7B fine-tuned on 50 high-quality examples of your domain/style will follow that style more reliably than the generic base.
- **More data helps, but quality matters more than quantity.** 50 hand-curated examples beat 500 sloppy ones. The review step exists so you can cull bad rows.
- **The generated dataset is only as good as your local model.** A 33B model generates better training data than a 7B one. Use the biggest model you can run for Step 2–3.

### What you get at the end

| Artifact | Format | Size (7B) | Use it with |
|----------|--------|-----------|-------------|
| **GGUF** | `.gguf` (Q4_K_M) | ~4–5 GB | Ollama, LM Studio, llama.cpp, Jan |
| **MLX** | directory (`.safetensors`) | ~4–5 GB | `server.py`, `mlx_lm.generate` (fastest on Mac) |
| **Modelfile** | text | <1 KB | `ollama create my-model -f Modelfile` |

---

## Using Your Trained Model

### In Ollama (recommended — easiest)

After downloading the GGUF and Modelfile, put them in the same folder and:

```bash
ollama create my-custom-model -f Modelfile
ollama run my-custom-model
```

### With the included OpenAI-compatible server

```bash
# Extract the MLX tar.gz, then:
MODEL_PATH=./merged_model python server.py --port 8000

# Now any OpenAI-compatible client works:
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

Works with **Aider**, **Cursor**, **Continue**, or any tool that speaks the OpenAI API.

### Direct command line

```bash
python -m mlx_lm.generate \
  --model ./merged_model \
  --prompt "Your prompt here"
```

---

## Module Reference

| File | Role | Used by |
|------|------|---------|
| `wizard.py` | FastAPI backend — 25 routes, WebSocket hub, thread workers | The browser |
| `templates/wizard.html` | Single-file UI (no build step) | The browser |
| `intent.py` | Natural-language → dataset (local-model powered) | wizard Step 2–3 |
| `robustness.py` | Validation, JSON repair, retry, dedup, normalization | All modules |
| `gemini_distill.py` | Pluggable backends (Ollama/llama.cpp/HF) | intent.py |
| `mlx_train.py` | Local MLX LoRA training + data prep + adapter fusion | wizard Step 5–6 |
| `gguf_export.py` | MLX → HF → GGUF conversion + Modelfile generation | wizard Step 6 |
| `setup_llamacpp.sh` | One-time llama.cpp build with Metal support | You, once |
| `server.py` | OpenAI-compatible API server for serving trained models | After training |
| `format_sft.py` | Standalone SFT formatter (HF dataset merging) | Optional, CLI |
| `mlx_quantize.py` | Standalone MLX quantization utility | Optional, CLI |
| `delta_net_config.py` | (Cloud path) DeltaNet LoRA config for 35B | Optional |
| `train_delta_net.py` | (Cloud path) 35B DeltaNet training on A100 | Optional |

---

## Troubleshooting

**"Cannot connect to Ollama"**
→ Is the Ollama daemon running? `ollama serve` or open the Ollama app.

**"GGUF export skipped — llama.cpp not found"**
→ Run `bash setup_llamacpp.sh` once. Takes ~5 minutes.

**Training is slow / OOM**
→ Drop to the 3B preset, or reduce batch size to 1 and increase iterations. Close other GPU-heavy apps.

**Loss isn't decreasing**
→ Check your dataset quality in Step 4. Bad training data = bad loss. The generated data is only as good as your generation model.

**Model returns garbled output after training**
→ You may need more iterations (try 1000+), or your dataset is too small (<20 samples). The 7B preset with 50+ good samples usually converges well.

**WebSocket progress not updating**
→ The UI auto-reconnects every 2 seconds if the socket drops. Refresh the page if it stalls.

---

## File Structure

```
defensive-architect/
├── wizard.py                # 🪄 Workbench backend (FastAPI + WebSocket)
├── templates/wizard.html    # 🪄 Single-file UI (no build step)
├── intent.py                # 🧠 Natural-language → dataset (local-model powered)
├── robustness.py            # 🛡 Validation, JSON repair, retry, dedup
├── gemini_distill.py        # Multi-backend generation (Ollama/llama.cpp/HF)
├── mlx_train.py             # Local MLX LoRA training + data prep + fusion
├── gguf_export.py           # MLX → HF → GGUF conversion + Modelfile
├── setup_llamacpp.sh        # One-time llama.cpp build for GGUF export
├── server.py                # OpenAI-compatible API server (for trained models)
├── format_sft.py            # Standalone SFT formatter + HF dataset merging
├── mlx_quantize.py          # Standalone MLX quantization utility
├── delta_net_config.py      # (Cloud path) DeltaNet LoRA config
├── train_delta_net.py       # (Cloud path) 35B DeltaNet training
├── requirements.txt         # Python dependencies
├── setup.sh                 # Legacy installer
└── README.md                # This file
```

---

## License

MIT
