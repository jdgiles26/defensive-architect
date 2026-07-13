# Defensive Architect — Wizard Step-by-Step User Manual

This manual provides a detailed, step-by-step guide for using the **Defensive Architect Local Fine-Tuning Workbench**. By following these instructions, you will learn how to go from a natural language prompt to a fully fine-tuned, quantized GGUF model running locally on your Mac.

---

## Table of Contents
1. [Step 1: Setup & Model Configuration](#step-1-setup--model-configuration)
2. [Step 2: Training Goal Definition](#step-2-training-goal-definition)
3. [Step 3: Dataset Generation](#step-3-dataset-generation)
4. [Step 4: Review & Import Data](#step-4-review--import-data)
5. [Step 5: Configure & Run Training](#step-5-configure--run-training)
6. [Step 6: Export & Ollama Integration](#step-6-export--ollama-integration)
7. [Troubleshooting & Best Practices](#troubleshooting--best-practices)

---

## Step 1: Setup & Model Configuration

In this step, you configure your environment by selecting a target model to train and verifying hardware compatibility.

### 📋 Form Fields & Options

1. **Hardware Info Badge (Read-Only)**
   - **What it is**: Displays your current system architecture (e.g., Apple M4 Max), Unified Memory size (RAM), and a recommended maximum model size.
   - **Example Display**: `Apple M4 Max · 64GB RAM · Recommended Max: 14b`

2. **Select Target Model (Split-Grid Layout)**
   - **Local Cached Models (Left)**: Automatically scans your Hugging Face cache directory and lists detected model paths. Select one to use as the base model.
     - *Example Path*: `/Users/joshua.giles/.cache/huggingface/hub/models--mlx-community--Qwen2.5-7B-Instruct-4bit/...`
   - **Curated Models (Right)**: Shows compatibility-filtered downloadable models cataloged from Hugging Face repositories. Click **Select** on any card to cue it.
     - *Example Card*: `Qwen2.5-7B-Instruct-4bit (Recommended: 7.6B parameters, optimal for 16GB+ RAM)`

3. **Bottom Selection Bar**
   - Displays your currently selected base model path.
   - Click **Confirm Setup** to lock in your settings and progress to Step 2.

---

## Step 2: Training Goal Definition

In this step, you define what you want the model to do using natural language. The backend will parse your description into a structured training configuration.

### 📋 Form Fields & Options

1. **Goal Text Input**
   - **What it is**: A text area where you type a description of the desired behavior.
   - **Example Input**: 
     > *"A model that writes defensive Python code with type hints, ensuring SQL queries use parameterized arguments and all input strings are sanitized."*

2. **Parsing & Goal Spec Generation**
   - Click **Parse Goal**. The generator backend (e.g., Ollama running `llama3.2:3b`) will automatically parse your prompt into a JSON spec:
     - **Goal Type**: Auto-detected category (e.g., `code`, `instruction`, `style`, or `domain`).
     - **Domain**: Auto-detected domain (e.g., `Python Security Best Practices`).
     - **Trained System Prompt**: The system prompt injected into the final model during inference.
       - *Example*: `"You are a defensive Python coder. Write code with strict type hints."`
     - **Example Seeds**: 10 to 15 ideas used as prompts to generate the training dataset.
       - *Example*: `"Implement a secure function to validate user input for a login system"`

---

## Step 3: Dataset Generation

In this step, you generate synthetic training examples using your local generator model.

### 📋 Form Fields & Options

1. **Dataset Size (Samples)**
   - **What it is**: The number of training examples to synthesize.
   - **Example Input**: `50` (A small but high-quality dataset is optimal for LoRA fine-tuning).

2. **Generate Button**
   - Click **Generate Dataset**. The local model will cycle through the seeds, generating a conversation example for each.
   - **Websocket Progress Stream**: Watch the real-time execution log:
     - `[1/50] ✓ Valid example generated.`
     - `[2/50] ✗ Validation failed (missing assistant role) - Retrying...`
   - **Diversity Heuristics**: Temperatures are dynamically scaled between `0.6` and `0.9` across cycles to maximize variety.

---

## Step 4: Review & Import Data

In this step, you inspect the generated data, edit the final system prompt, and optionally merge your own custom dataset.

### 📋 Form Fields & Options

1. **Review Table**
   - Inspect the generated rows of `user` prompts and `assistant` responses. Verify coding style, type hints, and correctness.

2. **Edit System Prompt**
   - Modify the text area to fine-tune the system prompt.
   - *Example*: `"You are a defensive Python coder. Write code with strict type hints and docstrings."`

3. **Import Custom JSONL**
   - **What it is**: Click **Upload File** or paste JSONL strings to merge with or overwrite generated data.
   - **Accepted Format**:
     ```json
     {"messages": [{"role": "user", "content": "Query..."}, {"role": "assistant", "content": "Response..."}]}
     ```
   - Click **Approve Dataset** to finalize.

---

## Step 5: Configure & Run Training

In this step, you set the hyperparameters for the MLX LoRA training loop.

### 📋 Form Fields & Options

1. **Training Iterations (iters)**
   - **What it is**: Total optimization steps.
   - **Examples**:
     - `5` (smoke test only, runs in ~3 seconds)
     - `600` (standard for small datasets, ~15 minutes)
     - `1000` (converged training for complex styles)

2. **Batch Size**
   - **What it is**: Number of samples processed simultaneously.
   - **Examples**: `1` (low VRAM, e.g. 8GB/16GB Mac) or `4` (standard for 7B models on 32GB+ Mac).

3. **LoRA Rank (Rank)**
   - **What it is**: Dimensionality of the low-rank adapter matrices. Higher means more capacity, but slower training.
   - **Examples**: `8` or `16` (recommended).

4. **Start Training**
   - Click **Start Training**. Watch the live training loss curve update in real-time. Final adapters will be written to `wizard_work/adapters/adapters.safetensors`.

---

## Step 6: Export & Ollama Integration

In this step, you fuse your trained LoRA adapters back into the base model and export the model to GGUF format.

### 📋 Form Fields & Options

1. **Fusing Adapters**
   - The workbench runs `mlx_lm.fuse` with `--dequantize` to merge your adapter weights and output float16 precision model files.

2. **Format Conversion**
   - Fused MLX float16 weights are automatically converted to HuggingFace `.safetensors`, and then to GGUF via llama.cpp.

3. **Quantization Type**
   - **What it is**: Selecting bit-depth compression.
   - **Examples**:
     - `Q4_K_M` (Recommended: optimal balance between size and performance, ~4.5 GB)
     - `Q8_0` (High precision, ~8 GB)

4. **Ollama Modelfile**
   - An Ollama-compatible `Modelfile` is auto-generated in `wizard_work/gguf_out/Modelfile`.

5. **Download Cards**
   - Download the compiled **GGUF** model and **Modelfile**. Place them in the same directory and run:
     ```bash
     ollama create my-defensive-model -f Modelfile
     ollama run my-defensive-model
     ```

---

## Troubleshooting & Best Practices

- **Deadlock or UI Freezes**: Ensure you are running Ollama locally. If training gets stuck, close other GPU-heavy applications to free up Unified Memory.
- **Model Output Hallucinations**: If the final model returns gibberish, increase training iterations to `1000+` and ensure your dataset in Step 4 contains at least 30-50 high-quality, edited examples.
