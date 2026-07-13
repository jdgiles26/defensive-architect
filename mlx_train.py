"""
Phase 2 (Local): MLX LoRA Fine-Tuning on Apple Silicon

Wraps `mlx_lm.lora` so it can be driven from the wizard UI with live progress
streaming. Designed for a 64GB Mac running 7B–8B models (the sweet spot).

What this module does:
  - build_lora_config():  writes the YAML MLX expects, returns its path
  - run_training():        runs `python -m mlx_lm.lora` and streams stdout
  - merge_and_export():    fuses adapters into the base for serving/quantizing
  - MODEL_PRESETS:         honest size/time/memory guidance for the picker

What this module deliberately does NOT do:
  - Train 35B models. That path lives in train_delta_net.py (cloud).
  - Hide that training takes real time. The UI shows per-iter loss live.
"""

from __future__ import annotations

import re
import sys
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional  # noqa: F811


# --------------------------------------------------------------------------- #
# Model presets — honest guidance for a 64GB Mac
# --------------------------------------------------------------------------- #

@dataclass
class ModelPreset:
    id: str
    label: str
    model_id: str          # HuggingFace id (mlx_lm will convert/quantize on the fly)
    recommended: bool = False
    note: str = ""
    memory_gb: str = ""    # rough resident footprint during LoRA training
    time_per_epoch: str = ""


MODEL_PRESETS: List[ModelPreset] = [
    ModelPreset(
        id="3b",
        label="3B (quick demo)",
        model_id="mlx-community/Qwen2.5-3B-Instruct-4bit",
        note="Fastest path to a working trained model. Great for proving the pipeline.",
        memory_gb="~8 GB",
        time_per_epoch="~5–10 min",
    ),
    ModelPreset(
        id="7b",
        label="7B–8B (recommended)",
        model_id="mlx-community/Qwen2.5-7B-Instruct-4bit",
        recommended=True,
        note="Best quality/memory tradeoff on 64GB. Real training, reasonable speed.",
        memory_gb="~18–24 GB",
        time_per_epoch="~20–60 min",
    ),
    ModelPreset(
        id="14b",
        label="14B (heavy)",
        model_id="mlx-community/Qwen2.5-14B-Instruct-4bit",
        note="Higher capacity. Fits in 64GB but leaves less room for context/batch.",
        memory_gb="~32–40 GB",
        time_per_epoch="~1–3 hr",
    ),
]


def get_preset(preset_id: str) -> ModelPreset:
    for p in MODEL_PRESETS:
        if p.id == preset_id:
            return p
    raise ValueError(f"Unknown preset '{preset_id}'. Options: {[p.id for p in MODEL_PRESETS]}")


# --------------------------------------------------------------------------- #
# LoRA config builder
# --------------------------------------------------------------------------- #

@dataclass
class LoRAParams:
    rank: int = 16
    scale: float = 16.0
    dropout: float = 0.05
    # MLX applies LoRA to these module suffixes by default; these are sane for
    # Qwen-style architectures (q/k/v/o + mlp gate/up/down).
    keys: List[str] = field(default_factory=lambda: [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    ])


def _messages_to_text(messages: List[Dict[str, str]]) -> str:
    """
    Render a list of chat messages into MLX's expected {"text": ...} form.

    MLX's LoRA data loader expects each JSONL line to have a "text" key. For
    chat fine-tuning we serialize the conversation using the Qwen/ChatML
    template, which mlx_lm's tokenizer.apply_chat_template will also produce.
    Using the raw ChatML markers here keeps the data model-independent.
    """
    parts = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")  # prompt the model to continue
    return "\n".join(parts)


def prepare_data_dir(
    data_path: str,
    output_dir: str,
    valid_ratio: float = 0.1,
    seed: int = 42,
) -> str:
    """
    Convert a single messages-format JSONL into the directory layout MLX needs:
        <output_dir>/train.jsonl   (required)
        <output_dir>/valid.jsonl   (optional, created from a split)

    Each output line is {"text": "<chat-templated conversation>"}.

    `data_path` may be either a JSONL file or a directory already containing
    train.jsonl (in which case it's passed through unchanged).
    """
    import random as _random

    p = Path(data_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Pass-through if already a proper MLX data dir
    if p.is_dir() and (p / "train.jsonl").exists():
        return str(p)

    if not p.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. Expected a .jsonl file or a "
            f"directory containing train.jsonl."
        )

    # Load all examples
    rows: List[Dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not rows:
        raise ValueError(f"No valid JSONL rows in {data_path}")

    # Normalize each row to {"text": ...}
    text_rows: List[Dict[str, str]] = []
    for row in rows:
        if "text" in row and isinstance(row["text"], str):
            text_rows.append({"text": row["text"]})
        elif "messages" in row and isinstance(row["messages"], list):
            text_rows.append({"text": _messages_to_text(row["messages"])})
        else:
            # Try prompt/completion
            pk = next((k for k in ("prompt", "input", "question") if k in row), None)
            ck = next((k for k in ("completion", "output", "answer") if k in row), None)
            if pk and ck:
                msgs = [
                    {"role": "user", "content": str(row[pk])},
                    {"role": "assistant", "content": str(row[ck])},
                ]
                text_rows.append({"text": _messages_to_text(msgs)})

    if not text_rows:
        raise ValueError(
            f"No rows could be normalized to {{text:...}} from {data_path}. "
            f"Expected keys: text, messages, or prompt+completion."
        )

    # Shuffle + split
    rng = _random.Random(seed)
    rng.shuffle(text_rows)
    n_valid = max(1, int(len(text_rows) * valid_ratio)) if len(text_rows) > 10 else 0
    valid = text_rows[:n_valid]
    train = text_rows[n_valid:]

    train_path = out / "train.jsonl"
    valid_path = out / "valid.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if valid:
        with open(valid_path, "w", encoding="utf-8") as f:
            for r in valid:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[mlx_train] Prepared data dir: {out} "
          f"(train={len(train)}, valid={len(valid)})")
    return str(out)


def build_lora_config(
    base_model: str,
    data_path: str,
    output_dir: str,
    adapter_path: str,
    params: Optional[LoRAParams] = None,
    iters: int = 600,
    batch_size: int = 4,
    num_layers: int = 16,
    steps_per_report: int = 10,
    steps_per_eval: int = 200,
    learning_rate: float = 1e-5,
    seed: int = 0,
) -> str:
    """
    Write an MLX-compatible LoRA YAML config and return its path.

    `data_path` is converted (if needed) into a directory containing
    train.jsonl / valid.jsonl via prepare_data_dir(). MLX's --data flag
    requires this directory layout — a single file will not work.
    """
    import yaml  # lazy

    # Resolve base_model using state.json or model_manager if not a valid directory
    if not base_model or not Path(base_model).is_dir():
        state_file = Path(output_dir) / "state.json"
        if state_file.exists():
            try:
                with open(state_file, "r") as f:
                    state_data = json.load(f)
                state_path = state_data.get("training_model_path")
                if state_path and Path(state_path).is_dir():
                    base_model = state_path
            except Exception:
                pass

    if not base_model or not Path(base_model).is_dir():
        try:
            import model_manager
            resolved = model_manager.resolve_training_model(base_model)
            if resolved and Path(resolved).is_dir():
                base_model = resolved
        except Exception:
            pass

    params = params or LoRAParams()
    output_dir_p = Path(output_dir)
    output_dir_p.mkdir(parents=True, exist_ok=True)
    Path(adapter_path).mkdir(parents=True, exist_ok=True)

    # Convert dataset into MLX's expected directory layout
    data_dir = prepare_data_dir(
        data_path,
        str(output_dir_p / "mlx_data"),
        valid_ratio=0.1,
        seed=seed,
    )

    cfg = {
        # model & data
        "model": base_model,
        "train": True,
        "data": data_dir,                # directory containing train.jsonl
        # training
        "batch_size": batch_size,
        "iters": iters,
        "steps_per_report": steps_per_report,
        "steps_per_eval": steps_per_eval,
        "learning_rate": learning_rate,
        "seed": seed,
        "adapter_path": adapter_path,
        # LoRA
        "lora_parameters": {
            "rank": params.rank,
            "scale": params.scale,
            "dropout": params.dropout,
        },
        "lora_layers": num_layers,
    }

    cfg_path = output_dir_p / "lora_config.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(f"[mlx_train] Wrote config: {cfg_path}")
    return str(cfg_path)


# --------------------------------------------------------------------------- #
# Training runner with progress streaming
# --------------------------------------------------------------------------- #

# MLX prints lines like:  "Iter 130: Train loss 1.234, Learning Rate 1.000e-05"
_ITER_RE = re.compile(r"Iter\s+(\d+):\s+Train loss\s+([0-9.]+)", re.IGNORECASE)
_VAL_RE = re.compile(r"Validation\s+loss\s+([0-9.]+)", re.IGNORECASE)


def run_training(
    config_path: str,
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Run `python -m mlx_lm.lora --config <path>` and stream progress.

    `progress` receives dicts like:
        {"type": "iter", "iter": 130, "loss": 1.234}
        {"type": "validation", "loss": 1.5}
        {"type": "log", "line": "..."}
        {"type": "done", "returncode": 0}
        {"type": "error", "message": "..."}
    """
    def emit(payload: Dict[str, Any]):
        print("[mlx_train]", payload)
        if progress:
            progress(payload)

    cmd = [sys.executable, "-m", "mlx_lm.lora", "--config", config_path]
    emit({"type": "log", "line": "$ " + " ".join(cmd)})

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except FileNotFoundError as e:
        emit({"type": "error", "message": f"Failed to launch training: {e}"})
        return {"returncode": -1, "error": str(e)}

    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        emit({"type": "log", "line": line})

        m = _ITER_RE.search(line)
        if m:
            emit({"type": "iter", "iter": int(m.group(1)), "loss": float(m.group(2))})
            continue
        m = _VAL_RE.search(line)
        if m:
            emit({"type": "validation", "loss": float(m.group(1))})

    proc.wait()
    result = {"returncode": proc.returncode}
    if proc.returncode == 0:
        emit({"type": "done", "returncode": 0})
    else:
        emit({"type": "error", "message": f"Training exited with code {proc.returncode}"})
        result["error"] = f"exit code {proc.returncode}"
    return result


# --------------------------------------------------------------------------- #
# Merge adapters into the base model
# --------------------------------------------------------------------------- #

def merge_and_export(
    base_model: str,
    adapter_path: str,
    output_dir: str,
    dequantize: bool = True,
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> str:
    """
    Fuse LoRA adapters back into the base model using `mlx_lm.fuse`.

    Returns the output directory containing the merged model.
    """
    # Resolve base_model using state.json or model_manager if not a valid directory
    if not base_model or not Path(base_model).is_dir():
        state_file = Path(adapter_path).parent / "state.json"
        if state_file.exists():
            try:
                with open(state_file, "r") as f:
                    state_data = json.load(f)
                state_path = state_data.get("training_model_path")
                if state_path and Path(state_path).is_dir():
                    base_model = state_path
            except Exception:
                pass

    if not base_model or not Path(base_model).is_dir():
        try:
            import model_manager
            resolved = model_manager.resolve_training_model(base_model)
            if resolved and Path(resolved).is_dir():
                base_model = resolved
        except Exception:
            pass

    def emit(payload: Dict[str, Any]):
        print("[mlx_train]", payload)
        if progress:
            progress(payload)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "mlx_lm.fuse",
        "--model", base_model,
        "--adapter-path", adapter_path,
        "--save-path", output_dir,
    ]
    if dequantize:
        cmd.append("--dequantize")
    emit({"type": "log", "line": "$ " + " ".join(cmd)})

    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                emit({"type": "log", "line": line})
        proc.wait()
    except FileNotFoundError as e:
        emit({"type": "error", "message": f"Failed to launch fuse: {e}"})
        raise

    if proc.returncode != 0:
        raise RuntimeError(f"mlx_lm.fuse exited with code {proc.returncode}")

    emit({"type": "done", "message": f"Merged model at {output_dir}"})
    return output_dir


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Local MLX LoRA training")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Run LoRA training")
    p_train.add_argument("--config", help="Path to existing YAML config")
    p_train.add_argument("--model", help="Base model id (if building config)")
    p_train.add_argument("--data", help="SFT JSONL path (if building config)")
    p_train.add_argument("--output-dir", default="./mlx_lora_run")
    p_train.add_argument("--adapter-path", default="./adapters")
    p_train.add_argument("--iters", type=int, default=600)
    p_train.add_argument("--batch-size", type=int, default=4)
    p_train.add_argument("--num-layers", type=int, default=16)

    p_merge = sub.add_parser("merge", help="Fuse adapters into base model")
    p_merge.add_argument("--model", required=True)
    p_merge.add_argument("--adapter-path", required=True)
    p_merge.add_argument("--output-dir", default="./merged_model")

    p_presets = sub.add_parser("presets", help="List model presets")

    args = parser.parse_args()

    if args.cmd == "presets":
        for p in MODEL_PRESETS:
            mark = "★ recommended" if p.recommended else ""
            print(f"  {p.id:4} {p.label:30} {p.model_id}")
            print(f"       memory={p.memory_gb}  time/epoch≈{p.time_per_epoch}  {mark}")
            print(f"       {p.note}")
        sys.exit(0)

    if args.cmd == "train":
        if args.config:
            cfg_path = args.config
        else:
            if not args.model or not args.data:
                parser.error("train requires either --config or both --model and --data")
            cfg_path = build_lora_config(
                base_model=args.model,
                data_path=args.data,
                output_dir=args.output_dir,
                adapter_path=args.adapter_path,
                iters=args.iters,
                batch_size=args.batch_size,
                num_layers=args.num_layers,
            )
        result = run_training(cfg_path)
        sys.exit(result.get("returncode", 1))

    if args.cmd == "merge":
        merge_and_export(args.model, args.adapter_path, args.output_dir)
