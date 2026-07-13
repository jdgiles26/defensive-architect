"""
GGUF export: convert a trained MLX model into a .gguf file that drops
into Ollama, LM Studio, llama.cpp, or any GGUF-compatible tool.

Pipeline:
  1. MLX model directory (from the train + fuse step)
       ↓  mlx_lm.convert --hf-path <mlx_dir> --mlx-path <hf_dir>
     (this re-exports back to HF safetensors format)
  2. HuggingFace-format directory
       ↓  llama.cpp/convert_hf_to_gguf.py <hf_dir> --outfile <out.gguf>
     (produces an unquantized or fp16 GGUF)
  3. (Optional) Quantize
       ↓  llama.cpp/build/bin/llama-quantize <out.gguf> <Q4_K_M.gguf> Q4_K_M
     (produces a 4-bit GGUF — recommended for local serving)

Each step is fail-safe: missing llama.cpp, missing build, or conversion
errors are reported clearly with the exact command to fix them.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

HERE = Path(__file__).resolve().parent
LLAMA_DIR = HERE / "llama.cpp"
CONVERT_SCRIPT = LLAMA_DIR / "convert_hf_to_gguf.py"


# --------------------------------------------------------------------------- #
# Status
# --------------------------------------------------------------------------- #

@dataclass
class ExportStatus:
    ok: bool
    gguf_path: str = ""
    quantized_path: str = ""
    errors: list = field(default_factory=list)
    logs: list = field(default_factory=list)


def check_llamacpp() -> tuple:
    """Return (is_ready, message)."""
    if not LLAMA_DIR.exists():
        return False, f"llama.cpp not found at {LLAMA_DIR}. Run: bash setup_llamacpp.sh"
    if not CONVERT_SCRIPT.exists():
        return False, f"convert_hf_to_gguf.py missing. Run: bash setup_llamacpp.sh"
    return True, "llama.cpp ready"


def find_quantize_binary() -> Optional[str]:
    """Locate the built llama-quantize binary."""
    for candidate in [
        LLAMA_DIR / "build" / "bin" / "llama-quantize",
        LLAMA_DIR / "build" / "llama-quantize",
        LLAMA_DIR / "build" / "bin" / "llama-quantize.exe",
    ]:
        if candidate.exists():
            return str(candidate)
    return None


# --------------------------------------------------------------------------- #
# Step runners
# --------------------------------------------------------------------------- #

def _run(cmd: list, log: Callable[[str], None]) -> int:
    """Run a subprocess, stream its output to log(). Returns exit code."""
    log("$ " + " ".join(cmd))
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except FileNotFoundError as e:
        log(f"ERROR launching: {e}")
        return -1

    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            log(line)
    proc.wait()
    return proc.returncode


def mlx_to_hf(mlx_dir: str, hf_dir: str, log: Callable[[str], None]) -> bool:
    """
    Convert MLX → HuggingFace safetensors format.

    `mlx_lm.convert` only goes HF→MLX, so we load the MLX model and re-save
    weights in HF layout using mlx.core + safetensors. The tokenizer/config
    files are copied as-is (MLX keeps them in HF-compatible form already).
    """
    import shutil
    import json as _json

    log(f"Converting MLX → HF: {mlx_dir} → {hf_dir}")
    src = Path(mlx_dir)
    dst = Path(hf_dir)
    dst.mkdir(parents=True, exist_ok=True)

    if not src.is_dir():
        log(f"ERROR: MLX model dir not found: {mlx_dir}")
        return False

    try:
        import mlx.core as mx
        from mlx_lm.utils import load_model_weights  # type: ignore
    except ImportError as e:
        log(f"ERROR: mlx not installed ({e}). Run: pip install mlx mlx-lm")
        return False

    # Copy non-weight config/tokenizer files through (they're already HF-format)
    for f in src.iterdir():
        if f.suffix in (".json", ".txt", ".model", ".tiktoken") or f.name.startswith("tokenizer"):
            shutil.copy2(f, dst / f.name)
            log(f"  copied {f.name}")

    # Load MLX safetensors and re-save in HF layout
    safetensors_src = list(src.glob("*.safetensors"))
    if not safetensors_src:
        # Some MLX saves use model.npz or weight files
        npz_src = list(src.glob("*.npz"))
        if npz_src:
            log("  found .npz weights (converting)")
            arr = mx.load(str(npz_src[0]))
            from safetensors.numpy import save_file as _save_np  # type: ignore
            import numpy as _np
            converted = {k: _np.asarray(v) for k, v in arr.items()}
            _save_np(converted, str(dst / "model.safetensors"))
        else:
            log("ERROR: no .safetensors or .npz found in MLX model dir")
            return False
    else:
        # Re-save safetensors via mlx → numpy → safetensors (HF layout)
        try:
            from safetensors.numpy import save_file as _save_np  # type: ignore
            import numpy as _np
        except ImportError:
            log("ERROR: safetensors not installed. Run: pip install safetensors")
            return False

        for st_file in safetensors_src:
            log(f"  converting {st_file.name}")
            # mlx.load reads safetensors directly
            weights = mx.load(str(st_file))
            # Convert mlx arrays → numpy (safetensors HF format)
            np_weights = {}
            for k, v in weights.items():
                try:
                    np_weights[k] = _np.asarray(v)
                except Exception as e:
                    log(f"    warn: skipping {k}: {e}")
            if np_weights:
                out_name = st_file.name if len(safetensors_src) > 1 else "model.safetensors"
                _save_np(np_weights, str(dst / out_name))

    log("✓ HF export complete")
    return True


def hf_to_gguf(hf_dir: str, out_gguf: str, log: Callable[[str], None]) -> bool:
    """Convert HF → GGUF using llama.cpp's convert_hf_to_gguf.py."""
    ready, msg = check_llamacpp()
    if not ready:
        log(f"ERROR: {msg}")
        return False

    log(f"Converting HF → GGUF: {hf_dir} → {out_gguf}")
    cmd = [
        sys.executable, str(CONVERT_SCRIPT),
        hf_dir,
        "--outfile", out_gguf,
    ]
    code = _run(cmd, log)
    if code != 0:
        log(f"ERROR: convert_hf_to_gguf.py exited {code}")
        return False
    if not Path(out_gguf).exists():
        log(f"ERROR: expected output {out_gguf} not created")
        return False
    log(f"✓ GGUF created: {out_gguf}")
    return True


def quantize_gguf(
    in_gguf: str,
    out_gguf: str,
    qtype: str = "Q4_K_M",
    log: Callable[[str], None] = None,
) -> bool:
    """Quantize a GGUF file. qtype example: Q4_K_M, Q5_K_M, Q8_0."""
    log = log or (lambda s: None)
    binary = find_quantize_binary()
    if not binary:
        log("⚠ llama-quantize not found — skipping quantization (fp16 GGUF kept)")
        return False

    log(f"Quantizing {in_gguf} → {out_gguf} ({qtype})")
    cmd = [binary, in_gguf, out_gguf, qtype]
    code = _run(cmd, log)
    if code != 0:
        log(f"ERROR: llama-quantize exited {code}")
        return False
    log(f"✓ Quantized: {out_gguf}")
    return True


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #

def export_to_gguf(
    mlx_dir: str,
    output_dir: str,
    quantize: bool = True,
    qtype: str = "Q4_K_M",
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> ExportStatus:
    """
    Full export: MLX → HF → GGUF → (optional) quantize.

    `progress` receives {"phase": ..., "message": ..., "type": "log"|"done"|"error"}.
    """
    status = ExportStatus(ok=False)
    def log(msg: str):
        status.logs.append(msg)
        print(f"[gguf] {msg}")
        if progress:
            progress({"phase": "gguf", "type": "log", "message": msg})

    mlx_dir_p = Path(mlx_dir)
    if not mlx_dir_p.is_dir():
        status.errors.append(f"MLX model dir not found: {mlx_dir}")
        log(f"ERROR: {status.errors[-1]}")
        return status

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Derive a name from the model dir
    model_name = mlx_dir_p.name
    hf_dir = str(out_dir / f"{model_name}_hf")
    raw_gguf = str(out_dir / f"{model_name}-f16.gguf")
    quant_gguf = str(out_dir / f"{model_name}-{qtype}.gguf")

    # Step 1: MLX → HF
    if progress:
        progress({"phase": "mlx_to_hf", "type": "start"})
    if not mlx_to_hf(mlx_dir, hf_dir, log):
        status.errors.append("MLX→HF conversion failed")
        return status

    # Step 2: HF → GGUF (f16)
    if progress:
        progress({"phase": "hf_to_gguf", "type": "start"})
    if not hf_to_gguf(hf_dir, raw_gguf, log):
        status.errors.append("HF→GGUF conversion failed")
        return status
    status.gguf_path = raw_gguf

    # Step 3: Quantize
    if quantize:
        if progress:
            progress({"phase": "quantize", "type": "start"})
        if quantize_gguf(raw_gguf, quant_gguf, qtype, log):
            status.quantized_path = quant_gguf
        # else: warning already logged; f16 still usable

    # Cleanup intermediate HF dir to save space
    try:
        shutil.rmtree(hf_dir)
        log("Cleaned up intermediate HF directory")
    except Exception:
        pass

    status.ok = True
    if progress:
        progress({
            "phase": "gguf", "type": "done",
            "gguf_path": status.gguf_path,
            "quantized_path": status.quantized_path,
        })
    return status


# --------------------------------------------------------------------------- #
# Ollama Modelfile generation
# --------------------------------------------------------------------------- #

def write_modelfile(
    gguf_path: str,
    output_path: str,
    system_prompt: str = "",
    name: str = "custom-model",
) -> str:
    """
    Write an Ollama Modelfile so the user can `ollama create` their model.
    """
    lines = [
        f"# Modelfile generated by Defensive Architect Wizard",
        f'FROM {gguf_path}',
        "",
    ]
    if system_prompt:
        # Ollama Modelfile uses triple-quoted SYSTEM blocks for multi-line.
        # Single-line `SYSTEM "..."` truncates at the first newline.
        lines.append('SYSTEM """')
        lines.append(system_prompt)
        lines.append('"""')
        lines.append("")
    lines.append('# Adjust these to taste:')
    lines.append('PARAMETER temperature 0.7')
    lines.append('PARAMETER top_p 0.9')
    lines.append('PARAMETER stop "<|im_end|>"')
    lines.append('PARAMETER stop "</s>"')

    Path(output_path).write_text("\n".join(lines) + "\n")
    return output_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export MLX model to GGUF")
    parser.add_argument("--mlx-dir", required=True, help="Trained MLX model directory")
    parser.add_argument("--output-dir", default="./gguf_out", help="Where to write .gguf")
    parser.add_argument("--no-quantize", action="store_true", help="Skip quantization")
    parser.add_argument("--qtype", default="Q4_K_M",
                        choices=["Q4_0", "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q8_0"])
    parser.add_argument("--system-prompt", default="", help="System prompt for Modelfile")
    parser.add_argument("--name", default="custom-model", help="Model name for Modelfile")
    args = parser.parse_args()

    ready, msg = check_llamacpp()
    if not ready:
        print(msg)
        sys.exit(1)

    result = export_to_gguf(
        mlx_dir=args.mlx_dir,
        output_dir=args.output_dir,
        quantize=not args.no_quantize,
        qtype=args.qtype,
    )

    if not result.ok:
        print("\nExport failed:")
        for e in result.errors:
            print(f"  - {e}")
        sys.exit(1)

    final = result.quantized_path or result.gguf_path
    print(f"\n✓ GGUF ready: {final}")

    # Write a Modelfile next to the gguf
    modelfile = str(Path(final).with_suffix(".Modelfile"))
    write_modelfile(final, modelfile, args.system_prompt, args.name)
    print(f"✓ Modelfile:  {modelfile}")
    print(f"\nLoad into Ollama with:")
    print(f"  ollama create {args.name} -f {modelfile}")
    print(f"  ollama run {args.name}")
