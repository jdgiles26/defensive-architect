"""
Model Manager: hardware detection, local-model scanning, and downloading.

This is the layer that makes Step 1 "just work":
  - detect_hardware()       → what Mac are we on, what can it train?
  - list_local_mlx_models() → what's already on disk (HF cache + prior outputs)?
  - list_local_ollama_models() → what Ollama models exist (for generation)?
  - ensure_model_local()    → download a model if missing, with progress
  - CURATED_MODELS          → hand-picked MLX models tagged by use-case

All detection is dependency-light: stdlib + sysctl on macOS. HuggingFace and
Ollama imports are lazy so the module loads even if those aren't installed.
"""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


# --------------------------------------------------------------------------- #
# Curated model catalog
# --------------------------------------------------------------------------- #

@dataclass
class CuratedModel:
    repo_id: str           # HuggingFace repo id
    label: str             # display name
    size_class: str        # "3b" | "7b" | "8b" | "14b" | "24b"
    min_ram_gb: int        # minimum RAM to train comfortably
    download_gb: float     # approximate download size
    good_for: List[str]    # tags: code, chat, domain, style, reasoning
    recommended: bool = False


CURATED_MODELS: List[CuratedModel] = [
    # ── 3B (quick / low-RAM) ──────────────────────────────────────────────
    CuratedModel(
        repo_id="mlx-community/Qwen2.5-3B-Instruct-4bit",
        label="Qwen2.5 3B",
        size_class="3b", min_ram_gb=16, download_gb=2.0,
        good_for=["chat", "instruction", "style"],
    ),
    CuratedModel(
        repo_id="mlx-community/Llama-3.2-3B-Instruct-4bit",
        label="Llama 3.2 3B",
        size_class="3b", min_ram_gb=16, download_gb=2.0,
        good_for=["chat", "instruction"],
    ),
    # ── 7B–8B (the sweet spot) ────────────────────────────────────────────
    CuratedModel(
        repo_id="mlx-community/Qwen2.5-7B-Instruct-4bit",
        label="Qwen2.5 7B",
        size_class="7b", min_ram_gb=32, download_gb=4.4,
        good_for=["chat", "instruction", "domain", "style", "code"],
        recommended=True,
    ),
    CuratedModel(
        repo_id="mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
        label="Qwen2.5 Coder 7B",
        size_class="7b", min_ram_gb=32, download_gb=4.4,
        good_for=["code", "domain"],
    ),
    CuratedModel(
        repo_id="mlx-community/Llama-3.1-8B-Instruct-4bit",
        label="Llama 3.1 8B",
        size_class="8b", min_ram_gb=32, download_gb=4.9,
        good_for=["chat", "instruction", "reasoning"],
    ),
    CuratedModel(
        repo_id="mlx-community/Mistral-7B-Instruct-v0.3-4bit",
        label="Mistral 7B v0.3",
        size_class="7b", min_ram_gb=32, download_gb=4.4,
        good_for=["chat", "instruction", "domain"],
    ),
    # ── 14B (higher capacity, needs 64GB) ─────────────────────────────────
    CuratedModel(
        repo_id="mlx-community/Qwen2.5-14B-Instruct-4bit",
        label="Qwen2.5 14B",
        size_class="14b", min_ram_gb=64, download_gb=8.5,
        good_for=["chat", "domain", "reasoning", "code"],
    ),
    CuratedModel(
        repo_id="mlx-community/Qwen2.5-Coder-14B-Instruct-4bit",
        label="Qwen2.5 Coder 14B",
        size_class="14b", min_ram_gb=64, download_gb=8.5,
        good_for=["code", "domain"],
    ),
]


def get_curated_for_ram(ram_gb: int) -> List[CuratedModel]:
    """Return curated models that fit in the given RAM, best first."""
    fitting = [m for m in CURATED_MODELS if m.min_ram_gb <= ram_gb]
    # Sort: recommended first, then by size class ascending
    size_order = {"3b": 0, "7b": 1, "8b": 1, "14b": 2, "24b": 3}
    fitting.sort(key=lambda m: (not m.recommended, size_order.get(m.size_class, 9)))
    return fitting


# --------------------------------------------------------------------------- #
# Hardware detection
# --------------------------------------------------------------------------- #

@dataclass
class HardwareInfo:
    arch: str = "unknown"
    is_apple_silicon: bool = False
    chip: str = "unknown"
    ram_gb: float = 0.0
    recommended_max_size: str = "3b"   # "3b" | "7b" | "14b" | "24b" | "too-small"
    can_train: bool = True
    warning: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch": self.arch,
            "is_apple_silicon": self.is_apple_silicon,
            "chip": self.chip,
            "ram_gb": round(self.ram_gb, 1),
            "recommended_max_size": self.recommended_max_size,
            "can_train": self.can_train,
            "warning": self.warning,
        }


def detect_hardware() -> HardwareInfo:
    """
    Detect Mac hardware specs. Uses sysctl (reliable on Apple Silicon,
    unlike platform.machine() which can lie under Rosetta).
    """
    info = HardwareInfo()
    info.arch = os.uname().machine
    info.is_apple_silicon = (info.arch == "arm64" and platform.system() == "Darwin")

    if platform.system() != "Darwin":
        info.warning = "Not macOS — MLX training requires Apple Silicon."
        info.can_train = False
        return info

    # Chip marketing name
    try:
        info.chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except Exception:
        info.chip = "Apple Silicon"

    # Total physical RAM
    try:
        mem_bytes = int(subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"], text=True
        ).strip())
        info.ram_gb = mem_bytes / (1024 ** 3)
    except Exception:
        info.ram_gb = 0.0

    # Recommend max trainable size from RAM.
    # Heuristics: LoRA training footprint ≈ 3-4× the quantized model size
    # (weights + optimizer state for adapters + activations).
    if info.ram_gb >= 64:
        info.recommended_max_size = "14b"
    elif info.ram_gb >= 32:
        info.recommended_max_size = "7b"
    elif info.ram_gb >= 16:
        info.recommended_max_size = "3b"
        info.warning = "16GB is the minimum. Stick to 3B models for comfort."
    else:
        info.recommended_max_size = "too-small"
        info.can_train = False
        info.warning = (
            f"Only {info.ram_gb:.0f} GB RAM detected. Fine-tuning needs at least 16 GB. "
            "Consider upgrading or using a cloud GPU."
        )

    return info


# --------------------------------------------------------------------------- #
# Local model scanning
# --------------------------------------------------------------------------- #

@dataclass
class LocalModel:
    """A model found on disk that can be used for training or generation."""
    path: str               # local directory path
    label: str              # display name
    repo_id: str            # HF repo id or "" if it's a local-only model
    size_gb: float          # size on disk
    size_class: str         # "3b" | "7b" | "8b" | "14b" | "unknown"
    source: str             # "hf-cache" | "local-dir" | "ollama"
    quantization: str = ""  # "4bit" etc.
    good_for: List[str] = field(default_factory=list)
    recommended: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "label": self.label,
            "repo_id": self.repo_id,
            "size_gb": round(self.size_gb, 2),
            "size_class": self.size_class,
            "source": self.source,
            "quantization": self.quantization,
            "good_for": self.good_for,
            "recommended": self.recommended,
        }


def _classify_by_name(name: str) -> str:
    """Guess model size class from a repo/name string."""
    n = name.lower()
    if "24b" in n or "32b" in n:
        return "24b"
    if "14b" in n or "13b" in n:
        return "14b"
    if "8b" in n or "7b" in n:
        return "7b"
    if "3b" in n:
        return "3b"
    if "1b" in n or "0.5b" in n:
        return "1b"
    return "unknown"


def list_local_mlx_models() -> List[LocalModel]:
    """
    Scan the HuggingFace cache for MLX-format models that can be fine-tuned.

    Returns models sorted by size (biggest-fitting-the-hardware first).
    """
    hw = detect_hardware()
    models: List[LocalModel] = []

    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return models  # huggingface_hub not installed

    try:
        info = scan_cache_dir()
    except Exception:
        return models

    for repo in info.repos:
        if repo.repo_type != "model":
            continue
        repo_id = repo.repo_id

        # Only interested in MLX-format models (they have the right weight layout)
        # Accept mlx-community/* or anything that looks MLX-quantized
        is_mlx = (
            repo_id.startswith("mlx-community/") or
            any("mlx" in r.commit_hash.lower() for r in repo.revisions) or
            _looks_like_mlx_repo(repo)
        )
        if not is_mlx:
            continue

        # Resolve the actual snapshot path
        try:
            from huggingface_hub import snapshot_download
            path = snapshot_download(repo_id=repo_id, local_files_only=True)
        except Exception:
            # Fallback: construct path from cache structure
            revisions = list(repo.revisions)
            if not revisions:
                continue
            path = str(revisions[0].snapshot_path) if hasattr(revisions[0], "snapshot_path") else ""

        if not path or not Path(path).is_dir():
            continue

        size_class = _classify_by_name(repo_id)
        label = repo_id.split("/")[-1].replace("-", " ")

        models.append(LocalModel(
            path=path,
            label=label,
            repo_id=repo_id,
            size_gb=repo.size_on_disk / (1024 ** 3),
            size_class=size_class,
            source="hf-cache",
            quantization="4bit" if "4bit" in repo_id.lower() or "4-bit" in repo_id.lower() else "",
        ))

    # Mark which fit the hardware and which is recommended
    size_rank = {"3b": 0, "7b": 1, "8b": 1, "14b": 2, "24b": 3, "unknown": -1, "1b": -1}
    hw_max = size_rank.get(hw.recommended_max_size, 1)

    for m in models:
        m_rank = size_rank.get(m.size_class, -1)
        if m_rank == -1:
            continue  # unknown size — leave it, user can decide
        if m_rank <= hw_max:
            # Fits hardware — is it the best (biggest that fits)?
            pass

    # The recommended local model = biggest one that fits the hardware
    fitting = [m for m in models if size_rank.get(m.size_class, -1) != -1
               and size_rank.get(m.size_class, 99) <= size_rank.get(hw.recommended_max_size, 99)]
    if fitting:
        best = max(fitting, key=lambda m: size_rank.get(m.size_class, -1))
        best.recommended = True

    # Sort: recommended first, then by size desc, then alpha
    models.sort(key=lambda m: (
        not m.recommended,
        -size_rank.get(m.size_class, -1),
        m.label.lower(),
    ))

    return models


def _looks_like_mlx_repo(repo) -> bool:
    """Heuristic: check if a cached repo has safetensors in MLX format."""
    try:
        for rev in repo.revisions:
            for blob in rev.blob_files:
                if blob.file_name.endswith(".safetensors"):
                    return True
    except Exception:
        pass
    return False


def list_local_dirs(search_dirs: List[str]) -> List[LocalModel]:
    """
    Scan arbitrary local directories for MLX-format models (e.g. previously
    fused models in wizard_work/merged_model).
    """
    models: List[LocalModel] = []
    for d in search_dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        # A valid MLX model dir has config.json + safetensors
        has_config = (p / "config.json").exists()
        has_weights = any(p.glob("*.safetensors")) or any(p.glob("*.npz"))
        if has_config and has_weights:
            # Size on disk
            try:
                size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            except Exception:
                size = 0
            models.append(LocalModel(
                path=str(p),
                label=p.name,
                repo_id="",
                size_gb=size / (1024 ** 3),
                size_class=_classify_by_name(p.name),
                source="local-dir",
            ))
    return models


def list_local_ollama_models() -> List[LocalModel]:
    """
    List Ollama models (for generation only — GGUF can't be MLX-trained directly).
    """
    models: List[LocalModel] = []
    try:
        import ollama
        resp = ollama.list()
    except Exception:
        return models

    raw = getattr(resp, "models", None)
    if raw is None and isinstance(resp, dict):
        raw = resp.get("models", [])
    if not raw:
        return models

    for m in raw:
        md = m if isinstance(m, dict) else getattr(m, "model_dump", lambda: {})()
        name = md.get("model") or md.get("name") or ""
        if not name:
            continue
        details = md.get("details") or {}
        models.append(LocalModel(
            path=name,  # Ollama models are referenced by name, not path
            label=name,
            repo_id="",
            size_gb=(md.get("size") or 0) / (1024 ** 3),
            size_class=_classify_by_name(name),
            source="ollama",
            quantization=details.get("quantization_level", ""),
        ))
    return models


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #

def is_model_cached(repo_id: str) -> bool:
    """Check if a model is already in the HF cache (no network call)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        from huggingface_hub.utils import LocalEntryNotFoundError
        try:
            p = try_to_load_from_cache(repo_id, "config.json")
            return p is not None and not isinstance(p, type(None))
        except (LocalEntryNotFoundError, Exception):
            return False
    except ImportError:
        return False


def ensure_model_local(
    repo_id: str,
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> str:
    """
    Ensure a model is downloaded locally. Returns the local path.

    Streams progress dicts:
      {"type": "checking"}
      {"type": "downloading", "repo_id": ...}
      {"type": "progress", "message": "..."}     (per-file, best-effort)
      {"type": "done", "path": "..."}
      {"type": "error", "message": "..."}
    """
    def emit(p: Dict[str, Any]):
        print(f"[model_manager] {p}")
        if progress:
            progress(p)

    emit({"type": "checking", "repo_id": repo_id})

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        emit({"type": "error", "message": "huggingface_hub not installed. Run: pip install huggingface_hub"})
        raise RuntimeError("huggingface_hub not installed")

    # Already cached?
    try:
        path = snapshot_download(repo_id=repo_id, local_files_only=True)
        emit({"type": "done", "path": path, "already_cached": True})
        return path
    except Exception:
        pass  # not cached, proceed to download

    emit({"type": "downloading", "repo_id": repo_id})

    # Download (snapshot_download shows tqdm bars by default).
    # For custom progress we'd use callbacks=, but tqdm to stderr is fine
    # for the wizard since we capture the subprocess-style output.
    try:
        path = snapshot_download(repo_id=repo_id)
        emit({"type": "done", "path": path, "already_cached": False})
        return path
    except Exception as e:
        emit({"type": "error", "message": str(e)})
        raise


# --------------------------------------------------------------------------- #
# Resolution helpers
# --------------------------------------------------------------------------- #

def resolve_training_model(path_or_repo_id: str) -> Optional[str]:
    """
    Given a string that's either a local path or a HF repo id, return the
    verified local path (downloading if needed), or None if it can't resolve.
    """
    if not path_or_repo_id:
        return None
    p = Path(path_or_repo_id)
    if p.is_dir():
        # Local path — verify it looks like a model
        if (p / "config.json").exists():
            return str(p)
        return None
    # Treat as repo id
    try:
        return ensure_model_local(path_or_repo_id)
    except Exception:
        return None


def pick_generation_model(training_model_path: str) -> Dict[str, Any]:
    """
    Auto-pick the best model for dataset generation. Prefer Ollama (fastest
    for generation), fall back to the training model itself.

    Returns {"source": "ollama"|"mlx"|"none", "model": str}
    """
    # Try Ollama first — it's optimized for inference
    ollama_models = list_local_ollama_models()
    if ollama_models:
        # Pick the biggest one (better generation quality)
        biggest = max(ollama_models, key=lambda m: m.size_gb)
        return {"source": "ollama", "model": biggest.path, "label": biggest.label}

    # Fall back to the training model (load via llama.cpp or mlx)
    if training_model_path and Path(training_model_path).is_dir():
        return {
            "source": "mlx",
            "model": training_model_path,
            "label": Path(training_model_path).name,
        }

    return {"source": "none", "model": "", "label": ""}
