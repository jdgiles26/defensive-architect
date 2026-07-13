"""
Defensive Architect — Local Fine-Tuning Workbench (wizard backend)

A FastAPI app that serves a browser wizard for the full flow:

  1. Setup      — pick a local model + training model size
  2. Describe   — state your goal in English (the AI parses it)
  3. Generate   — local model synthesizes a dataset for your goal
  4. Review     — approve/edit the dataset (+ optional manual import)
  5. Train      — local MLX LoRA with live loss streaming
  6. Export     — MLX + GGUF, with Ollama Modelfile

Run:  python wizard.py   →   http://127.0.0.1:7860
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import tarfile
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import (
    FastAPI, WebSocket, WebSocketDisconnect, HTTPException,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gemini_distill
import intent as intent_mod
import mlx_train
import robustness
import gguf_export
import model_manager


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

TEMPLATES_DIR = HERE / "templates"
WORK_DIR = HERE / "wizard_work"
WORK_DIR.mkdir(exist_ok=True)

STATE_FILE = WORK_DIR / "state.json"
GENERATED_DATASET = WORK_DIR / "generated.jsonl"
FINAL_DATASET = WORK_DIR / "dataset.jsonl"
LORA_CONFIG_PATH = WORK_DIR / "lora_config.yaml"
ADAPTER_DIR = WORK_DIR / "adapters"
MERGED_MODEL_DIR = WORK_DIR / "merged_model"
GGUF_DIR = WORK_DIR / "gguf_out"


# --------------------------------------------------------------------------- #
# State (persisted)
# --------------------------------------------------------------------------- #

@dataclass
class WizardState:
    # Step 1: setup — the model to fine-tune (verified local path)
    training_model_path: str = ""    # real directory on disk, verified
    training_model_label: str = ""   # display name
    training_model_class: str = ""   # "3b"/"7b"/"14b" — for UI hints
    # Generation model (auto-picked; hidden in UI by default)
    gen_backend: str = "auto"        # "auto" | "ollama" | "mlx" | "hf"
    gen_model: str = ""              # ollama tag, mlx path, or hf repo id
    gen_model_label: str = ""
    gguf_path: str = ""              # legacy, for manual llamacpp override
    hf_token: str = ""               # legacy, for hf backend
    # Hardware detected at setup (cached for display)
    hardware: Dict[str, Any] = field(default_factory=dict)

    # Step 2: parsed goal
    goal_text: str = ""
    goal_spec: Dict[str, Any] = field(default_factory=dict)

    # Step 3-4: dataset
    n_samples: int = 50
    dataset_rows: int = 0
    system_prompt: str = ""

    # Step 5: training config
    iters: int = 600
    batch_size: int = 4
    rank: int = 16
    base_model: str = ""             # set from training_model_path at configure time

    # Step 6: export
    final_mlx_path: str = ""
    final_gguf_path: str = ""
    modelfile_path: str = ""

    # completion flags + current step
    completed: Dict[str, bool] = field(default_factory=dict)
    current_step: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(cls) -> "WizardState":
        if STATE_FILE.exists():
            try:
                return cls(**json.loads(STATE_FILE.read_text()))
            except Exception:
                pass
        return cls()

    def save(self):
        STATE_FILE.write_text(json.dumps(self.to_dict(), indent=2))


STATE = WizardState.load()


# --------------------------------------------------------------------------- #
# WebSocket hub
# --------------------------------------------------------------------------- #

class Hub:
    def __init__(self):
        self.clients: List[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.clients.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.clients:
            self.clients.remove(ws)

    async def broadcast(self, payload: Dict[str, Any]):
        dead = []
        for ws in list(self.clients):
            try:
                await ws.send_text(json.dumps(payload))
            except Exception:
                dead.append(ws)
        for d in dead:
            self.disconnect(d)


HUB = Hub()
_MAIN_LOOP: Optional[asyncio.AbstractEventLoop] = None


def emit(payload: Dict[str, Any]):
    """Thread-safe emit to all WS clients. Never raises."""
    loop = _MAIN_LOOP
    try:
        if loop is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(HUB.broadcast(payload), loop)
            return
        # Startup/shutdown window — best effort, never crash the worker
        asyncio.run(HUB.broadcast(payload))
    except RuntimeError:
        pass  # no running loop / loop already closing
    except Exception:
        pass  # a failed progress emit must not kill the pipeline


def _run_worker(fn, *args):
    """Schedule a blocking worker on the executor. Returns 503 if loop isn't ready."""
    loop = _MAIN_LOOP
    if loop is None:
        raise HTTPException(503, "Server still starting up, retry in a moment.")
    loop.run_in_executor(None, fn, *args)


# --------------------------------------------------------------------------- #
# Pydantic request models
# --------------------------------------------------------------------------- #

class SetupRequest(BaseModel):
    training_model_path: str = Field("", description="Verified local path to the model to fine-tune")
    training_model_label: str = ""
    training_model_class: str = ""
    # Optional overrides for generation model (auto-picked if blank)
    gen_backend: str = "auto"
    gen_model: str = ""


class DownloadModelRequest(BaseModel):
    repo_id: str = Field(..., description="HuggingFace repo id to download")


class GoalRequest(BaseModel):
    goal_text: str = Field(..., description="Natural-language training goal")


class GenerateRequest(BaseModel):
    n_samples: int = 50


class ReviewDatasetRequest(BaseModel):
    """User reviews/edits the dataset. Sends back rows they approve."""
    rows: List[Dict[str, Any]] = Field(default_factory=list)
    action: str = "approve"   # approve | regenerate | skip
    system_prompt: str = ""


class ManualImportRequest(BaseModel):
    file_path: str = ""
    paste_text: str = ""
    merge_mode: str = "merge"  # merge | replace


class TrainConfigRequest(BaseModel):
    iters: int = 600
    batch_size: int = 4
    rank: int = 16
    num_layers: int = 16
    learning_rate: float = 1e-5


class ExportRequest(BaseModel):
    quantize: bool = True
    qtype: str = "Q4_K_M"


# --------------------------------------------------------------------------- #
# Worker functions (run in threads)
# --------------------------------------------------------------------------- #

def _backend_config() -> gemini_distill.BackendConfig:
    """
    Build the generation backend config. If the user set gen_backend="auto"
    (the default), pick the best available: Ollama if installed, else the
    training model itself loaded as MLX.
    """
    backend = STATE.gen_backend
    model = STATE.gen_model
    gguf_path = None
    hf_token = STATE.hf_token or None

    if backend == "auto" or not model:
        # Auto-pick
        pick = model_manager.pick_generation_model(STATE.training_model_path)
        if pick["source"] == "ollama":
            backend = "ollama"
            model = pick["model"]
        elif pick["source"] == "mlx":
            # The training model is MLX format — we can't use mlx for generation
            # via the gemini_distill backends (they need ollama/llamacpp/hf).
            # Try ollama anyway by model name, else fall back to HF remote.
            backend = "ollama"
            model = pick.get("label", "")
        else:
            backend = "hf"
            model = "Qwen/Qwen2.5-7B-Instruct"  # reasonable free default

    return gemini_distill.BackendConfig(
        backend=backend,
        model=model,
        gguf_path=gguf_path,
        hf_token=hf_token,
        temperature=0.7,
        top_p=0.9,
        max_tokens=8192,
    )


def _worker_parse_goal(req: GoalRequest):
    try:
        emit({"step": "goal", "type": "log", "message": "Parsing goal with local model…"})
        engine = intent_mod.IntentEngine(_backend_config())
        spec = engine.parse_goal(req.goal_text)
        STATE.goal_text = req.goal_text
        STATE.goal_spec = spec.to_dict()
        STATE.system_prompt = spec.system_prompt
        STATE.n_samples = spec.suggested_samples
        STATE.completed["goal"] = True
        STATE.save()
        emit({"step": "goal", "type": "done", "spec": spec.to_dict()})
    except Exception as e:
        emit({"step": "goal", "type": "error", "message": str(e)})


def _worker_generate(req: GenerateRequest):
    try:
        if not STATE.goal_spec:
            raise RuntimeError("No goal parsed. Run Step 2 first.")
        gs = STATE.goal_spec or {}
        spec = intent_mod.GoalSpec(
            goal_type=gs.get("goal_type", "instruction"),
            domain=gs.get("domain", ""),
            summary=gs.get("summary", ""),
            system_prompt=gs.get("system_prompt", ""),
            style_notes=gs.get("style_notes", ""),
            example_seeds=gs.get("example_seeds", []),
            suggested_samples=gs.get("suggested_samples", 50),
        )
        n = req.n_samples or spec.suggested_samples
        engine = intent_mod.IntentEngine(_backend_config())

        def progress(p: Dict[str, Any]):
            emit({"step": "generate", **p})

        emit({"step": "generate", "type": "start", "total": n})
        examples = engine.generate_dataset(spec, n, progress=progress)

        # Save generated dataset
        robustness.save_jsonl(examples, str(GENERATED_DATASET))
        STATE.dataset_rows = len(examples)
        STATE.completed["generate"] = True
        STATE.save()
        emit({"step": "generate", "type": "done",
              "count": len(examples),
              "preview": examples[:5]})
    except Exception as e:
        emit({"step": "generate", "type": "error", "message": str(e)})


def _worker_review(req: ReviewDatasetRequest):
    """User has approved/edited the dataset. Normalize + save as final."""
    try:
        if req.action == "skip":
            # use generated as-is
            examples, errs = robustness.load_dataset_file(str(GENERATED_DATASET))
        else:
            examples = req.rows
        if not examples:
            # fallback: load generated
            examples, _ = robustness.load_dataset_file(str(GENERATED_DATASET))

        # Normalize to messages format
        sys_prompt = req.system_prompt or STATE.system_prompt
        normalized = robustness.normalize_dataset(examples, system_prompt=sys_prompt)

        # Validate
        result = robustness.validate_dataset(normalized, STATE.goal_spec.get("goal_type", "instruction"))
        if not result.valid:
            emit({"step": "review", "type": "error",
                  "message": "No valid examples after normalization",
                  "errors": result.errors[:10]})
            return

        robustness.save_jsonl(normalized, str(FINAL_DATASET))
        STATE.system_prompt = sys_prompt
        STATE.dataset_rows = len(normalized)
        STATE.completed["review"] = True
        STATE.save()
        emit({"step": "review", "type": "done",
              "count": len(normalized),
              "valid": getattr(result, "valid_count", len(normalized)),
              "warnings": result.warnings[:5]})
    except Exception as e:
        emit({"step": "review", "type": "error", "message": str(e)})


def _worker_manual_import(req: ManualImportRequest):
    try:
        examples: List[Dict[str, Any]] = []
        source_label = ""

        if req.file_path:
            examples, errs = robustness.load_dataset_file(req.file_path)
            if errs:
                emit({"step": "review", "type": "log",
                      "message": f"Import warnings: {errs[:3]}"})
            source_label = f"file:{req.file_path}"
        elif req.paste_text:
            # parse as JSONL or JSON
            text = req.paste_text.strip()
            try:
                if text.startswith("["):
                    examples = [x for x in json.loads(text) if isinstance(x, dict)]
                elif text.startswith("{"):
                    obj = json.loads(text)
                    examples = [obj] if isinstance(obj, dict) else obj
                else:
                    for line in text.splitlines():
                        line = line.strip()
                        if line:
                            examples.append(json.loads(line))
            except json.JSONDecodeError as e:
                emit({"step": "review", "type": "error",
                      "message": f"Could not parse pasted text: {e}"})
                return
            source_label = "paste"

        if not examples:
            emit({"step": "review", "type": "error",
                  "message": "No examples found in import"})
            return

        if req.merge_mode == "replace":
            combined = examples
        else:
            existing, _ = robustness.load_dataset_file(str(GENERATED_DATASET))
            combined = existing + examples

        # dedup
        combined, removed = robustness.dedup_examples(combined)
        robustness.save_jsonl(combined, str(GENERATED_DATASET))
        STATE.dataset_rows = len(combined)
        STATE.completed["review"] = True   # import satisfies the review gate
        STATE.save()
        emit({"step": "review", "type": "import_done",
              "count": len(combined),
              "imported": len(examples),
              "removed_dupes": removed,
              "source": source_label})
    except Exception as e:
        emit({"step": "review", "type": "error", "message": str(e)})


def _worker_download(req: DownloadModelRequest):
    """Download a model with progress streaming over WS."""
    try:
        def progress(p: Dict[str, Any]):
            emit({"step": "setup", "type": "download_progress", **p})

        path = model_manager.ensure_model_local(req.repo_id, progress=progress)
        emit({"step": "setup", "type": "download_done",
              "repo_id": req.repo_id, "path": path})
    except Exception as e:
        emit({"step": "setup", "type": "download_error",
              "repo_id": req.repo_id, "message": str(e)})


def _worker_configure(req: TrainConfigRequest):
    try:
        if not STATE.training_model_path or not Path(STATE.training_model_path).is_dir():
            raise RuntimeError("No training model selected. Complete Step 1 first.")
        STATE.base_model = STATE.training_model_path  # MLX accepts local dirs
        STATE.iters = req.iters
        STATE.batch_size = req.batch_size
        STATE.rank = req.rank

        params = mlx_train.LoRAParams(rank=req.rank)
        cfg = mlx_train.build_lora_config(
            base_model=STATE.training_model_path,
            data_path=str(FINAL_DATASET),
            output_dir=str(WORK_DIR),
            adapter_path=str(ADAPTER_DIR),
            params=params,
            iters=req.iters,
            batch_size=req.batch_size,
            num_layers=req.num_layers,
            learning_rate=req.learning_rate,
        )
        STATE.completed["configure"] = True
        STATE.save()
        emit({"step": "train", "type": "configured",
              "config_path": cfg, "model": STATE.training_model_label})
    except Exception as e:
        emit({"step": "train", "type": "error", "message": str(e)})


def _worker_train():
    def progress(p: Dict[str, Any]):
        emit({"step": "train", **p})
    try:
        cfg_path = str(WORK_DIR / "lora_config.yaml")
        if not Path(cfg_path).exists():
            raise RuntimeError("Config not built. Run Step 5 configure first.")
        result = mlx_train.run_training(cfg_path, progress=progress)
        if result.get("returncode") == 0:
            STATE.completed["train"] = True
            STATE.save()
        emit({"step": "train", "type": "result", **result})
    except Exception as e:
        emit({"step": "train", "type": "error", "message": str(e)})


def _worker_export(req: ExportRequest):
    def emit_log(msg: str):
        emit({"step": "export", "type": "log", "message": msg})
    try:
        if not STATE.completed.get("train"):
            raise RuntimeError("Train first (Step 5).")

        # 1) Fuse adapters into base → merged MLX model
        emit_log("Fusing LoRA adapters into base model…")
        merged = mlx_train.merge_and_export(
            base_model=STATE.base_model,
            adapter_path=str(ADAPTER_DIR),
            output_dir=str(MERGED_MODEL_DIR),
            progress=lambda p: emit({"step": "export", **p}),
        )
        STATE.final_mlx_path = merged
        emit_log(f"Merged MLX model: {merged}")

        # 2) Export to GGUF
        ready, msg = gguf_export.check_llamacpp()
        if not ready:
            emit_log(f"GGUF export skipped: {msg}")
            emit_log("You can still use the MLX model with server.py.")
            STATE.completed["export"] = True
            STATE.save()
            emit({"step": "export", "type": "done",
                  "mlx_path": merged, "gguf_path": "", "gguf_skipped": True,
                  "setup_hint": "Run: bash setup_llamacpp.sh"})
            return

        emit_log("Converting to GGUF (this takes a few minutes)…")
        status = gguf_export.export_to_gguf(
            mlx_dir=merged,
            output_dir=str(GGUF_DIR),
            quantize=req.quantize,
            qtype=req.qtype,
            progress=lambda p: emit({"step": "export", **p}),
        )
        if not status.ok:
            emit({"step": "export", "type": "error",
                  "message": "GGUF export failed: " + "; ".join(status.errors)})
            return

        STATE.final_gguf_path = status.quantized_path or status.gguf_path

        # 3) Write Ollama Modelfile
        modelfile_path = GGUF_DIR / "Modelfile"
        gguf_export.write_modelfile(
            gguf_path=STATE.final_gguf_path,
            output_path=str(modelfile_path),
            system_prompt=STATE.system_prompt,
            name="custom-model",
        )
        STATE.modelfile_path = str(modelfile_path)

        STATE.completed["export"] = True
        STATE.save()
        emit({"step": "export", "type": "done",
              "mlx_path": STATE.final_mlx_path,
              "gguf_path": STATE.final_gguf_path,
              "modelfile_path": STATE.modelfile_path,
              "gguf_skipped": False})
    except Exception as e:
        import traceback
        traceback.print_exc()
        emit_log(f"ERROR: {e}")
        emit({"step": "export", "type": "error", "message": str(e)})


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Capture the running event loop so worker threads can emit to WS."""
    global _MAIN_LOOP
    _MAIN_LOOP = asyncio.get_running_loop()
    yield
    _MAIN_LOOP = None


def create_app() -> FastAPI:
    app = FastAPI(
        title="Defensive Architect — Workbench",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
    )

    # --- HTML ----------------------------------------------------------- #

    @app.get("/", response_class=HTMLResponse)
    async def index():
        html = TEMPLATES_DIR / "wizard.html"
        if not html.exists():
            return HTMLResponse("<h1>wizard.html missing</h1>", 500)
        return HTMLResponse(html.read_text())

    # --- State ---------------------------------------------------------- #

    @app.get("/api/state")
    async def get_state():
        return STATE.to_dict()

    @app.post("/api/state/reset")
    async def reset_state():
        global STATE
        STATE = WizardState()
        STATE.save()
        return STATE.to_dict()

    # --- Info: hardware + models ---------------------------------------- #

    @app.get("/api/hardware")
    async def hardware():
        """Detect Mac hardware and return training recommendation."""
        info = model_manager.detect_hardware()
        return info.to_dict()

    @app.get("/api/models/local")
    async def local_models():
        """List models already on disk: HF cache (MLX) + prior outputs + Ollama."""
        mlx_models = model_manager.list_local_mlx_models()
        local_dirs = model_manager.list_local_dirs([
            str(MERGED_MODEL_DIR),
            str(WORK_DIR / "merged_model"),
        ])
        ollama_models = model_manager.list_local_ollama_models()
        return {
            "mlx": [m.to_dict() for m in mlx_models],
            "local_dirs": [m.to_dict() for m in local_dirs],
            "ollama": [m.to_dict() for m in ollama_models],
        }

    @app.get("/api/models/curated")
    async def curated_models():
        """Curated downloadable models, filtered by this Mac's RAM."""
        hw = model_manager.detect_hardware()
        fitting = model_manager.get_curated_for_ram(int(hw.ram_gb) if hw.ram_gb else 32)
        return {
            "hardware": hw.to_dict(),
            "models": [
                {
                    "repo_id": m.repo_id, "label": m.label,
                    "size_class": m.size_class, "min_ram_gb": m.min_ram_gb,
                    "download_gb": m.download_gb, "good_for": m.good_for,
                    "recommended": m.recommended,
                    "cached": model_manager.is_model_cached(m.repo_id),
                }
                for m in fitting
            ],
        }

    @app.get("/api/backends")
    async def backends():
        health = {}
        for name, cls in gemini_distill._BACKENDS.items():
            try:
                health[name] = cls().health()
            except Exception:
                health[name] = False
        return {"backends": list(gemini_distill._BACKENDS), "health": health}

    @app.get("/api/goal-types")
    async def goal_types():
        return {"types": intent_mod.GOAL_TYPES}

    @app.get("/api/ollama/models")
    async def ollama_models():
        try:
            import ollama
            info = ollama.list()
            raw = info.get("models", []) if isinstance(info, dict) else getattr(info, "models", [])
            models = []
            for m in raw:
                name = m.get("name") or m.get("model") if isinstance(m, dict) else str(m)
                if name:
                    models.append(name)
            return {"models": models}
        except Exception as e:
            return {"models": [], "error": str(e)}

    @app.get("/api/llamacpp/status")
    async def llamacpp_status():
        ready, msg = gguf_export.check_llamacpp()
        quant_bin = gguf_export.find_quantize_binary()
        return {"ready": ready, "message": msg, "quantize_available": quant_bin is not None}

    # --- Step 1: Setup -------------------------------------------------- #

    @app.post("/api/models/download")
    async def download_model(req: DownloadModelRequest):
        """Download a model from HuggingFace with WS progress streaming."""
        _run_worker(_worker_download, req)
        return {"status": "started"}

    @app.post("/api/setup")
    async def setup(req: SetupRequest):
        """
        Confirm the training model selection. The path MUST be a real local
        directory — this is what makes Step 1 "just work": no abstract repo
        IDs that fail at training time.
        """
        if not req.training_model_path:
            raise HTTPException(400, "Select a training model first.")
        if not Path(req.training_model_path).is_dir():
            raise HTTPException(400, f"Model path not found on disk: {req.training_model_path}")
        # Verify it looks like a model
        if not (Path(req.training_model_path) / "config.json").exists():
            raise HTTPException(400, f"Not a valid model directory (no config.json): {req.training_model_path}")

        STATE.training_model_path = req.training_model_path
        STATE.training_model_label = req.training_model_label or Path(req.training_model_path).name
        STATE.training_model_class = req.training_model_class

        # Auto-pick generation model (user can override via Advanced)
        if req.gen_backend and req.gen_backend != "auto":
            STATE.gen_backend = req.gen_backend
            STATE.gen_model = req.gen_model
        else:
            pick = model_manager.pick_generation_model(req.training_model_path)
            STATE.gen_backend = pick["source"] if pick["source"] != "none" else "auto"
            STATE.gen_model = pick["model"]
            STATE.gen_model_label = pick.get("label", "")

        # Cache hardware info for display
        if not STATE.hardware:
            STATE.hardware = model_manager.detect_hardware().to_dict()

        STATE.completed["setup"] = True
        STATE.current_step = 2
        STATE.save()
        return STATE.to_dict()

    # --- Step 2: Parse goal --------------------------------------------- #

    @app.post("/api/goal/parse")
    async def parse_goal(req: GoalRequest):
        if not STATE.completed.get("setup"):
            raise HTTPException(400, "Complete Step 1 first.")
        _run_worker(_worker_parse_goal, req)
        return {"status": "started"}

    # --- Step 3: Generate dataset --------------------------------------- #

    @app.post("/api/generate")
    async def generate(req: GenerateRequest):
        if not STATE.completed.get("goal"):
            raise HTTPException(400, "Parse a goal first (Step 2).")
        _run_worker(_worker_generate, req)
        return {"status": "started"}

    @app.get("/api/dataset/preview")
    async def dataset_preview():
        """Return up to 50 rows of the generated dataset for review."""
        path = GENERATED_DATASET if GENERATED_DATASET.exists() else FINAL_DATASET
        if not path.exists():
            return {"rows": [], "count": 0}
        rows = []
        with open(path) as f:
            for i, line in enumerate(f):
                if i >= 50:
                    break
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        with open(path) as fc:
            total = sum(1 for _ in fc)
        return {"rows": rows, "count": total}

    # --- Step 4: Review + manual import --------------------------------- #

    @app.post("/api/dataset/review")
    async def review_dataset(req: ReviewDatasetRequest):
        _run_worker(_worker_review, req)
        return {"status": "started"}

    @app.post("/api/dataset/import")
    async def manual_import(req: ManualImportRequest):
        _run_worker(_worker_manual_import, req)
        return {"status": "started"}

    # --- Step 5: Configure + train -------------------------------------- #

    @app.post("/api/train/configure")
    async def train_configure(req: TrainConfigRequest):
        if not STATE.completed.get("review"):
            raise HTTPException(400, "Approve a dataset first (Step 4).")
        _run_worker(_worker_configure, req)
        return {"status": "started"}

    @app.post("/api/train/run")
    async def train_run():
        if not STATE.completed.get("configure"):
            raise HTTPException(400, "Configure training first (Step 5).")
        _run_worker(_worker_train)
        return {"status": "started"}

    # --- Step 6: Export ------------------------------------------------- #

    @app.post("/api/export")
    async def export_model(req: ExportRequest):
        if not STATE.completed.get("train"):
            raise HTTPException(400, "Train first (Step 5).")
        _run_worker(_worker_export, req)
        return {"status": "started"}

    # --- Downloads ------------------------------------------------------ #

    @app.get("/api/download/mlx")
    async def download_mlx():
        """Stream the MLX model directory as a tar.gz (it's a directory, not a file)."""
        if not STATE.final_mlx_path or not Path(STATE.final_mlx_path).is_dir():
            raise HTTPException(404, "No MLX model. Run export first.")

        mlx_path = Path(STATE.final_mlx_path)
        arcname = mlx_path.name

        def _stream():
            import io
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                tar.add(str(mlx_path), arcname=arcname)
            buf.seek(0)
            while True:
                chunk = buf.read(1024 * 1024)  # 1MB chunks
                if not chunk:
                    break
                yield chunk

        return StreamingResponse(
            _stream(),
            media_type="application/gzip",
            headers={
                "Content-Disposition": f'attachment; filename="{arcname}.tar.gz"',
            },
        )

    @app.get("/api/download/gguf")
    async def download_gguf():
        if not STATE.final_gguf_path or not Path(STATE.final_gguf_path).exists():
            raise HTTPException(404, "No GGUF model. Run export with llama.cpp set up.")
        return FileResponse(
            STATE.final_gguf_path,
            media_type="application/octet-stream",
            filename=Path(STATE.final_gguf_path).name,
        )

    @app.get("/api/download/modelfile")
    async def download_modelfile():
        if not STATE.modelfile_path or not Path(STATE.modelfile_path).exists():
            raise HTTPException(404, "No Modelfile. Run GGUF export first.")
        return FileResponse(
            STATE.modelfile_path,
            media_type="text/plain",
            filename="Modelfile",
        )

    # --- WebSocket ------------------------------------------------------ #

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await HUB.connect(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            HUB.disconnect(ws)

    return app


app = create_app()


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Defensive Architect Workbench")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Defensive Architect — Local Fine-Tuning Workbench")
    print(f"  Open http://{args.host}:{args.port}")
    print("=" * 60 + "\n")

    uvicorn.run("wizard:app", host=args.host, port=args.port, reload=args.reload)
