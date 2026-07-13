"""
Phase 0: Defensive Architect Dataset Generator (Multi-Backend)

Generates 5-stage "defensive architect" blueprints for SFT using a pluggable
local backend. Three backends are supported:

  - ollama   : talk to a local Ollama daemon (default; models like nemotron3:33b)
  - llamacpp : load a .gguf file directly via llama-cpp-python (no daemon needed)
  - hf       : free HuggingFace Inference API (remote, needs a free HF token)

The 5-stage scaffold (PRD, Spec, TDD_Plan, Guardrails, Workflow_Prompt) is
identical across backends. Output is JSONL: one line per topic.

This module is import-safe: a missing optional dependency only fails if you
actually select the backend that needs it.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol


# --------------------------------------------------------------------------- #
# System instruction (shared across all backends)
# --------------------------------------------------------------------------- #

SYSTEM_INSTRUCTION = """You are an elite Software Planning Agent. For any coding request, you must return a strictly formatted JSON object following this 5-stage scaffold:

1. PRD: Problem statement, Scope, Acceptance Criteria, and Non-Goals.
2. Spec: Interface contracts, Data models, and Architectural diagrams (in Mermaid or text).
3. TDD Plan: Detailed test list and Red-Green-Refactor sequence.
4. Guardrails: Exit criteria, boundary conditions, and Negative Constraints (architectural patterns that MUST NOT be used).
5. Workflow Prompt: A structured system prompt that a downstream executor agent (like Aider) should use to implement this code.

Your goal is "Defensive Coding": anticipate failures before they happen.

Output format must be valid JSON with keys: "PRD", "Spec", "TDD_Plan", "Guardrails", "Workflow_Prompt"
"""

REQUIRED_KEYS = ["PRD", "Spec", "TDD_Plan", "Guardrails", "Workflow_Prompt"]


# --------------------------------------------------------------------------- #
# Backend config
# --------------------------------------------------------------------------- #

@dataclass
class BackendConfig:
    """Configuration for a generation backend."""
    backend: str = "ollama"          # one of: ollama, llamacpp, hf
    model: str = "nemotron3:33b-q4_K_M"  # ollama tag OR hf model id
    gguf_path: Optional[str] = None  # required for llamacpp
    hf_token: Optional[str] = None   # required for hf (free token from hf.co/settings/tokens)
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 8192
    # llama.cpp extras (optional)
    n_ctx: int = 8192
    n_gpu_layers: int = -1           # -1 = offload all layers to Metal


# --------------------------------------------------------------------------- #
# Backend protocol + implementations
# --------------------------------------------------------------------------- #

class Backend(Protocol):
    """A minimal chat-completion backend."""

    def generate(self, messages: List[Dict[str, str]], config: BackendConfig) -> str:
        """Return the assistant's text reply for the given messages."""
        ...

    def health(self) -> bool:
        """Return True if the backend appears usable (deps + resources present)."""
        ...


class OllamaBackend:
    """Talks to a local Ollama daemon."""

    name = "ollama"

    def generate(self, messages, config: BackendConfig) -> str:
        import ollama  # lazy import

        response = ollama.chat(
            model=config.model,
            messages=messages,
            format="json",  # Ollama enforces strict JSON natively
            options={
                "temperature": config.temperature,
                "top_p": config.top_p,
                "num_predict": config.max_tokens,
            },
        )
        return response["message"]["content"]

    def health(self) -> bool:
        try:
            import ollama  # noqa: F401
        except ImportError:
            return False
        # Probe the daemon
        try:
            import ollama
            ollama.list()
            return True
        except Exception:
            return False


class LlamaCppBackend:
    """Loads a .gguf file directly via llama-cpp-python (no daemon)."""

    name = "llamacpp"

    def __init__(self):
        # Cache the loaded model so we don't reload between topics.
        self._llm = None
        self._loaded_key: Optional[str] = None

    def _load(self, config: BackendConfig):
        if not config.gguf_path:
            raise ValueError("llamacpp backend requires BackendConfig.gguf_path")
        if not Path(config.gguf_path).is_file():
            raise FileNotFoundError(f"GGUF file not found: {config.gguf_path}")

        key = f"{config.gguf_path}|{config.n_ctx}|{config.n_gpu_layers}"
        if self._llm is None or self._loaded_key != key:
            from llama_cpp import Llama  # lazy import

            print(f"  [llama.cpp] Loading {config.gguf_path} (n_ctx={config.n_ctx})")
            self._llm = Llama(
                model_path=config.gguf_path,
                n_ctx=config.n_ctx,
                n_gpu_layers=config.n_gpu_layers,
                verbose=False,
            )
            self._loaded_key = key
        return self._llm

    def generate(self, messages, config: BackendConfig) -> str:
        llm = self._load(config)
        resp = llm.create_chat_completion(
            messages=messages,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            response_format={"type": "json_object"},
        )
        return resp["choices"][0]["message"]["content"]

    def health(self) -> bool:
        try:
            import llama_cpp  # noqa: F401
            return True
        except ImportError:
            return False


class HuggingFaceBackend:
    """Free remote option via HuggingFace Inference API."""

    name = "hf"

    def generate(self, messages, config: BackendConfig) -> str:
        from huggingface_hub import InferenceClient  # lazy import

        token = config.hf_token or os.environ.get("HF_TOKEN")
        if not token:
            raise ValueError(
                "hf backend requires a token — set BackendConfig.hf_token or HF_TOKEN env var "
                "(free at https://huggingface.co/settings/tokens)"
            )

        client = InferenceClient(token=token)
        resp = client.chat_completion(
            model=config.model,
            messages=messages,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
        )
        return resp.choices[0].message.content

    def health(self) -> bool:
        try:
            import huggingface_hub  # noqa: F401
            return True
        except ImportError:
            return False


_BACKENDS: Dict[str, Callable[[], Backend]] = {
    "ollama": OllamaBackend,
    "llamacpp": LlamaCppBackend,
    "hf": HuggingFaceBackend,
}


def make_backend(config: BackendConfig) -> Backend:
    """Factory: return a backend instance for the configured type."""
    if config.backend not in _BACKENDS:
        raise ValueError(
            f"Unknown backend '{config.backend}'. "
            f"Choose one of: {list(_BACKENDS)}"
        )
    return _BACKENDS[config.backend]()


# --------------------------------------------------------------------------- #
# Generator (orchestration)
# --------------------------------------------------------------------------- #

class DefensiveArchitectGenerator:
    """Generate defensive architect blueprints via any supported backend."""

    def __init__(self, config: Optional[BackendConfig] = None):
        self.config = config or BackendConfig()
        self.backend = make_backend(self.config)

    # backward-compatible constructor signature
    @classmethod
    def from_model(cls, model_name: str = "nemotron3:33b-q4_K_M") -> "DefensiveArchitectGenerator":
        return cls(BackendConfig(model=model_name))

    def generate_sample(
        self,
        topic: str,
        retry_count: int = 3,
        progress: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Generate one blueprint. `progress` is called with status strings."""
        def log(msg: str):
            print(msg)
            if progress:
                progress(msg)

        prompt = f"Develop a defensive architect blueprint for: {topic}"
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": prompt},
        ]

        last_err: Optional[Exception] = None
        for attempt in range(retry_count):
            try:
                log(f"  Generating blueprint for: {topic} "
                    f"(attempt {attempt + 1}/{retry_count}, backend={self.config.backend})")
                return self.backend.generate(messages, self.config)
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                log(f"    Error on attempt {attempt + 1}: {e}")
                # Fail fast on a dead Ollama daemon (no point retrying)
                if self.config.backend == "ollama" and "connection refused" in msg:
                    log("    CRITICAL: Cannot connect to Ollama. Is the daemon running?")
                    raise
                if attempt < retry_count - 1:
                    time.sleep(2 ** attempt)  # exponential backoff
        assert last_err is not None
        raise last_err

    def generate_dataset(
        self,
        topics: List[str],
        output_file: str = "raw_local_outputs.jsonl",
        max_samples: int = 2000,
        progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> int:
        """Generate a dataset. Emits progress dicts for UI streaming."""
        output_path = Path(output_file)
        generated = 0
        total = len(topics)

        with open(output_path, "w") as f:
            for i, topic in enumerate(topics):
                if generated >= max_samples:
                    print(f"Reached max samples ({max_samples}), stopping.")
                    break

                if progress:
                    progress({
                        "type": "topic_start",
                        "index": i + 1,
                        "total": total,
                        "topic": topic,
                    })
                else:
                    print(f"[{i+1}/{total}] Processing: {topic}")

                try:
                    # Forward a sub-status adapter so the UI can show per-attempt retries
                    def _sub(msg: str):
                        if progress:
                            progress({"type": "substatus", "message": msg})
                    content = self.generate_sample(topic, progress=_sub if progress else None)

                    valid_json = True
                    try:
                        parsed = json.loads(content)
                        missing = [k for k in REQUIRED_KEYS if k not in parsed]
                        if missing:
                            valid_json = False
                            print(f"    Warning: missing keys {missing}")
                    except json.JSONDecodeError:
                        valid_json = False
                        print(f"    Warning: output is not valid JSON")

                    entry = {
                        "prompt": f"Develop a defensive architect blueprint for: {topic}",
                        "completion": content,
                        "topic": topic,
                        "valid_json": valid_json,
                        "timestamp": time.time(),
                    }
                    f.write(json.dumps(entry) + "\n")
                    generated += 1

                    if progress:
                        progress({
                            "type": "topic_done",
                            "index": i + 1,
                            "total": total,
                            "topic": topic,
                            "valid": valid_json,
                            "generated": generated,
                        })
                    else:
                        print(f"    ✓ Generated successfully")

                except Exception as e:
                    err_entry = {
                        "prompt": f"Develop a defensive architect blueprint for: {topic}",
                        "completion": None,
                        "error": str(e),
                        "topic": topic,
                    }
                    f.write(json.dumps(err_entry) + "\n")
                    if progress:
                        progress({
                            "type": "topic_error",
                            "index": i + 1,
                            "total": total,
                            "topic": topic,
                            "error": str(e),
                        })
                    else:
                        print(f"    ✗ Skipping {topic}: {e}")

        print(f"\nGeneration complete: {generated}/{min(max_samples, total)} "
              f"samples written to {output_file}")

        if progress:
            progress({"type": "done", "generated": generated})
        return generated


# --------------------------------------------------------------------------- #
# Topic helpers
# --------------------------------------------------------------------------- #

DEFAULT_TOPICS: List[str] = [
    "Distributed Redis Lock in Rust",
    "WebSocket CRDT in Go",
    "Atomic Git Patcher in Python",
    "Event-Driven Microservices Orchestrator",
    "Multi-Tenant SaaS Authentication System",
    "Real-time Collaborative Code Editor",
    "Distributed Task Queue with Priority",
    "GraphQL Federation Gateway",
    "Machine Learning Model Serving Pipeline",
    "Blockchain Smart Contract Verifier",
]


def load_topics_from_file(file_path: str) -> List[str]:
    """Load topics from a text file, one per line."""
    with open(file_path, "r") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate Defensive Architect Dataset (multi-backend)"
    )
    parser.add_argument(
        "--backend",
        choices=list(_BACKENDS),
        default="ollama",
        help="Generation backend (default: ollama)",
    )
    parser.add_argument("--model", default="nemotron3:33b-q4_K_M",
                        help="Ollama tag or HF model id")
    parser.add_argument("--gguf-path", help="Path to .gguf file (llamacpp backend)")
    parser.add_argument("--hf-token", help="HuggingFace token (hf backend)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--n-ctx", type=int, default=8192, help="Context size (llamacpp)")
    parser.add_argument("--n-gpu-layers", type=int, default=-1, help="GPU layers (llamacpp)")
    parser.add_argument("--topics", nargs="+", help="Topics to generate blueprints for")
    parser.add_argument("--topics-file", help="File containing topics (one per line)")
    parser.add_argument("--output", default="raw_local_outputs.jsonl")
    parser.add_argument("--max-samples", type=int, default=2000)

    args = parser.parse_args()

    # Collect topics
    topics: List[str] = []
    if args.topics:
        topics.extend(args.topics)
    if args.topics_file:
        topics.extend(load_topics_from_file(args.topics_file))
    if not topics:
        topics = DEFAULT_TOPICS

    config = BackendConfig(
        backend=args.backend,
        model=args.model,
        gguf_path=args.gguf_path,
        hf_token=args.hf_token,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
    )

    print(f"Backend: {config.backend}")
    if config.backend == "llamacpp":
        print(f"GGUF:    {config.gguf_path}")
    else:
        print(f"Model:   {config.model}")
    print(f"Topics:  {len(topics)}")
    print(f"Output:  {args.output}")
    print("=" * 60)

    gen = DefensiveArchitectGenerator(config)
    gen.generate_dataset(topics, args.output, args.max_samples)
