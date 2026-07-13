"""
Intent layer: turn a natural-language goal into a structured spec and a
high-quality training dataset, using your local model as the intelligence.

Two-stage pipeline:

  Stage A — parse_goal(goal_text) -> GoalSpec
      Your local model reads the English description and outputs a
      structured spec: goal_type, domain, system_prompt, example seeds.

  Stage B — generate_dataset(spec) -> List[example]
      Uses the spec to generate N diverse, validated training pairs.
      Each example is validated; bad ones are regenerated or dropped.

Every model call routes through robustness.retry_with_backoff and every
parsed JSON routes through robustness.parse_json_lenient. Bad data is
never silently kept.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import robustness
from gemini_distill import BackendConfig, DefensiveArchitectGenerator


# --------------------------------------------------------------------------- #
# Goal types
# --------------------------------------------------------------------------- #

GOAL_TYPES = {
    "instruction": {
        "label": "Instruction / chat",
        "desc": "Model gets a user request, produces a helpful response.",
        "shape": "user request → helpful response",
    },
    "domain": {
        "label": "Domain knowledge",
        "desc": "Teach a specific codebase, API, or knowledge base.",
        "shape": "domain question → accurate answer",
    },
    "style": {
        "label": "Style / format",
        "desc": "Make the model write in a specific voice or format.",
        "shape": "input → output in target style",
    },
    "code": {
        "label": "Code / structured",
        "desc": "Model produces code, configs, or structured artifacts.",
        "shape": "spec → code/JSON",
    },
}


# --------------------------------------------------------------------------- #
# Goal spec
# --------------------------------------------------------------------------- #

@dataclass
class GoalSpec:
    """A parsed, structured training goal."""
    goal_type: str = "instruction"          # one of GOAL_TYPES
    domain: str = ""                         # e.g. "game dev in Rust"
    summary: str = ""                        # one-line restatement
    system_prompt: str = ""                  # system prompt for the trained model
    style_notes: str = ""                    # voice/format requirements
    example_seeds: List[str] = field(default_factory=list)  # diverse input prompts
    suggested_samples: int = 50

    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal_type": self.goal_type,
            "domain": self.domain,
            "summary": self.summary,
            "system_prompt": self.system_prompt,
            "style_notes": self.style_notes,
            "example_seeds": self.example_seeds,
            "suggested_samples": self.suggested_samples,
        }


# --------------------------------------------------------------------------- #
# Intent engine
# --------------------------------------------------------------------------- #

class IntentEngine:
    """Uses a local model to parse goals and generate datasets."""

    def __init__(self, backend_config: BackendConfig):
        self.config = backend_config
        self.gen = DefensiveArchitectGenerator(backend_config)

    def _ask_model(self, system: str, user: str) -> str:
        """One model call with retries. Returns raw text."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        # Call backend directly (bypasses DefensiveArchitectGenerator's system instruction)
        def _call():
            return self.gen.backend.generate(messages, self.config)
        return robustness.retry_with_backoff(
            _call, max_attempts=3, base_delay=2.0,
            on_retry=lambda a, e: print(f"    [intent] retry {a}: {e}"),
        )

    # ------------------------------------------------------------------- #
    # Stage A: parse goal
    # ------------------------------------------------------------------- #

    def parse_goal(self, goal_text: str) -> GoalSpec:
        """Parse a natural-language goal into a structured spec."""
        if not goal_text.strip():
            raise ValueError("Goal text is empty")

        types_list = "\n".join(
            f"  - {k}: {v['desc']}" for k, v in GOAL_TYPES.items()
        )
        system = (
            "You are a dataset architect. Given a user's training goal, produce "
            "a structured spec that will drive dataset generation. "
            f"Choose exactly one goal_type from:\n{types_list}\n\n"
            "Respond with STRICT JSON with these keys:\n"
            '  goal_type: one of instruction|domain|style|code\n'
            '  domain: short phrase for the subject area\n'
            '  summary: one-sentence restatement of the goal\n'
            '  system_prompt: a system prompt the trained model should use\n'
            '  style_notes: voice/format requirements (empty string if none)\n'
            '  example_seeds: array of 8-15 diverse input prompts that cover '
            'different aspects of the goal. Each seed is a string.\n'
            '  suggested_samples: integer, 20-200, how many examples to generate\n'
        )
        user = f"Training goal:\n{goal_text}\n\nProduce the spec JSON."

        raw = self._ask_model(system, user)
        parsed, err = robustness.parse_json_lenient(raw)
        if parsed is None:
            raise RuntimeError(f"Could not parse goal spec from model: {err}\nRaw:\n{raw[:500]}")

        # Validate + clamp
        gt = str(parsed.get("goal_type", "instruction")).lower().strip()
        if gt not in GOAL_TYPES:
            gt = "instruction"

        seeds = parsed.get("example_seeds", [])
        if not isinstance(seeds, list):
            seeds = []
        seeds = [str(s) for s in seeds if isinstance(s, str) and s.strip()]
        if len(seeds) < 4:
            # Fallback: synthesize generic seeds from the goal text
            seeds = self._fallback_seeds(goal_text, gt)

        try:
            n = int(parsed.get("suggested_samples", 50))
        except (ValueError, TypeError):
            n = 50
        n = max(20, min(200, n))

        spec = GoalSpec(
            goal_type=gt,
            domain=str(parsed.get("domain", "")).strip(),
            summary=str(parsed.get("summary", goal_text[:120])).strip(),
            system_prompt=str(parsed.get("system_prompt", "")).strip(),
            style_notes=str(parsed.get("style_notes", "")).strip(),
            example_seeds=seeds,
            suggested_samples=n,
        )
        return spec

    def _fallback_seeds(self, goal_text: str, goal_type: str) -> List[str]:
        """If the model gave too few seeds, synthesize generic ones."""
        base = goal_text.strip().split("\n")[0][:80]
        templates = {
            "instruction": [
                f"Explain {base}",
                f"How do I {base}?",
                f"Walk me through {base}",
                f"What are the best practices for {base}?",
                f"Help me with {base}",
                f"Give me an overview of {base}",
            ],
            "domain": [
                f"What is {base}?",
                f"How does {base} work internally?",
                f"Common pitfalls with {base}",
                f"Advanced techniques for {base}",
            ],
            "style": [
                f"Rewrite this in the target style: {base}",
                f"Generate an example of {base}",
                f"Show me a typical {base} output",
            ],
            "code": [
                f"Write code for {base}",
                f"Implement {base} with error handling",
                f"Refactor this {base}",
                f"Add tests for {base}",
            ],
        }
        return templates.get(goal_type, templates["instruction"])

    # ------------------------------------------------------------------- #
    # Stage B: generate dataset
    # ------------------------------------------------------------------- #

    def generate_dataset(
        self,
        spec: GoalSpec,
        n_samples: int,
        progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate n_samples validated training examples from the spec.

        Progress callback receives dicts:
          {"type":"start","total":N}
          {"type":"example","index":i,"total":N,"seed":...}
          {"type":"example_done","index":i,"valid":bool}
          {"type":"batch_done","generated":k,"valid":v}
          {"type":"done","total_valid":v}
          {"type":"error","message":...}
        """
        def emit(p: Dict[str, Any]):
            print(f"[intent] {p}")
            # Only forward granular progress events through the callback.
            # Lifecycle events (start/done) are owned by the caller (wizard),
            # which emits its own with the schema the UI expects.
            if progress and p.get("type") not in ("start", "done"):
                progress(p)

        seeds = spec.example_seeds or self._fallback_seeds(spec.summary, spec.goal_type)
        emit({"type": "start", "total": n_samples, "seeds": len(seeds)})

        examples: List[Dict[str, Any]] = []
        attempts_per_example = 2  # regenerate once if validation fails
        idx = 0

        # Cycle through seeds with temperature variation for diversity
        while len(examples) < n_samples:
            seed = seeds[idx % len(seeds)]
            temp_offset = (idx // len(seeds)) * 0.1  # gradually raise temp
            emit({"type": "example", "index": idx + 1, "total": n_samples, "seed": seed[:60]})

            got_valid = False
            for attempt in range(attempts_per_example):
                try:
                    ex = self._generate_one(spec, seed, temperature_offset=temp_offset)
                    if ex is None:
                        continue
                    result = robustness.validate_example(ex, spec.goal_type)
                    if result.valid:
                        examples.append(ex)
                        got_valid = True
                        emit({"type": "example_done", "index": idx + 1, "valid": True})
                        break
                    else:
                        emit({"type": "example_done", "index": idx + 1, "valid": False,
                              "errors": result.errors[:2]})
                except Exception as e:
                    emit({"type": "example_done", "index": idx + 1, "valid": False,
                          "errors": [str(e)[:200]]})

            if not got_valid:
                # skip this seed, move on — don't block the whole run
                emit({"type": "example_done", "index": idx + 1, "valid": False,
                      "errors": ["skipped seed after retries"]})

            idx += 1
            # Safety valve: don't loop forever if generation is failing
            if idx > n_samples * 3 and len(examples) < n_samples * 0.3:
                emit({"type": "error",
                      "message": f"Generation struggling: {len(examples)}/{n_samples} after {idx} tries. Stopping."})
                break

        # Dedup
        examples, removed = robustness.dedup_examples(examples)
        if removed:
            emit({"type": "log", "message": f"Removed {removed} duplicates"})

        emit({"type": "done", "count": len(examples)})
        return examples

    def _generate_one(
        self,
        spec: GoalSpec,
        seed: str,
        temperature_offset: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """Generate one training example for the given seed."""
        base_temp = self.config.temperature + temperature_offset
        base_temp = min(1.5, max(0.2, base_temp))

        style_clause = f"\nStyle requirements: {spec.style_notes}" if spec.style_notes else ""

        system = (
            f"You are generating high-quality training data for fine-tuning. "
            f"Goal type: {spec.goal_type}. Domain: {spec.domain or 'general'}.{style_clause}\n\n"
            "Produce a SINGLE training example as STRICT JSON with one of these shapes:\n"
            '  {"prompt": "...", "completion": "..."}\n'
            '  {"messages": [{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}\n\n'
            "The prompt should be inspired by but NOT identical to the seed. "
            "Make it specific, realistic, and diverse. The completion should be "
            "accurate, helpful, and in the target style. Both fields must be "
            "non-empty and substantive (at least 20 characters each).\n"
        )
        user = f"Seed: {seed}\n\nGenerate one varied training example as JSON."

        # Override temperature for this call
        orig_temp = self.config.temperature
        self.config.temperature = base_temp
        try:
            raw = self._ask_model(system, user)
        finally:
            self.config.temperature = orig_temp

        parsed, err = robustness.parse_json_lenient(raw)
        if parsed is None or not isinstance(parsed, dict):
            return None

        # If it came back as messages, keep it; else wrap into prompt/completion
        if "messages" in parsed:
            return parsed
        # Normalize keys
        prompt_key = next((k for k in ("prompt", "input", "question") if k in parsed), None)
        completion_key = next((k for k in ("completion", "output", "answer") if k in parsed), None)
        if prompt_key and completion_key:
            return {"prompt": parsed[prompt_key], "completion": parsed[completion_key]}
        return None


# --------------------------------------------------------------------------- #
# Convenience: full pipeline
# --------------------------------------------------------------------------- #

def goal_to_dataset(
    goal_text: str,
    backend_config: BackendConfig,
    n_samples: Optional[int] = None,
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> tuple:
    """
    End-to-end: natural-language goal → validated dataset.
    Returns (GoalSpec, List[example]).
    """
    engine = IntentEngine(backend_config)
    spec = engine.parse_goal(goal_text)
    n = n_samples or spec.suggested_samples
    examples = engine.generate_dataset(spec, n, progress=progress)
    return spec, examples
