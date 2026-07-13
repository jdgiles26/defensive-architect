"""
Robustness utilities: validation, retry, and fail-safe helpers.

Every layer of the workbench routes through these so that errors are
surfaced clearly, bad data is never silently kept, and transient failures
get retried with backoff.
"""

from __future__ import annotations

import json
import time
import hashlib
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

T = TypeVar("T")


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

@dataclass
class ValidationResult:
    valid: bool
    errors: List[str]
    warnings: List[str]

    def merge(self, other: "ValidationResult") -> "ValidationResult":
        return ValidationResult(
            valid=self.valid and other.valid,
            errors=self.errors + other.errors,
            warnings=self.warnings + other.warnings,
        )


def validate_example(example: Dict[str, Any], goal_type: str) -> ValidationResult:
    """
    Validate a single training example against the expected shape for its goal.

    Accepted shapes (any of these is fine):
      - {"messages": [{"role","content"}, ...]}
      - {"prompt": str, "completion": str}
      - {"input": str, "output": str}
      - {"question": str, "answer": str}
    """
    errors: List[str] = []
    warnings: List[str] = []

    if not isinstance(example, dict):
        return ValidationResult(False, [f"Not a dict: {type(example)}"], [])

    # messages format
    if "messages" in example:
        msgs = example["messages"]
        if not isinstance(msgs, list) or len(msgs) < 2:
            errors.append("messages must be a list with >=2 entries")
            return ValidationResult(False, errors, warnings)
        roles = [m.get("role") for m in msgs if isinstance(m, dict)]
        if "user" not in roles or "assistant" not in roles:
            errors.append("messages must include at least one user and one assistant")
        for m in msgs:
            if not isinstance(m, dict):
                errors.append(f"message not a dict: {m}")
                continue
            if "role" not in m or "content" not in m:
                errors.append(f"message missing role/content: {m}")
            elif not isinstance(m["content"], str) or len(m["content"].strip()) < 1:
                errors.append(f"empty content in message: {m.get('role')}")
        return ValidationResult(not errors, errors, warnings)

    # prompt/completion (or input/output, question/answer)
    prompt_key = next((k for k in ("prompt", "input", "question") if k in example), None)
    completion_key = next((k for k in ("completion", "output", "answer") if k in example), None)
    if not prompt_key or not completion_key:
        errors.append(
            f"Example missing required keys. Need one of: messages, "
            f"prompt+completion, input+output, question+answer. Got: {list(example.keys())}"
        )
        return ValidationResult(False, errors, warnings)

    p = example.get(prompt_key, "")
    c = example.get(completion_key, "")
    if not isinstance(p, str) or not isinstance(c, str):
        errors.append(f"{prompt_key}/{completion_key} must be strings")
        return ValidationResult(False, errors, warnings)
    if len(p.strip()) < 3:
        warnings.append(f"{prompt_key} very short ({len(p)} chars)")
    if len(c.strip()) < 3:
        warnings.append(f"{completion_key} very short ({len(c)} chars)")

    # length sanity
    if len(c) > 32000:
        warnings.append(f"{completion_key} very long ({len(c)} chars) — may truncate")

    return ValidationResult(not errors, errors, warnings)


def validate_dataset(examples: List[Dict[str, Any]], goal_type: str) -> ValidationResult:
    """Validate a whole dataset, aggregating per-example results."""
    all_errors: List[str] = []
    all_warnings: List[str] = []
    valid_count = 0
    for i, ex in enumerate(examples):
        r = validate_example(ex, goal_type)
        if r.valid:
            valid_count += 1
        else:
            for e in r.errors:
                all_errors.append(f"[row {i}] {e}")
        all_warnings.extend(f"[row {i}] {w}" for w in r.warnings)

    if valid_count < len(examples) * 0.8 and len(examples) > 10:
        all_warnings.append(
            f"Only {valid_count}/{len(examples)} examples valid "
            f"({100*valid_count/len(examples):.0f}%) — quality may be poor"
        )

    overall = ValidationResult(valid_count > 0, all_errors, all_warnings)
    overall.valid_count = valid_count  # type: ignore[attr-defined]
    overall.total = len(examples)      # type: ignore[attr-defined]
    return overall


# --------------------------------------------------------------------------- #
# JSON parsing with repair attempts
# --------------------------------------------------------------------------- #

def parse_json_lenient(text: str) -> Tuple[Optional[Any], Optional[str]]:
    """
    Try hard to extract JSON from model output. Returns (parsed, error).

    Handles: surrounding prose, ```json fences, trailing commas, partial output.
    """
    if not text or not text.strip():
        return None, "empty text"

    text = text.strip()

    # Strip markdown fences
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    # Direct parse
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        pass

    # Find the first { or [ and last } or ]
    first_obj = text.find("{")
    first_arr = text.find("[")
    starts = [x for x in (first_obj, first_arr) if x != -1]
    if not starts:
        return None, "no JSON delimiter found"
    start = min(starts)

    last_obj = text.rfind("}")
    last_arr = text.rfind("]")
    ends = [x for x in (last_obj, last_arr) if x != -1]
    if not ends:
        return None, "no closing delimiter found"
    end = max(ends) + 1

    snippet = text[start:end]
    try:
        return json.loads(snippet), None
    except json.JSONDecodeError as e:
        pass

    # Try removing trailing commas
    repaired = snippet.replace(",}", "}").replace(",]", "]")
    try:
        return json.loads(repaired), None
    except json.JSONDecodeError as e:
        return None, f"could not parse JSON: {e}"


# --------------------------------------------------------------------------- #
# Retry with exponential backoff
# --------------------------------------------------------------------------- #

def retry_with_backoff(
    fn: Callable[..., T],
    args: tuple = (),
    kwargs: Optional[Dict] = None,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    exceptions: Tuple = (Exception,),
    on_retry: Optional[Callable[[int, Exception], None]] = None,
) -> T:
    """
    Call fn with retries + exponential backoff. Re-raises the last error
    if all attempts fail.
    """
    kwargs = kwargs or {}
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(*args, **kwargs)
        except exceptions as e:
            last_exc = e
            if attempt < max_attempts:
                if on_retry:
                    on_retry(attempt, e)
                time.sleep(base_delay * (2 ** (attempt - 1)))
            else:
                raise
    assert last_exc is not None
    raise last_exc  # unreachable


# --------------------------------------------------------------------------- #
# Deduplication
# --------------------------------------------------------------------------- #

def dedup_examples(examples: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """
    Remove near-duplicate examples by hashing their normalized text content.
    Returns (deduped, removed_count).
    """
    seen: set = set()
    deduped: List[Dict[str, Any]] = []
    for ex in examples:
        # Hash on a normalized concatenation of all string values
        text = json.dumps(ex, sort_keys=True, ensure_ascii=False).lower()
        # Normalize whitespace for the hash so trivial spacing doesn't dedup
        normalized = " ".join(text.split())
        h = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            deduped.append(ex)
    return deduped, len(examples) - len(deduped)


# --------------------------------------------------------------------------- #
# Dataset I/O (fail-safe)
# --------------------------------------------------------------------------- #

def load_dataset_file(path: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Load a dataset from .jsonl or .json. Returns (examples, errors).
    Never raises — bad files return ([], [error_message]).
    """
    p = Path(path)
    if not p.exists():
        return [], [f"File not found: {path}"]
    if p.stat().st_size == 0:
        return [], [f"File is empty: {path}"]

    errors: List[str] = []
    examples: List[Dict[str, Any]] = []

    try:
        text = p.read_text(encoding="utf-8")
    except Exception as e:
        return [], [f"Could not read {path}: {e}"]

    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        for i, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    examples.append(obj)
                elif isinstance(obj, list):
                    examples.extend(x for x in obj if isinstance(x, dict))
            except json.JSONDecodeError as e:
                errors.append(f"line {i}: {e}")
    elif suffix == ".json":
        try:
            data = json.loads(text)
            if isinstance(data, list):
                examples = [x for x in data if isinstance(x, dict)]
            elif isinstance(data, dict):
                if "examples" in data and isinstance(data["examples"], list):
                    examples = data["examples"]
                elif "data" in data and isinstance(data["data"], list):
                    examples = data["data"]
                else:
                    examples = [data]
            else:
                errors.append("JSON root is not a list or object")
        except json.JSONDecodeError as e:
            errors.append(str(e))
    else:
        errors.append(f"Unsupported file type: {suffix} (use .jsonl or .json)")

    return examples, errors


def save_jsonl(examples: List[Dict[str, Any]], path: str) -> int:
    """Save examples to JSONL. Returns count written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    return len(examples)


# --------------------------------------------------------------------------- #
# Normalization to SFT messages format
# --------------------------------------------------------------------------- #

def to_messages(example: Dict[str, Any], system_prompt: str = "") -> List[Dict[str, str]]:
    """
    Normalize any accepted shape into [{"role","content"}, ...] with an
    optional leading system message.
    """
    msgs: List[Dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})

    if "messages" in example and isinstance(example["messages"], list):
        body = example["messages"]
        # If example already includes a system message, don't duplicate it
        if system_prompt and body and isinstance(body[0], dict) and body[0].get("role") == "system":
            body = body[1:]
        msgs.extend(body)
        return msgs

    prompt_key = next((k for k in ("prompt", "input", "question") if k in example), None)
    completion_key = next((k for k in ("completion", "output", "answer") if k in example), None)
    if prompt_key and completion_key:
        msgs.append({"role": "user", "content": str(example[prompt_key])})
        msgs.append({"role": "assistant", "content": str(example[completion_key])})

    return msgs


def normalize_dataset(
    examples: List[Dict[str, Any]],
    system_prompt: str = "",
) -> List[Dict[str, Any]]:
    """Normalize a list of examples into {"messages": [...]} form."""
    out = []
    for ex in examples:
        msgs = to_messages(ex, system_prompt)
        if len(msgs) >= 2:
            out.append({"messages": msgs})
    return out
