"""Autoregressive ReAct baseline (T > 1) and head-to-head T=1 vs T>1 benchmarking."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import json
import re
import time
from typing import Sequence

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.core.model import DecisionModel
from src.core.prompts import format_decision_prompt, format_option_label


@dataclass(frozen=True)
class ReActParseResult:
    """Result of parsing a free-form ReAct model generation."""

    status: str  # "valid" | "syntax_error" | "hallucinated_action"
    predicted_class_id: int | None
    extracted_action: str | None
    raw_text: str

    @property
    def is_valid(self) -> bool:
        return self.status == "valid"

    @property
    def is_syntax_error(self) -> bool:
        return self.status == "syntax_error"

    @property
    def is_hallucination(self) -> bool:
        return self.status == "hallucinated_action"


@dataclass(frozen=True)
class InferenceBenchmarkSummary:
    """Aggregated performance, latency, VRAM, and validity metrics for T=1 or ReAct (T>1)."""

    num_samples: int
    accuracy: float
    syntax_error_rate: float
    hallucination_rate: float
    invalid_total_rate: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    mean_generated_tokens: float
    peak_vram_mb: float


# Backward-compatible aliases
ReActBenchmarkSummary = InferenceBenchmarkSummary
DecisionT1BenchmarkSummary = InferenceBenchmarkSummary


def _normalize_intent_name(name: str) -> str:
    """Normalize an intent/tool identifier for catalog matching."""
    cleaned = name.strip().lower().replace("-", "_").replace(" ", "_")
    return re.sub(r"_+", "_", cleaned)


def format_react_prompt(query: str, option_names: Sequence[str], humanize_labels: bool = False) -> str:
    """Format an autoregressive ReAct prompt asking for a JSON action selection."""
    catalog = ", ".join(format_option_label(opt, humanize=humanize_labels) for opt in option_names)
    return (
        "You are an autonomous banking agent following the ReAct paradigm.\n"
        f"Available actions ({len(option_names)} total): [{catalog}]\n\n"
        "Respond strictly with a single JSON object containing your brief reasoning and "
        'the exact action name from the catalog: {"thought": "...", "action": "<action_name>"}\n'
        f"User Query: {query.strip()}\n"
        "Response:\n"
    )


def parse_react_output(raw_text: str, option_names: Sequence[str]) -> ReActParseResult:
    """Parse free-form ReAct text and detect JSON syntax failures or hallucinated tools."""
    norm_to_class_id = {_normalize_intent_name(opt): cid for cid, opt in enumerate(option_names)}

    match = re.search(r"\{.*?\}", raw_text, flags=re.DOTALL)
    if match is None:
        return ReActParseResult(
            status="syntax_error",
            predicted_class_id=None,
            extracted_action=None,
            raw_text=raw_text,
        )

    candidate = match.group(0)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        return ReActParseResult(
            status="syntax_error",
            predicted_class_id=None,
            extracted_action=None,
            raw_text=raw_text,
        )

    if not isinstance(payload, dict) or "action" not in payload:
        return ReActParseResult(
            status="syntax_error",
            predicted_class_id=None,
            extracted_action=None,
            raw_text=raw_text,
        )

    action_val = payload["action"]
    if not isinstance(action_val, str) or not action_val.strip():
        return ReActParseResult(
            status="syntax_error",
            predicted_class_id=None,
            extracted_action=None,
            raw_text=raw_text,
        )

    norm_action = _normalize_intent_name(action_val)
    if norm_action not in norm_to_class_id:
        return ReActParseResult(
            status="hallucinated_action",
            predicted_class_id=None,
            extracted_action=action_val,
            raw_text=raw_text,
        )

    return ReActParseResult(
        status="valid",
        predicted_class_id=norm_to_class_id[norm_action],
        extracted_action=action_val,
        raw_text=raw_text,
    )


def summarize_react_generations(
    raw_outputs: Sequence[str],
    class_ids: Sequence[int],
    option_names: Sequence[str],
    latencies_ms: Sequence[float],
    generated_token_counts: Sequence[int],
    peak_vram_mb: float = 0.0,
) -> InferenceBenchmarkSummary:
    """Compute accuracy, syntax error rate, hallucination rate, and latency percentiles."""
    num_samples = len(raw_outputs)
    if num_samples == 0:
        raise ValueError("raw_outputs cannot be empty")
    if len(class_ids) != num_samples or len(latencies_ms) != num_samples or len(generated_token_counts) != num_samples:
        raise ValueError("All input sequences to summarize_react_generations must have equal length")

    correct = 0
    syntax_errors = 0
    hallucinations = 0

    for text, class_id in zip(raw_outputs, class_ids):
        parsed = parse_react_output(text, option_names)
        if parsed.is_syntax_error:
            syntax_errors += 1
        elif parsed.is_hallucination:
            hallucinations += 1
        elif parsed.predicted_class_id == int(class_id):
            correct += 1

    lat_tensor = torch.tensor(list(latencies_ms), dtype=torch.float32)
    tok_tensor = torch.tensor(list(generated_token_counts), dtype=torch.float32)

    return InferenceBenchmarkSummary(
        num_samples=num_samples,
        accuracy=correct / num_samples,
        syntax_error_rate=syntax_errors / num_samples,
        hallucination_rate=hallucinations / num_samples,
        invalid_total_rate=(syntax_errors + hallucinations) / num_samples,
        mean_latency_ms=float(lat_tensor.mean().item()),
        p50_latency_ms=float(torch.quantile(lat_tensor, 0.50).item()),
        p95_latency_ms=float(torch.quantile(lat_tensor, 0.95).item()),
        mean_generated_tokens=float(tok_tensor.mean().item()),
        peak_vram_mb=float(peak_vram_mb),
    )


def benchmark_decision_model_t1(
    decision_model: DecisionModel,
    tokenizer: PreTrainedTokenizerBase,
    queries: Sequence[str],
    class_ids: Sequence[int],
    option_texts: Sequence[str],
    device: torch.device,
    warmup_steps: int = 2,
) -> InferenceBenchmarkSummary:
    """Measure live single-pass (T = 1) Time-to-Action latency, VRAM, and accuracy."""
    if len(queries) == 0 or len(queries) != len(class_ids):
        raise ValueError("queries and class_ids must be non-empty and of equal length")

    decision_model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    latencies_ms: list[float] = []
    correct = 0

    with torch.no_grad():
        for w_idx in range(min(warmup_steps, len(queries))):
            ex = format_decision_prompt(queries[w_idx], option_texts, shuffle_options=False)
            enc = tokenizer(ex.prompt, return_tensors="pt").to(device)
            _ = decision_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])

        for query, class_id in zip(queries, class_ids):
            ex = format_decision_prompt(query, option_texts, shuffle_options=False)
            enc = tokenizer(ex.prompt, return_tensors="pt").to(device)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            out = decision_model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
            )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            predicted_class_id = int(out.logits[0].argmax(dim=-1).item())
            if predicted_class_id == int(class_id):
                correct += 1
            latencies_ms.append(elapsed_ms)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    lat_tensor = torch.tensor(latencies_ms, dtype=torch.float32)
    num_samples = len(queries)

    return InferenceBenchmarkSummary(
        num_samples=num_samples,
        accuracy=correct / num_samples,
        syntax_error_rate=0.0,
        hallucination_rate=0.0,
        invalid_total_rate=0.0,
        mean_latency_ms=float(lat_tensor.mean().item()),
        p50_latency_ms=float(torch.quantile(lat_tensor, 0.50).item()),
        p95_latency_ms=float(torch.quantile(lat_tensor, 0.95).item()),
        mean_generated_tokens=1.0,
        peak_vram_mb=float(peak_vram_mb),
    )


def run_react_baseline(
    base_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    queries: Sequence[str],
    class_ids: Sequence[int],
    option_names: Sequence[str],
    device: torch.device,
    max_new_tokens: int = 48,
    warmup_steps: int = 2,
) -> InferenceBenchmarkSummary:
    """Run autoregressive ReAct decoding (T > 1) and record latency, VRAM, and errors."""
    base_model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    raw_outputs: list[str] = []
    latencies_ms: list[float] = []
    token_counts: list[int] = []

    # If base_model is wrapped in PeftModel, disable LoRA T=1 adapters during ReAct
    # generation so the pure instruct model is evaluated without loading a 2nd model.
    adapter_ctx = (
        base_model.disable_adapter()
        if hasattr(base_model, "disable_adapter")
        else nullcontext()
    )

    with torch.no_grad(), adapter_ctx:
        for w_idx in range(min(warmup_steps, len(queries))):
            prompt = format_react_prompt(queries[w_idx], option_names)
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            _ = base_model.generate(
                **enc,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        for query in queries:
            prompt = format_react_prompt(query, option_names)
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            prompt_len = enc["input_ids"].size(1)

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            gen_ids = base_model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            new_tokens = gen_ids[0, prompt_len:]
            decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)

            raw_outputs.append(decoded)
            latencies_ms.append(elapsed_ms)
            token_counts.append(int(new_tokens.numel()))

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    return summarize_react_generations(
        raw_outputs=raw_outputs,
        class_ids=class_ids,
        option_names=option_names,
        latencies_ms=latencies_ms,
        generated_token_counts=token_counts,
        peak_vram_mb=peak_vram_mb,
    )
