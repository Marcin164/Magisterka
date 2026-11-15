"""
Wspólne definicje konfiguracji LLM (model + szablon promptu) dla skryptów ewaluacyjnych.

Każda konfiguracja buduje prompt DOKŁADNIE tak jak oryginalny skrypt eksperymentu
(funkcje i stałe są importowane z oryginałów, nie kopiowane), a iter_configs()
wczytuje modele leniwie — OPT-125M raz dla zero-shot i few-shot, potem OPT-350M.

Użycie:
    for cfg, model, tokenizer in iter_configs():
        prompt = cfg.build_prompt(events)   # events = EventSequence.split()
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_fewshot_opt125m as fs125  # noqa: E402
import llm_zeroshot_opt125m as zs125  # noqa: E402
import llm_zeroshot_opt350m as zs350  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "data" / "results"


@dataclass
class LLMConfig:
    name: str
    slug: str
    module: object
    build_prompt: Callable[[list[str]], str]
    test_predictions_path: Path


def _zero_shot_builder(module, tokenizer, template_map) -> Callable[[list[str]], str]:
    budget = (module.MAX_PROMPT_TOKENS
              - len(tokenizer(module.PROMPT_PREFIX, add_special_tokens=True)["input_ids"])
              - len(tokenizer(module.PROMPT_SUFFIX, add_special_tokens=False)["input_ids"]))

    def build(events: list[str]) -> str:
        seq_text, _ = module.build_sequence_text(events, template_map, tokenizer, budget)
        return module.PROMPT_PREFIX + seq_text + module.PROMPT_SUFFIX

    return build


def _few_shot_builder(tokenizer, template_map) -> Callable[[list[str]], str]:
    demos = fs125.select_demonstrations(fs125.load_train_data(), fs125.RANDOM_STATE)
    prefix = fs125.build_fewshot_prefix(demos, fs125.load_event_templates(), tokenizer)
    budget = (fs125.MAX_PROMPT_TOKENS_FEWSHOT
              - len(tokenizer(prefix, add_special_tokens=True)["input_ids"])
              - len(tokenizer(fs125.QUESTION_SUFFIX, add_special_tokens=False)["input_ids"]))

    def build(events: list[str]) -> str:
        seq_text, _ = fs125.build_sequence_text(events, template_map, tokenizer, budget)
        return prefix + seq_text + fs125.QUESTION_SUFFIX

    build.demo_block_ids = {d["BlockId"] for d in demos}
    return build


def iter_configs() -> Iterator[tuple[LLMConfig, object, object]]:
    template_map = zs125.load_event_templates()

    model, tokenizer = zs125.load_model_and_tokenizer()
    yield (LLMConfig("OPT-125M-zeroshot", "zeroshot_opt125m", zs125,
                     _zero_shot_builder(zs125, tokenizer, template_map),
                     RESULTS_DIR / "llm_zeroshot_opt125m_predictions.csv"), model, tokenizer)
    yield (LLMConfig("OPT-125M-fewshot-k4", "fewshot_opt125m", fs125,
                     _few_shot_builder(tokenizer, template_map),
                     RESULTS_DIR / "llm_fewshot_opt125m_predictions.csv"), model, tokenizer)
    del model

    model, tokenizer = zs350.load_model_and_tokenizer()
    yield (LLMConfig("OPT-350M-zeroshot", "zeroshot_opt350m", zs350,
                     _zero_shot_builder(zs350, tokenizer, template_map),
                     RESULTS_DIR / "llm_zeroshot_opt350m_predictions.csv"), model, tokenizer)
