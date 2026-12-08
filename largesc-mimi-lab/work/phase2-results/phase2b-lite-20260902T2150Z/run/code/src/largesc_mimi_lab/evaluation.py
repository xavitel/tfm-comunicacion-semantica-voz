from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any


def campaign_conditions() -> list[dict[str, Any]]:
    """Return the frozen pilot matrix: clean, IID and burst channels."""
    rows: list[dict[str, Any]] = [{"id": "clean", "model": "iid", "loss_rate": 0.0, "seed": 13}]
    for loss_rate in (0.05, 0.10, 0.20):
        for seed in (13, 42, 97):
            rows.append({"id": f"iid-{int(loss_rate * 100):02d}-{seed}", "model": "iid", "loss_rate": loss_rate, "seed": seed})
    for burst in (2.0, 4.0):
        for seed in (13, 42, 97):
            rows.append({"id": f"ge-10-b{int(burst)}-{seed}", "model": "gilbert_elliott", "loss_rate": 0.10, "mean_burst_packets": burst, "seed": seed})
    return rows


def critical_token_errors(reference: str, hypothesis: str, critical_tokens: list[str]) -> list[str]:
    ref = reference.casefold()
    hyp = hypothesis.casefold()
    return [token for token in critical_tokens if token.casefold() in ref and token.casefold() not in hyp]


def provenance(*, stage: str, model: str | None, input_path: str, loss_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "stage": stage,
        "model": model,
        "input_path": input_path,
        "restored_or_generated": stage in {"mimi_loss_concealed", "reuse_restored"},
        "loss_metadata": loss_metadata,
    }


def tokenise(text: str) -> list[str]:
    return re.findall(r"[\wÀ-ÿ]+(?:['’][\wÀ-ÿ]+)?", text.casefold())
