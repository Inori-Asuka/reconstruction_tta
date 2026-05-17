"""Step-wise safe update utilities for adapter-only TTA."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class SafeUpdateDecision:
    accepted: bool
    reason: str


class SafeUpdateController:
    """Accept or roll back candidate PEFT updates using held-out proxy metrics."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.accept_count = 0
        self.rollback_count = 0
        self.best_score: float | None = None
        self.best_state: dict[str, torch.Tensor] | None = None

    def snapshot(self, wrapper, optimizer=None) -> dict[str, Any]:
        snap: dict[str, Any] = {"peft_state": wrapper.export_peft_state()}
        if optimizer is not None:
            snap["optimizer_state"] = copy.deepcopy(optimizer.state_dict())
        return snap

    def restore(self, wrapper, optimizer, snapshot: dict[str, Any]) -> None:
        wrapper.load_peft_state(snapshot["peft_state"])
        if optimizer is not None and "optimizer_state" in snapshot:
            optimizer.load_state_dict(snapshot["optimizer_state"])

    def should_accept(self, before: dict[str, float], after: dict[str, float]) -> SafeUpdateDecision:
        before_score = float(before.get("score", math.inf))
        after_score = float(after.get("score", math.inf))

        if self.cfg.rollback_on_nan and (math.isnan(before_score) or math.isnan(after_score)):
            return SafeUpdateDecision(False, "nan_score")
        if self.cfg.rollback_on_inf and (math.isinf(before_score) or math.isinf(after_score)):
            return SafeUpdateDecision(False, "inf_score")

        track_delta = _metric_delta(before, after, "loss_track_reprojection_reproj_error")
        if (
            track_delta is not None
            and track_delta > float(self.cfg.max_track_residual_increase)
        ):
            return SafeUpdateDecision(False, "track_residual_increase")

        match_delta = _metric_delta(before, after, "loss_match_reprojection_reproj_error")
        if (
            match_delta is not None
            and match_delta > float(self.cfg.max_match_residual_increase)
        ):
            return SafeUpdateDecision(False, "match_residual_increase")

        required = before_score - float(self.cfg.min_improvement)
        if after_score <= required:
            return SafeUpdateDecision(True, "heldout_improved")
        return SafeUpdateDecision(False, "heldout_not_improved")

    def observe(self, decision: SafeUpdateDecision, after: dict[str, float], wrapper) -> None:
        if decision.accepted:
            self.accept_count += 1
            score = float(after.get("score", math.inf))
            if self.cfg.keep_best_state and (self.best_score is None or score < self.best_score):
                self.best_score = score
                self.best_state = wrapper.export_peft_state()
        else:
            self.rollback_count += 1

    def log_metrics(self) -> dict[str, float]:
        total = self.accept_count + self.rollback_count
        return {
            "safe_accept_count": float(self.accept_count),
            "safe_rollback_count": float(self.rollback_count),
            "safe_accept_ratio": float(self.accept_count) / max(total, 1),
            "safe_rollback_ratio": float(self.rollback_count) / max(total, 1),
        }


def _metric_delta(before: dict[str, float], after: dict[str, float], key: str) -> float | None:
    if key not in before or key not in after:
        return None
    lhs = float(before[key])
    rhs = float(after[key])
    if not math.isfinite(lhs) or not math.isfinite(rhs):
        return None
    return rhs - lhs
