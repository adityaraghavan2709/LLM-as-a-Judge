from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RubricScore:
    dimension: str
    score: int  # 1-5
    reasoning: str


@dataclass
class RubricEvaluation:
    model_name: str
    video_name: str
    judge_mode: str  # "video-aware" or "text-only"
    scores: list[RubricScore] = field(default_factory=list)
    raw_judge_response: str = ""

    def average_score(self) -> float:
        if not self.scores:
            return 0.0
        return sum(s.score for s in self.scores) / len(self.scores)

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "video_name": self.video_name,
            "judge_mode": self.judge_mode,
            "scores": [
                {"dimension": s.dimension, "score": s.score, "reasoning": s.reasoning}
                for s in self.scores
            ],
            "average_score": self.average_score(),
            "raw_judge_response": self.raw_judge_response,
        }


@dataclass
class PairwiseResult:
    model_a: str
    model_b: str
    video_name: str
    winner: str  # "A", "B", or "tie"
    reasoning: str
    confidence: float  # 0.0-1.0
    judge_mode: str  # "video-aware" or "text-only"
    presentation_order: list[str] = field(default_factory=list)  # actual order shown to judge
    raw_judge_response: str = ""

    def to_dict(self) -> dict:
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "video_name": self.video_name,
            "winner": self.winner,
            "winning_model": self._winning_model(),
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "judge_mode": self.judge_mode,
            "presentation_order": self.presentation_order,
            "raw_judge_response": self.raw_judge_response,
        }

    def _winning_model(self) -> str:
        if self.winner == "tie":
            return "tie"
        # Map A/B back to actual model names using presentation order
        idx = 0 if self.winner == "A" else 1
        return self.presentation_order[idx] if self.presentation_order else self.winner


@dataclass
class BenchmarkSummary:
    rubric_scores: dict[str, dict[str, float]] = field(default_factory=dict)  # model -> dimension -> avg
    pairwise_wins: dict[str, dict[str, int]] = field(default_factory=dict)  # model -> opponent -> wins
    pairwise_total: dict[str, dict[str, int]] = field(default_factory=dict)
