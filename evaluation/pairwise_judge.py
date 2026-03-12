import base64
import io
import json
import random
import re
import time

import requests
from PIL import Image

from .schema import PairwiseResult
from .rubric_judge import _encode_frame, _call_openrouter, JUDGE_MODEL

PAIRWISE_PROMPT = """You are an expert evaluator comparing two video analysis outputs. {context_note}

**Output A:**
```json
{output_a}
```

**Output B:**
```json
{output_b}
```

Compare A and B holistically on: accuracy, completeness, temporal detail, schema compliance, and searchable text quality.

Respond with ONLY valid JSON:
{{
  "winner": "A" | "B" | "tie",
  "reasoning": "Detailed explanation of why one is better or why they tie",
  "confidence": <0.0-1.0>
}}"""


def _strip_model_identifiers(output: str) -> str:
    """Remove obvious model name references from output text."""
    cleaned = output
    model_patterns = [
        r"InternVL\S*", r"LLaVA\S*", r"Qwen\S*", r"Nemotron\S*", r"GPT-?4\S*",
        r"Gemini\S*", r"Claude\S*", r"Phi\S*",
    ]
    for pat in model_patterns:
        cleaned = re.sub(pat, "[MODEL]", cleaned, flags=re.IGNORECASE)
    return cleaned


def pairwise_compare(
    output_a: str,
    output_b: str,
    model_a: str,
    model_b: str,
    video_name: str,
    api_key: str,
    video_frames: list[Image.Image] | None = None,
    rng: random.Random | None = None,
) -> PairwiseResult:
    if rng is None:
        rng = random.Random()

    # Randomize presentation order
    models = [model_a, model_b]
    outputs = [output_a, output_b]
    if rng.random() < 0.5:
        models = models[::-1]
        outputs = outputs[::-1]

    clean_a = _strip_model_identifiers(outputs[0])
    clean_b = _strip_model_identifiers(outputs[1])

    judge_mode = "video-aware" if video_frames else "text-only"

    if video_frames:
        context_note = "You are also shown frames from the original video to help judge accuracy."
        content = []
        step = max(1, len(video_frames) // 8)
        sampled = video_frames[::step][:8]
        for frame in sampled:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{_encode_frame(frame)}"},
            })
        content.append({
            "type": "text",
            "text": PAIRWISE_PROMPT.format(
                context_note=context_note, output_a=clean_a, output_b=clean_b
            ),
        })
        messages = [{"role": "user", "content": content}]
    else:
        context_note = "You do NOT have access to the original video. Judge based on text quality only."
        messages = [
            {
                "role": "user",
                "content": PAIRWISE_PROMPT.format(
                    context_note=context_note, output_a=clean_a, output_b=clean_b
                ),
            }
        ]

    raw = _call_openrouter(api_key, messages)

    # Parse response
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
    data = json.loads(text)

    return PairwiseResult(
        model_a=model_a,
        model_b=model_b,
        video_name=video_name,
        winner=data["winner"],
        reasoning=data["reasoning"],
        confidence=float(data["confidence"]),
        judge_mode=judge_mode,
        presentation_order=models,
        raw_judge_response=raw,
    )
