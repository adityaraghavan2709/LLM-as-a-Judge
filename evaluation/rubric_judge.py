import base64
import json
import time
import io
import requests
from PIL import Image

from .schema import RubricScore, RubricEvaluation

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
JUDGE_MODEL = "google/gemini-2.5-flash-lite"

VIDEO_AWARE_DIMENSIONS = [
    "Domain Accuracy",
    "Visual Accuracy",
    "Completeness",
    "Temporal Granularity",
    "Schema Compliance",
    "Searchable Text Quality",
]

TEXT_ONLY_DIMENSIONS = [
    "Schema Compliance",
    "Searchable Text Quality",
    "Internal Consistency",
    "Domain Plausibility",
]

VIDEO_AWARE_PROMPT = """You are an expert video analysis evaluator. You will be shown video frames and a model's JSON output describing the video. Score the output on each dimension from 1 (worst) to 5 (best).

**Dimensions:**
1. **Domain Accuracy** (1-5): Is the domain classification (indoor_charades vs outdoor_dashcam) correct? Does the scene_type match?
2. **Visual Accuracy** (1-5): Do the described objects, actions, and visual details match what's actually in the frames?
3. **Completeness** (1-5): Are all major objects, actions, and events captured? Are audio cues reasonable?
4. **Temporal Granularity** (1-5): Are actions described with timestamps? Is temporal ordering plausible?
5. **Schema Compliance** (1-5): Does the output follow the required JSON schema exactly (domain, modalities.audio, modalities.visual, searchable_text)?
6. **Searchable Text Quality** (1-5): Is the searchable_text field comprehensive, descriptive, and useful for embedding-based retrieval?

**Model Output:**
```json
{model_output}
```

Respond with ONLY valid JSON:
{{
  "scores": [
    {{"dimension": "Domain Accuracy", "score": <1-5>, "reasoning": "..."}},
    {{"dimension": "Visual Accuracy", "score": <1-5>, "reasoning": "..."}},
    {{"dimension": "Completeness", "score": <1-5>, "reasoning": "..."}},
    {{"dimension": "Temporal Granularity", "score": <1-5>, "reasoning": "..."}},
    {{"dimension": "Schema Compliance", "score": <1-5>, "reasoning": "..."}},
    {{"dimension": "Searchable Text Quality", "score": <1-5>, "reasoning": "..."}}
  ]
}}"""

TEXT_ONLY_PROMPT = """You are an expert evaluator of structured video annotations. You will see ONLY a model's JSON output (no video). Score it on text-only dimensions from 1 (worst) to 5 (best).

**Dimensions:**
1. **Schema Compliance** (1-5): Does the output follow the required JSON schema exactly? Required fields: domain, modalities.audio (transcript, audio_cues, summary), modalities.visual (summary, scene_type, objects with name/attributes, actions with timestamp/description), searchable_text.
2. **Searchable Text Quality** (1-5): Is the searchable_text comprehensive, descriptive, and useful for embedding-based retrieval?
3. **Internal Consistency** (1-5): Are the different fields consistent with each other? (e.g., does domain match scene_type, do objects appear in actions, does searchable_text reflect the visual summary?)
4. **Domain Plausibility** (1-5): Given the stated domain, are the described objects, actions, and scene details plausible and specific (not generic)?

**Model Output:**
```json
{model_output}
```

Respond with ONLY valid JSON:
{{
  "scores": [
    {{"dimension": "Schema Compliance", "score": <1-5>, "reasoning": "..."}},
    {{"dimension": "Searchable Text Quality", "score": <1-5>, "reasoning": "..."}},
    {{"dimension": "Internal Consistency", "score": <1-5>, "reasoning": "..."}},
    {{"dimension": "Domain Plausibility", "score": <1-5>, "reasoning": "..."}}
  ]
}}"""


def _encode_frame(frame: Image.Image) -> str:
    buf = io.BytesIO()
    frame.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _call_openrouter(api_key: str, messages: list, max_retries: int = 5) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": JUDGE_MODEL,
        "messages": messages,
        "max_tokens": 2048,
        "temperature": 0.0,
    }
    for attempt in range(max_retries):
        try:
            resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=120)
            if resp.status_code == 429:
                wait = 2 ** attempt
                print(f"Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except (requests.RequestException, KeyError) as e:
            if attempt == max_retries - 1:
                raise
            wait = 2 ** attempt
            print(f"API error ({e}), retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("Max retries exceeded")


def _parse_scores(raw: str) -> list[RubricScore]:
    # Strip markdown fences if present
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
    data = json.loads(text)
    return [
        RubricScore(
            dimension=s["dimension"],
            score=int(s["score"]),
            reasoning=s["reasoning"],
        )
        for s in data["scores"]
    ]


def video_aware_rubric(
    video_frames: list[Image.Image],
    model_output: str,
    model_name: str,
    video_name: str,
    api_key: str,
) -> RubricEvaluation:
    content = []
    # Add frames as images (sample up to 8 to manage token cost)
    step = max(1, len(video_frames) // 8)
    sampled = video_frames[::step][:8]
    for frame in sampled:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{_encode_frame(frame)}"},
        })
    content.append({
        "type": "text",
        "text": VIDEO_AWARE_PROMPT.format(model_output=model_output),
    })
    messages = [{"role": "user", "content": content}]
    raw = _call_openrouter(api_key, messages)
    scores = _parse_scores(raw)
    return RubricEvaluation(
        model_name=model_name,
        video_name=video_name,
        judge_mode="video-aware",
        scores=scores,
        raw_judge_response=raw,
    )


def text_only_rubric(
    model_output: str,
    model_name: str,
    video_name: str,
    api_key: str,
) -> RubricEvaluation:
    messages = [
        {
            "role": "user",
            "content": TEXT_ONLY_PROMPT.format(model_output=model_output),
        }
    ]
    raw = _call_openrouter(api_key, messages)
    scores = _parse_scores(raw)
    return RubricEvaluation(
        model_name=model_name,
        video_name=video_name,
        judge_mode="text-only",
        scores=scores,
        raw_judge_response=raw,
    )
