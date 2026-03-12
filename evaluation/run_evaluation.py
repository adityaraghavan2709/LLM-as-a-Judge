#!/usr/bin/env python3
"""Orchestration CLI for VLM benchmark evaluation."""

import argparse
import csv
import json
import os
import random
import sys
from itertools import combinations
from pathlib import Path

from PIL import Image

try:
    import cv2
    import numpy as np
    HAS_VIDEO_DEPS = True
except ImportError:
    HAS_VIDEO_DEPS = False

# Add parent dir to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.schema import BenchmarkSummary, RubricEvaluation, PairwiseResult
from evaluation.rubric_judge import video_aware_rubric, text_only_rubric
from evaluation.pairwise_judge import pairwise_compare


def load_video_frames(video_path: str, num_segments: int = 16) -> list[Image.Image]:
    if not HAS_VIDEO_DEPS:
        raise RuntimeError("OpenCV is required for video-aware evaluation. Install it first.")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.linspace(0, total_frames - 1, num_segments, dtype=int).tolist()
    frames = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        success, frame = cap.read()
        if success:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
    cap.release()
    return frames


def discover_models_and_videos(results_dir: str) -> tuple[list[str], dict[str, dict[str, str]]]:
    """Returns (model_names, {model: {video_name: json_path}})."""
    models = {}
    for model_name in sorted(os.listdir(results_dir)):
        model_dir = os.path.join(results_dir, model_name)
        if not os.path.isdir(model_dir):
            continue
        videos = {}
        for f in sorted(os.listdir(model_dir)):
            if f.endswith(".json"):
                video_name = f.removesuffix(".json")
                videos[video_name] = os.path.join(model_dir, f)
        if videos:
            models[model_name] = videos
    model_names = sorted(models.keys())
    return model_names, models


def load_model_output(json_path: str) -> str:
    """Load and return the inference_output field as a string."""
    with open(json_path) as f:
        data = json.load(f)
    output = data.get("inference_output", "")
    if isinstance(output, dict):
        return json.dumps(output, indent=2)
    return str(output)


def load_json_valid(json_path: str) -> bool | None:
    """Load the json_valid field from an inference output. Returns None if not present."""
    with open(json_path) as f:
        data = json.load(f)
    return data.get("json_valid")


def load_schema_valid(json_path: str) -> bool | None:
    """Load the schema_valid field from an inference output. Returns None if not present."""
    with open(json_path) as f:
        data = json.load(f)
    return data.get("schema_valid")


def generate_json_adherence_csv(
    model_names: list[str],
    models: dict[str, dict[str, str]],
    output_path: str,
):
    """Generate CSV summarizing JSON and schema adherence rates per model."""
    rows = []
    for model_name in model_names:
        total = 0
        json_valid_count = 0
        schema_valid_count = 0
        json_missing = 0
        schema_missing = 0

        for video_name, json_path in models[model_name].items():
            total += 1
            jv = load_json_valid(json_path)
            sv = load_schema_valid(json_path)

            if jv is None:
                json_missing += 1
            elif jv:
                json_valid_count += 1

            if sv is None:
                schema_missing += 1
            elif sv:
                schema_valid_count += 1

        json_rate = f"{json_valid_count / total:.2%}" if total else "-"
        schema_rate = f"{schema_valid_count / total:.2%}" if total else "-"

        rows.append({
            "model": model_name,
            "total_videos": total,
            "json_valid": json_valid_count,
            "json_invalid": total - json_valid_count - json_missing,
            "json_missing": json_missing,
            "json_adherence_rate": json_rate,
            "schema_valid": schema_valid_count,
            "schema_invalid": total - schema_valid_count - schema_missing,
            "schema_missing": schema_missing,
            "schema_adherence_rate": schema_rate,
        })

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model", "total_videos",
            "json_valid", "json_invalid", "json_missing", "json_adherence_rate",
            "schema_valid", "schema_invalid", "schema_missing", "schema_adherence_rate"
        ])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Validation adherence summary saved to {output_path}")
    # Also print to stdout for visibility
    for r in rows:
        print(f"  {r['model']}:")
        print(f"    JSON valid: {r['json_adherence_rate']} ({r['json_valid']}/{r['total_videos']})")
        print(f"    Schema valid: {r['schema_adherence_rate']} ({r['schema_valid']}/{r['total_videos']})")


def run_rubric_evaluation(
    model_names: list[str],
    models: dict[str, dict[str, str]],
    videos_dir: str,
    video_aware_videos: set[str],
    all_videos: set[str],
    api_key: str,
    output_dir: str,
):
    rubric_dir = os.path.join(output_dir, "rubric")
    os.makedirs(rubric_dir, exist_ok=True)

    results = []
    total = sum(len(models[m]) for m in model_names)
    done = 0

    for model_name in model_names:
        for video_name, json_path in models[model_name].items():
            done += 1
            output_text = load_model_output(json_path)

            # Video-aware evaluation for subset
            if video_name in video_aware_videos:
                video_path = _find_video(videos_dir, video_name)
                if video_path:
                    print(f"[{done}/{total}] Video-aware rubric: {model_name} / {video_name}")
                    try:
                        frames = load_video_frames(video_path)
                        ev = video_aware_rubric(frames, output_text, model_name, video_name, api_key)
                        _save_result(rubric_dir, f"{video_name}_{model_name}_video_aware.json", ev.to_dict())
                        results.append(ev)
                    except Exception as e:
                        print(f"  ERROR: {e}")

            # Text-only evaluation for all videos
            print(f"[{done}/{total}] Text-only rubric: {model_name} / {video_name}")
            try:
                ev = text_only_rubric(output_text, model_name, video_name, api_key)
                _save_result(rubric_dir, f"{video_name}_{model_name}_text_only.json", ev.to_dict())
                results.append(ev)
            except Exception as e:
                print(f"  ERROR: {e}")

    return results


def run_pairwise_evaluation(
    model_names: list[str],
    models: dict[str, dict[str, str]],
    videos_dir: str,
    video_aware_videos: set[str],
    all_videos: set[str],
    api_key: str,
    output_dir: str,
    seed: int,
):
    pairwise_dir = os.path.join(output_dir, "pairwise")
    os.makedirs(pairwise_dir, exist_ok=True)

    rng = random.Random(seed)
    results = []
    pairs = list(combinations(model_names, 2))

    # Find common videos for each pair
    for model_a, model_b in pairs:
        common = sorted(set(models[model_a].keys()) & set(models[model_b].keys()))
        for video_name in common:
            output_a = load_model_output(models[model_a][video_name])
            output_b = load_model_output(models[model_b][video_name])

            # Video-aware
            if video_name in video_aware_videos:
                video_path = _find_video(videos_dir, video_name)
                if video_path:
                    print(f"Pairwise (video-aware): {model_a} vs {model_b} on {video_name}")
                    try:
                        frames = load_video_frames(video_path)
                        res = pairwise_compare(
                            output_a, output_b, model_a, model_b, video_name, api_key,
                            video_frames=frames, rng=rng,
                        )
                        _save_result(pairwise_dir, f"{video_name}_{model_a}_vs_{model_b}_video_aware.json", res.to_dict())
                        results.append(res)
                    except Exception as e:
                        print(f"  ERROR: {e}")

            # Text-only
            print(f"Pairwise (text-only): {model_a} vs {model_b} on {video_name}")
            try:
                res = pairwise_compare(
                    output_a, output_b, model_a, model_b, video_name, api_key,
                    video_frames=None, rng=rng,
                )
                _save_result(pairwise_dir, f"{video_name}_{model_a}_vs_{model_b}_text_only.json", res.to_dict())
                results.append(res)
            except Exception as e:
                print(f"  ERROR: {e}")

    return results


def _find_video(videos_dir: str, video_name: str) -> str | None:
    for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]:
        path = os.path.join(videos_dir, video_name + ext)
        if os.path.exists(path):
            return path
    # Try without adding extension (video_name might already have it)
    path = os.path.join(videos_dir, video_name)
    if os.path.exists(path):
        return path
    return None


def _save_result(directory: str, filename: str, data: dict):
    path = os.path.join(directory, filename)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def generate_rubric_csv(results: list[RubricEvaluation], output_path: str):
    """Generate CSV: rows=models, cols=dimensions, cells=avg scores."""
    from collections import defaultdict

    # model -> dimension -> list of scores
    agg: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for ev in results:
        for s in ev.scores:
            agg[ev.model_name][s.dimension].append(s.score)

    if not agg:
        return

    all_dims = sorted({d for dims in agg.values() for d in dims})
    models = sorted(agg.keys())

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + all_dims + ["overall_avg"])
        for model in models:
            row = [model]
            all_scores = []
            for dim in all_dims:
                scores = agg[model][dim]
                avg = sum(scores) / len(scores) if scores else 0
                row.append(f"{avg:.2f}")
                all_scores.extend(scores)
            overall = sum(all_scores) / len(all_scores) if all_scores else 0
            row.append(f"{overall:.2f}")
            writer.writerow(row)

    print(f"Rubric summary saved to {output_path}")


def generate_pairwise_csv(results: list[PairwiseResult], model_names: list[str], output_path: str):
    """Generate win-rate matrix CSV."""
    from collections import defaultdict

    wins = defaultdict(lambda: defaultdict(int))
    total = defaultdict(lambda: defaultdict(int))

    for r in results:
        winning_model = r._winning_model()
        total[r.model_a][r.model_b] += 1
        total[r.model_b][r.model_a] += 1
        if winning_model == "tie":
            pass  # no wins counted
        elif winning_model == r.model_a:
            wins[r.model_a][r.model_b] += 1
        elif winning_model == r.model_b:
            wins[r.model_b][r.model_a] += 1

    models = sorted(model_names)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + models + ["total_win_rate"])
        for m in models:
            row = [m]
            total_w, total_g = 0, 0
            for opp in models:
                if m == opp:
                    row.append("-")
                else:
                    w = wins[m][opp]
                    t = total[m][opp]
                    total_w += w
                    total_g += t
                    row.append(f"{w}/{t}" if t else "-")
            rate = f"{total_w / total_g:.2%}" if total_g else "-"
            row.append(rate)
            writer.writerow(row)

    print(f"Pairwise summary saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="VLM Benchmark Evaluation Pipeline")
    parser.add_argument("--results-dir", required=True, help="Directory with model results: results/{model}/{video}.json")
    parser.add_argument("--videos-dir", default="vids", help="Directory with video files")
    parser.add_argument("--mode", choices=["rubric", "pairwise", "both"], default="rubric", help="Evaluation type: rubric, pairwise, or both (default: rubric)")
    parser.add_argument("--video-aware-subset", type=int, default=20, help="Number of videos for video-aware evaluation (default: 20)")
    parser.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY"), help="OpenRouter API key")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--output-dir", default="evaluation/results", help="Output directory for evaluation results")
    args = parser.parse_args()

    if not args.api_key:
        print("ERROR: --api-key or OPENROUTER_API_KEY env var required")
        sys.exit(1)

    model_names, models = discover_models_and_videos(args.results_dir)
    if not model_names:
        print(f"ERROR: No model results found in {args.results_dir}")
        sys.exit(1)

    print(f"Found {len(model_names)} models: {model_names}")

    # Collect all video names across all models
    all_videos = set()
    for m in models.values():
        all_videos.update(m.keys())
    print(f"Found {len(all_videos)} unique videos")

    # Select video-aware subset (seeded)
    rng = random.Random(args.seed)
    sorted_videos = sorted(all_videos)
    subset_size = min(args.video_aware_subset, len(sorted_videos))
    video_aware_videos = set(rng.sample(sorted_videos, subset_size))
    print(f"Video-aware subset: {subset_size} videos")

    os.makedirs(args.output_dir, exist_ok=True)

    # JSON adherence summary (always runs, no API needed)
    print("\n=== JSON Adherence Check ===")
    generate_json_adherence_csv(model_names, models, os.path.join(args.output_dir, "summary_json_adherence.csv"))

    rubric_results = []
    pairwise_results = []

    if args.mode in ("rubric", "both"):
        rubric_results = run_rubric_evaluation(
            model_names, models, args.videos_dir, video_aware_videos, all_videos, args.api_key, args.output_dir,
        )
        generate_rubric_csv(rubric_results, os.path.join(args.output_dir, "summary_rubric.csv"))

    if args.mode in ("pairwise", "both"):
        pairwise_results = run_pairwise_evaluation(
            model_names, models, args.videos_dir, video_aware_videos, all_videos, args.api_key, args.output_dir, args.seed,
        )
        generate_pairwise_csv(pairwise_results, model_names, os.path.join(args.output_dir, "summary_pairwise.csv"))

    print("Evaluation complete!")


if __name__ == "__main__":
    main()
