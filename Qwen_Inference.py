import base64
import json
import re
import time
import os
import io
import argparse
import requests
from PIL import Image
import numpy as np
import cv2

def validate_schema(data):
    """
    Validate JSON against schema. Returns (is_valid, cleaned_data).
    is_valid = True only if all required fields match schema exactly.
    """
    required_fields = {"domain", "modalities", "searchable_text"}
    required_modalities = {"audio", "visual"}
    required_audio = {"transcript", "audio_cues", "summary"}
    required_visual = {"summary", "scene_type", "objects", "actions"}

    try:
        if not isinstance(data, dict):
            return False, data
        if not required_fields.issubset(set(data.keys())):
            return False, data
        if data.get("domain") not in ["indoor_charades", "outdoor_dashcam"]:
            return False, data
        modalities = data.get("modalities", {})
        if not isinstance(modalities, dict) or not required_modalities.issubset(set(modalities.keys())):
            return False, data
        audio = modalities.get("audio", {})
        if not isinstance(audio, dict) or not required_audio.issubset(set(audio.keys())):
            return False, data
        if not isinstance(audio.get("audio_cues"), list):
            return False, data
        visual = modalities.get("visual", {})
        if not isinstance(visual, dict) or not required_visual.issubset(set(visual.keys())):
            return False, data
        if not isinstance(visual.get("objects"), list) or not isinstance(visual.get("actions"), list):
            return False, data
        for action in visual.get("actions", []):
            if isinstance(action, dict):
                timestamp = action.get("timestamp", "")
                if not re.match(r"^\d{2}:\d{2}$", timestamp):
                    return False, data
        return True, data
    except Exception:
        return False, data

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

MODEL_MAP = {
    "qwen-3.5-flash": "qwen/qwen3.5-flash-02-23",
    "qwen-3.5-35B-A3B": "qwen/qwen3.5-35b-a3b",
}

PROMPT = '''
Analyze this video and return the JSON index following the schema.

You are an expert multimodal AI system. Analyze video content to create a comprehensive JSON index.

**Instructions:**
1. Identify if the video is 'indoor_charades' or 'outdoor_dashcam'.
2. For Charades: Focus on human-object interaction (e.g., 'holding a cup', 'opening a box'). Focus on sequential events that happen one after the other. Also focus on possible audio cues present in the video.
3. For Dashcam: Focus on traffic actors, lighting, and weather.
4. Output ONLY valid JSON.

**Schema:**
{
"domain": "indoor_charades | outdoor_dashcam",
"modalities": {
    "audio": {
    "transcript": "string or 'None'",
    "audio_cues": ["list of environmental sounds"],
    "summary": "string"
    },
    "visual": {
    "summary": "High-level 1-2 sentence overview",
    "scene_type": "Specific location (e.g., 'kitchen', 'highway at night')",
    "objects": [
        {
        "name": "object_name",
        "attributes": ["attribute1", "attribute2"]
        }
    ],
    "actions": [
        {
        "timestamp": "MM:SS",
        "description": "Granular action description"
        }
    ]
    }
},
"searchable_text": "A comprehensive, prose-style description optimized for embedding models."
}
'''


def load_frames(video_path, num_frames=16):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Sample 16 indices evenly across the video
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        success, frame = cap.read()
        if success:
            # OpenCV loads frames in BGR format; AI models expect RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
            
    cap.release()
    return frames


def encode_frame(frame, quality=85):
    buf = io.BytesIO()
    frame.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def call_openrouter(api_key, model_id, messages, max_retries=5):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_id,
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


def run_inference(video_path, output_json, model_name, api_key):
    print(f"--- Starting Qwen ({model_name}): {os.path.basename(video_path)} ---")
    start_time = time.time()

    model_id = MODEL_MAP[model_name]
    frames = load_frames(video_path)

    # Build multimodal message with frames as base64 images
    content = []
    for frame in frames:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{encode_frame(frame)}"},
        })
    content.append({"type": "text", "text": PROMPT})

    messages = [{"role": "user", "content": content}]

    print("Calling OpenRouter API...")
    response = call_openrouter(api_key, model_id, messages)

    end_time = time.time()

    # Strip markdown code blocks if present
    response_text = response.strip()
    if response_text.startswith("```"):
        response_text = response_text.split("```")[1]
        if response_text.startswith("json"):
            response_text = response_text[4:]
    response_text = response_text.strip()

    # Extract JSON and validate
    json_valid = False
    schema_valid = False
    inference_output = response
    json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
    if json_match:
        try:
            parsed_json = json.loads(json_match.group(0))
            json_valid = True  # Successfully parsed JSON
            # Validate against schema
            is_schema_valid, cleaned_json = validate_schema(parsed_json)
            schema_valid = is_schema_valid
            inference_output = cleaned_json
        except json.JSONDecodeError:
            pass

    data = {
        "video_filename": os.path.basename(video_path),
        "inference_output": inference_output,
        "json_valid": json_valid,
        "schema_valid": schema_valid,
        "metrics": {
            "duration_seconds": round(end_time - start_time, 2),
            "api_model": model_id,
        }
    }

    with open(output_json, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"Saved to: {output_json}")


MODEL_FOLDER_MAP = {
    "qwen-3.5-flash": "Qwen_3.5_Flash",
    "qwen-3.5-35B-A3B": "Qwen_35B_A3B",
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, help="Single video path")
    parser.add_argument("--output", type=str, help="Single output path")
    parser.add_argument("--videos-dir", type=str, help="Directory of videos for batch mode")
    parser.add_argument("--results-dir", type=str, default="results",
                        help="Base results directory (batch mode)")
    parser.add_argument("--model", type=str, choices=list(MODEL_MAP.keys()),
                        help="Qwen model variant (omit in batch mode to run all)")
    parser.add_argument("--api-key", type=str, required=True,
                        help="OpenRouter API key")
    args = parser.parse_args()

    if args.videos_dir:
        # Batch mode: process all videos for selected (or all) models
        video_extensions = ('.mp4', '.mkv', '.webm')
        videos = sorted([
            os.path.join(args.videos_dir, f)
            for f in os.listdir(args.videos_dir)
            if f.lower().endswith(video_extensions)
        ])
        if not videos:
            print(f"No videos found in {args.videos_dir}")
            exit(1)

        models = [args.model] if args.model else list(MODEL_MAP.keys())

        for model_name in models:
            folder = MODEL_FOLDER_MAP[model_name]
            out_dir = os.path.join(args.results_dir, folder)
            os.makedirs(out_dir, exist_ok=True)

            for video_path in videos:
                stem = os.path.splitext(os.path.basename(video_path))[0]
                out_file = os.path.join(out_dir, f"{stem}.json")

                if os.path.exists(out_file):
                    print(f"Skipping (exists): {out_file}")
                    continue

                try:
                    run_inference(video_path, out_file, model_name, args.api_key)
                except Exception as e:
                    print(f"ERROR on {video_path} with {model_name}: {e}")

        print("Batch processing complete.")
    else:
        # Single-video mode (backward compatible)
        if not args.video or not args.output or not args.model:
            parser.error("Single-video mode requires --video, --output, and --model")
        run_inference(args.video, args.output, args.model, args.api_key)
