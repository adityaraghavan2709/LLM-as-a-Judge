import torch
import json
import re
import time
import os
import argparse
from textwrap import dedent
from PIL import Image
from transformers import AutoModel, AutoTokenizer
from decord import VideoReader, cpu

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

def load_video(video_path, num_segments=16):
    vr = VideoReader(video_path, ctx=cpu(0))
    total_frames = len(vr)
    indices = torch.linspace(0, total_frames - 1, num_segments).long().tolist()
    frames = [Image.fromarray(vr[i].asnumpy()).convert('RGB') for i in indices]
    return frames

def run_inference(video_path, output_json, prompt):
    start_time = time.time()

    model_path = "OpenGVLab/InternVL3_5-8B"

    # Load model from HuggingFace (downloads on first run, then cached locally)
    print("Loading InternVL 8B...", end=" ", flush=True)
    try:
        # 1. We remove device_map entirely to avoid the Meta-Tensor crash
        # 2. We load directly and then move to .cuda()
        model = AutoModel.from_pretrained(
            model_path,
            dtype=torch.bfloat16, # Use 'dtype' instead of deprecated 'torch_dtype'
            attn_implementation="eager", 
            trust_remote_code=True,
            local_files_only=True, # Assuming you've pre-cached
        ).eval().cuda() # Move to GPU manually
        
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        print("✓")
    except Exception as e:
        raise RuntimeError(
            f"Failed to load {model_path}: {str(e)}"
        )

    frames = load_video(video_path)

    torch.cuda.reset_peak_memory_stats()

    response, _ = model.chat(tokenizer, frames, prompt, dict(max_new_tokens=1024))

    end_time = time.time()

    # Strip chat template if present (for consistency across models)
    if "ASSISTANT:" in response:
        response = response.split("ASSISTANT:")[-1].strip()

    # Strip markdown code blocks if present
    response = response.strip()
    if response.startswith("```"):
        response = response.split("```")[1]
        if response.startswith("json"):
            response = response[4:]
    response = response.strip()

    # Extract JSON and validate
    json_valid = False
    schema_valid = False
    inference_output = response
    json_match = re.search(r"\{.*\}", response, re.DOTALL)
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
            "gpu_model": torch.cuda.get_device_name(0),
            "max_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        }
    }

    with open(output_json, 'w') as f:
        json.dump(data, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    PROMPT = dedent('''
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
        ''').strip()
    run_inference(args.video, args.output, PROMPT)
