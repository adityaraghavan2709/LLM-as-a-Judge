import torch
import json
import time
import os
import argparse
from textwrap import dedent
from transformers import LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor
from decord import VideoReader, cpu
import numpy as np
import re
import cv2

def validate_schema(data):
    """
    Validate JSON against schema. Returns (is_valid, cleaned_data).
    is_valid = True only if all required fields match schema exactly.
    cleaned_data = beautified JSON (valid or not).
    """
    required_fields = {"domain", "modalities", "searchable_text"}
    required_modalities = {"audio", "visual"}
    required_audio = {"transcript", "audio_cues", "summary"}
    required_visual = {"summary", "scene_type", "objects", "actions"}

    try:
        # Check top-level fields
        if not isinstance(data, dict):
            return False, data

        if not required_fields.issubset(set(data.keys())):
            return False, data

        # Validate domain
        if data.get("domain") not in ["indoor_charades", "outdoor_dashcam"]:
            return False, data

        # Validate modalities structure
        modalities = data.get("modalities", {})
        if not isinstance(modalities, dict) or not required_modalities.issubset(set(modalities.keys())):
            return False, data

        # Validate audio
        audio = modalities.get("audio", {})
        if not isinstance(audio, dict) or not required_audio.issubset(set(audio.keys())):
            return False, data

        if not isinstance(audio.get("audio_cues"), list):
            return False, data

        # Validate visual
        visual = modalities.get("visual", {})
        if not isinstance(visual, dict) or not required_visual.issubset(set(visual.keys())):
            return False, data

        if not isinstance(visual.get("objects"), list) or not isinstance(visual.get("actions"), list):
            return False, data

        # Validate timestamp format (MM:SS)
        for action in visual.get("actions", []):
            if isinstance(action, dict):
                timestamp = action.get("timestamp", "")
                if not re.match(r"^\d{2}:\d{2}$", timestamp):
                    return False, data

        # All validations passed
        return True, data

    except Exception as e:
        return False, data

def load_video(video_path, num_frames=16):
    try:
        # 1. Try Decord (Fast & Hardware Accelerated)
        vr = VideoReader(video_path, ctx=cpu(0))
        total_frames = len(vr)
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        video_frames = vr.get_batch(indices).asnumpy()
        return video_frames
    except Exception as e:
        print(f"Decord failed on {video_path}, trying OpenCV fallback...")
        # 2. OpenCV Fallback (Slower but reads almost any .webm/.mkv)
        cap = cv2.VideoCapture(video_path)
        frames = []
        # Get total frame count; if metadata is missing, we'll read until end
        v_len = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if v_len <= 0:
            # Handle videos with broken metadata by reading all frames first
            all_frames = []
            while True:
                ret, frame = cap.read()
                if not ret: break
                all_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cap.release()
            if not all_frames: return None
            indices = np.linspace(0, len(all_frames) - 1, num_frames, dtype=int)
            return np.array([all_frames[i] for i in indices])
            
        indices = np.linspace(0, v_len - 1, num_frames, dtype=int)
        for i in range(v_len):
            ret, frame = cap.read()
            if not ret: break
            if i in indices:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        return np.array(frames)

def run_inference(video_path, output_json, prompt_text):
    print(f"--- Starting LLaVA-Video: {os.path.basename(video_path)} ---")
    start_time = time.time()

    # NOTE: Use local_files_only=True to avoid "thundering herd" cache corruption
    # on clusters. Ensure models are pre-cached by running preload_models.py first.
    model_id = "llava-hf/LLaVA-NeXT-Video-7B-hf"
    use_local_only = True  # Prevents re-downloads; assumes model is pre-cached

    # 1. Load Model & Processor
    print("Loading model to GPU...")
    try:
        print(f"  Trying: {model_id}...", end=" ", flush=True)
        model = LlavaNextVideoForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            local_files_only=use_local_only,
        )
        processor = LlavaNextVideoProcessor.from_pretrained(
            model_id,
            local_files_only=use_local_only,
        )
        print("✓")
    except OSError as e:
        print(f"✗")
        # If local-only fails, try downloading (1-time cost)
        print(f"  Model not in cache. Downloading...")
        try:
            model = LlavaNextVideoForConditionalGeneration.from_pretrained(
                model_id,
                dtype=torch.float16,
                device_map="auto",
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                local_files_only=False,
            )
            processor = LlavaNextVideoProcessor.from_pretrained(model_id)
            print(f"  ✓ Downloaded & cached: {model_id}")
        except Exception as download_err:
            raise RuntimeError(
                f"Failed to download {model_id}: {str(download_err)}\n"
                f"Suggestion: Run 'python preload_models.py' to pre-cache models."
            )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load {model_id}: {str(e)}\n"
            f"Suggestion: Run 'python preload_models.py' to pre-cache models."
        )

    # 2. Process Video
    video_frames = load_video(video_path, num_frames=16)
    
    # 3. Apply Chat Template (Crucial for LLaVA)
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "video"},
            ],
        },
    ]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    
    # 4. Prepare Inputs
    inputs = processor(text=prompt, videos=video_frames, return_tensors="pt").to("cuda")

    # 5. Generate
    print("Generating structured description...")
    torch.cuda.reset_peak_memory_stats()
    out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
    response = processor.batch_decode(out, skip_special_tokens=True)[0]

    end_time = time.time()

    # Strip chat template to get only model's response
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

    # Always save in standard format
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
    print(f"Saved to: {output_json} (json_valid={json_valid})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    VASTRA_PROMPT = dedent('''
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

    run_inference(args.video, args.output, VASTRA_PROMPT)