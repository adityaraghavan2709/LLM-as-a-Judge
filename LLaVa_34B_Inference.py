import torch
import json
import time
import os
import argparse
import numpy as np
import re
import cv2
from textwrap import dedent
from transformers import (
    LlavaNextVideoForConditionalGeneration,
    LlavaNextVideoProcessor,
    BitsAndBytesConfig,
)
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
    except Exception as e:
        return False, data

def load_video(video_path, num_frames=16):
    """
    Loads video frames with a fast Decord path and a robust OpenCV fallback.
    """
    try:
        # 1. Try Decord (Fast & Hardware Accelerated)
        vr = VideoReader(video_path, ctx=cpu(0))
        total_frames = len(vr)
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        video_frames = vr.get_batch(indices).asnumpy()
        return video_frames
    except Exception as e:
        print(f"Decord failed on {video_path}, trying OpenCV fallback...")
        # 2. OpenCV Fallback (Slower but reads almost any container)
        cap = cv2.VideoCapture(video_path)
        frames = []
        v_len = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if v_len <= 0:
            # Handle videos with broken metadata by reading all frames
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

def run_inference(video_path, output_json, prompt_text, model, processor):
    print(f"--- Starting LLaVA-34B Inference: {os.path.basename(video_path)} ---")
    start_time = time.time()

    # 1. Process Video
    video_frames = load_video(video_path, num_frames=16)
    if video_frames is None:
        print(f"FAILED: Could not load frames for {video_path}")
        return

    # 2. Apply Chat Template (Using ChatML/IM format for 34B)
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
    
    # 3. Prepare Inputs
    inputs = processor(text=prompt, videos=video_frames, return_tensors="pt").to("cuda")

    # 4. Generate with No Grad to save memory
    print("Generating structured description...")
    with torch.no_grad():
        out = model.generate(
            **inputs, 
            max_new_tokens=1024, 
            do_sample=False,
            use_cache=True
        )
    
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

    # Save in standard format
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

    # --- MODEL INITIALIZATION (Outside the loop for speed) ---
    # NOTE: Use local_files_only=True to avoid "thundering herd" cache corruption
    # on clusters. Ensure models are pre-cached by running preload_models.py first.
    model_id = "llava-hf/LLaVA-NeXT-Video-34B-hf"
    use_local_only = True  # Prevents re-downloads; assumes model is pre-cached

    # Configure 4-bit quantization (fits RTX 6000)
    # LLaVA 34B: 68GB → ~17GB (4-bit)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    print("Loading LLaVA-34B (4-bit quantized)...")
    try:
        print(f"  Trying: {model_id}...", end=" ", flush=True)
        model = LlavaNextVideoForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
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
                quantization_config=bnb_config,
                device_map="auto",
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

    # --- PROJECT VASTRA PROMPT ---
    VASTRA_PROMPT = dedent("""
        Analyze this video and return the JSON index following the schema.
        You are an expert multimodal AI system. Analyze video content to create a comprehensive JSON index.

        **Instructions:**
        1. Identify if the video is 'indoor_charades' or 'outdoor_dashcam'.
        2. For Charades: Focus on human-object interaction and sequential events. Include audio cues if present.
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
                    "summary": "1-2 sentence overview",
                    "scene_type": "Specific location",
                    "objects": [{"name": "obj", "attributes": ["attr"]}],
                    "actions": [{"timestamp": "MM:SS", "description": "desc"}]
                }
            },
            "searchable_text": "Prose-style description for embedding models."
        }
        """).strip()

    run_inference(args.video, args.output, VASTRA_PROMPT, model, processor)