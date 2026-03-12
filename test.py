import torch
import numpy as np
from PIL import Image
from decord import VideoReader, cpu
from transformers import AutoModel, AutoTokenizer
from textwrap import dedent

# 1. Setup Model & Tokenizer
model_path = "OpenGVLab/InternVL3_5-8B"
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model (using trust_remote_code=True is required for InternVL)
model = AutoModel.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True
).eval().to(device)

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)

def load_video(video_path, num_segments=16):
    """Decodes video and samples frames."""
    vr = VideoReader(video_path, ctx=cpu(0))
    total_frames = len(vr)
    
    # Sample indices evenly across the video
    indices = np.linspace(0, total_frames - 1, num_segments, dtype=int)
    frames = vr.get_batch(indices).asnumpy()
    
    # Convert to PIL Images
    pixel_values = [Image.fromarray(frame).convert('RGB') for frame in frames]
    return pixel_values

# 2. Prepare Inputs
video_file = "/storage/home/hcoda1/2/araghavan68/scratch/Test Videos/fixing_light6.mp4" # Replace with your path
question = dedent('''
        ### Task
        You are an expert multimodal AI video analysis system. Your goal is to generate a comprehensive JSON index for the provided video.

        ### Instructions
        1. **Domain Identification**: Determine if the video belongs to 'indoor_charades' (human-object interaction) or 'outdoor_dashcam' (traffic/weather/lighting).
        2. **Modalities**: 
           - **Audio**: Describe the transcript (if any) and identify specific audio cues (e.g., "door creaking", "engine humming").
           - **Visual**: Focus on the scene type, a list of objects with attributes, and a granular list of actions.
        3. **Action Timestamps**: You MUST use the "MM:SS" format for all actions.
        4. **Searchable Text**: Provide a high-density prose description of the entire video, optimized for semantic search and embedding models.
        5. **Constraint**: Output ONLY valid JSON that strictly follows the schema. Do not include any conversational filler.

        ### JSON Schema
        {
          "domain": "indoor_charades | outdoor_dashcam",
          "modalities": {
            "audio": {
              "transcript": "string or 'None'",
              "audio_cues": ["sound_1", "sound_2"],
              "summary": "string"
            },
            "visual": {
              "summary": "1-2 sentence overview",
              "scene_type": "specific location",
              "objects": [{"name": "object", "attributes": ["attr1"]}],
              "actions": [{"timestamp": "MM:SS", "description": "action"}]
            }
          },
          "searchable_text": "prose description"
        }

        ### Example Format
        {
          "domain": "indoor_charades",
          "modalities": {
            "audio": {"transcript": "None", "audio_cues": ["clinking glass"], "summary": "Quiet indoor environment with metallic sounds."},
            "visual": {
              "summary": "A person is organizing a kitchen cabinet.",
              "scene_type": "modern kitchen",
              "objects": [{"name": "glass bowl", "attributes": ["clear", "large"]}],
              "actions": [{"timestamp": "00:02", "description": "Person reaches for the top shelf"}]
            }
          },
          "searchable_text": "In a modern kitchen, a person is seen organizing a large clear glass bowl..."
        }
        ''').strip()

# InternVL2 uses a specific tag format for videos/multi-images
# We sample 8 frames; the prompt should reflect the number of image tokens
frames = load_video(video_file, num_segments=16)
pixel_values = model.vis_processor(frames).to(torch.bfloat16).to(device)

# 3. Generate Response
# Note: The 'chat' method is a convenience wrapper provided by InternVL's remote code
generation_config = dict(max_new_tokens=512, do_sample=False)
response = model.chat(
    tokenizer=tokenizer,
    pixel_values=pixel_values,
    question=question,
    generation_config=generation_config
)

print(f"Assistant: {response}")