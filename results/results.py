import os
import json
import glob
import pandas as pd
from tabulate import tabulate

# --- Configuration ---
RESULTS_DIR = "LLaVA-NeXT-Video-7B"

def generate_summary():
    json_files = glob.glob(os.path.join(RESULTS_DIR, "*.json"))
    
    if not json_files:
        print(f"No results found in {RESULTS_DIR}")
        return

    all_data = []
    for f_path in json_files:
        try:
            with open(f_path, 'r') as f:
                all_data.append(json.load(f))
        except Exception as e:
            print(f"Error reading {f_path}: {e}")

    # Convert to DataFrame for easy analysis
    df = pd.json_normalize(all_data)
    
    # --- 1. Success Metrics ---
    total = len(df)
    successful = df['json_valid'].sum()
    failed = total - successful
    success_rate = (successful / total) * 100

    # --- 2. Performance Metrics ---
    # renaming columns for clarity if nested
    avg_time = df['metrics.duration_seconds'].mean()
    max_time = df['metrics.duration_seconds'].max()
    min_time = df['metrics.duration_seconds'].min()
    avg_vram = df['metrics.max_vram_gb'].mean()
    peak_vram = df['metrics.max_vram_gb'].max()

    # --- 3. Display Dashboard ---
    print("\n" + "="*50)
    print("VASTRA PROJECT: OVERALL BATCH METRICS")
    print("="*50)
    
    summary_table = [
        ["Total Videos Processed", total],
        ["Successful JSON Parsed", successful],
        ["Success Rate", f"{success_rate:.1f}%"],
        ["Average Inference Time", f"{avg_time:.2f}s"],
        ["Slowest Video (Outlier)", f"{max_time:.2f}s"],
        ["Fastest Video", f"{min_time:.2f}s"],
        ["Average VRAM Usage", f"{avg_vram:.2f} GB"],
        ["Peak VRAM Usage", f"{peak_vram:.2f} GB"],
    ]
    
    print(tabulate(summary_table, tablefmt="fancy_grid"))


    if failed > 0:
        print("\n[Action Required: Failed JSON Parsing]")
        fails = df[df['json_valid'] == False]['video_filename'].tolist()
        for f in fails:
            print(f"  - {f}")

if __name__ == "__main__":
    generate_summary()