import torch
import time
import json
import os
from diffusers import StableDiffusionXLPipeline

# ============================================
# Configuration
# ============================================
PROMPT_PATH = 'data/prompts/my_prompts.txt'
OUTPUT_BASE = 'results/sdxl_base_outputs'
model_id = "stabilityai/stable-diffusion-xl-base-1.0"

# ============================================
# Setup
# ============================================
os.makedirs(OUTPUT_BASE, exist_ok=True)
torch.cuda.empty_cache()

# Load prompts
print(f"Loading prompts from {PROMPT_PATH}...")
with open(PROMPT_PATH, 'r') as f:
    prompts = [line.strip() for line in f if line.strip()]
print(f" Loaded {len(prompts)} prompts\n")

# ============================================
# Load Pipeline
# ============================================
print("Loading SDXL Base pipeline...")
pipe = StableDiffusionXLPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True
).to("cuda")

# Memory optimizations
pipe.enable_xformers_memory_efficient_attention()
pipe.enable_vae_tiling()
pipe.enable_attention_slicing()
print(" Pipeline ready!\n")

# ============================================
# Generate Images with Timing
# ============================================
print(f"\n{'='*70}")
print(f"SDXL Base (50 steps - High Quality Baseline)")
print(f"{'='*70}")

times = []
results = {
    'model': 'SDXL Base',
    'steps': 50,
    'prompts': []
}

for idx, prompt in enumerate(prompts, 1):
    print(f"\n[{idx}/{len(prompts)}] Generating...")
    print(f"Prompt: {prompt[:100]}...")
    
    # Measure generation time
    t0 = time.time()
    image = pipe(
        prompt,
        num_inference_steps=50,
        guidance_scale=7.5,  # Default for SDXL
        height=1024,
        width=1024
    ).images[0]
    t1 = time.time()
    
    elapsed = t1 - t0
    times.append(elapsed)
    
    # Save image
    savepath = f"{OUTPUT_BASE}/sdxl_base_{idx:02d}.png"
    image.save(savepath)
    
    results['prompts'].append({
        'idx': idx,
        'time': round(elapsed, 2),
        'path': savepath
    })
    
    print(f" Generated in {elapsed:.2f}s | Saved: {savepath}")

# Calculate statistics
avg_time = sum(times) / len(times)
min_time = min(times)
max_time = max(times)

results['stats'] = {
    'avg_time': round(avg_time, 2),
    'min_time': round(min_time, 2),
    'max_time': round(max_time, 2),
    'total_time': round(sum(times), 2)
}

print(f"\n Statistics for SDXL Base (50 steps):")
print(f"   Average time per image: {avg_time:.2f}s")
print(f"   Min time: {min_time:.2f}s")
print(f"   Max time: {max_time:.2f}s")
print(f"   Total time: {sum(times):.2f}s")

# ============================================
# Save Results
# ============================================
results_file = f"{OUTPUT_BASE}/sdxl_base_results.json"
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*70}")
print(f" SDXL BASE GENERATION COMPLETE!")
print(f"{'='*70}")
print(f"Results saved to: {results_file}")
print(f"Images saved to: {OUTPUT_BASE}/")
