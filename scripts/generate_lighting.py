import torch
import time
import json
import os
from diffusers import StableDiffusionXLPipeline, EulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

# ============================================
# Configuration
# ============================================
PROMPT_PATH = 'data/prompts/my_prompts.txt'
OUTPUT_BASE = 'results/sdxl_lightning_outputs'
base_model = "stabilityai/stable-diffusion-xl-base-1.0"
repo = "ByteDance/SDXL-Lightning"
ckpt = "sdxl_lightning_4step_unet.safetensors"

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
print("Loading SDXL-Lightning pipeline...")
pipe = StableDiffusionXLPipeline.from_pretrained(
    base_model,
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True
).to("cuda")

# Memory optimizations
pipe.enable_xformers_memory_efficient_attention()
pipe.enable_vae_tiling()
pipe.enable_attention_slicing()

# Load Lightning UNet
print("Loading Lightning UNet...")
torch.cuda.empty_cache()
unet_path = hf_hub_download(repo, ckpt)
unet_state = load_file(unet_path, device="cpu")
pipe.unet.load_state_dict(unet_state)
del unet_state
torch.cuda.empty_cache()

# Configure scheduler
pipe.scheduler = EulerDiscreteScheduler.from_config(
    pipe.scheduler.config,
    timestep_spacing="trailing"
)
print(" Pipeline ready!\n")

# ============================================
# Generate Images with Timing
# ============================================
step_settings = [4, 8]  # Generate with both 4 and 8 steps
all_results = []

for steps in step_settings:
    print(f"\n{'='*70}")
    print(f"Generating images with {steps} steps")
    print(f"{'='*70}")
    
    times = []
    step_results = {
        'steps': steps,
        'prompts': []
    }
    
    for idx, prompt in enumerate(prompts, 1):
        print(f"\n[{idx}/{len(prompts)}] Generating...")
        print(f"Prompt: {prompt[:100]}...")
        
        # Measure generation time
        t0 = time.time()
        image = pipe(
            prompt,
            num_inference_steps=steps,
            guidance_scale=0.0,
            height=1024,
            width=1024
        ).images[0]
        t1 = time.time()
        
        elapsed = t1 - t0
        times.append(elapsed)
        
        # Save image
        savepath = f"{OUTPUT_BASE}/lightning_{steps}steps_{idx:02d}.png"
        image.save(savepath)
        
        step_results['prompts'].append({
            'idx': idx,
            'time': round(elapsed, 2),
            'path': savepath
        })
        
        print(f" Generated in {elapsed:.2f}s | Saved: {savepath}")
    
    # Calculate statistics
    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    
    step_results['stats'] = {
        'avg_time': round(avg_time, 2),
        'min_time': round(min_time, 2),
        'max_time': round(max_time, 2),
        'total_time': round(sum(times), 2)
    }
    
    all_results.append(step_results)
    
    print(f"\n Statistics for {steps} steps:")
    print(f"   Average time per image: {avg_time:.2f}s")
    print(f"   Min time: {min_time:.2f}s")
    print(f"   Max time: {max_time:.2f}s")
    print(f"   Total time: {sum(times):.2f}s")

# ============================================
# Save Results
# ============================================
results_file = f"{OUTPUT_BASE}/lightning_results.json"
with open(results_file, 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"\n{'='*70}")
print(f" ALL IMAGES GENERATED SUCCESSFULLY!")
print(f"{'='*70}")
print(f"Results saved to: {results_file}")
print(f"Images saved to: {OUTPUT_BASE}/")

# ============================================
# Summary Table
# ============================================
print(f"\n{'='*70}")
print(f"SUMMARY")
print(f"{'='*70}")
for result in all_results:
    steps = result['steps']
    stats = result['stats']
    print(f"\n{steps}-Step Configuration:")
    print(f"  • Average time: {stats['avg_time']:.2f}s per image")
    print(f"  • Min/Max: {stats['min_time']:.2f}s / {stats['max_time']:.2f}s")
    print(f"  • Total: {stats['total_time']:.2f}s for {len(prompts)} images")
    print(f"  • Speed: ~{(len(prompts)/stats['total_time']):.1f} images/min")
