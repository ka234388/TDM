import torch
from diffusers import StableDiffusionXLPipeline
import tomesd
import time
import os
import json


def load_prompts(prompts_file="data/prompts/my_prompts.txt"):
    with open(prompts_file, 'r', encoding='utf-8') as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts


def generate_sdxl_token_merging(prompts, output_dir="results/sdxl_token_merging_outputs", num_inference_steps=50, merge_ratio=0.5):
    print("=" * 80)
    print("SDXL with Token Merging Generation")
    print("=" * 80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device: " + str(device))
    
    print("Loading SDXL model...")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True
    ).to(device)
    
    print("Applying Token Merging...")
    tomesd.apply_patch(pipe, ratio=merge_ratio)
    
    print("Model ready")
    print("Number of prompts: " + str(len(prompts)))
    print("Inference steps: " + str(num_inference_steps))
    print("Token merge ratio: " + str(merge_ratio))
    
    generation_times = []
    results_list = []
    
    for idx, prompt in enumerate(prompts):
        print("\nGenerating " + str(idx + 1) + "/" + str(len(prompts)))
        print("Prompt: " + prompt[:70])
        
        start_time = time.time()
        
        try:
            image = pipe(
                prompt=prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=7.5,
                height=1024,
                width=1024
            ).images[0]
            
            end_time = time.time()
            gen_time = end_time - start_time
            generation_times.append(gen_time)
            
            output_path = os.path.join(output_dir, "tome_" + str(idx + 1).zfill(2) + ".png")
            image.save(output_path)
            
            results_list.append({
                'index': idx + 1,
                'time': round(gen_time, 2),
                'path': output_path
            })
            
            print("Time: " + str(round(gen_time, 2)) + "s")
            
        except Exception as e:
            print("Error: " + str(e))
            continue
    
    if len(generation_times) == 0:
        print("No images generated")
        return []
    
    avg_time = sum(generation_times) / len(generation_times)
    total_time = sum(generation_times)
    
    print("\n" + "=" * 80)
    print("Token Merging Generation Complete")
    print("=" * 80)
    print("Total images: " + str(len(generation_times)))
    print("Average time: " + str(round(avg_time, 2)) + "s")
    print("Total time: " + str(round(total_time, 2)) + "s")
    
    results_json = {
        'model': 'SDXL + Token Merging',
        'steps': num_inference_steps,
        'merge_ratio': merge_ratio,
        'stats': {
            'total_images': len(generation_times),
            'avg_time': round(avg_time, 2),
            'total_time': round(total_time, 2)
        }
    }
    
    results_file = os.path.join(output_dir, "tome_results.json")
    with open(results_file, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    print("Results saved to: " + results_file)
    return generation_times


if __name__ == "__main__":
    prompts = load_prompts()
    print("Loaded " + str(len(prompts)) + " prompts")
    
    times = generate_sdxl_token_merging(
        prompts=prompts, 
        output_dir="results/sdxl_token_merging_outputs", 
        num_inference_steps=50, 
        merge_ratio=0.5
    )
