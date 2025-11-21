import torch
import os
import json
import time
from diffusers import StableDiffusion3Pipeline, AutoencoderTiny

# ============================================================
# CONFIGURATION
# ============================================================
PROMPTS_FILE = "/content/drive/MyDrive/TDM/prompt.txt"
OUTPUT_DIR = "/content/drive/MyDrive/TDM/results/sd3_lora_outputs1"
LORA_REPO = 'Luo-Yihong/TDM_sd3_lora'

# ============================================================
# LOAD PROMPTS
# ============================================================
def load_prompts(prompts_file=PROMPTS_FILE):
    with open(prompts_file, 'r', encoding='utf-8') as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts

# ============================================================
# SETUP PIPELINE
# ============================================================
def setup_pipeline():
    print("Loading SD3 Medium...")
    pipe = StableDiffusion3Pipeline.from_pretrained(
        "stabilityai/stable-diffusion-3-medium-diffusers",
        torch_dtype=torch.float16
    ).to("cuda")
    
    print("Loading TDM LoRA weights...")
    pipe.load_lora_weights(LORA_REPO, adapter_name='tdm')
    
    # CRITICAL: Set LoRA strength to 0.125 (NOT 0.40)
    pipe.set_adapters(["tdm"], [0.125])
    
    print("Loading tiny VAE for memory efficiency...")
    pipe.vae = AutoencoderTiny.from_pretrained(
        "madebyollin/taesd3",
        torch_dtype=torch.float16
    )
    pipe.vae.config.shift_factor = 0.0
    
    pipe = pipe.to("cuda")
    
    # Keep SD3's native scheduler (do NOT swap to DPMSolver)
    print("Using native SD3 scheduler (FlowMatchEulerDiscreteScheduler)...")
    
    print("Pipeline ready!\n")
    return pipe

# ============================================================
# GENERATE IMAGES
# ============================================================
def generate_sd3_lora_batch(prompts, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)
    
    pipe = setup_pipeline()
    
    student_times = []
    teacher_times = []
    
    print("=" * 80)
    print("GENERATING IMAGES (TDM Paper Configuration, SD3 Native Scheduler)")
    print("=" * 80)
    
    for idx, prompt in enumerate(prompts):
        print(f"\n--- Image {idx+1}/{len(prompts)} ---")
        print(f"Prompt: {prompt[:75]}...")
        
        # ======== STUDENT IMAGE (TDM LoRA, 4 steps) ========
        print("Generating Student (TDM LoRA, 4 steps, 1024x1024)...")
        
        # Ensure LoRA is set to 0.125
        pipe.set_adapters(["tdm"], [0.125])
        
        generator = torch.manual_seed(8888)
        start = time.time()
        
        image_student = pipe(
            prompt=prompt,
            negative_prompt="",
            num_inference_steps=4,
            height=1024,
            width=1024,
            guidance_scale=1.0,
            generator=generator
        ).images[0]
        
        student_time = time.time() - start
        student_times.append(student_time)
        
        student_path = os.path.join(output_dir, f"student_sd3_{idx+1:02d}.png")
        image_student.save(student_path)
        print(f"  ✓ Saved in {round(student_time,2)}s")
        
        # ======== TEACHER IMAGE (Base SD3 Medium, 28 steps) ========
        print("Generating Teacher (Base SD3, 28 steps, 1024x1024)...")
        
        # Disable LoRA for teacher
        pipe.set_adapters(["tdm"], [0.0])
        
        generator = torch.manual_seed(8888)
        start = time.time()
        
        image_teacher = pipe(
            prompt=prompt,
            negative_prompt="",
            num_inference_steps=28,
            height=1024,
            width=1024,
            guidance_scale=7.0,
            generator=generator
        ).images[0]
        
        teacher_time = time.time() - start
        teacher_times.append(teacher_time)
        
        teacher_path = os.path.join(output_dir, f"teacher_sd3_{idx+1:02d}.png")
        image_teacher.save(teacher_path)
        print(f"  ✓ Saved in {round(teacher_time,2)}s")
    
    # ============================================================
    # RESULTS & STATS
    # ============================================================
    avg_student = sum(student_times) / len(student_times) if student_times else 0
    avg_teacher = sum(teacher_times) / len(teacher_times) if teacher_times else 0
    
    results = {
        'model': 'SD3 Medium + TDM LoRA',
        'method': 'Native SD3 Scheduler (FlowMatchEulerDiscreteScheduler)',
        'student_config': {
            'method': 'TDM LoRA (4-step distilled)',
            'steps': 4,
            'resolution': '1024x1024',
            'guidance_scale': 1.0,
            'lora_strength': 0.125
        },
        'teacher_config': {
            'method': 'Base SD3 Medium',
            'steps': 28,
            'resolution': '1024x1024',
            'guidance_scale': 7.0,
            'lora_strength': 0.0
        },
        'student_stats': {
            'avg_time': round(avg_student, 2),
            'total_time': round(sum(student_times), 2)
        },
        'teacher_stats': {
            'avg_time': round(avg_teacher, 2),
            'total_time': round(sum(teacher_times), 2)
        },
        'speedup': round(avg_teacher / avg_student, 2) if avg_student > 0 else 0,
        'total_images': len(prompts)
    }
    
    results_path = os.path.join(output_dir, "sd3_lora_timing.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "=" * 80)
    print("GENERATION COMPLETE")
    print("=" * 80)
    print(f"Student avg time:     {avg_student}s per image (4 steps)")
    print(f"Teacher avg time:     {avg_teacher}s per image (28 steps)")
    print(f"Speedup ratio:        {results['speedup']}x")
    print(f"Total images:         {len(prompts)}")
    print(f"Results saved to:     {results_path}")
    print("=" * 80 + "\n")
    
    return results

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    prompts = load_prompts()
    print(f"✓ Loaded {len(prompts)} prompts\n")
    results = generate_sd3_lora_batch(prompts)