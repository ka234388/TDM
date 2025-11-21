import torch
import os
import time
import json
from diffusers import StableDiffusion3Pipeline, DPMSolverMultistepScheduler

PROMPTS_FILE = "/content/drive/MyDrive/TDM/prompt.txt"
OUTPUT_DIR = "/content/drive/MyDrive/TDM/results/sd3_lora_outputs1"
LORA_REPO = 'Luo-Yihong/TDM_sd3_lora'  # Only for student generation

# --- 1. Prompt loader ---
def load_prompts(prompts_file=PROMPTS_FILE):
    with open(prompts_file, 'r', encoding='utf-8') as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts

# --- 2. Teacher Pipeline (Pure SD3 Medium) ---
def setup_teacher_pipeline():
    print("Loading SD3 Medium base...")
    pipe = StableDiffusion3Pipeline.from_pretrained(
        "stabilityai/stable-diffusion-3-medium-diffusers",
        torch_dtype=torch.float16
    )
    pipe = pipe.to("cuda")
    pipe.enable_attention_slicing()
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe

# --- 3. Student Pipeline (SD3 Medium + LoRA) ---
def setup_student_pipeline():
    print("Loading SD3 Medium base...")
    pipe = StableDiffusion3Pipeline.from_pretrained(
        "stabilityai/stable-diffusion-3-medium-diffusers",
        torch_dtype=torch.float16
    )
    print("Loading TDM LoRA weights...")
    pipe.load_lora_weights(LORA_REPO, adapter_name='tdm')
    pipe = pipe.to("cuda")
    pipe.enable_attention_slicing()
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe

# --- 4. Generate Images ---
def generate_sd3_lora_batch(prompts, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)
    student_pipe = setup_student_pipeline()
    teacher_pipe = setup_teacher_pipeline()

    student_times = []
    teacher_times = []

    for idx, prompt in enumerate(prompts):
        print(f"\n--- Generating image {idx+1}/{len(prompts)} ---")
        print(f"Prompt: {prompt[:80]}")

        # --- Student Image (TDM LoRA, fast) ---
        student_pipe.set_adapters(["tdm"], [0.40])
        generator = torch.manual_seed(8888)
        start = time.time()
        image_student = student_pipe(
            prompt=prompt,
            negative_prompt="",
            num_inference_steps=4,
            height=512,
            width=512,
            guidance_scale=3.5,
            generator=generator
        ).images[0]
        student_time = time.time() - start
        student_times.append(student_time)
        student_path = os.path.join(output_dir, f"student_sd3_{idx+1:02d}.png")
        image_student.save(student_path)
        print(f"Student: {round(student_time,2)}s -- Saved: {student_path}")

        # --- Teacher Image (base SD3 Medium, slow, high quality) ---
        generator = torch.manual_seed(8888)
        start = time.time()
        # No adapters or LoRA for teacher
        image_teacher = teacher_pipe(
            prompt=prompt,
            negative_prompt="",
            num_inference_steps=28,  # higher steps for quality
            height=512,
            width=512,
            guidance_scale=7.0,
            generator=generator
        ).images[0]
        teacher_time = time.time() - start
        teacher_times.append(teacher_time)
        teacher_path = os.path.join(output_dir, f"teacher_sd3_{idx+1:02d}.png")
        image_teacher.save(teacher_path)
        print(f"Teacher: {round(teacher_time,2)}s -- Saved: {teacher_path}")

    avg_student = sum(student_times) / len(student_times) if student_times else 0
    avg_teacher = sum(teacher_times) / len(teacher_times) if teacher_times else 0
    results = {
        'model': 'SD3 Medium (8-bit T5)',
        'student_stats': {
            'avg_time': round(avg_student, 2),
            'total_time': round(sum(student_times), 2),
            'steps': 4,
            'resolution': '512x512'
        },
        'teacher_stats': {
            'avg_time': round(avg_teacher, 2),
            'total_time': round(sum(teacher_times), 2),
            'steps': 28,
            'resolution': '512x512'
        },
        'speedup': round(avg_teacher / avg_student, 2) if avg_student > 0 else 0,
        'total_images': len(prompts)
    }
    with open(os.path.join(output_dir, "sd3_lora_timing.json"), 'w') as f:
        json.dump(results, f, indent=2)
    print("\nGeneration done. Stats JSON saved.")
    return results

# --- 5. Run main ---
if __name__ == "__main__":
    prompts = load_prompts()
    print(f"Loaded {len(prompts)} prompts")
    results = generate_sd3_lora_batch(prompts)
