import torch
import os
import time
import json
from diffusers import StableDiffusion3Pipeline, DPMSolverMultistepScheduler, AutoencoderTiny
# from transformers import T5EncoderModel, BitsAndBytesConfig


def load_prompts(prompts_file="data/prompts/my_prompts.txt"):
    with open(prompts_file, 'r', encoding='utf-8') as f:
        prompts = [line.strip() for line in f if line.strip()]
    return prompts


def setup_pipeline():
    print("Loading SD3 Medium (attention slicing optimization)...")
    
    pipe = StableDiffusion3Pipeline.from_pretrained(
        "stabilityai/stable-diffusion-3-medium-diffusers",
        torch_dtype=torch.float16,
        text_encoder_3=None,
        tokenizer_3=None,
    )

    print("Loading TDM LoRA weights...")
    pipe.load_lora_weights('Luo-Yihong/TDM_sd3_lora', adapter_name='tdm')
    
    print("Loading tiny VAE...")
    pipe.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd3", torch_dtype=torch.float16)
    pipe.vae.config.shift_factor = 0.0
    
    print("Moving pipeline to GPU...")
    pipe = pipe.to("cuda")
    
    print("Enabling memory optimizations...")
    pipe.enable_attention_slicing()
    
    print("Setting scheduler...")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    
    return pipe





def generate_sd3_lora_batch(prompts, output_dir="results/sd3_lora_outputs1"):
    os.makedirs(output_dir, exist_ok=True)
    
    pipe = setup_pipeline()
    
    student_times = []
    teacher_times = []
    
    print("\n" + "=" * 80)
    print("GENERATING IMAGES WITH SD3 MEDIUM + TDM LoRA (8-bit T5, 512x512)")
    print("=" * 80)
    
    for idx, prompt in enumerate(prompts):
        print("\n" + "-" * 80)
        print("Image " + str(idx+1) + " of " + str(len(prompts)))
        print("Prompt: " + prompt[:75])
        print("-" * 80)
        
        pipe.set_adapters(["tdm"], [0.40])
        
        generator = torch.manual_seed(8888)
        start = time.time()
        
        print("Generating student (TDM LoRA, 4 steps)...")
        image_student = pipe(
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
        
        student_path = os.path.join(output_dir, "student_sd3_" + str(idx+1).zfill(2) + ".png")
        image_student.save(student_path)
        
        print("  Time: " + str(round(student_time, 2)) + "s")
        print("  Saved: " + student_path)
        
        pipe.set_adapters(["tdm"], [0.0])
        
        generator = torch.manual_seed(8888)
        start = time.time()
        
        print("Generating teacher (baseline, 28 steps)...")
        image_teacher = pipe(
            prompt=prompt,
            negative_prompt="",
            num_inference_steps=28,
            height=512,
            width=512,
            guidance_scale=7.0,
            generator=generator
        ).images[0]
        
        teacher_time = time.time() - start
        teacher_times.append(teacher_time)
        
        teacher_path = os.path.join(output_dir, "teacher_sd3_" + str(idx+1).zfill(2) + ".png")
        image_teacher.save(teacher_path)
        
        print("  Time: " + str(round(teacher_time, 2)) + "s")
        print("  Saved: " + teacher_path)
    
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
        'total_images': len(prompts),
        'memory_optimization': '8-bit T5 quantization + attention slicing + float16'
    }
    
    with open(os.path.join(output_dir, "sd3_lora_timing.json"), 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "=" * 80)
    print("GENERATION COMPLETE")
    print("=" * 80)
    print("Student (TDM LoRA) avg: " + str(avg_student) + "s per image (4 steps, 512x512)")
    print("Teacher (baseline) avg: " + str(avg_teacher) + "s per image (28 steps, 512x512)")
    print("Speedup: " + str(results['speedup']) + "x")
    print("Total images: " + str(len(prompts)))
    print("Output directory: " + output_dir)
    print("Results saved to: " + os.path.join(output_dir, "sd3_lora_timing.json"))
    
    return results


if __name__ == "__main__":
    prompts = load_prompts()
    print("Loaded " + str(len(prompts)) + " prompts")
    results = generate_sd3_lora_batch(prompts)

