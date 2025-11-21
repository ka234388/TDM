"""
Script 1: Download and Extract Prompts from HuggingFace Dataset
Modified for local working directory
"""

from datasets import load_dataset
import os

def download_prompts(student_number=28, prompts_per_student=10):
    """
    Download prompts from HuggingFace dataset based on student number.
    
    Args:
       
        prompts_per_student: Number of prompts per student (default: 10)
    """
    print("=" * 60)
    print("Step 1: Downloading Prompts from HuggingFace Dataset")
    print("=" * 60)
    
    # Load the dataset
    print("\nLoading dataset...")
    dataset = load_dataset("Gustavosta/Stable-Diffusion-Prompts", split="test")
    
    # Calculate which prompts to extract
    start_idx = (student_number - 1) * prompts_per_student
    end_idx = start_idx + prompts_per_student
    
    print(f"\nStudent Number: {student_number}")
    print(f"Extracting prompts {start_idx + 1} to {end_idx}")
    
    # Extract your assigned prompts
    my_prompts = []
    for i in range(start_idx, end_idx):
        if i < len(dataset):
            prompt = dataset[i]['Prompt']
            my_prompts.append(prompt)
            print(f"Prompt {i + 1}: {prompt[:80]}...")  # Show first 80 chars
    
    # Create directories
    os.makedirs("data/prompts", exist_ok=True)
    os.makedirs("data/sdxl_outputs", exist_ok=True)
    os.makedirs("data/sdxl_turbo_outputs", exist_ok=True)
    os.makedirs("data/sdxl_tdm_outputs", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    # Save prompts to file
    output_file = "data/prompts/my_prompts.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        for prompt in my_prompts:
            f.write(prompt + '\n')
    
    print(f"\n✓ Saved {len(my_prompts)} prompts to {output_file}")
    print("=" * 60)
    
    return my_prompts

if __name__ == "__main__":
    
    STUDENT_NUMBER = 23 
    
    prompts = download_prompts(student_number=STUDENT_NUMBER, prompts_per_student=10)
    
    print("\nYour assigned prompts:")
    for i, prompt in enumerate(prompts, 1):
        print(f"{i}. {prompt}")
