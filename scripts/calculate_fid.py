import os
import json
import pandas as pd
from PIL import Image
import numpy as np
import torch
from scipy.linalg import sqrtm
from torchvision import models
from torchvision.transforms import Resize, Compose, ToTensor, Normalize
from tqdm import tqdm

# Setup
BASE_DIR = 'results/sdxl_base_outputs'
TURBO_DIR = 'results/sdxl_turbo_outputs'
LIGHTNING_4_DIR = 'results/sdxl_lightning_outputs/lightning_4step_only'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("="*80)
print("FID SCORE CALCULATION")
print("="*80)
print("Device: " + str(device))

# Load InceptionV3 Model
print("\nLoading InceptionV3 model...")
inception = models.inception_v3(pretrained=True, transform_input=False)
inception.fc = torch.nn.Identity()
inception.eval().to(device)

# Define image transform
transform = Compose([
    Resize((299, 299)),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], 
              std=[0.229, 0.224, 0.225])
])

# Extract Features Function
def extract_features(image_dir, max_images=10):
    """Extract InceptionV3 features from all images in a directory"""
    features_list = []
    
    image_files = [f for f in os.listdir(image_dir) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))][:max_images]
    
    print("Processing " + str(len(image_files)) + " images from: " + image_dir)
    
    with torch.no_grad():
        for img_file in tqdm(image_files):
            try:
                img_path = os.path.join(image_dir, img_file)
                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0).to(device)
                features = inception(img_tensor).cpu().numpy()
                features_list.append(features)
            except Exception as e:
                print("Error processing " + img_file + ": " + str(e))
                continue
    
    return np.concatenate(features_list, axis=0)

# Calculate FID Score Function
def calculate_fid_score(real_features, gen_features):
    """Calculate FID between two feature sets"""
    mu_real = np.mean(real_features, axis=0)
    mu_gen = np.mean(gen_features, axis=0)
    
    sigma_real = np.cov(real_features.T)
    sigma_gen = np.cov(gen_features.T)
    
    diff = mu_real - mu_gen
    cov_sqrt = sqrtm(sigma_real @ sigma_gen)
    
    if np.iscomplexobj(cov_sqrt):
        cov_sqrt = np.real(cov_sqrt)
    
    fid = diff @ diff + np.trace(sigma_real + sigma_gen - 2 * cov_sqrt)
    return fid

# FID 1: SDXL Base vs SDXL Turbo
print("\n" + "="*80)
print("FID CALCULATION 1: SDXL Base vs SDXL Turbo")
print("="*80)

print("\nExtracting features from SDXL Base...")
base_features = extract_features(BASE_DIR, max_images=10)
print("Shape: " + str(base_features.shape))

print("\nExtracting features from SDXL Turbo...")
turbo_features = extract_features(TURBO_DIR, max_images=10)
print("Shape: " + str(turbo_features.shape))

print("\nCalculating FID score...")
fid_base_vs_turbo = calculate_fid_score(base_features, turbo_features)
print("FID (SDXL Base vs SDXL Turbo): " + str(round(fid_base_vs_turbo, 2)))

# FID 2: SDXL Turbo vs SDXL-Lightning
print("\n" + "="*80)
print("FID CALCULATION 2: SDXL Turbo vs SDXL-Lightning (4-step)")
print("="*80)

print("\nExtracting features from SDXL-Lightning...")
lightning_features = extract_features(LIGHTNING_4_DIR, max_images=10)
print("Shape: " + str(lightning_features.shape))

print("\nCalculating FID score...")
fid_turbo_vs_lightning = calculate_fid_score(turbo_features, lightning_features)
print("FID (SDXL Turbo vs SDXL-Lightning): " + str(round(fid_turbo_vs_lightning, 2)))

# Results Summary
print("\n" + "="*80)
print("FID SCORES SUMMARY")
print("="*80)

results_df = pd.DataFrame({
    'Comparison': [
        'SDXL Base vs SDXL Turbo',
        'SDXL Turbo vs SDXL-Lightning'
    ],
    'FID Score': [
        round(fid_base_vs_turbo, 2),
        round(fid_turbo_vs_lightning, 2)
    ],
    'Interpretation': [
        'Quality difference: Base vs Turbo',
        'Quality difference: Turbo vs Lightning'
    ]
})

print("\n" + results_df.to_string(index=False))

# Analysis
print("\n" + "="*80)
print("ANALYSIS")
print("="*80)

print("\n1. FID: SDXL Base vs SDXL Turbo = " + str(round(fid_base_vs_turbo, 2)))
print("   This measures quality loss from base to turbo")
print("   Interpretation: Speed gained at cost of " + str(round(fid_base_vs_turbo, 2)) + " FID points")

print("\n2. FID: SDXL Turbo vs SDXL-Lightning = " + str(round(fid_turbo_vs_lightning, 2)))
print("   This compares two 4-step distillation methods")
print("   Lower score means methods are more similar in quality")

print("\n3. COMPARISON:")
if fid_turbo_vs_lightning < fid_base_vs_turbo:
    print("   Lightning is better than Turbo")
    print("   The quality difference between them (" + str(round(fid_turbo_vs_lightning, 2)) + ")")
    print("   is SMALLER than the quality loss from Base to Turbo")
else:
    print("   Quality loss from Base to Turbo (" + str(round(fid_base_vs_turbo, 2)) + ")")
    print("   is SMALLER than difference between Turbo and Lightning")

# Save Results
results_json = {
    'fid_scores': {
        'sdxl_base_vs_turbo': round(fid_base_vs_turbo, 2),
        'turbo_vs_lightning_4step': round(fid_turbo_vs_lightning, 2)
    },
    'interpretation': {
        'base_vs_turbo': 'Quality difference base to turbo: ' + str(round(fid_base_vs_turbo, 2)),
        'turbo_vs_lightning': 'Quality difference turbo to lightning: ' + str(round(fid_turbo_vs_lightning, 2))
    }
}

output_file = 'results/fid_comparison_results.json'
with open(output_file, 'w') as f:
    json.dump(results_json, f, indent=2)

print("\nResults saved to: " + output_file)

print("\n" + "="*80)
print("FID CALCULATION COMPLETE")
print("="*80)
