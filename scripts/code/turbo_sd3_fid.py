import os
import json
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision.models import inception_v3
from PIL import Image
from scipy import linalg
from tqdm import tqdm

# ============================================================
# PATHS - UPDATED FOR LOCAL MACHINE
# ============================================================
BASE_DIR = os.path.dirname("/home/ka234388/TDM/")
SDXL_TURBO_DIR = os.path.join(BASE_DIR, "results", "sdxl_turbo_outputs")
SD3_STUDENT_DIR = os.path.join(BASE_DIR, "results", "sd3_lora_outputs1")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
RESULTS_FILE = os.path.join(RESULTS_DIR, "fid_comparison_results.json")

# ============================================================
# INCEPTION V3 FEATURE EXTRACTOR
# ============================================================
class InceptionFeatureExtractor:
    def __init__(self, device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device.upper()}")
        
        # Load InceptionV3 model
        self.model = inception_v3(pretrained=True, transform_input=False)
        self.model.fc = torch.nn.Identity()  # Remove final layer
        self.model.eval()
        self.model.to(self.device)
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def extract_features(self, image_dir, batch_size=8, filter_keyword=None):
        """Extract Inception features from all images in directory"""
        image_files = [f for f in os.listdir(image_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Filter by keyword if provided
        if filter_keyword:
            image_files = [f for f in image_files if filter_keyword.lower() in f.lower()]
            print(f"Filtered to images containing '{filter_keyword}': {len(image_files)} files")
        
        if len(image_files) == 0:
            raise ValueError(f"No images found in {image_dir}")
        
        print(f"Processing {len(image_files)} images from {os.path.basename(image_dir)}...")
        
        features_list = []
        
        with torch.no_grad():
            for i in tqdm(range(0, len(image_files), batch_size), desc="Extracting features"):
                batch_files = image_files[i:i+batch_size]
                batch_images = []
                
                for img_file in batch_files:
                    img_path = os.path.join(image_dir, img_file)
                    try:
                        img = Image.open(img_path).convert('RGB')
                        img_tensor = self.transform(img)
                        batch_images.append(img_tensor)
                    except Exception as e:
                        print(f"Warning: Could not load {img_file}: {e}")
                        continue
                
                if len(batch_images) == 0:
                    continue
                
                batch_tensor = torch.stack(batch_images).to(self.device)
                features = self.model(batch_tensor)
                features_list.append(features.cpu().numpy())
        
        all_features = np.vstack(features_list)
        print(f"Extracted features shape: {all_features.shape}")
        return all_features

# ============================================================
# FID CALCULATION
# ============================================================
def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Calculate Frechet Distance between two Gaussian distributions"""
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    diff = mu1 - mu2
    
    # Product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    
    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component {m}")
        covmean = covmean.real
    
    tr_covmean = np.trace(covmean)
    
    fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
    return fid

def calculate_activation_statistics(features):
    """Calculate mean and covariance of features"""
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma

# ============================================================
# VALIDATE DIRECTORIES
# ============================================================
def validate_directories():
    print(f"\nChecking directories:")
    print(f"  Base: {BASE_DIR}")
    print(f"  SDXL Turbo: {SDXL_TURBO_DIR}")
    print(f"  SD3 Student: {SD3_STUDENT_DIR}")
    print()
    
    if not os.path.exists(SDXL_TURBO_DIR):
        print(f"ERROR: SDXL Turbo directory not found: {SDXL_TURBO_DIR}")
        return False
    if not os.path.exists(SD3_STUDENT_DIR):
        print(f"ERROR: SD3 Student directory not found: {SD3_STUDENT_DIR}")
        return False
    
    sdxl_count = len([f for f in os.listdir(SDXL_TURBO_DIR) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    sd3_all_count = len([f for f in os.listdir(SD3_STUDENT_DIR) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    sd3_student_count = len([f for f in os.listdir(SD3_STUDENT_DIR) 
                            if f.lower().endswith(('.png', '.jpg', '.jpeg')) 
                            and 'student' in f.lower()])
    
    print(f"SDXL Turbo images found: {sdxl_count}")
    print(f"SD3 total images found: {sd3_all_count}")
    print(f"SD3 STUDENT images found: {sd3_student_count}")
    
    if sdxl_count == 0 or sd3_student_count == 0:
        print("ERROR: No images found in one or both directories!")
        return False
    
    return True

# ============================================================
# CALCULATE FID
# ============================================================
def calculate_fid():
    print("\n" + "=" * 80)
    print("CALCULATING FID SCORE")
    print("=" * 80)
    
    if not validate_directories():
        return None
    
    try:
        # Initialize feature extractor
        extractor = InceptionFeatureExtractor()
        
        # Extract features from both directories
        print("\n[1/3] Extracting features from SDXL Turbo images...")
        features1 = extractor.extract_features(SDXL_TURBO_DIR)
        
        print("\n[2/3] Extracting features from SD3 Student images (STUDENT only)...")
        features2 = extractor.extract_features(SD3_STUDENT_DIR, filter_keyword='student')
        
        # Calculate statistics
        print("\n[3/3] Calculating FID score...")
        mu1, sigma1 = calculate_activation_statistics(features1)
        mu2, sigma2 = calculate_activation_statistics(features2)
        
        # Calculate FID
        fid_score = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
        
        print(f"\nFID Score calculated: {fid_score:.4f}")
        return fid_score
        
    except Exception as e:
        print(f"ERROR during FID calculation: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============================================================
# SAVE RESULTS
# ============================================================
def save_results(fid_score):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    results = {
        'model_1': 'SDXL Turbo',
        'model_1_path': SDXL_TURBO_DIR,
        'model_2': 'SD3 Medium + TDM LoRA (Student)',
        'model_2_path': SD3_STUDENT_DIR,
        'fid_score': round(fid_score, 4),
        'interpretation': interpret_fid(fid_score)
    }
    
    with open(RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=2)
    
    return results

# ============================================================
# INTERPRET FID SCORE
# ============================================================
def interpret_fid(fid_score):
    if fid_score < 10:
        return "Excellent - Very similar distributions"
    elif fid_score < 25:
        return "Very Good - Similar feature distributions"
    elif fid_score < 50:
        return "Good - Moderate similarity"
    elif fid_score < 100:
        return "Fair - Notable differences"
    else:
        return "Poor - Significant distribution differences"

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("\nStarting FID Evaluation (Manual Implementation)")
    print(f"Project Directory: {BASE_DIR}\n")
    
    fid_score = calculate_fid()
    
    if fid_score is not None:
        results = save_results(fid_score)
        
        print("\n" + "=" * 80)
        print("FID EVALUATION COMPLETE")
        print("=" * 80)
        print(f"Model 1: {results['model_1']}")
        print(f"Model 2: {results['model_2']}")
        print(f"\nFID Score: {results['fid_score']}")
        print(f"Interpretation: {results['interpretation']}")
        print(f"\nResults saved to: {RESULTS_FILE}")
        print("=" * 80 + "\n")
    else:
        print("\nFID calculation failed. Please check your image directories.")
        print("Make sure you have images in:")
        print(f"  - {SDXL_TURBO_DIR}")
        print(f"  - {SD3_STUDENT_DIR}\n")