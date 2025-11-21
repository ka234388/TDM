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
# PATHS - UPDATED FOR STUDENT/TEACHER COMPARISON
# ============================================================
BASE_DIR = os.path.dirname("/home/ka234388/TDM/")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
RESULTS_FILE = os.path.join(RESULTS_DIR, "fid_student_teacher.json")
SD3_ALL_DIR = os.path.join(RESULTS_DIR, "sd3_lora_outputs1")

# ============================================================
# INCEPTION V3 FEATURE EXTRACTOR
# ============================================================
class InceptionFeatureExtractor:
    def __init__(self, device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device.upper()}")

        # Load InceptionV3 model
        self.model = inception_v3(pretrained=True, transform_input=False)
        self.model.fc = torch.nn.Identity()  # Remove final classification layer
        self.model.eval()
        self.model.to(self.device)

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        ])

    def extract_features(self, image_files, batch_size=8):
        """Extract Inception features from image file list"""
        if len(image_files) == 0:
            raise ValueError("No images to process!")
        print(f"Processing {len(image_files)} images...")
        features_list = []
        with torch.no_grad():
            for i in tqdm(range(0, len(image_files), batch_size), desc="Extracting features"):
                batch_files = image_files[i:i+batch_size]
                batch_images = []
                for img_path in batch_files:
                    try:
                        img = Image.open(img_path).convert('RGB')
                        img_tensor = self.transform(img)
                        batch_images.append(img_tensor)
                    except Exception as e:
                        print(f"Warning: Could not load {img_path}: {e}")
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
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    diff = mu1 - mu2

    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component {m}")
        covmean = covmean.real
    tr_covmean = np.trace(covmean)
    fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
    return fid

def calculate_activation_statistics(features):
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma

# ============================================================
# FIND IMAGE FILES BY TYPE
# ============================================================
def collect_image_lists(image_dir):
    all_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    student_files = [os.path.join(image_dir, f) for f in all_files if 'student' in f.lower()]
    teacher_files = [os.path.join(image_dir, f) for f in all_files if 'teacher' in f.lower()]
    print(f"Found {len(student_files)} student images, {len(teacher_files)} teacher images.")
    return student_files, teacher_files

# ============================================================
# VALIDATE IMAGES
# ============================================================
def validate_images(student_files, teacher_files):
    if len(student_files) == 0:
        print("ERROR: No student images found!")
        return False
    if len(teacher_files) == 0:
        print("ERROR: No teacher images found!")
        return False
    return True

# ============================================================
# MAIN FID CALCULATION
# ============================================================
def calculate_fid_student_teacher():
    print("\nStarting FID Evaluation (Student vs Teacher)...")
    student_files, teacher_files = collect_image_lists(SD3_ALL_DIR)
    if not validate_images(student_files, teacher_files):
        return None

    print("\nExtracting Student features...")
    extractor = InceptionFeatureExtractor()
    features_student = extractor.extract_features(student_files)

    print("\nExtracting Teacher features...")
    features_teacher = extractor.extract_features(teacher_files)

    print("\nCalculating FID score...")
    mu_student, sigma_student = calculate_activation_statistics(features_student)
    mu_teacher, sigma_teacher = calculate_activation_statistics(features_teacher)
    fid_score = calculate_frechet_distance(mu_student, sigma_student, mu_teacher, sigma_teacher)
    print(f"\nFID Score (Student vs Teacher): {fid_score:.4f}")
    return fid_score

# ============================================================
# SAVE AND INTERPRET RESULTS
# ============================================================
def save_results(fid_score):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = {
        'model_1': 'SD3 Student',
        'model_2': 'SD3 Teacher',
        'image_dir': SD3_ALL_DIR,
        'fid_score': round(fid_score, 4),
        'interpretation': interpret_fid(fid_score)
    }
    with open(RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=2)
    return results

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
# RUN
# ============================================================
if __name__ == "__main__":
    fid_score = calculate_fid_student_teacher()
    if fid_score is not None:
        results = save_results(fid_score)
        print("\n" + "=" * 80)
        print("FID EVALUATION COMPLETE")
        print("=" * 80)
        print(f"Student images: {results['image_dir']}")
        print(f"Teacher images: {results['image_dir']}")
        print(f"\nFID Score: {results['fid_score']}")
        print(f"Interpretation: {results['interpretation']}")
        print(f"\nResults saved to: {RESULTS_FILE}")
        print("=" * 80 + "\n")
    else:
        print("\nFID calculation failed. Please check your image files (student/teacher).")
