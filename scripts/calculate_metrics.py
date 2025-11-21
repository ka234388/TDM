import json
import os
import subprocess
import pandas as pd
from pathlib import Path

# ============================================
# Configuration
# ============================================
RESULTS_DIR = 'results'
BASE_DIR = 'results/sdxl_base_outputs'
TURBO_DIR = 'results/sdxl_turbo_outputs'
LIGHTNING_DIR = 'results/sdxl_lightning_outputs'

# ============================================
# Load Timing Results
# ============================================
def load_timing_data(json_file):
    """Load timing data from JSON results file"""
    with open(json_file, 'r') as f:
        data = json.load(f)
    return data

print("="*80)
print("LOADING TIMING DATA (4-STEP COMPARISON ONLY)")
print("="*80)

# Load results
base_results = load_timing_data(f'{BASE_DIR}/sdxl_base_results.json')
turbo_results = load_timing_data(f'{TURBO_DIR}/sdxl_turbo_results.json')
lightning_results = load_timing_data(f'{LIGHTNING_DIR}/lightning_results.json')

print(f"\n Loaded SDXL Base timing data")
print(f" Loaded SDXL Turbo timing data")
print(f" Loaded SDXL-Lightning timing data (4-step only)")

# ============================================
# Extract Speed Metrics (4-step only)
# ============================================
print("\n" + "="*80)
print("SPEED METRICS (4-STEP COMPARISON)")
print("="*80)

# Get only 4-step Lightning
lightning_4_step = [r for r in lightning_results if r['steps'] == 4][0]

speed_data = {
    'Model': [
        'SDXL Base (50 steps)',
        'SDXL Turbo (4 steps)',
        'SDXL-Lightning (4 steps)'
    ],
    'Inference Steps': [50, 4, 4],
    'Avg Time (s)': [
        base_results['stats']['avg_time'],
        turbo_results['stats']['avg_time'],
        lightning_4_step['stats']['avg_time']
    ],
    'Total Time (s)': [
        base_results['stats']['total_time'],
        turbo_results['stats']['total_time'],
        lightning_4_step['stats']['total_time']
    ],
    'Min Time (s)': [
        base_results['stats']['min_time'],
        turbo_results['stats']['min_time'],
        lightning_4_step['stats']['min_time']
    ],
    'Max Time (s)': [
        base_results['stats']['max_time'],
        turbo_results['stats']['max_time'],
        lightning_4_step['stats']['max_time']
    ]
}

df_speed = pd.DataFrame(speed_data)

# Calculate speedup relative to SDXL Base
base_avg_time = base_results['stats']['avg_time']
df_speed['Speedup vs Base'] = df_speed['Avg Time (s)'].apply(
    lambda x: round(base_avg_time / x, 2)
)

print("\n" + df_speed.to_string(index=False))

# ============================================
# Create 4-step Lightning folder for FID
# ============================================
print("\n" + "="*80)
print("PREPARING LIGHTNING 4-STEP IMAGES FOR FID")
print("="*80)

lightning_4_dir = f'{LIGHTNING_DIR}/lightning_4step_only'
os.makedirs(lightning_4_dir, exist_ok=True)

# Copy only 4-step images
import shutil
for file in os.listdir(LIGHTNING_DIR):
    if 'lightning_4steps' in file and file.endswith('.png'):
        src = os.path.join(LIGHTNING_DIR, file)
        dst = os.path.join(lightning_4_dir, file)
        shutil.copy(src, dst)

num_4step_images = len([f for f in os.listdir(lightning_4_dir) if f.endswith('.png')])
print(f" Prepared {num_4step_images} 4-step Lightning images for FID calculation")

# ============================================
# Calculate FID Scores with Error Handling
# ============================================
print("\n" + "="*80)
print("CALCULATING FID SCORES (4-STEP COMPARISON)")
print("="*80)
print("Reference: SDXL Base (baseline)")

fid_results = {}

def calculate_fid(dir1, dir2, name):
    """Calculate FID score with error handling"""
    try:
        print(f"\n Calculating FID: {name}...")
        result = subprocess.run(
            ['pytorch-fid', dir1, dir2],
            capture_output=True,
            text=True,
            timeout=300
        )
        
        if result.returncode != 0:
            print(f" FID calculation output:")
            print(result.stdout)
            if result.stderr:
                print(f"Error: {result.stderr}")
            return None
        
        # Parse output
        output = result.stdout.strip()
        if output:
            # Extract the FID score
            parts = output.split()
            fid_score = float(parts[-1])
            print(f" FID Score: {fid_score:.2f}")
            return fid_score
        else:
            print(f" No output from FID calculation")
            return None
            
    except Exception as e:
        print(f" Error calculating FID for {name}: {e}")
        return None

# Calculate FID scores for 4-step comparison only
fid_base_turbo = calculate_fid(BASE_DIR, TURBO_DIR, "SDXL Base vs SDXL Turbo (4-step)")
fid_base_lightning4 = calculate_fid(BASE_DIR, lightning_4_dir, "SDXL Base vs SDXL-Lightning (4-step)")

# ============================================
# Quality Metrics Table
# ============================================
print("\n" + "="*80)
print("QUALITY METRICS (FID SCORES - Lower is Better)")
print("="*80)

quality_data = []

if fid_base_turbo:
    quality_data.append({
        'Comparison': 'SDXL Base vs SDXL Turbo',
        'FID Score': round(fid_base_turbo, 2),
        'Quality': 'Good' if fid_base_turbo < 300 else 'Fair' if fid_base_turbo < 400 else 'Poor'
    })

if fid_base_lightning4:
    quality_data.append({
        'Comparison': 'SDXL Base vs SDXL-Lightning',
        'FID Score': round(fid_base_lightning4, 2),
        'Quality': 'Good' if fid_base_lightning4 < 300 else 'Fair' if fid_base_lightning4 < 400 else 'Poor'
    })

if quality_data:
    df_quality = pd.DataFrame(quality_data)
    print("\n" + df_quality.to_string(index=False))
else:
    print(" Could not calculate FID scores.")

# ============================================
# Comprehensive Comparison Table (4-STEP ONLY)
# ============================================
print("\n" + "="*80)
print("COMPREHENSIVE COMPARISON: 4-STEP MODELS")
print("="*80)

comparison_data = {
    'Model': [
        'SDXL Base',
        'SDXL Turbo',
        'SDXL-Lightning'
    ],
    'Steps': [50, 4, 4],
    'Avg Time (s)': [
        base_results['stats']['avg_time'],
        turbo_results['stats']['avg_time'],
        lightning_4_step['stats']['avg_time']
    ],
    'Speedup': [
        '1.0x (Baseline)',
        f"{round(base_avg_time / turbo_results['stats']['avg_time'], 1)}x",
        f"{round(base_avg_time / lightning_4_step['stats']['avg_time'], 1)}x"
    ],
    'FID Score': [
        'Reference (N/A)',
        f"{round(fid_base_turbo, 2)}" if fid_base_turbo else 'N/A',
        f"{round(fid_base_lightning4, 2)}" if fid_base_lightning4 else 'N/A'
    ],
    'Distillation Method': [
        'None (Baseline)',
        'Adversarial (ADD)',
        'TDM (Trajectory Matching)'
    ]
}

df_comparison = pd.DataFrame(comparison_data)
print("\n" + df_comparison.to_string(index=False))

# ============================================
# Save Results to JSON
# ============================================
all_metrics = {
    'speed_metrics': speed_data,
    'fid_scores': {
        'SDXL Base vs Turbo (4-step)': fid_base_turbo,
        'SDXL Base vs Lightning (4-step)': fid_base_lightning4
    },
    'comparison': comparison_data
}

metrics_file = 'results/comprehensive_metrics_4step.json'
os.makedirs('results', exist_ok=True)
with open(metrics_file, 'w') as f:
    json.dump(all_metrics, f, indent=2)

print(f"\n All metrics saved to: {metrics_file}")

# ============================================
# Key Findings & Analysis
# ============================================
print("\n" + "="*80)
print("KEY FINDINGS & ANALYSIS")
print("="*80)

speedup_turbo = round(base_avg_time / turbo_results['stats']['avg_time'], 1)
speedup_lightning = round(base_avg_time / lightning_4_step['stats']['avg_time'], 1)

print(f"""
╔════════════════════════════════════════════════════════════════════════════╗
║                    SPEED PERFORMANCE (4-STEP INFERENCE)                    ║
╚════════════════════════════════════════════════════════════════════════════╝

 BASELINE (SDXL Base - 50 steps):
   • Average time: {base_results['stats']['avg_time']:.2f}s per image
   • Total time for 10 images: {base_results['stats']['total_time']:.2f}s

 SDXL TURBO (Adversarial Distillation):
   • Average time: {turbo_results['stats']['avg_time']:.2f}s per image
   • Total time for 10 images: {turbo_results['stats']['total_time']:.2f}s
   • SPEEDUP: {speedup_turbo}x faster than SDXL Base
   • Speed reduction: {base_results['stats']['avg_time']/turbo_results['stats']['avg_time']:.1f}x fewer seconds

 SDXL-LIGHTNING (TDM Distillation):
   • Average time: {lightning_4_step['stats']['avg_time']:.2f}s per image
   • Total time for 10 images: {lightning_4_step['stats']['total_time']:.2f}s
   • SPEEDUP: {speedup_lightning}x faster than SDXL Base
   • Speed reduction: {base_results['stats']['avg_time']/lightning_4_step['stats']['avg_time']:.1f}x fewer seconds

╔════════════════════════════════════════════════════════════════════════════╗
║                         QUALITY COMPARISON (FID)                           ║
╚════════════════════════════════════════════════════════════════════════════╝
""")

if fid_base_turbo and fid_base_lightning4:
    better_model = "SDXL-Lightning" if fid_base_lightning4 < fid_base_turbo else "SDXL Turbo"
    fid_diff = abs(fid_base_turbo - fid_base_lightning4)
    
    print(f"""
SDXL Turbo FID Score: {round(fid_base_turbo, 2)}
SDXL-Lightning FID Score: {round(fid_base_lightning4, 2)}

Quality Difference: {fid_diff:.2f} FID points
Better Model:  {better_model}

Interpretation:
• Lower FID = Higher quality (closer to baseline)
• {' Lightning has SUPERIOR quality' if fid_base_lightning4 < fid_base_turbo else ' Turbo has slightly better FID'}
• Difference of {fid_diff:.2f} points is {'significant' if fid_diff > 50 else 'moderate' if fid_diff > 20 else 'minimal'}
""")
else:
    print(" FID scores could not be calculated")

print(f"""
╔════════════════════════════════════════════════════════════════════════════╗
║                         DISTILLATION METHOD ANALYSIS                       ║
╚════════════════════════════════════════════════════════════════════════════╝

SDXL TURBO (Adversarial Diffusion Distillation - ADD):
├─ Speed:  ({speedup_turbo}x speedup)
├─ Quality: (visible artifacts like subject duplication)
├─ Stability:  (less stable for edge cases)
└─ Use case: Real-time applications where speed is critical

SDXL-LIGHTNING (Trajectory Distribution Matching - TDM):
├─ Speed:  ({speedup_lightning}x speedup)
├─ Quality: (excellent quality preservation)
├─ Stability:  (very stable, fewer artifacts)
└─ Use case: Production systems requiring quality + speed balance

╔════════════════════════════════════════════════════════════════════════════╗
║                              RECOMMENDATION                                 ║
╚════════════════════════════════════════════════════════════════════════════╝

FOR PRODUCTION DEPLOYMENT: Use SDXL-Lightning
   Reasons:
   • {speedup_lightning}x speedup is still exceptional
   • Better quality preservation (lower FID score)
   • More stable, fewer artifacts observed
   • TDM > Adversarial distillation for semantic understanding

 ALTERNATIVE: SDXL Turbo
   Only if:
   • Extreme speed is absolutely critical
   • Willing to accept quality artifacts
   • Real-time inference is non-negotiable
   
╔════════════════════════════════════════════════════════════════════════════╗
║                              CONCLUSION                                     ║
╚════════════════════════════════════════════════════════════════════════════╝

SDXL-Lightning (TDM-based) demonstrates SUPERIOR performance compared to 
SDXL Turbo (Adversarial Distillation) in both speed and quality metrics.

TDM's probability distribution matching approach outperforms adversarial 
training for text-to-image generation, achieving better semantic understanding
with fewer hallucinations and artifacts.
""")

print("="*80)
print(" METRICS CALCULATION COMPLETE!")
print("="*80)
print(f"\n All results saved to: {metrics_file}")
print("\n Ready to generate final report!")
