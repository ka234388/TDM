# TDM - Stable Diffusion XL Performance Analysis

**Comprehensive Performance Analysis of Stable Diffusion XL Variants: A Comparative Study of Speed-Quality Tradeoffs in Text-to-Image Generation**

## 📋 Project Overview

This project presents a comprehensive empirical analysis of Stable Diffusion XL (SDXL) model variants with Trajectory Distribution Matching (TDM), focusing on their performance characteristics in text-to-image generation. The study compares multiple optimization strategies including distillation techniques and token merging approaches to evaluate the speed-quality tradeoffs across different model architectures.

## 🎯 Objectives

- Compare SDXL baseline (50 steps) against optimized variants (SDXL Turbo and SDXL-Lightning at 4 steps)
- Evaluate speed-quality tradeoffs using FID scores and runtime performance metrics
- Analyze Token Merging (ToMe) as an alternative optimization approach for efficiency
- Validate distillation principles using SD3 Medium with TDM LoRA fine-tuning
- Determine the optimal model for production deployment based on performance characteristics

## 🔬 Models Evaluated

| Model | Inference Steps | Time (seconds) | Speedup | FID Score | Optimization Method |
|-------|-----------------|----------------|---------|-----------|---------------------|
| **SDXL Base** | 50 | 16.71 | 1.0× | - | Baseline |
| **SDXL Turbo** | 4 | 1.30 | 12.85× | 268.2 | Adversarial Diffusion Distillation (ADD) |
| **SDXL-Lightning** | 4 | 2.51 | 6.66× | 239.58 | Progressive Distillation |
| **SDXL Token Merging** | 50 | 15.26 | 1.10× | 256.18 | Token Optimization (ToMe) |
| **SD3 Student (TDM LoRA)** | 4 | 1.87 | 2.34× | 169.05 | TDM LoRA Distillation |
| **SD3 Teacher** | 28 | 4.37 | 1.0× | - | Baseline |

## 🏆 Key Findings

- **SDXL-Lightning** emerges as the optimal choice for production deployment with **6.66× speedup** and excellent quality (FID: **239.58**)
- **SDXL Turbo** achieves extreme acceleration (**12.85× speedup**) suitable for real-time applications with acceptable visual fidelity
- **SD3 Student** demonstrates superior FID score (**169.05**), validating that base model architecture quality significantly influences distillation effectiveness
- Token Merging provides a viable efficiency improvement route for quality-prioritized deployments without changing model structure
- Distillation techniques significantly outperform architectural optimization methods in achieving speed-quality balance

## 🛠️ Requirements

### System Requirements
- Python 3.8+
- NVIDIA GPU with CUDA 11.8+ (recommended for faster inference)
- 16GB+ RAM
- 50GB+ disk space for model checkpoints

### Python Dependencies

Install all required packages:

```bash
pip install -r requirements.txt
```

### Key Dependencies:
```
torch>=2.0.0
torchvision>=0.15.0
diffusers>=0.21.0
transformers>=4.30.0
accelerate>=0.20.0
scipy>=1.10.0
scikit-image>=0.21.0
pillow>=9.5.0
numpy>=1.24.0
peft>=0.4.0
tqdm
pandas
matplotlib
```

## 🚀 How to Run the Code

### Step 1: Clone the Repository

```bash
git clone https://github.com/ka234388/TDM.git
cd TDM
```

### Step 2: Create Virtual Environment (Optional but Recommended)

```bash
# Using Python venv
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download Models

Models will be automatically downloaded from Hugging Face on first run. Ensure you have internet connectivity and sufficient disk space.

### Step 5: Run SDXL Variants Comparison

Run all SDXL model variants (Base, Turbo, Lightning, Token Merging):

```bash
python scripts/run_sdxl_comparison.py
```

**Arguments:**
```bash
python scripts/run_sdxl_comparison.py \
    --num_images 10 \
    --output_dir ./results \
    --device cuda  # or 'cpu' for CPU inference (slower)
```

### Step 6: Run SD3 TDM LoRA Distillation

Evaluate SD3 student and teacher model comparison:

```bash
python scripts/run_sd3_tdm.py
```

**Arguments:**
```bash
python scripts/run_sd3_tdm.py \
    --num_images 10 \
    --lora_path ./checkpoints/sd3_tdm_lora \
    --output_dir ./results/sd3_lora_outputs1 \
    --device cuda
```

### Step 7: Calculate FID Scores

Calculate FID scores for generated images against reference dataset:

```bash
python scripts/calculate_fid.py \
    --generated_path ./results/generated \
    --reference_path ./data/reference
```

### Step 8: Generate Summary Report

```bash
python scripts/generate_report.py \
    --results_dir ./results \
    --output_file summary_report.json
```

## 📂 Project Structure

```
TDM/
├── data/                              # Reference images for FID calculation
│   └── reference/                     # Ground truth images
├── results/                           # Generated images and outputs
│   ├── sdxl_base_outputs/            # SDXL baseline generated images
│   ├── sdxl_turbo_outputs/           # SDXL Turbo optimized outputs
│   ├── sdxl_lightning_outputs/       # SDXL-Lightning distilled outputs
│   ├── sdxl_token_merging_outputs/   # Token Merging optimization outputs
│   ├── sd3_lora_outputs1/            # SD3 Student with TDM LoRA outputs
│   ├── fid_scores.json               # FID metrics for all models
│   └── performance_metrics.csv       # Runtime and efficiency data
├── scripts/                           # Python scripts for running experiments
│   ├── run_sdxl_comparison.py        # SDXL variants comparison script
│   ├── run_sd3_tdm.py                # SD3 TDM LoRA evaluation script
│   ├── calculate_fid.py              # FID score calculation
│   ├── generate_report.py            # Generate summary report
│   └── utils.py                      # Utility functions
├── checkpoints/                       # Model checkpoints
│   └── sd3_tdm_lora/                 # Pre-trained TDM LoRA weights
├── Report_TDM.pdf                    # Detailed technical report
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## 📊 Evaluation Metrics

### Frechet Inception Distance (FID)
FID measures the similarity in feature space between generated and reference images using InceptionV3 embeddings. 

- **Lower scores** = Better quality and diversity
- **Typical range**: 0-500 for text-to-image models
- **Benchmark**: SDXL Base FID ≈ 250-300 (50 steps)

### Runtime Performance
Measured in seconds for single image generation on consistent hardware (NVIDIA GPU).

- **Speedup ratio**: Time_baseline / Time_model
- **Throughput**: Images per minute
- **Latency**: Time to generate one image

### Token Count Reduction
For token merging approaches, measures the percentage of tokens pruned while maintaining quality.

## 🖼️ Sample Outputs

The project generates images across multiple model variants. Visual comparisons demonstrate:

- **SDXL Turbo**: Fastest generation with acceptable quality for real-time applications
- **SDXL-Lightning**: Excellent balance between speed and visual quality
- **Token Merging**: Moderate speedup with well-maintained quality
- **SD3 Student**: Superior quality with TDM LoRA distillation providing best FID scores

### Example Prompts Used:
- "A serene landscape with mountains and a lake at sunset"
- "A professional portrait photograph of a person"
- "An abstract digital art piece with vibrant colors"
- "A cozy coffee shop interior"
- "A futuristic city with neon lights"

## 📈 Results Summary

### Speed Performance Rankings
1. **SDXL Turbo** - 1.30s (12.85× speedup) - Best for real-time inference
2. **SD3 Student** - 1.87s (2.34× speedup) - Best quality-speed balance
3. **SDXL-Lightning** - 2.51s (6.66× speedup) - Optimal for production
4. **SDXL Token Merging** - 15.26s (1.10× speedup) - Minimal speedup
5. **SDXL Base** - 16.71s (1.0×) - Baseline reference

### Quality Performance Rankings
1. **SD3 Student TDM LoRA** - FID: 169.05 (Best quality)
2. **SDXL-Lightning** - FID: 239.58 (Excellent quality)
3. **SDXL Token Merging** - FID: 256.18 (Good quality)
4. **SDXL Turbo** - FID: 268.2 (Acceptable quality)

### Recommendations by Use Case

| Use Case | Recommended Model | Reason |
|----------|-------------------|--------|
| **Real-time Applications** | SDXL Turbo | Fastest inference (1.3s) |
| **Production Deployment** | SDXL-Lightning | Best speed-quality tradeoff |
| **Quality Priority** | SD3 Student (TDM LoRA) | Highest FID score (169.05) |
| **Mobile/Edge** | SDXL Turbo with quantization | Extreme speedup with acceptable quality |

## 🎓 Course Information

- **Course**: CAP 6411 - Computer Vision Systems
- **Institution**: University of Central Florida (UCF)
- **Author**: Karthika Ramasamy
- **Date**: November 18, 2025
- **Semester**: Fall 2025

## 🔗 References & Resources

- [Stable Diffusion XL - Hugging Face](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
- [SDXL Turbo](https://huggingface.co/stabilityai/sdxl-turbo)
- [SDXL-Lightning](https://huggingface.co/ByteDance/SDXL-Lightning)
- [Token Merging (ToMe)](https://github.com/facebookresearch/ToMe)
- [Stable Diffusion 3 Medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium)
- [Diffusers Library Documentation](https://huggingface.co/docs/diffusers)
- [PEFT - Parameter Efficient Fine-Tuning](https://huggingface.co/docs/peft)

## 📝 Methodology

### Experimental Setup
- **Test Dataset**: 10 diverse text prompts covering various scenes and objects
- **Hardware**: NVIDIA GPU (specific model used in experiments)
- **Batch Size**: 1 (single image generation per inference)
- **Random Seed**: Fixed for reproducibility

### FID Calculation
- **Reference Dataset**: 50 real images from standard computer vision datasets
- **Generated Images**: 10 per model variant
- **Feature Extractor**: InceptionV3 (pretrained on ImageNet)
- **Distance Metric**: Fréchet distance in feature space

### Distillation Techniques

**Adversarial Diffusion Distillation (ADD)** - Used in SDXL Turbo
- Trains student model using adversarial loss
- Achieves 4-step generation from 50-step baseline
- Significant quality loss but extreme speedup

**Progressive Distillation** - Used in SDXL-Lightning
- Multi-stage training process
- Gradually reduces inference steps
- Better quality-speed tradeoff than ADD

**Trajectory Distribution Matching (TDM) LoRA** - Used in SD3
- Low-rank adaptation for efficient fine-tuning
- Maintains high quality while reducing computational cost
- Trainable parameters only in adapter layers

## ⚠️ Known Limitations

- SDXL Turbo shows visible quality degradation at 4 steps
- Token Merging provides only marginal speedup (1.1×)
- Model downloads require significant internet bandwidth
- GPU memory requirement depends on batch size (16GB recommended minimum)
- Some prompts may generate low-quality images with extreme speedup models

## 🐛 Troubleshooting

### Out of Memory (OOM) Error
```bash
# Reduce batch size or use gradient checkpointing
python scripts/run_sdxl_comparison.py --device cuda --use_half_precision
```

### Slow Inference on CPU
```bash
# Use GPU instead (highly recommended)
python scripts/run_sdxl_comparison.py --device cuda
```

### Model Download Fails
```bash
# Set cache directory
export HF_HOME=/path/to/cache
python scripts/run_sdxl_comparison.py
```

### Low FID Scores (Check Reference Images)
Ensure reference images are present in `./data/reference/` directory before running FID calculation.

## 📧 Contact & Support

For questions, issues, or collaboration:
- Open an issue on GitHub
- Check existing issues for solutions
- Refer to the detailed Report_TDM.pdf for technical details

## 📄 License

This project is for academic and research purposes as part of the CAP 6411 Computer Vision Systems course at UCF. Unauthorized commercial use is prohibited.

---

**Last Updated**: November 21, 2025  
**Repository**: https://github.com/ka234388/TDM
