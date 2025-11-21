# Face Generation with GANs and VAEs

A PyTorch implementation of Deep Convolutional GANs (DCGAN) and Variational Autoencoders (VAE) for generating realistic face images from the CelebA dataset. This project provides complete implementations of both generative models with comprehensive evaluation, comparison, and detailed documentation.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Architecture](#architecture)
- [Results](#results)
- [GAN vs VAE Comparison](#gan-vs-vae-comparison)
- [Training](#training)
- [Troubleshooting](#troubleshooting)
- [References](#references)

## 🎯 Overview

This project implements:
- **DCGAN (Deep Convolutional GAN)**: Generates 64×64 RGB face images from CelebA dataset
- **VAE (Variational Autoencoder)**: Encodes and reconstructs face images with structured latent space
- **Comprehensive Evaluation**: Includes FID scores, visual comparisons, and training analysis

## ✨ Features

- ✅ Full DCGAN implementation with Generator and Discriminator
- ✅ Convolutional VAE with encoder-decoder architecture
- ✅ Training visualization and progress tracking
- ✅ FID score evaluation for quantitative assessment
- ✅ Latent space interpolation and exploration
- ✅ Image reconstruction and generation capabilities
- ✅ Training stability monitoring

## 📁 Project Structure

```
.
├── CelebA_GAN.ipynb          # Main GAN implementation
├── CelebA_VAE.ipynb          # VAE implementation
├── MNIST_GAN.ipynb           # MNIST GAN reference implementation
├── MNIST_VAE.ipynb           # MNIST VAE reference implementation
├── README.md                 # Project documentation
├── requirements.txt          # Python dependencies
├── celeba_samples/           # Generated GAN images
│   ├── fake_epoch_*.png     # Training progression samples
│   ├── final_generated_images.png
│   ├── real_vs_fake_comparison.png
│   └── training_progression.gif
├── celeba_vae_samples/      # Generated VAE images
│   ├── vae_generated_epoch_*.png
│   ├── vae_final_generated.png
│   ├── vae_reconstruction_comparison.png
│   └── vae_interpolation.png
└── docs/                     # Technical documentation
    ├── Architecture_Choice_Analysis.md
    ├── Parameter_Explanation.md
    ├── Channel_Reduction_Explained.md
    ├── MNIST_vs_CelebA_Comparison.md
    └── ...
```

## 📦 Requirements

- Python 3.7+
- PyTorch >= 1.9.0
- CUDA-capable GPU (recommended) or CPU

### Dependencies

Install required packages:

```bash
pip install -r requirements.txt
```

**Main dependencies:**
- `torch >= 1.9.0`
- `torchvision >= 0.10.0`
- `matplotlib >= 3.3.0`
- `numpy >= 1.20.0`
- `Pillow >= 8.0.0`
- `imageio >= 2.9.0`
- `tqdm >= 4.60.0`

## 🚀 Installation

1. **Clone or download the repository**
   ```bash
   git clone <repository-url>
   cd face-generation-gans-vaes
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download CelebA dataset** (automatically on first run, or manually):
   - The dataset will be automatically downloaded when running the notebooks
   - Manual download: [CelebA Dataset](http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
   - Place in `data/celeba/` directory

## 💻 Usage

### Running GAN Implementation

1. Open `CelebA_GAN.ipynb` in Jupyter Notebook or JupyterLab
2. Run cells sequentially:
   - **Setup**: Import libraries and configure parameters
   - **Data Loading**: Load and visualize CelebA dataset
   - **Model Definition**: Define Generator and Discriminator
   - **Training**: Train the GAN model (takes several hours)
   - **Evaluation**: Generate images and evaluate results

### Running VAE Implementation

1. Open `CelebA_VAE.ipynb`
2. Run all cells to train the VAE model
3. Compare results with GAN outputs

### Quick Start

```python
# The notebooks are self-contained
# Simply run all cells in order
# Training will automatically:
# - Download CelebA dataset
# - Create necessary directories
# - Save checkpoints and generated images
```

## 🏗️ Architecture

### GAN Architecture (DCGAN)

**Generator:**
- Input: 100-dimensional noise vector
- Architecture: Transposed convolutions (4×4→8×8→16×16→32×32→64×64)
- Output: 64×64×3 RGB images
- Activation: ReLU (hidden), Tanh (output)

**Discriminator:**
- Input: 64×64×3 RGB images
- Architecture: Convolutions (64×64→32×32→16×16→8×8→4×4)
- Output: Binary classification (real/fake)
- Activation: LeakyReLU, Sigmoid

### VAE Architecture

**Encoder:**
- Input: 64×64×3 RGB images
- Architecture: Convolutional layers (3→32→64→128→256)
- Output: Mean (μ) and log-variance (log σ²) vectors (128-dim)

**Decoder:**
- Input: 128-dimensional latent vector
- Architecture: Transposed convolutions (256→128→64→32→3)
- Output: 64×64×3 RGB images

## 📊 Results

### GAN Results
- Successfully generates diverse, realistic face images
- Training progression visible in `celeba_samples/` directory
- Final FID score: [Add your FID score if available]

### VAE Results
- FID Score: **83.53** (Good quality: 50 ≤ FID < 100)
- Stable training with consistent convergence
- Smooth latent space interpolation
- Reconstruction quality: [See `vae_reconstruction_comparison.png`]

## 🔄 GAN vs VAE Comparison

| Feature | GAN | VAE |
|---------|-----|-----|
| **Image Quality** | ⭐⭐⭐⭐⭐ Sharp, photorealistic | ⭐⭐⭐ Smooth, sometimes blurry |
| **Training Stability** | ⭐⭐ Unstable, requires tuning | ⭐⭐⭐⭐⭐ Very stable, consistent |
| **Diversity** | ⭐⭐⭐ Mode collapse risk | ⭐⭐⭐⭐ Good diversity, no collapse |
| **Latent Space** | ⭐⭐ Unstructured | ⭐⭐⭐⭐⭐ Smooth, interpretable |
| **Training Time** | ⭐⭐⭐ Medium (adversarial) | ⭐⭐⭐⭐ Faster (single objective) |
| **Implementation** | ⭐⭐ Complex (balance G&D) | ⭐⭐⭐⭐ Simpler |

### When to Use GAN
- High-quality image generation (art, photo enhancement)
- Photorealistic results required
- Can accept training instability

### When to Use VAE
- Data analysis and exploration
- Interpretable latent space needed
- Face attribute editing and interpolation
- Anomaly detection and compression
- Prototyping and proof-of-concept

## ⚙️ Training

### Configuration

**GAN Hyperparameters:**
- Image size: 64×64 pixels
- Batch size: 128
- Epochs: 50
- Learning rate: 2e-4
- Latent dimension: 100
- Optimizer: Adam (β₁=0.5, β₂=0.999)

**VAE Hyperparameters:**
- Image size: 64×64 pixels
- Batch size: 128
- Epochs: 50
- Learning rate: 1e-3
- Latent dimension: 128
- Beta (β-VAE): 1.0

### Training Time Estimates

**GPU Training (Recommended):**
- RTX 3080: ~2-3 hours (50 epochs)
- RTX 2080: ~3-4 hours (50 epochs)
- GTX 1080: ~4-6 hours (50 epochs)

**CPU Training:**
- ~24-48 hours (not recommended)

### Monitoring Training

- Generated images saved every 10 epochs
- Loss curves tracked and visualized
- Training progression GIF created automatically
- Model checkpoints saved in `models/` directory

## 🔧 Troubleshooting

### CUDA Out of Memory

```python
# Reduce batch size
cfg.batch_size = 64  # From 128 to 64

# Or use CPU (slower)
DEVICE = torch.device("cpu")
```

### Dataset Download Issues

CelebA dataset is large (~1.4GB). If automatic download fails:
1. Manually download from [CelebA website](http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
2. Extract to `data/celeba/` directory
3. Ensure correct file structure

### Training Instability

If experiencing mode collapse or unstable training:

```python
# Adjust learning rate
cfg.lr = 1e-4  # Reduce learning rate

# Adjust optimizer parameters
cfg.beta1 = 0.5
cfg.beta2 = 0.999
```

### Common Issues

- **Blurry images**: Increase training epochs or adjust learning rate
- **Mode collapse**: Reduce learning rate, increase batch size
- **Slow training**: Use GPU, reduce batch size if memory limited

## 📖 Documentation

For detailed technical information, see the [Technical Guide](docs/Technical_Guide.md) covering:
- DCGAN architecture design and rationale
- Hyperparameter selection and tuning
- Channel reduction mechanism
- MNIST vs CelebA implementation differences

## 📚 References

### Papers
1. Goodfellow, I., et al. (2014). [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661). NIPS.
2. Radford, A., et al. (2015). [Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434). ICLR.
3. Kingma, D. P., & Welling, M. (2013). [Auto-encoding Variational Bayes](https://arxiv.org/abs/1312.6114). ICLR.
4. Liu, Z., et al. (2015). [Deep Learning Face Attributes in the Wild](https://arxiv.org/abs/1411.7766). ICCV.

### Tutorials
- [PyTorch DCGAN Tutorial](https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html)
- [PyTorch VAE Tutorial](https://github.com/pytorch/examples/tree/main/vae)

## 📝 License

This project is for educational purposes. Please refer to the CelebA dataset license for image usage.

## 🙏 Acknowledgments

- CelebA dataset creators
- PyTorch community
- DCGAN paper authors

---

**Note**: Ensure you have sufficient computational resources and time for training. GPU is highly recommended for reasonable training times.
