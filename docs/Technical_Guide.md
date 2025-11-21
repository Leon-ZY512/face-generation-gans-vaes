# Technical Guide: GAN and VAE Implementation

A comprehensive guide covering architecture design, hyperparameters, and implementation details for DCGAN and VAE on CelebA dataset.

## Table of Contents

1. [DCGAN Architecture Design](#dcgan-architecture-design)
2. [Hyperparameter Guide](#hyperparameter-guide)
3. [Channel Reduction Explained](#channel-reduction-explained)
4. [MNIST vs CelebA Comparison](#mnist-vs-celeba-comparison)

---

## DCGAN Architecture Design

### Generator Architecture

#### Overall Design: Bottom-up Upsampling
```python
Noise vector (100D) → Linear layer → 4×4 → 8×8 → 16×16 → 32×32 → 64×64 image
```

#### Key Design Choices

**1. Input Layer: Linear Expansion**
```python
self.linear = nn.Linear(nz, ngf * 8 * 4 * 4)
# 100 → 64*8*4*4 = 8192
```
- Converts 1D noise into 2D feature map starting point
- `ngf*8` ensures sufficient channels for convolutional processing
- `4×4` is the standard DCGAN starting size

**2. Upsampling Sequence: Transposed Convolutions**
```python
# Channel reduction: 512 → 256 → 128 → 64 → 3
# Spatial expansion: 4×4 → 8×8 → 16×16 → 32×32 → 64×64
nn.ConvTranspose2d(ngf*8, ngf*4, 4, 2, 1)  # 512→256
nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1)  # 256→128
nn.ConvTranspose2d(ngf*2, ngf, 4, 2, 1)    # 128→64
nn.ConvTranspose2d(ngf, nc, 4, 2, 1)       # 64→3
```

**3. Activation Functions**
- **ReLU**: Hidden layers for smooth gradients
- **Tanh**: Output layer for [-1,1] range matching data preprocessing

**4. Batch Normalization**
- Applied to all layers for training stability

### Discriminator Architecture

#### Overall Design: Top-down Downsampling
```python
64×64 image → 32×32 → 16×16 → 8×8 → 4×4 → single probability value
```

#### Key Design Choices

**1. Downsampling Sequence: Standard Convolutions**
```python
# Channel increase: 3 → 64 → 128 → 256 → 512
# Spatial reduction: 64×64 → 32×32 → 16×16 → 8×8 → 4×4
nn.Conv2d(nc, ndf, 4, 2, 1)        # 3→64
nn.Conv2d(ndf, ndf*2, 4, 2, 1)     # 64→128
nn.Conv2d(ndf*2, ndf*4, 4, 2, 1)   # 128→256
nn.Conv2d(ndf*4, ndf*8, 4, 2, 1)   # 256→512
```

**2. Activation Functions**
- **LeakyReLU(0.2)**: All hidden layers to prevent dead neurons
- **Sigmoid**: Final layer for binary classification probability

**3. Symmetric Design**
- Discriminator mirrors Generator structure
- Ensures balanced training between G and D

---

## Hyperparameter Guide

### Core Parameters

#### 1. `nz = 100` (Latent Vector Dimension)
- **Why 100?**: Optimal balance between expressiveness and computational efficiency
- **Encoding capacity**: Can represent facial shape, features, hairstyle, expression, pose
- **Empirically validated**: DCGAN paper standard

#### 2. `ngf = ndf = 64` (Feature Map Size)
- **Why 64?**: Sufficient capacity without excessive memory usage
- **GPU friendly**: Works well on 8GB+ GPUs with batch_size=128
- **Training stability**: Balanced parameter count prevents overfitting

#### 3. `nc = 3` (RGB Channels)
- **Data-driven**: CelebA is RGB color images
- **Realism**: Color images more realistic than grayscale

#### 4. Image Size: 64×64
- **Quality vs efficiency**: Good balance for face generation
- **Computational cost**: Reasonable training time on modern GPUs

### Training Parameters

```python
batch_size = 128      # Optimal for GPU utilization
learning_rate = 2e-4  # Standard DCGAN learning rate
epochs = 50          # Sufficient for convergence
beta1 = 0.5          # Adam optimizer parameter
beta2 = 0.999        # Adam optimizer parameter
```

### Parameter Impact

| Parameter | Low Value | Optimal | High Value |
|-----------|-----------|---------|------------|
| `nz` | 50 (quality ↓) | 100 ✅ | 200 (overfitting) |
| `ngf/ndf` | 32 (blurry) | 64 ✅ | 128 (memory ↑) |
| `img_size` | 32 (fast, low quality) | 64 ✅ | 128 (needs strong GPU) |

---

## Channel Reduction Explained

### Generator Channel Progression

```python
100-dim noise
    ↓ Linear: nn.Linear(100, 64*8*4*4)
4×4×512   ← Starting channels
    ↓ ConvTranspose2d(512→256)
8×8×256   
    ↓ ConvTranspose2d(256→128)
16×16×128 
    ↓ ConvTranspose2d(128→64)
32×32×64  
    ↓ ConvTranspose2d(64→3)
64×64×3   ← Final RGB output
```

### Why This Pattern?

1. **Information Refinement**: 
   - Early layers: Many channels for abstract features
   - Later layers: Fewer channels for specific details
   - Final layer: Only 3 channels for RGB

2. **Computational Efficiency**:
   - Parameter count grows quadratically with channels
   - Reducing channels saves memory and computation

3. **Spatial Expansion**:
   - Channels decrease while spatial size increases
   - Maintains information balance

### Why 512 Instead of 1024?

- ✅ Lower memory usage (4× less)
- ✅ Faster training
- ✅ Sufficient for 64×64 images
- ✅ More stable training

---

## MNIST vs CelebA Comparison

### Architecture Differences

| Aspect | MNIST GAN | CelebA GAN |
|--------|-----------|------------|
| **Network Type** | Fully Connected | Convolutional (DCGAN) |
| **Image Size** | 28×28 | 64×64 |
| **Channels** | 1 (grayscale) | 3 (RGB) |
| **Parameters** | Hardcoded sizes | Parameterized (ngf, ndf) |
| **Complexity** | Simple | Complex |

### Parameter Comparison

**Same Parameters:**
- `z_dim/nz = 100`
- `batch_size = 128`
- `learning_rate = 2e-4`
- `epochs = 50`

**Different Parameters:**

```python
# MNIST GAN (Simple)
class Config:
    z_dim = 100
    # No ngf, ndf, nc needed (FC network)

# CelebA GAN (DCGAN)
class Config:
    nz = 100      # Latent dimension
    ngf = 64      # Generator features
    ndf = 64      # Discriminator features
    nc = 3        # RGB channels
    img_size = 64 # Image size
```

### Why Different Architectures?

1. **Data Complexity**:
   - MNIST: 784 pixels, simple patterns
   - CelebA: 12,288 pixels, complex faces

2. **Network Choice**:
   - MNIST: FC network sufficient
   - CelebA: Needs CNN for spatial relationships

3. **Learning Path**:
   - Start with MNIST to understand GAN basics
   - Progress to CelebA for real-world complexity

---

## Key Design Principles

1. **Follow DCGAN Standards**: Proven architecture from research
2. **Symmetric Design**: Generator and Discriminator mirror each other
3. **Parameter Efficiency**: Convolutions more efficient than FC layers
4. **GPU Friendly**: Balanced memory usage and computation
5. **Theoretically Sound**: Every choice has solid basis

---

## References

- Radford, A., et al. (2015). [Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434). ICLR.
- Goodfellow, I., et al. (2014). [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661). NIPS.

