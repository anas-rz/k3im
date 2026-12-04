---
hide:
  - toc
---

# Model catalog

K3IM has **38 models** built from **17 architectures**. Most architectures come in more than one data shape. Every model is a function that returns a `keras.Model`, takes its input sizes as arguments and outputs **logits**.

!!! tip "Not sure where to start?"
    Read [Choosing a model](../getting-started/choosing-a-model.md), or start with [Simple ViT](simple-vit.md).

## Vision Transformers

| Architecture | 1D signals | 2D images | 3D volumes | Video |
|---|---|---|---|---|
| [Vision Transformer (ViT)](vit.md) | `ViT1DModel` | `ViT` | `ViT3DModel` | `ViViT` |
| [Simple ViT](simple-vit.md) | `SimpleViT1DModel` | `SimpleViT` | `SimpleViT3DModel` |  |
| [CaiT](cait.md) | `CAiT_1DModel` | `CaiTModel` | `CAiT3DModel` |  |
| [CrossViT](cross-vit.md) |  | `CrossViT` |  |  |
| [DeepViT](deep-vit.md) |  | `DeepViT` |  |  |
| [Swin Transformer](swin.md) |  | `SwinTModel` |  |  |
| [TokenLearner](token-learner.md) |  | `ViTokenLearner` |  |  |
| [ViT with Register Tokens](register-tokens.md) |  | `SimpleViT_RT` |  |  |
| [ViT with Patch Dropout](patch-dropout.md) |  | `SimpleViTPD` |  |  |
| [Simple ViT with FFT](simple-vit-fft.md) |  | `SimpleViTFFT` |  |  |

## Convolutional hybrids

| Architecture | 1D signals | 2D images | 3D volumes | Video |
|---|---|---|---|---|
| [Compact Convolutional Transformer (CCT)](cct.md) | `CCT_1DModel` | `CCT` | `CCT3DModel` |  |
| [ConvMixer](convmixer.md) | `ConvMixer1DModel` | `ConvMixer` | `ConvMixer3DModel` |  |

## Attention-free & linear-cost

| Architecture | 1D signals | 2D images | 3D volumes | Video |
|---|---|---|---|---|
| [MLP-Mixer](mlp-mixer.md) | `Mixer1DModel` | `MlpMixer` | `MLPMixer3DModel` | `VideoMixerModel` |
| [gMLP](gmlp.md) | `gMLP1DModel` | `gMLPModel` | `gMLP3DModel` |  |
| [FNet](fnet.md) | `FNet1DModel` | `FNetModel` | `FNet3DModel` |  |
| [External Attention (EANet)](eanet.md) | `EANet1DModel` | `EANet` | `EANet3DModel` | `VideoEANet` |
| [FocalNet](focalnet.md) |  | `FocalNetModel` |  |  |

## Input shapes

| Data shape | Input tensor |
|---|---|
| 1D signals | `(batch, seq_len, channels)` |
| 2D images | `(batch, height, width, channels)` |
| 3D volumes | `(batch, depth, height, width, channels)` |
| Video | `(batch, frames, height, width, channels)` |
