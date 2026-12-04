# Simple ViT with FFT

An experimental Simple ViT variant that adds a second patch branch computed from the image's Fourier transform, so the model sees both spatial and frequency-domain features. There is no dedicated paper; it builds on Simple ViT.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Vision Transformers |
| **Data shapes** | `2D` |
| **Paper** | [Better plain ViT baselines for ImageNet-1k](https://arxiv.org/abs/2205.01580) · Beyer et al., 2022 |

</div>

## Usage

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.simple_vit_with_fft import SimpleViTFFT

    model = SimpleViTFFT(
        image_size=224,
        patch_size=16,
        freq_patch_size=16,
        num_classes=1000,
        dim=512,
        depth=6,
        heads=8,
        mlp_dim=1024,
    )
    ```

## API reference

::: k3im.simple_vit_with_fft.SimpleViTFFT
