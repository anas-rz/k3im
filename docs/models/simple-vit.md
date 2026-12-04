# Simple ViT

A cleaned-up ViT: fixed sin-cos position embeddings and global average pooling instead of a class token. Fewer moving parts, trains reliably, and is the recommended first baseline.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Vision Transformers |
| **Data shapes** | `1D` `2D` `3D` |
| **Paper** | [Better plain ViT baselines for ImageNet-1k](https://arxiv.org/abs/2205.01580) · Beyer et al., 2022 |

</div>

## Usage

=== "1D signals"

    Input shape: `(batch, seq_len, channels)`

    ```python
    from k3im.simple_vit_1d import SimpleViT1DModel

    model = SimpleViT1DModel(
        seq_len=500,
        patch_size=20,
        num_classes=10,
        dim=32,
        depth=3,
        heads=8,
        mlp_dim=64,
        channels=1,
    )
    ```

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.simple_vit import SimpleViT

    model = SimpleViT(
        image_size=224,
        patch_size=16,
        num_classes=1000,
        dim=512,
        depth=6,
        heads=8,
        mlp_dim=1024,
    )
    ```

=== "3D volumes"

    Input shape: `(batch, depth, height, width, channels)`

    ```python
    from k3im.simple_vit_3d import SimpleViT3DModel

    model = SimpleViT3DModel(
        image_size=64,
        image_patch_size=16,
        frames=16,
        frame_patch_size=4,
        num_classes=10,
        dim=128,
        depth=4,
        heads=4,
        mlp_dim=256,
    )
    ```

## API reference

::: k3im.simple_vit_1d.SimpleViT1DModel

::: k3im.simple_vit.SimpleViT

::: k3im.simple_vit_3d.SimpleViT3DModel
