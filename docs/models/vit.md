# Vision Transformer (ViT)

The original Vision Transformer: split the input into patches, embed them, prepend a learnable class token and run a standard Transformer encoder. The baseline almost every other model here builds on. The video version, ViViT, factorizes attention into a spatial encoder followed by a temporal encoder.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Vision Transformers |
| **Data shapes** | `1D` `2D` `3D` `Video` |
| **Paper** | [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) · Dosovitskiy et al., 2020<br>[ViViT: A Video Vision Transformer](https://arxiv.org/abs/2103.15691) · Arnab et al., 2021 |

</div>

## Usage

=== "1D signals"

    Input shape: `(batch, seq_len, channels)`

    ```python
    from k3im.vit_1d import ViT1DModel

    model = ViT1DModel(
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
    from k3im.vit import ViT

    model = ViT(
        image_size=(224, 224),
        patch_size=(16, 16),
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
    from k3im.vit_3d import ViT3DModel

    model = ViT3DModel(
        image_size=64,
        image_patch_size=16,
        frames=16,
        frame_patch_size=4,
        num_classes=10,
        dim=128,
        depth=4,
        heads=4,
        mlp_dim=256,
        pool="mean",
    )
    ```

=== "Video"

    Input shape: `(batch, frames, height, width, channels)`

    ```python
    from k3im.vivit import ViViT

    model = ViViT(
        image_size=64,
        image_patch_size=16,
        frames=16,
        frame_patch_size=2,
        num_classes=10,
        dim=128,
        spatial_depth=4,
        temporal_depth=4,
        heads=4,
        mlp_dim=256,
        channels=3,
        pool="cls",
    )
    ```

## API reference

::: k3im.vit_1d.ViT1DModel

::: k3im.vit.ViT

::: k3im.vit_3d.ViT3DModel

::: k3im.vivit.ViViT
