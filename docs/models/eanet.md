# External Attention (EANet)

Replaces self-attention with attention against two small learnable memories shared across the dataset. Implemented as two linear layers plus normalization, with cost linear in the number of patches.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Attention-free & linear-cost |
| **Data shapes** | `1D` `2D` `3D` `Video` |
| **Paper** | [Beyond Self-attention: External Attention using Two Linear Layers for Visual Tasks](https://arxiv.org/abs/2105.02358) · Guo et al., 2021 |

</div>

## Usage

=== "1D signals"

    Input shape: `(batch, seq_len, channels)`

    ```python
    from k3im.eanet_1d import EANet1DModel

    model = EANet1DModel(
        seq_len=500,
        patch_size=20,
        num_classes=10,
        dim=96,
        depth=3,
        heads=32,
        mlp_dim=64,
        dim_coefficient=2,
        channels=1,
    )
    ```

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.eanet import EANet

    model = EANet(
        input_shape=(224, 224, 3),
        patch_size=16,
        embedding_dim=256,
        num_transformer_blocks=4,
        mlp_dim=512,
        num_heads=8,
        dim_coefficient=4,
        attention_dropout=0.1,
        projection_dropout=0.1,
        num_classes=1000,
    )
    ```

=== "3D volumes"

    Input shape: `(batch, depth, height, width, channels)`

    ```python
    from k3im.eanet3d import EANet3DModel

    model = EANet3DModel(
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

=== "Video"

    Input shape: `(batch, frames, height, width, channels)`

    ```python
    from k3im.video_eanet import VideoEANet

    model = VideoEANet(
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

::: k3im.eanet_1d.EANet1DModel

::: k3im.eanet.EANet

::: k3im.eanet3d.EANet3DModel

::: k3im.video_eanet.VideoEANet
