# CaiT

Class-Attention in Image Transformers. Patches first attend to each other only; a separate, shallow class-attention stage then summarizes them into the class token. This decoupling makes much deeper ViTs stable to train.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Vision Transformers |
| **Data shapes** | `1D` `2D` `3D` |
| **Paper** | [Going deeper with Image Transformers](https://arxiv.org/abs/2103.17239) · Touvron et al., 2021 |

</div>

## Usage

=== "1D signals"

    Input shape: `(batch, seq_len, channels)`

    ```python
    from k3im.cait_1d import CAiT_1DModel

    model = CAiT_1DModel(
        seq_len=500,
        patch_size=20,
        num_classes=10,
        dim=64,
        dim_head=32,
        mlp_dim=64,
        depth=2,
        cls_depth=2,
        heads=4,
        channels=1,
    )
    ```

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.cait import CaiTModel

    model = CaiTModel(
        image_size=(224, 224),
        patch_size=(16, 16),
        num_classes=1000,
        dim=384,
        depth=24,
        heads=8,
        mlp_dim=1536,
        cls_depth=2,
        channels=3,
    )
    ```

=== "3D volumes"

    Input shape: `(batch, depth, height, width, channels)`

    ```python
    from k3im.cait_3d import CAiT3DModel

    model = CAiT3DModel(
        image_size=64,
        image_patch_size=16,
        frames=16,
        frame_patch_size=4,
        num_classes=10,
        dim=128,
        depth=4,
        cls_depth=2,
        heads=4,
        mlp_dim=256,
    )
    ```

## API reference

::: k3im.cait_1d.CAiT_1DModel

::: k3im.cait.CaiTModel

::: k3im.cait_3d.CAiT3DModel
