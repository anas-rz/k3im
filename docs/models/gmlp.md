# gMLP

An MLP model with a Spatial Gating Unit: a linear projection across patches gates the features element-wise, giving cross-patch interaction without attention.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Attention-free & linear-cost |
| **Data shapes** | `1D` `2D` `3D` |
| **Paper** | [Pay Attention to MLPs](https://arxiv.org/abs/2105.08050) · Liu et al., 2021 |

</div>

## Usage

=== "1D signals"

    Input shape: `(batch, seq_len, channels)`

    ```python
    from k3im.gmlp_1d import gMLP1DModel

    model = gMLP1DModel(
        seq_len=500,
        patch_size=20,
        num_classes=10,
        dim=64,
        depth=4,
        channels=1,
    )
    ```

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.gmlp import gMLPModel

    model = gMLPModel(
        image_size=224,
        patch_size=16,
        embedding_dim=256,
        num_blocks=6,
        dropout_rate=0.1,
        num_classes=1000,
    )
    ```

=== "3D volumes"

    Input shape: `(batch, depth, height, width, channels)`

    ```python
    from k3im.gmlp_3d import gMLP3DModel

    model = gMLP3DModel(
        image_size=64,
        image_patch_size=16,
        frames=16,
        frame_patch_size=4,
        num_classes=10,
        dim=128,
        depth=4,
        hidden_units=128,
        dropout_rate=0.1,
    )
    ```

## API reference

::: k3im.gmlp_1d.gMLP1DModel

::: k3im.gmlp.gMLPModel

::: k3im.gmlp_3d.gMLP3DModel
