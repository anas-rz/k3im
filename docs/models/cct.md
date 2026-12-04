# Compact Convolutional Transformer (CCT)

Replaces patchify with a small convolutional tokenizer and the class token with attention-based sequence pooling. Built to train from scratch on small datasets with few parameters.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Convolutional hybrids |
| **Data shapes** | `1D` `2D` `3D` |
| **Paper** | [Escaping the Big Data Paradigm with Compact Transformers](https://arxiv.org/abs/2104.05704) · Hassani et al., 2021 |

</div>

## Usage

=== "1D signals"

    Input shape: `(batch, seq_len, channels)`

    ```python
    from k3im.cct_1d import CCT_1DModel

    model = CCT_1DModel(
        input_shape=(500, 1),
        num_heads=4,
        projection_dim=154,
        kernel_size=10,
        stride=15,
        padding=5,
        transformer_units=[154],
        stochastic_depth_rate=0.5,
        transformer_layers=1,
        num_classes=4,
    )
    ```

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.cct import CCT

    model = CCT(
        input_shape=(224, 224, 3),
        num_heads=8,
        projection_dim=64,
        kernel_size=3,
        stride=1,
        padding=1,
        transformer_units=[128, 64],  # last value must equal projection_dim
        stochastic_depth_rate=0.1,
        transformer_layers=2,
        num_classes=1000,
    )
    ```

=== "3D volumes"

    Input shape: `(batch, depth, height, width, channels)`

    ```python
    from k3im.cct_3d import CCT3DModel

    model = CCT3DModel(
        input_shape=(16, 64, 64, 3),  # (depth/frames, height, width, channels)
        num_heads=4,
        projection_dim=128,
        kernel_size=3,
        stride=2,
        padding=1,
        transformer_units=[256, 128],  # last value must equal projection_dim
        stochastic_depth_rate=0.1,
        transformer_layers=2,
        num_classes=10,
    )
    ```

## API reference

::: k3im.cct_1d.CCT_1DModel

::: k3im.cct.CCT

::: k3im.cct_3d.CCT3DModel
