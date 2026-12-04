# Swin Transformer

A hierarchical Transformer that computes attention inside local windows and shifts the windows between layers so information flows across them. Cost grows linearly with image size, which suits high-resolution inputs.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Vision Transformers |
| **Data shapes** | `2D` |
| **Paper** | [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030) · Liu et al., 2021 |

</div>

## Usage

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.swint import SwinTModel

    model = SwinTModel(
        img_size=224,
        patch_size=4,
        embed_dim=96,
        num_heads=4,
        window_size=7,
        num_mlp=256,
        qkv_bias=True,
        dropout_rate=0.1,
        shift_size=3,
        num_classes=1000,
    )
    ```

## API reference

::: k3im.swint.SwinTModel
