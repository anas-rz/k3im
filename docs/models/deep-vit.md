# DeepViT

Adds re-attention, a learnable mix of attention maps across heads, so attention doesn't collapse to the same pattern as the model gets deeper.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Vision Transformers |
| **Data shapes** | `2D` |
| **Paper** | [DeepViT: Towards Deeper Vision Transformer](https://arxiv.org/abs/2103.11886) · Zhou et al., 2021 |

</div>

## Usage

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.deepvit import DeepViT

    model = DeepViT(
        image_size=224,
        patch_size=16,
        num_classes=1000,
        dim=384,
        depth=16,
        heads=12,
        mlp_dim=1536,
    )
    ```

## API reference

::: k3im.deepvit.DeepViT
