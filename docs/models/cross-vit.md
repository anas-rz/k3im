# CrossViT

Two ViT branches see the image at different patch sizes, and their class tokens exchange information through cross-attention. Captures fine and coarse detail at the same time.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Vision Transformers |
| **Data shapes** | `2D` |
| **Paper** | [CrossViT: Cross-Attention Multi-Scale Vision Transformer for Image Classification](https://arxiv.org/abs/2103.14899) · Chen et al., 2021 |

</div>

## Usage

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.cross_vit import CrossViT

    model = CrossViT(
        image_size=224,
        num_classes=1000,
        sm_dim=192,
        lg_dim=384,
        channels=3,
        sm_patch_size=16,  # both patch sizes must divide image_size
        lg_patch_size=32,
    )
    ```

## API reference

::: k3im.cross_vit.CrossViT
