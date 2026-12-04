# ViT with Patch Dropout

Simple ViT that randomly drops a fraction of patch tokens during training. Acts as a regularizer and makes each training step cheaper; inference uses all patches.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Vision Transformers |
| **Data shapes** | `2D` |
| **Paper** | [PatchDropout: Economizing Vision Transformers Using Patch Dropout](https://arxiv.org/abs/2208.07220) · Liu et al., 2022 |

</div>

## Usage

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.vit_with_patch_dropout import SimpleViTPD

    model = SimpleViTPD(
        image_size=224,
        patch_size=16,
        num_classes=1000,
        dim=512,
        depth=6,
        heads=8,
        mlp_dim=1024,
        patch_dropout=0.25,
    )
    ```

## API reference

::: k3im.vit_with_patch_dropout.SimpleViTPD
