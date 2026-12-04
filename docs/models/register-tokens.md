# ViT with Register Tokens

Simple ViT plus a few extra learnable "register" tokens that are discarded at the output. They give the model scratch space and remove the high-norm artifact tokens that otherwise appear in attention maps.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Vision Transformers |
| **Data shapes** | `2D` |
| **Paper** | [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588) · Darcet et al., 2023 |

</div>

## Usage

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.simple_vit_with_register_tokens import SimpleViT_RT

    model = SimpleViT_RT(
        image_size=224,
        patch_size=16,
        num_classes=1000,
        dim=512,
        depth=6,
        heads=8,
        mlp_dim=1024,
        num_register_tokens=4,
    )
    ```

## API reference

::: k3im.simple_vit_with_register_tokens.SimpleViT_RT
