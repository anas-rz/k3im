# FocalNet

Focal modulation replaces self-attention: each token gathers context from progressively larger neighbourhoods with depthwise convolutions, then uses it to modulate its own features. Comes with 16 size presets, from `focalnet_kid` (for 28×28 experiments) to `focalnet_huge_fl4`.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Attention-free & linear-cost |
| **Data shapes** | `2D` |
| **Paper** | [Focal Modulation Networks](https://arxiv.org/abs/2203.11926) · Yang et al., 2022 |

</div>

## Usage

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.focalnet import focalnet_kid, focalnet_tiny_srf

    # Small testing model
    model_kid = focalnet_kid(img_size=28, in_channels=1, num_classes=10)

    # Tiny model with small receptive field
    model_tiny = focalnet_tiny_srf(img_size=224, num_classes=1000)
    ```

## API reference

::: k3im.focalnet.FocalNetModel

::: k3im.focalnet.focalnet_kid

::: k3im.focalnet.focalnet_tiny_srf
