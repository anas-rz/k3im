# FNet

Swaps self-attention for a parameter-free Fourier transform along the patch and feature axes. Mixing costs O(n log n) and adds no weights.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Attention-free & linear-cost |
| **Data shapes** | `1D` `2D` `3D` |
| **Paper** | [FNet: Mixing Tokens with Fourier Transforms](https://arxiv.org/abs/2105.03824) · Lee-Thorp et al., 2021 |

</div>

## Usage

=== "1D signals"

    Input shape: `(batch, seq_len, channels)`

    ```python
    from k3im.fnet_1d import FNet1DModel

    model = FNet1DModel(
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
    from k3im.fnet import FNetModel

    model = FNetModel(
        image_size=224,
        patch_size=16,
        embedding_dim=256,
        num_blocks=4,
        dropout_rate=0.1,
        num_classes=1000,
    )
    ```

=== "3D volumes"

    Input shape: `(batch, depth, height, width, channels)`

    ```python
    from k3im.fnet_3d import FNet3DModel

    model = FNet3DModel(
        image_size=64,
        image_patch_size=16,
        frames=16,
        frame_patch_size=4,
        num_classes=10,
        dim=128,
        depth=4,
        hidden_units=128,  # must equal dim
        dropout_rate=0.1,
        channels=3,
    )
    ```

## API reference

::: k3im.fnet_1d.FNet1DModel

::: k3im.fnet.FNetModel

::: k3im.fnet_3d.FNet3DModel
