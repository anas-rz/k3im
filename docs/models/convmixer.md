# ConvMixer

Keeps the isotropic patch-based design of ViT and MLP-Mixer but mixes with plain depthwise (spatial) and pointwise (channel) convolutions. Very simple and strong on small data.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Convolutional hybrids |
| **Data shapes** | `1D` `2D` `3D` |
| **Paper** | [Patches Are All You Need?](https://arxiv.org/abs/2201.09792) · Trockman & Kolter, 2022 |

</div>

## Usage

=== "1D signals"

    Input shape: `(batch, seq_len, channels)`

    ```python
    from k3im.convmixer_1d import ConvMixer1DModel

    model = ConvMixer1DModel(
        seq_len=500,
        n_features=1,
        filters=128,
        depth=4,
        kernel_size=15,
        patch_size=4,
        num_classes=10,
    )
    ```

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.convmixer import ConvMixer

    model = ConvMixer(
        image_size=224,
        filters=256,
        depth=8,
        kernel_size=5,
        patch_size=7,
        num_classes=1000,
    )
    ```

=== "3D volumes"

    Input shape: `(batch, depth, height, width, channels)`

    ```python
    from k3im.convmixer_3d import ConvMixer3DModel

    model = ConvMixer3DModel(
        image_size=64,
        num_frames=16,
        filters=128,
        depth=4,
        kernel_size=5,
        kernel_depth=3,
        patch_size=4,
        patch_depth=2,
        num_classes=10,
    )
    ```

## API reference

::: k3im.convmixer_1d.ConvMixer1DModel

::: k3im.convmixer.ConvMixer

::: k3im.convmixer_3d.ConvMixer3DModel
