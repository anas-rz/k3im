# MLP-Mixer

No attention and no convolutions: alternating MLPs mix information across patches (token mixing) and across features (channel mixing). The 2D version ships with ImageNet-pretrained presets; see [Pretrained weights](../guides/pretrained.md).

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Attention-free & linear-cost |
| **Data shapes** | `1D` `2D` `3D` `Video` |
| **Paper** | [MLP-Mixer: An all-MLP Architecture for Vision](https://arxiv.org/abs/2105.01601) · Tolstikhin et al., 2021 |

</div>

## Usage

=== "1D signals"

    Input shape: `(batch, seq_len, channels)`

    ```python
    from k3im.mlp_mixer_1d import Mixer1DModel

    model = Mixer1DModel(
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
    from k3im.mlp_mixer import MlpMixer

    model = MlpMixer(
        num_classes=1000,
        img_size=224,
        in_chans=3,
        patch_size=16,
        num_blocks=8,
        embed_dim=512,
    )
    ```

=== "3D volumes"

    Input shape: `(batch, depth, height, width, channels)`

    ```python
    from k3im.mlp_mixer_3d import MLPMixer3DModel

    model = MLPMixer3DModel(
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

=== "Video"

    Input shape: `(batch, frames, height, width, channels)`

    ```python
    from k3im.video_mixer import VideoMixerModel

    model = VideoMixerModel(
        image_size=64,
        image_patch_size=16,
        frames=16,
        frame_patch_size=2,
        num_classes=10,
        dim=128,
        spatial_depth=4,
        temporal_depth=4,
        mlp_dim=128,  # must equal dim
        channels=3,
    )
    ```

## API reference

::: k3im.mlp_mixer_1d.Mixer1DModel

::: k3im.mlp_mixer.MlpMixer

::: k3im.mlp_mixer.mixer_b16_224

::: k3im.mlp_mixer.mixer_l16_224

::: k3im.mlp_mixer_3d.MLPMixer3DModel

::: k3im.video_mixer.VideoMixerModel
