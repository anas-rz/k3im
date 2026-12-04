# TokenLearner

Inserts a TokenLearner module that learns to compress many patch tokens into a handful of adaptive tokens, cutting the cost of every layer after it.

<div class="k3-meta" markdown>

| | |
|---|---|
| **Family** | Vision Transformers |
| **Data shapes** | `2D` |
| **Paper** | [TokenLearner: What Can 8 Learned Tokens Do for Images and Videos?](https://arxiv.org/abs/2106.11297) · Ryoo et al., 2021 |

</div>

## Usage

=== "2D images"

    Input shape: `(batch, height, width, channels)`

    ```python
    from k3im.token_learner import ViTokenLearner

    model = ViTokenLearner(
        image_size=224,
        patch_size=16,
        num_classes=1000,
        dim=512,
        depth=6,
        heads=8,
        mlp_dim=1024,
        token_learner_units=8,
    )
    ```

## API reference

::: k3im.token_learner.ViTokenLearner
