# Building your own model

Every K3IM model is assembled from ordinary Keras layers plus a few reusable pieces: tokenizers, positional embeddings, attention variants, mixers and pooling layers. They are all listed in the [layers reference](../reference/layers.md), and you can import them directly to build your own architecture.

## Example: a compact 1D transformer

This combines a convolutional patch embedding, K3IM's fixed sin-cos positional embedding, standard attention blocks with K3IM's `FeedForward`, and CCT's attention-based `SequencePooling`:

```python
import keras
from keras import layers
from k3im.commons import FeedForward, posemb_sincos_1d
from k3im.cct_1d import SequencePooling

def TinySignalTransformer(seq_len, channels, num_classes, dim=64, depth=2, heads=4):
    inputs = keras.Input((seq_len, channels))
    x = layers.Conv1D(dim, kernel_size=16, strides=16)(inputs)  # patchify
    x = x + posemb_sincos_1d(x)
    for _ in range(depth):
        h = layers.LayerNormalization()(x)
        x = x + layers.MultiHeadAttention(heads, dim // heads)(h, h)
        x = x + FeedForward(dim, dim * 2)(x)
    x = layers.LayerNormalization()(x)
    x = SequencePooling()(x)
    return keras.Model(inputs, layers.Dense(num_classes)(x))

model = TinySignalTransformer(seq_len=512, channels=3, num_classes=5)
model.summary()
```

## Where to look

| You want | Layer | Module |
|---|---|---|
| A transformer MLP block | `FeedForward` | `k3im.commons` |
| Fixed 1D positional embeddings | `posemb_sincos_1d` | `k3im.commons` |
| Learnable position embeddings | `PositionEmbedding` | `k3im.cct` |
| A convolutional tokenizer | `CCTTokenizer1D`, `CCTTokenizer3D` | `k3im.cct_1d`, `k3im.cct_3d` |
| Attention pooling instead of a class token | `SequencePooling` | `k3im.cct_1d` |
| Linear-cost attention | `ExternalAttention` | `k3im.eanet_1d` |
| Fewer tokens, adaptively | `TokenLearner` | `k3im.token_learner` |
| Register tokens | `RegisterTokens` | `k3im.simple_vit_with_register_tokens` |
| Attention-free mixing | `MLPMixerLayer`, `gMLPLayer`, `FNetLayer`, `FocalModulation` | see the [reference](../reference/layers.md) |
| Stochastic depth | `DropPath` | `k3im.mlp_mixer` |

Reading a model's source is often the quickest way to see how these fit together. Each architecture is a single short module, linked under "Source code" on every API entry.
