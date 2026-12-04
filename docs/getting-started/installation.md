# Installation

K3IM needs Python 3.9+ and Keras 3. It doesn't install a deep-learning backend for you unless you ask for one.

## Install

=== "With a backend"

    ```bash
    pip install -U "k3im[jax]"         # or k3im[torch], k3im[tensorflow]
    ```

    The extras install CPU builds (`jax[cpu]`, `torch` + `torchvision`, `tensorflow-cpu`). For GPU, install the backend yourself first by following its own instructions, then install plain `k3im`.

=== "Backend already installed"

    ```bash
    pip install -U k3im
    ```

=== "From source"

    ```bash
    git clone https://github.com/anas-rz/k3im.git
    cd k3im
    pip install -e ".[dev]"
    ```

## Choose a backend

Keras 3 runs the same model code on JAX, PyTorch or TensorFlow. Pick one with the `KERAS_BACKEND` environment variable:

=== "In Python"

    ```python
    import os
    os.environ["KERAS_BACKEND"] = "jax"  # "jax", "torch" or "tensorflow"

    import keras  # must come after the line above
    import k3im
    ```

=== "In the shell"

    ```bash
    export KERAS_BACKEND=torch
    python train.py
    ```

!!! warning "Set the backend before the first `import keras`"
    Keras reads `KERAS_BACKEND` once, when it's first imported, and that includes imports through `k3im`. Setting it later has no effect. In a notebook, restart the kernel to switch.

If you don't set it, Keras uses TensorFlow (or whatever `~/.keras/keras.json` says).

## Check it works

```python
import keras
from k3im.simple_vit import SimpleViT

print("Backend:", keras.backend.backend())
model = SimpleViT(image_size=32, patch_size=8, num_classes=10,
                  dim=64, depth=2, heads=4, mlp_dim=128)
print(model(keras.random.uniform((2, 32, 32, 3))).shape)  # (2, 10)
```

Next: [Quickstart →](quickstart.md)
