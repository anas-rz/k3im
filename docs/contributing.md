# Contributing

Is a paper missing, or is an architecture available in 2D when you need it in 1D or 3D? Contributions are welcome. Issues and pull requests go to [github.com/anas-rz/k3im](https://github.com/anas-rz/k3im).

## Set up

```bash
git clone https://github.com/anas-rz/k3im.git && cd k3im
pip install -e ".[dev,docs]"
pip install "jax[cpu]"  # and/or torch, tensorflow-cpu
```

## Run the tests

CI runs the whole suite on JAX, PyTorch and TensorFlow. Run it against at least one backend before you open a PR:

```bash
KERAS_BACKEND=jax pytest              # repeat with torch / tensorflow
KERAS_BACKEND=jax pytest -m smoke     # fast: build, forward pass, output shape
KERAS_BACKEND=jax pytest -m training  # compile, one training step, weights change
```

The suite also executes every Python example in `README.md` and in these docs, so broken examples fail CI.

## Adding a model

1. **Put the code in one module** under `k3im/`, for example `k3im/my_model.py` or `k3im/my_model_1d.py`. It should expose a function that returns a `keras.Model`, takes `num_classes`, and outputs logits.
2. **Write a Google-style docstring** with an `Args:` section, so the API reference renders properly. Use plain parameter names, not names in backticks.
3. **Add two tests** to the matching `tests/test_*d_models.py` file, using the helpers in `tests/conftest.py`: `assert_model_smoke_shape` and `assert_model_trains`. Keep the sizes tiny.
4. **Document it.** Add a page under `docs/models/` (copy an existing one), list it in `nav` in `mkdocs.yml`, and add a row to `docs/models/index.md`.
5. **Credit your sources.** Link the paper and any reference implementation you ported in the module docstring.

## Preview the docs

```bash
mkdocs serve
```

Then open <http://127.0.0.1:8000>.
