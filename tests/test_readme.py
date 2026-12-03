"""Execute every ```python block in README.md so the examples can't rot.

Blocks containing ``doc-test: network`` download weights and are skipped
unless K3IM_DOCTEST_NETWORK=1 is set.
"""
import os
import re
from pathlib import Path

import keras
import pytest

README = Path(__file__).resolve().parent.parent / "README.md"
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(), flags=re.S)


def _block_id(code):
    for line in code.splitlines():
        if line.startswith("from k3im"):
            return line.split()[1]
    return "block"


@pytest.mark.smoke
@pytest.mark.parametrize("code", BLOCKS, ids=[_block_id(b) for b in BLOCKS])
def test_readme_snippet_runs(code, monkeypatch):
    if "doc-test: network" in code and os.environ.get("K3IM_DOCTEST_NETWORK") != "1":
        pytest.skip("downloads pretrained weights; set K3IM_DOCTEST_NETWORK=1 to run")
    # Snippets may set KERAS_BACKEND; keras is already imported, so it has no
    # effect here. monkeypatch restores the environment afterwards.
    monkeypatch.setenv("KERAS_BACKEND", os.environ.get("KERAS_BACKEND", "tensorflow"))
    exec(compile(code, str(README), "exec"), {"__name__": "__readme__"})
    keras.backend.clear_session()


@pytest.mark.smoke
def test_readme_has_snippets():
    assert len(BLOCKS) >= 5
