"""Execute every ```python block in README.md and docs/**/*.md so examples can't rot.

Blocks containing ``doc-test: network`` download weights and are skipped
unless K3IM_DOCTEST_NETWORK=1 is set. docs/index.md is skipped on purpose:
its snippet is an illustration that uses placeholder data (x_train).
"""
import os
import re
import textwrap
from pathlib import Path

import keras
import pytest

ROOT = Path(__file__).resolve().parent.parent
FILES = [ROOT / "README.md"] + sorted(
    p for p in (ROOT / "docs").rglob("*.md") if p.name != "index.md" or p.parent.name != "docs"
)
# Matches fenced python blocks, including ones indented inside content tabs.
FENCE = re.compile(r"^([ \t]*)```python\n(.*?)^\1```", re.S | re.M)


def _collect():
    params = []
    for path in FILES:
        rel = path.relative_to(ROOT).as_posix()
        for i, m in enumerate(FENCE.finditer(path.read_text())):
            code = textwrap.dedent(m.group(2))
            params.append(pytest.param(code, id=f"{rel}#{i}"))
    return params


EXAMPLES = _collect()


@pytest.mark.smoke
@pytest.mark.parametrize("code", EXAMPLES)
def test_doc_example_runs(code, monkeypatch, tmp_path):
    if "doc-test: network" in code and os.environ.get("K3IM_DOCTEST_NETWORK") != "1":
        pytest.skip("downloads pretrained weights; set K3IM_DOCTEST_NETWORK=1 to run")
    # Snippets may set KERAS_BACKEND; keras is already imported, so it has no
    # effect here. monkeypatch restores the environment afterwards.
    monkeypatch.setenv("KERAS_BACKEND", os.environ.get("KERAS_BACKEND", "tensorflow"))
    monkeypatch.chdir(tmp_path)  # snippets that save files write here
    exec(compile(code, "<doc example>", "exec"), {"__name__": "__doc_example__"})
    keras.backend.clear_session()


@pytest.mark.smoke
def test_examples_were_found():
    assert len(EXAMPLES) >= 40
