# Analysis environment

Routine analyses need PyStars and a plotting and statistics stack, not a copy of
the development tools. This page describes a setup with one locked environment
per computer that every notebook shares. To develop PyStars itself, see the
[Conda + uv environment guide](conda-uv-environment.md).

## Install from GitHub

PyStars is not on PyPI. The `pystars` name there belongs to an unrelated
project, so `uv add pystars` installs the wrong package. Install from GitHub
instead, pinned to a release tag:

```bash
uv add git+https://github.com/LucaMasin/pystars --tag v0.2.0
```

Replace the tag with the release you want. See the
[changelog](../CHANGELOG.md) for what each release contains. To follow the
latest development version, use `--branch main` instead of `--tag`.

## One environment per machine

Create a small uv project outside any cloud-synced folder, add your analysis
packages, and register a Jupyter kernel from it:

```bash
mkdir analysis-env && cd analysis-env
uv init --bare --python 3.11
uv python pin 3.11
uv add git+https://github.com/LucaMasin/pystars --tag v0.2.0
uv add seaborn ipykernel
uv run python -m ipykernel install --user --name analysis-env --display-name "Python (analysis-env)"
```

Then select that kernel in VS Code or Jupyter for any notebook, wherever the
notebook lives. Keep the project's `pyproject.toml`, `uv.lock`, and
`.python-version` in Git so other computers can recreate the same environment
with `uv sync --locked`. Never synchronize `.venv` through OneDrive or similar
services.

Add packages with `uv add` in this project, not with `%pip install` in a
notebook. The next `uv sync` removes anything it did not install.

## Record what produced a result

Call `show_versions()` in the last cell of a notebook:

```python
import pystars

pystars.show_versions()
```

```
PyStars          0.2.0 (git 1663dec)
Python           3.11.16
Platform         Linux-7.3.8-4-omarchy-x86_64-with-glibc2.44
numpy            2.4.6
pandas           3.0.3
scipy            1.17.1
pingouin         0.6.1
scikit-posthocs  0.14.0
matplotlib       3.11.0
rich             15.0.0
openpyxl         3.1.5
```

The saved output documents the PyStars release, the Git commit for installs
from GitHub, and the versions of the statistics backends. `pystars.__version__`
holds the release string alone.

For a publication, also note the commit of your environment project. Checking
out that commit and running `uv sync --locked` rebuilds the same environment.
