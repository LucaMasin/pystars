"""Version reporting for reproducible analyses."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import unquote, urlparse

_DEPENDENCIES = (
    "numpy",
    "pandas",
    "scipy",
    "pingouin",
    "scikit-posthocs",
    "matplotlib",
    "rich",
    "openpyxl",
)

_COMMIT_LENGTH = 7


def _distribution_version(name: str) -> str | None:
    """Return the installed version of a distribution, or None if it is missing."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _direct_url() -> dict[str, Any] | None:
    """Read the PEP 610 install record of PyStars, if the installer wrote one."""
    try:
        text = metadata.distribution("pystars").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    return json.loads(text) if text else None


def _commit_from_direct_url(direct_url: dict[str, Any] | None) -> str | None:
    """Extract a short commit hash from a PEP 610 record of a Git install."""
    if not direct_url:
        return None
    commit = direct_url.get("vcs_info", {}).get("commit_id")
    return commit[:_COMMIT_LENGTH] if commit else None


def _commit_from_checkout(direct_url: dict[str, Any] | None) -> str | None:
    """Ask Git for the commit of an editable install's source checkout."""
    if not direct_url or not direct_url.get("dir_info", {}).get("editable"):
        return None
    path = Path(unquote(urlparse(direct_url.get("url", "")).path))
    # Windows file URLs look like /C:/path; drop the leading slash.
    if len(path.parts) > 1 and path.parts[1].endswith(":"):
        path = Path(*path.parts[1:])
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", f"--short={_COMMIT_LENGTH}", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _pystars_commit() -> str | None:
    direct_url = _direct_url()
    return _commit_from_direct_url(direct_url) or _commit_from_checkout(direct_url)


__version__ = _distribution_version("pystars") or "unknown"


def show_versions(file: TextIO | None = None) -> None:
    """Print the versions of PyStars, Python, and the statistics backends.

    Call this in the last cell of a notebook so the saved output records which
    code produced the results. For installs from GitHub, the report includes
    the Git commit.

    Parameters
    ----------
    file : file-like, optional
        Destination for the report. Defaults to standard output.

    Returns
    -------
    None
        The report is written to ``file``.
    """
    out = file if file is not None else sys.stdout
    commit = _pystars_commit()
    pystars_version = f"{__version__} (git {commit})" if commit else __version__

    rows = [
        ("PyStars", pystars_version),
        ("Python", platform.python_version()),
        ("Platform", platform.platform()),
    ]
    for name in _DEPENDENCIES:
        rows.append((name, _distribution_version(name) or "not installed"))

    width = max(len(name) for name, _ in rows)
    for name, value in rows:
        print(f"{name:<{width}}  {value}", file=out)
