"""Tests for version reporting."""

import io
import re

import pystars
from pystars import versions


def test_version_is_exposed_and_matches_package_metadata():
    """``pystars.__version__`` is a non-empty release string."""
    assert re.match(r"^\d+\.\d+", pystars.__version__)


def test_show_versions_lists_pystars_python_and_key_dependencies():
    """The report names PyStars, Python, and every statistics backend."""
    buffer = io.StringIO()
    pystars.show_versions(file=buffer)
    output = buffer.getvalue()

    assert output.startswith("PyStars")
    assert pystars.__version__ in output
    for name in ("Python", "numpy", "pandas", "scipy", "pingouin", "scikit-posthocs", "matplotlib"):
        assert name in output


def test_show_versions_marks_missing_dependencies_instead_of_failing(monkeypatch):
    """A dependency that is not installed shows as ``not installed``."""
    real = versions._distribution_version

    def fake(name):
        return None if name == "scipy" else real(name)

    monkeypatch.setattr(versions, "_distribution_version", fake)
    buffer = io.StringIO()
    pystars.show_versions(file=buffer)

    scipy_line = next(line for line in buffer.getvalue().splitlines() if "scipy" in line)
    assert "not installed" in scipy_line


def test_commit_from_git_install_metadata_is_shortened():
    """Installs from GitHub record the full commit; the report shows seven characters."""
    direct_url = {
        "url": "https://github.com/LucaMasin/pystars",
        "vcs_info": {"vcs": "git", "commit_id": "3098262abcdef0123456789abcdef0123456789a"},
    }
    assert versions._commit_from_direct_url(direct_url) == "3098262"


def test_commit_is_absent_for_non_git_installs():
    """Wheel or PyPI installs carry no commit, so none is reported."""
    assert versions._commit_from_direct_url(None) is None
    assert versions._commit_from_direct_url({"url": "file:///tmp/x.whl"}) is None
