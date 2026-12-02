"""Platform defaults for the Webots launcher."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from webots_runner import default_home  # noqa: E402


def test_environment_override_is_used(monkeypatch, tmp_path):
    monkeypatch.setenv("WEBOTS_HOME", str(tmp_path))
    assert default_home() == tmp_path


def test_app_bundle_override_is_kept(monkeypatch, tmp_path):
    bundle = tmp_path / "Webots.app"
    monkeypatch.setenv("WEBOTS_HOME", str(bundle))
    assert default_home() == bundle


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS bundle layout")
def test_contents_override_is_folded_into_the_bundle(monkeypatch, tmp_path):
    bundle = tmp_path / "Webots.app"
    monkeypatch.setenv("WEBOTS_HOME", str(bundle / "Contents"))
    assert default_home() == bundle


def test_default_follows_the_platform(monkeypatch):
    monkeypatch.delenv("WEBOTS_HOME", raising=False)
    home = default_home()
    if sys.platform == "darwin":
        assert home == Path("/Applications/Webots.app")
    elif sys.platform == "win32":
        assert home == Path("C:/Program Files/Webots")
    else:
        assert home == Path("/usr/local/webots")
