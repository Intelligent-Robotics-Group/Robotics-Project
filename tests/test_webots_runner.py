"""Platform defaults and command construction for the Webots launcher."""

import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from webots_runner import build_command, default_home, free_port, platform_paths  # noqa: E402


def test_free_port_skips_an_occupied_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        taken = busy.getsockname()[1]
        assert free_port(taken) != taken


def test_environment_override_is_used(monkeypatch):
    monkeypatch.setenv("WEBOTS_HOME", "/opt/Webots")
    assert default_home() == Path("/opt/Webots")


def test_app_bundle_override_is_kept(monkeypatch):
    monkeypatch.setenv("WEBOTS_HOME", "/Applications/Webots.app")
    assert default_home() == Path("/Applications/Webots.app")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS bundle layout")
def test_contents_override_is_folded_into_the_bundle(monkeypatch):
    monkeypatch.setenv("WEBOTS_HOME", "/Applications/Webots.app/Contents")
    assert default_home() == Path("/Applications/Webots.app")


def test_default_follows_the_platform(monkeypatch):
    monkeypatch.delenv("WEBOTS_HOME", raising=False)
    home = default_home()
    if sys.platform == "darwin":
        assert home == Path("/Applications/Webots.app")
    elif sys.platform == "win32":
        assert home == Path("C:/Program Files/Webots")
    else:
        assert home == Path("/usr/local/webots")


def test_linux_paths_and_command():
    simulator, launcher, binary = platform_paths("linux", Path("/usr/local/webots"))
    assert simulator == Path("/usr/local/webots/webots")
    assert launcher == Path("/usr/local/webots/webots-controller")
    assert binary is None
    command = build_command("linux", simulator, "world.wbt")
    assert "--minimize" not in command
    assert command[-1] == "world.wbt"


def test_macos_paths_and_command():
    simulator, launcher, binary = platform_paths("darwin", Path("/Applications/Webots.app"))
    assert simulator == Path("/Applications/Webots.app/Contents/MacOS/webots")
    assert launcher == Path("/Applications/Webots.app/Contents/MacOS/webots-controller")
    assert binary is None
    assert "--minimize" not in build_command("darwin", simulator, "world.wbt")


def test_windows_paths_and_command():
    simulator, launcher, binary = platform_paths("win32", Path("C:/Program Files/Webots"))
    assert simulator.name == "webots-bin.exe"
    assert launcher.name == "webots-controller.exe"
    assert binary is not None and binary.name == "bin"
    assert "--minimize" in build_command("win32", simulator, "world.wbt")
    assert "--minimize" not in build_command("win32", simulator, "world.wbt", show=True)


def test_realtime_switches_the_mode():
    command = build_command("linux", Path("/x/webots"), "world.wbt", realtime=True)
    assert "--mode=realtime" in command
    assert "--mode=fast" not in command
