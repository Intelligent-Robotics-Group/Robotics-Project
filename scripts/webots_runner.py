"""Run an owned Webots instance and external Python controller without global settings."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def platform_paths(platform, home):
    """Return the simulator, the controller launcher and the extra binary directory."""
    home = Path(home)
    if platform == "win32":
        binary = home / "msys64/mingw64/bin"
        return binary / "webots-bin.exe", binary / "webots-controller.exe", binary
    if platform == "darwin":
        contents = home / "Contents"
        return contents / "MacOS/webots", contents / "MacOS/webots-controller", None
    return home / "webots", home / "webots-controller", None


def build_command(platform, simulator, world, *, port=1259, show=False, realtime=False):
    """Return the Webots argument list for this platform.

    ``--minimize`` only exists on Windows; passing it elsewhere makes Webots reject
    the command line. macOS and Linux still need a display, so callers either run
    with ``show`` from a desktop session or under a virtual display.
    """
    command = [
        str(simulator),
        "--batch",
        "--stdout",
        "--stderr",
        f"--port={port}",
        "--mode=realtime" if realtime else "--mode=fast",
    ]
    if not show and platform == "win32":
        command.append("--minimize")
    command.append(str(world))
    return command


def free_port(preferred=1259, span=20):
    """Return the first free localhost port, starting from ``preferred``.

    Batch runs and parallel shells both need their own Webots instance, so a busy
    default port should not abort the run.
    """
    for candidate in range(preferred, preferred + span):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            return candidate
    raise RuntimeError(f"no free port between {preferred} and {preferred + span}")


def run_webots(
    home,
    world,
    controller,
    arguments,
    output,
    *,
    port=1259,
    show=False,
    realtime=False,
    timeout=240,
):
    requested = port
    port = free_port(port)
    if port != requested:
        print(f"port {requested} is busy; using {port}", file=sys.stderr)
    home = Path(home).resolve()
    env = os.environ.copy()
    simulator, launcher, binary = platform_paths(sys.platform, home)
    if binary is not None:
        env["PATH"] = os.pathsep.join([str(binary), str(binary / "cpp"), env.get("PATH", "")])
        profile = output / "profile"
        (profile / "Temp").mkdir(parents=True, exist_ok=True)
        env["LOCALAPPDATA"] = str(profile)
    controller_root = home
    if sys.platform == "darwin":
        # The python controller appends "Contents/lib/..." to WEBOTS_HOME, so the
        # bundle root is the value it expects. The executables live one level down.
        controller_root = home / "Contents"
    if not simulator.is_file() or not launcher.is_file():
        raise FileNotFoundError("Webots executable not found; specify --webots-home")
    controller_python = controller_root / "lib/controller/python"
    env["WEBOTS_HOME"] = str(home)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), str(controller_python), env.get("PYTHONPATH", "")]
    )
    env["PYTHONIOENCODING"] = "utf-8"
    # Controllers use this explicit interpreter instead of a machine-specific runtime.ini.
    controller_command = [
        str(launcher),
        f"--port={port}",
        sys.executable,
        str(controller),
        *map(str, arguments),
    ]
    command = build_command(sys.platform, simulator, world, port=port, show=show, realtime=realtime)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with (output / "webots.log").open("w", encoding="utf-8") as log:
        simulation = subprocess.Popen(
            command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=flags
        )
        control = None
        try:
            time.sleep(2)
            if simulation.poll() is not None:
                raise RuntimeError(f"Webots exited {simulation.returncode}; inspect webots.log")
            control = subprocess.Popen(
                controller_command,
                env=env,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )
            return control.wait(timeout=timeout)
        finally:
            for process in (control, simulation):
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()


def default_home():
    """Return the Webots installation for this platform, honouring WEBOTS_HOME."""
    override = os.environ.get("WEBOTS_HOME")
    if override:
        home = Path(override)
        if home.suffix == ".app":
            return home
        if home.name == "Contents" and home.parent.suffix == ".app":
            return home.parent
        return home
    if sys.platform == "darwin":
        return Path("/Applications/Webots.app")
    if sys.platform == "win32":
        return Path("C:/Program Files/Webots")
    return Path("/usr/local/webots")
