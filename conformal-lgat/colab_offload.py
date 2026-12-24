"""Helper CLI to offload powergridgnn / conformal-lgat compute to Google Colab.

Wraps the official `google-colab-cli` (`colab`) so you can provision a Colab VM,
sync your local code, install repo dependencies, run scripts remotely, pull back
generated data/models, and tear down the VM with simple commands.

Examples:
    python conformal-lgat/colab_offload.py up --gpu T4
    python conformal-lgat/colab_offload.py run sim/grids.py
    python conformal-lgat/colab_offload.py run sim/cascade.py
    python conformal-lgat/colab_offload.py pull data/dataset.pt conformal-lgat/data/dataset.pt
    python conformal-lgat/colab_offload.py stop
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent  # .../powergridgnn/conformal-lgat
REPO_ROOT = PROJECT_DIR.parent                 # .../powergridgnn
DEFAULT_SESSION = "powergrid"
REMOTE_PROJECT_DIR = "/content/powergridgnn/conformal-lgat"
REMOTE_TAR_PATH = "/content/_powergrid_sync.tar.gz"
REQUIREMENTS_FILE = PROJECT_DIR / "requirements-colab.txt"

SKIP_DIRS = {
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ipynb_checkpoints",
    "processed",
    "logs",
}
SYNC_SUFFIXES = {".py", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini"}


def find_colab_bin() -> str:
    """Locate the `colab` executable on PATH or in uv's default Windows/POSIX bin dir."""
    found = shutil.which("colab")
    if found:
        return found
    candidates = [
        Path.home() / ".local" / "bin" / "colab.exe",
        Path.home() / ".local" / "bin" / "colab",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    sys.exit(
        "Could not find `colab` CLI. Install it with: "
        "uv tool install --python 3.12 google-colab-cli"
    )


def run_colab(
    args: list[str],
    *,
    auth: str | None = None,
    stdin_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    cmd = [find_colab_bin()]
    if auth:
        cmd.extend(["--auth", auth])
    cmd.extend(args)
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    return subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        encoding="utf-8",
        env=env,
        check=check,
    )


def build_sync_tarball(tar_path: Path) -> list[str]:
    """Pack source files under conformal-lgat/ into a gzipped tarball."""
    packed: list[str] = []
    with tarfile.open(tar_path, "w:gz") as tf:
        for root, dirs, files in os.walk(PROJECT_DIR):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            root_path = Path(root)
            for fname in sorted(files):
                fpath = root_path / fname
                if fpath.suffix.lower() not in SYNC_SUFFIXES:
                    continue
                rel = fpath.relative_to(PROJECT_DIR).as_posix()
                tf.add(fpath, arcname=rel)
                packed.append(rel)
    return packed


def sync_code(session: str, auth: str | None = None) -> None:
    """Upload current source files to REMOTE_PROJECT_DIR on the Colab VM."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / "sync.tar.gz"
        packed = build_sync_tarball(tar_path)
        print(f"[colab-offload] Syncing {len(packed)} source files to {REMOTE_PROJECT_DIR} ...")
        run_colab(["upload", "-s", session, str(tar_path), REMOTE_TAR_PATH], auth=auth)

    extract_code = f"""
import os, tarfile
dst = {REMOTE_PROJECT_DIR!r}
tar_path = {REMOTE_TAR_PATH!r}
os.makedirs(dst, exist_ok=True)
os.makedirs(os.path.join(dst, "data"), exist_ok=True)
os.makedirs(os.path.join(dst, "models"), exist_ok=True)
with tarfile.open(tar_path, "r:gz") as tf:
    tf.extractall(dst)
os.remove(tar_path)
print("Synced to", dst)
""".strip()
    run_colab(["exec", "-s", session], auth=auth, stdin_text=extract_code)


def normalize_script_rel(script_arg: str) -> str:
    """Resolve a local script path to a POSIX path relative to conformal-lgat/."""
    raw = Path(script_arg)
    for base in (Path.cwd(), PROJECT_DIR, REPO_ROOT):
        candidate = (base / raw).resolve() if not raw.is_absolute() else raw.resolve()
        if candidate.is_file():
            try:
                return candidate.relative_to(PROJECT_DIR).as_posix()
            except ValueError as exc:
                raise SystemExit(
                    f"Script must live inside {PROJECT_DIR}: got {candidate}"
                ) from exc
    # Fall back to treating it as a remote relative path if not found locally
    cleaned = script_arg.replace("\\", "/").lstrip("/")
    if cleaned.startswith("conformal-lgat/"):
        cleaned = cleaned[len("conformal-lgat/") :]
    return cleaned


def resolve_remote_path(remote_arg: str) -> str:
    cleaned = remote_arg.replace("\\", "/")
    if cleaned.startswith("/"):
        return cleaned
    if cleaned.startswith("conformal-lgat/"):
        cleaned = cleaned[len("conformal-lgat/") :]
    return posixpath.join(REMOTE_PROJECT_DIR, cleaned)


def cmd_up(args: argparse.Namespace) -> None:
    new_args = ["new", "-s", args.session]
    if args.gpu:
        new_args.extend(["--gpu", args.gpu])
    if args.tpu:
        new_args.extend(["--tpu", args.tpu])
    if args.high_mem:
        new_args.append("--high-mem")

    print(f"[colab-offload] Provisioning Colab session '{args.session}' ...")
    run_colab(new_args, auth=args.auth)

    if not args.no_install and REQUIREMENTS_FILE.is_file():
        print(f"[colab-offload] Installing dependencies from {REQUIREMENTS_FILE.name} ...")
        run_colab(["install", "-s", args.session, "-r", str(REQUIREMENTS_FILE)], auth=args.auth)

    sync_code(args.session, auth=args.auth)
    print(f"[colab-offload] Session '{args.session}' is ready.")


def cmd_sync(args: argparse.Namespace) -> None:
    sync_code(args.session, auth=args.auth)


def cmd_run(args: argparse.Namespace) -> None:
    script_rel = normalize_script_rel(args.script)
    if not args.no_sync:
        sync_code(args.session, auth=args.auth)

    script_args = list(args.script_args)
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]

    runner_code = f"""
import os, runpy, sys

project_dir = {REMOTE_PROJECT_DIR!r}
script_rel = {script_rel!r}
script_args = {json.dumps(script_args)}

os.chdir(project_dir)
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

# Drop cached local project modules so freshly synced edits always reload
for mod_name in list(sys.modules):
    mod = sys.modules.get(mod_name)
    mod_file = getattr(mod, "__file__", None)
    if mod_file and os.path.abspath(mod_file).startswith(os.path.abspath(project_dir)):
        sys.modules.pop(mod_name, None)

script_path = os.path.join(project_dir, script_rel)
if not os.path.isfile(script_path):
    raise FileNotFoundError(f"Remote script not found: {{script_path}}")

sys.argv = [script_path, *script_args]
_ = runpy.run_path(script_path, run_name="__main__")
""".strip()

    exec_args = ["exec", "-s", args.session, "--timeout", str(args.timeout)]
    for item in args.env:
        exec_args.extend(["--env", item])
    print(f"[colab-offload] Running {script_rel} on session '{args.session}' ...")
    proc = run_colab(exec_args, auth=args.auth, stdin_text=runner_code, check=False)
    sys.exit(proc.returncode)


def cmd_bg(args: argparse.Namespace) -> None:
    """Launch a script detached in the background on the Colab VM (survives WebSocket drops)."""
    script_rel = normalize_script_rel(args.script)
    if not args.no_sync:
        sync_code(args.session, auth=args.auth)

    script_args = list(args.script_args)
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]

    job_name = args.name or Path(script_rel).stem
    remote_log = posixpath.join(REMOTE_PROJECT_DIR, "logs", f"{job_name}.log")
    remote_pid = posixpath.join(REMOTE_PROJECT_DIR, "logs", f"{job_name}.pid")

    launch_code = f"""
import json, os, subprocess, sys

project_dir = {REMOTE_PROJECT_DIR!r}
script_path = os.path.join(project_dir, {script_rel!r})
log_path = {remote_log!r}
pid_path = {remote_pid!r}
script_args = {json.dumps(script_args)}
extra_env = {json.dumps(args.env)}

os.makedirs(os.path.dirname(log_path), exist_ok=True)
env = os.environ.copy()
env["PYTHONPATH"] = project_dir + os.pathsep + env.get("PYTHONPATH", "")
env["PYTHONUNBUFFERED"] = "1"
for item in extra_env:
    if "=" in item:
        k, v = item.split("=", 1)
        env[k] = v

with open(log_path, "w", encoding="utf-8") as logf:
    proc = subprocess.Popen(
        [sys.executable, "-u", script_path, *script_args],
        cwd=project_dir,
        env=env,
        stdout=logf,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
with open(pid_path, "w", encoding="utf-8") as pf:
    pf.write(str(proc.pid))

print(f"Started background job '{job_name}' (PID={{proc.pid}})")
print(f"Log file: {{log_path}}")
""".strip()

    run_colab(["exec", "-s", args.session], auth=args.auth, stdin_text=launch_code)


def cmd_logs(args: argparse.Namespace) -> None:
    """Check status and print output of a background job on the Colab VM."""
    job_name = args.name
    remote_log = posixpath.join(REMOTE_PROJECT_DIR, "logs", f"{job_name}.log")
    remote_pid = posixpath.join(REMOTE_PROJECT_DIR, "logs", f"{job_name}.pid")

    inspect_code = f"""
import os

log_path = {remote_log!r}
pid_path = {remote_pid!r}
tail_lines = {args.tail}

status = "UNKNOWN"
if os.path.isfile(pid_path):
    pid = int(open(pid_path, encoding="utf-8").read().strip())
    try:
        os.kill(pid, 0)
        stat_path = f"/proc/{{pid}}/stat"
        if os.path.isfile(stat_path) and " Z " in open(stat_path).read():
            status = f"FINISHED (PID={{pid}})"
        else:
            status = f"RUNNING (PID={{pid}})"
    except ProcessLookupError:
        status = f"FINISHED (PID={{pid}})"
    except PermissionError:
        status = f"RUNNING (PID={{pid}})"

print(f"[colab-offload] Job '{job_name}' status: {{status}}")
print("-" * 60)
if os.path.isfile(log_path):
    lines = open(log_path, encoding="utf-8", errors="replace").read().splitlines()
    if tail_lines > 0 and len(lines) > tail_lines:
        print(f"... (showing last {{tail_lines}} of {{len(lines)}} lines) ...")
        lines = lines[-tail_lines:]
    print("\\n".join(lines))
else:
    print(f"No log file found at {{log_path}}")
""".strip()

    run_colab(["exec", "-s", args.session], auth=args.auth, stdin_text=inspect_code)


def cmd_push(args: argparse.Namespace) -> None:
    local_path = Path(args.local_path).resolve()
    if not local_path.is_file():
        sys.exit(f"Local file not found: {local_path}")
    remote_path = resolve_remote_path(args.remote_path or local_path.name)
    remote_parent = posixpath.dirname(remote_path)
    run_colab(
        ["exec", "-s", args.session],
        auth=args.auth,
        stdin_text=f"import os; os.makedirs({remote_parent!r}, exist_ok=True)",
    )
    run_colab(["upload", "-s", args.session, str(local_path), remote_path], auth=args.auth)


def cmd_pull(args: argparse.Namespace) -> None:
    remote_path = resolve_remote_path(args.remote_path)
    if args.local_path:
        local_path = Path(args.local_path)
    else:
        rel = remote_path
        prefix = REMOTE_PROJECT_DIR.rstrip("/") + "/"
        if rel.startswith(prefix):
            rel = rel[len(prefix) :]
        else:
            rel = posixpath.basename(rel)
        local_path = PROJECT_DIR / rel
    local_path.parent.mkdir(parents=True, exist_ok=True)
    run_colab(["download", "-s", args.session, remote_path, str(local_path)], auth=args.auth)
    print(f"[colab-offload] Saved {remote_path} -> {local_path}")


def cmd_install(args: argparse.Namespace) -> None:
    install_args = ["install", "-s", args.session]
    if args.packages:
        install_args.extend(args.packages)
    else:
        install_args.extend(["-r", str(REQUIREMENTS_FILE)])
    run_colab(install_args, auth=args.auth)


def cmd_passthrough(subcmd: str, args: argparse.Namespace) -> None:
    cmd = [subcmd]
    if getattr(args, "all", False):
        cmd.append("--all")
    elif getattr(args, "session", None) and subcmd in {"status", "stop", "url"}:
        cmd.extend(["-s", args.session])
    if getattr(args, "open_browser", False):
        cmd.append("--open")
    run_colab(cmd, auth=args.auth)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offload conformal-lgat compute to a Google Colab runtime via google-colab-cli."
    )
    parser.add_argument(
        "--auth",
        choices=["oauth2", "adc"],
        default=None,
        help="Override colab CLI auth strategy (default: oauth2).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_up = sub.add_parser("up", help="Create a Colab session, install deps, and sync code.")
    p_up.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_up.add_argument("--gpu", choices=["T4", "L4", "G4", "A100", "H100"], default=None)
    p_up.add_argument("--tpu", choices=["v5e1", "v6e1"], default=None)
    p_up.add_argument("--high-mem", action="store_true")
    p_up.add_argument("--no-install", action="store_true")
    p_up.set_defaults(func=cmd_up)

    p_sync = sub.add_parser("sync", help="Upload updated local source files to the session.")
    p_sync.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_sync.set_defaults(func=cmd_sync)

    p_run = sub.add_parser("run", help="Sync code and run a Python script on the Colab VM.")
    p_run.add_argument("script", help="Script path, e.g. sim/grids.py or sim/cascade.py")
    p_run.add_argument("script_args", nargs=argparse.REMAINDER, help="Args forwarded to script")
    p_run.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_run.add_argument("--no-sync", action="store_true", help="Skip uploading code before running")
    p_run.add_argument(
        "--timeout",
        type=float,
        default=0.0,
        help="No-output timeout in seconds (0 = unlimited, default: 0).",
    )
    p_run.add_argument("--env", action="append", default=[], help="KEY=VALUE env var (repeatable)")
    p_run.set_defaults(func=cmd_run)

    p_bg = sub.add_parser("bg", help="Sync code and launch a detached background job on Colab.")
    p_bg.add_argument("script", help="Script path, e.g. sim/check_cascades_all_grids.py")
    p_bg.add_argument("script_args", nargs=argparse.REMAINDER, help="Args forwarded to script")
    p_bg.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_bg.add_argument("--name", default=None, help="Job name for log/pid tracking (default: script stem)")
    p_bg.add_argument("--no-sync", action="store_true", help="Skip uploading code before running")
    p_bg.add_argument("--env", action="append", default=[], help="KEY=VALUE env var (repeatable)")
    p_bg.set_defaults(func=cmd_bg)

    p_logs = sub.add_parser("logs", help="Check status and output of a detached background job.")
    p_logs.add_argument("name", help="Job name (e.g. check_cascades_all_grids)")
    p_logs.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_logs.add_argument("--tail", type=int, default=80, help="Lines to show from end (0 = all)")
    p_logs.set_defaults(func=cmd_logs)

    p_push = sub.add_parser("push", help="Upload a single data/model file to the Colab VM.")
    p_push.add_argument("local_path")
    p_push.add_argument("remote_path", nargs="?", default=None)
    p_push.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_push.set_defaults(func=cmd_push)

    p_pull = sub.add_parser("pull", help="Download a generated file from the Colab VM.")
    p_pull.add_argument("remote_path", help="Remote path (relative to conformal-lgat/ or absolute)")
    p_pull.add_argument("local_path", nargs="?", default=None)
    p_pull.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_pull.set_defaults(func=cmd_pull)

    p_inst = sub.add_parser("install", help="Install requirements-colab.txt or extra packages.")
    p_inst.add_argument("packages", nargs="*")
    p_inst.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_inst.set_defaults(func=cmd_install)

    p_status = sub.add_parser("status", help="Show status of the Colab session.")
    p_status.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_status.set_defaults(func=lambda a: cmd_passthrough("status", a))

    p_sessions = sub.add_parser("sessions", help="List all active Colab sessions.")
    p_sessions.set_defaults(func=lambda a: cmd_passthrough("sessions", a))

    p_usage = sub.add_parser("usage", help="Show Colab compute-unit balance and burn rate.")
    p_usage.set_defaults(func=lambda a: cmd_passthrough("usage", a))

    p_url = sub.add_parser("url", help="Print (or open) browser URL for the Colab session.")
    p_url.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_url.add_argument("--open", dest="open_browser", action="store_true")
    p_url.set_defaults(func=lambda a: cmd_passthrough("url", a))

    p_stop = sub.add_parser("stop", help="Stop the Colab session to stop burning compute units.")
    p_stop.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_stop.add_argument("--all", action="store_true")
    p_stop.set_defaults(func=lambda a: cmd_passthrough("stop", a))

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)


if __name__ == "__main__":
    main()
