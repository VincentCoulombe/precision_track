import datetime as _dt
import hashlib
import json
import os
import os.path as osp
import platform
import shlex
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from typing import Dict, Iterable, Optional

MANIFEST_FILE = "run_manifest.json"
REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))


def md5sum(path: str, chunk: int = 1 << 20) -> Optional[str]:
    if not osp.isfile(path):
        return None
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _run(cmd, cwd: Optional[str] = None) -> Optional[str]:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_state(out_dir: str, stage: str) -> Dict:
    sha = _run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
    state = dict(
        commit=sha,
        branch=_run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT),
        dirty=None,
        diff_file=None,
    )
    if sha is None:
        return state
    diff = _run(["git", "diff", "HEAD"], cwd=REPO_ROOT) or ""
    untracked = _run(["git", "ls-files", "--others", "--exclude-standard"], cwd=REPO_ROOT) or ""
    state["dirty"] = bool(diff or untracked)
    state["untracked_files"] = [line for line in untracked.splitlines() if line]
    if diff:
        diff_file = osp.join(out_dir, f"git_diff_{stage}.patch")
        with open(diff_file, "w") as handle:
            handle.write(diff + "\n")
        state["diff_file"] = osp.basename(diff_file)
    return state


def environment(out_dir: str, stage: str) -> Dict:
    freeze = _run([sys.executable, "-m", "pip", "freeze"]) or ""
    freeze_file = osp.join(out_dir, f"pip_freeze_{stage}.txt")
    with open(freeze_file, "w") as handle:
        handle.write(freeze + "\n")

    env = dict(
        python=sys.version.split()[0],
        executable=sys.executable,
        conda_env=os.environ.get("CONDA_DEFAULT_ENV") or osp.basename(osp.dirname(osp.dirname(sys.executable))),
        platform=platform.platform(),
        hostname=socket.gethostname(),
        cpu=platform.processor() or _cpu_model(),
        cpu_count=os.cpu_count(),
        pip_freeze_file=osp.basename(freeze_file),
    )
    import site

    env["user_site_enabled"] = bool(site.ENABLE_USER_SITE)
    env["user_site_modules"] = sorted(
        {
            m.__file__.split("site-packages/")[1].split("/")[0]
            for m in list(sys.modules.values())
            if getattr(m, "__file__", None) and str(m.__file__).startswith(osp.expanduser("~/.local/"))
        }
    )
    try:
        import torch

        env.update(torch=torch.__version__, torch_cuda=torch.version.cuda)
        try:
            env["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        except RuntimeError as error:
            env["cudnn"] = f"ERROR: {error}"
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    env["nvidia_driver"] = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    return env


def _cpu_model() -> Optional[str]:
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def gpu_clocks() -> Optional[str]:
    return _run(["nvidia-smi", "-q", "-d", "CLOCK"])


def record_stage(
    out_dir: str,
    stage: str,
    *,
    params: Optional[Dict] = None,
    inputs: Iterable[str] = (),
    outputs: Iterable[str] = (),
    wall_time_s: Optional[float] = None,
    extra: Optional[Dict] = None,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = osp.join(out_dir, MANIFEST_FILE)
    manifest = {}
    if osp.isfile(path):
        with open(path) as handle:
            manifest = json.load(handle)
    manifest.setdefault("stages", {})

    record = dict(
        finished_at=_dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        command=" ".join(shlex.quote(a) for a in [sys.executable, *sys.argv]),
        cwd=os.getcwd(),
        wall_time_s=wall_time_s,
        params=_jsonable(params or {}),
        inputs={osp.abspath(p): md5sum(p) for p in inputs},
        outputs={osp.abspath(p): md5sum(p) for p in outputs},
        git=git_state(out_dir, stage),
        environment=environment(out_dir, stage),
    )
    if extra:
        record["extra"] = _jsonable(extra)
    manifest["stages"][stage] = record

    tmp = path + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=False)
    shutil.move(tmp, path)
    return path


@contextmanager
def stage_timer():
    box = {"seconds": None}
    start = time.perf_counter()
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - start


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
