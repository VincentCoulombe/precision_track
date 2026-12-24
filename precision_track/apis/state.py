"""Snapshots of a tracker's per-video state that leave the inference runtimes out.

A tracker holds two kinds of objects:

- heavy **runtimes** (TensorRT engines, ONNX sessions, PyTorch models: every
  :class:`~precision_track.models.runtimes.base.BaseRuntime`), which are costly to load and
  carry no per-video state;
- light **state** (association tracks and ID registry, motion state, validator and analyzer
  memories), which defines where tracking stands.

``dumps`` pickles the state while replacing every runtime by a stable key, and ``loads``
re-links those keys to the runtimes already loaded in the current process. This is used to:

- reset a tracker between independent videos without reloading its models (restore the
  snapshot taken right after construction);
- checkpoint a tracker after each video of a shared-tracker batch, so an interrupted batch
  resumes exactly where it stopped.
"""

import io
import os
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from precision_track.models.runtimes.base import BaseRuntime

STATE_FORMAT_VERSION = 1


def _runtime_base_key(runtime: BaseRuntime) -> str:
    checkpoint = getattr(runtime, "checkpoint", None)
    if isinstance(checkpoint, (str, os.PathLike)):
        checkpoint = os.path.abspath(str(checkpoint))
    model = getattr(runtime, "model", None)
    model_type = model.get("type") if isinstance(model, dict) else type(model).__name__
    return f"{type(runtime).__name__}|{checkpoint}|{model_type}"


class _StatePickler(pickle.Pickler):

    def __init__(self, file, runtimes: Dict[str, BaseRuntime]):
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.runtimes = runtimes
        self._keys: Dict[int, str] = {}
        self._counts: Dict[str, int] = {}

    def persistent_id(self, obj: Any) -> Optional[Tuple[str, str]]:
        if not isinstance(obj, BaseRuntime):
            return None
        key = self._keys.get(id(obj))
        if key is None:
            base = _runtime_base_key(obj)
            # Distinct runtimes sharing class/checkpoint/model are told apart by their order of
            # appearance, which is stable for a given tracker configuration.
            n = self._counts.get(base, 0)
            self._counts[base] = n + 1
            key = f"{base}#{n}"
            self._keys[id(obj)] = key
            self.runtimes[key] = obj
        return ("runtime", key)


class _StateUnpickler(pickle.Unpickler):

    def __init__(self, file, runtimes: Dict[str, BaseRuntime]):
        super().__init__(file)
        self.runtimes = runtimes

    def persistent_load(self, pid):
        kind, key = pid
        if kind != "runtime":
            raise pickle.UnpicklingError(f"Unknown persistent id {pid!r}.")
        if key not in self.runtimes:
            raise pickle.UnpicklingError(
                f"The saved tracker state references a model ({key}) that is not loaded by the current tracker. "
                "Was the tracking configuration changed since the state was saved?"
            )
        return self.runtimes[key]


def dumps(obj: Any) -> Tuple[bytes, Dict[str, BaseRuntime]]:
    """Pickle ``obj`` without its runtimes. Returns the payload and the runtimes it references."""
    runtimes: Dict[str, BaseRuntime] = {}
    buffer = io.BytesIO()
    _StatePickler(buffer, runtimes).dump(obj)
    return buffer.getvalue(), runtimes


def loads(payload: bytes, runtimes: Dict[str, BaseRuntime]) -> Any:
    """Inverse of :func:`dumps`, re-linking the runtimes given (by key)."""
    return _StateUnpickler(io.BytesIO(payload), runtimes).load()


class StateSnapshot:
    """In-memory snapshot of a group of state objects, restorable any number of times."""

    def __init__(self, objs: Dict[str, Any]):
        self.payload, self.runtimes = dumps(objs)

    def restore(self) -> Dict[str, Any]:
        return loads(self.payload, self.runtimes)

    def restore_from(self, payload: bytes) -> Dict[str, Any]:
        """Restore another payload (e.g. a checkpoint) using this snapshot's runtimes."""
        return loads(payload, self.runtimes)


def save_state_file(path: os.PathLike, group: str, payload: bytes) -> None:
    """Atomically write one state group (e.g. ``"tracking"`` or ``"analyzer"``) to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(dict(version=STATE_FORMAT_VERSION, group=group, payload=payload), f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_state_file(path: os.PathLike, group: str) -> Optional[bytes]:
    """Payload of the state group saved at ``path``, or ``None`` if there is none."""
    path = Path(path)
    if not path.is_file():
        return None
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict) or data.get("version") != STATE_FORMAT_VERSION or data.get("group") != group:
        raise ValueError(f"{path} is not a valid '{group}' tracker state file.")
    return data["payload"]


def state_file(base: os.PathLike, group: str) -> Path:
    """``<base>.<group>.pkl``: where a state group is checkpointed."""
    base = Path(base)
    return base.with_name(f"{base.name}.{group}.pkl")
