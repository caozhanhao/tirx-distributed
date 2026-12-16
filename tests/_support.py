"""Shared checkout and native-test setup. No framework or compiler required at import."""

import os
import shutil
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import tirx_distributed as D  # noqa: E402

CXX = shutil.which("g++") or shutil.which("clang++")


@contextmanager
def native_cache():
    """Compile the real DLPack trampoline from scratch, without touching the user cache."""
    if not CXX:
        raise unittest.SkipTest("DLPack capsule export requires a C++ compiler")
    with ExitStack() as stack:
        path = stack.enter_context(tempfile.TemporaryDirectory())
        env = {"TIRX_DISTRIBUTED_CACHE_DIR": path, "CXX": CXX}
        stack.enter_context(mock.patch.dict(os.environ, env))
        stack.enter_context(mock.patch.object(D.common.shim, "_LOADED_LIBS", {}))
        stack.enter_context(mock.patch.object(D.common.dlpack, "_NATIVE_CREATE_CAPSULE", None))
        yield Path(path)
