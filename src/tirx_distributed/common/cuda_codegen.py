"""Shared CUDA codegen hooks and composable top-of-file header injection.

Addresses two ``tvm-tirx`` codegen quirks once for all out-of-tree comm bindings:

1. **Verbatim op lookup**: ``CodeGenCUDA::Dispatch_(CallObj)`` queries
   ``CODEGEN_REGISTRY`` using ``call_op->name`` verbatim, whereas TVM's
   ``@register_codegen`` unconditionally prepends ``"tirx."``.
   :func:`register_cuda_codegen` registers full out-of-tree op names directly.

2. **Header ordering vs Linux ``#define uint``**: TVM's CUDA header generator
   emits ``#define uint unsigned int`` on Linux. Vendor headers such as
   ``<nccl_device.h>`` or ``<infiniband/mlx5dv.h>`` pull in ``<sys/types.h>``
   (``typedef unsigned int uint;``) and fail to compile unless placed *above*
   TVM's base header. :func:`register_cuda_header_tag` installs a single
   composable wrapper around ``tirx.intrinsics.cuda.header_generator`` so
   multiple communication libraries never clobber one another.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

from .ir import has_tvm_tirx, require_tvm_tirx, to_tirx_type

_HeaderPosition = Literal["top", "bottom"]


@dataclass(frozen=True)
class CudaHelper:
    """Pure-Python representation of an emitted ``__forceinline__ __device__`` helper.

    Keeping C++ helper generation decoupled from TVM's ``func_call`` lets every
    comm binding test its generated CUDA C++ offline without ``tvm_tirx`` or a GPU.
    """

    helper_name: str
    c_signature: str
    body: str
    return_type: str = "void"
    header_tags: tuple[str, ...] = ()
    arg_indices: tuple[int, ...] | None = None

    @property
    def source_code(self) -> str:
        return (
            f"\n__forceinline__ __device__ {self.return_type} "
            f"{self.helper_name}{self.c_signature} {{\n{self.body}\n}}\n"
        )


@dataclass(frozen=True)
class _HeaderTagSpec:
    """Registered CUDA header snippet associated with a codegen tag."""

    tag: str
    snippet: str
    position: _HeaderPosition = "top"
    priority: int = 0


_CUSTOM_HEADER_TAGS: dict[str, _HeaderTagSpec] = {}
_HEADER_HOOK_INSTALLED: bool = False
_ORIGINAL_HEADER_GENERATOR: Callable | None = None


def register_cuda_header_tag(
    tag: str,
    snippet: str,
    *,
    position: _HeaderPosition = "top",
    priority: int = 0,
) -> None:
    """Register an out-of-tree CUDA header tag and install the TVM wrapper if available.

    Multiple custom tags sharing the same ``position`` are emitted in
    deterministic ``(priority, tag)`` order regardless of C++ ``unordered_set``
    iteration order inside TVM's ``CodeGenCUDA``.
    """
    if position not in ("top", "bottom"):
        raise ValueError(f"position must be 'top' or 'bottom', got {position!r}")
    spec = _HeaderTagSpec(tag=tag, snippet=snippet, position=position, priority=int(priority))
    existing = _CUSTOM_HEADER_TAGS.get(tag)
    if existing is not None and existing != spec:
        raise ValueError(
            f"Conflicting CUDA header tag registration for {tag!r}: "
            f"existing={existing!r}, new={spec!r}"
        )
    _CUSTOM_HEADER_TAGS[tag] = spec
    if has_tvm_tirx():
        install_cuda_header_hook()


def build_cuda_header(tags: Iterable[str], base_header: str) -> str:
    """Compose registered custom header snippets around TVM's base CUDA header.

    ``position="top"`` snippets are emitted *before* ``base_header`` so vendor
    headers always precede TVM's ``#define uint unsigned int``. Multiple custom
    tags are ordered deterministically by ``(priority, tag)``.
    """
    top_specs: list[_HeaderTagSpec] = []
    bottom_specs: list[_HeaderTagSpec] = []
    seen: set[str] = set()
    for tag in tags:
        if tag in seen:
            continue
        seen.add(tag)
        spec = _CUSTOM_HEADER_TAGS.get(tag)
        if spec is None:
            continue
        if spec.position == "top":
            top_specs.append(spec)
        else:
            bottom_specs.append(spec)

    top_specs.sort(key=lambda s: (s.priority, s.tag))
    bottom_specs.sort(key=lambda s: (s.priority, s.tag))

    pieces: list[str] = []
    if top_specs:
        pieces.append("\n".join(spec.snippet.strip("\n") for spec in top_specs) + "\n")
    pieces.append(base_header)
    if bottom_specs:
        pieces.append("\n" + "\n".join(spec.snippet.strip("\n") for spec in bottom_specs) + "\n")
    return "".join(pieces)


def install_cuda_header_hook() -> None:
    """Idempotently wrap ``tirx.intrinsics.cuda.header_generator`` to honor custom tags."""
    global _HEADER_HOOK_INSTALLED, _ORIGINAL_HEADER_GENERATOR
    if _HEADER_HOOK_INSTALLED:
        return

    _, tvm_ffi = require_tvm_tirx()
    # Ensure TVM's built-in header_generator is registered before we wrap it.
    import tvm_tirx.backend.cuda.codegen.header  # noqa: F401

    _ORIGINAL_HEADER_GENERATOR = tvm_ffi.get_global_func("tirx.intrinsics.cuda.header_generator")

    @tvm_ffi.register_global_func("tirx.intrinsics.cuda.header_generator", override=True)
    def _tirx_dist_header_generator(tags):
        raw_tags = [str(t) for t in tags]
        base_tags = [t for t in raw_tags if t not in _CUSTOM_HEADER_TAGS]
        base_header = _ORIGINAL_HEADER_GENERATOR(base_tags)
        return build_cuda_header(raw_tags, str(base_header))

    _HEADER_HOOK_INSTALLED = True


def emit_func_call(helper: CudaHelper, forward_args: list):
    """Build TVM's ``(tirx.cuda.func_call(...), header_tags)`` tuple from a :class:`CudaHelper`."""
    require_tvm_tirx()
    from tvm_tirx.backend.cuda.op import func_call

    if helper.arg_indices is not None:
        forward_args = [forward_args[i] for i in helper.arg_indices]
    call_node = func_call(
        helper.helper_name,
        *forward_args,
        helper.source_code,
        ty=to_tirx_type(helper.return_type),
    )
    return call_node, list(helper.header_tags)


def register_cuda_codegen(
    full_op_name: str,
    codegen_fn: Callable[[list, object | None], tuple],
) -> None:
    """Register a verbatim op name into ``tvm_tirx.backend.cuda.codegen.registry.CODEGEN_REGISTRY``.

    ``codegen_fn`` receives ``(arg_list, attrs)`` and returns
    ``(func_call_node, header_tags)``.
    """
    require_tvm_tirx()
    from tvm_tirx.backend.cuda.codegen.registry import CODEGEN_REGISTRY

    install_cuda_header_hook()

    def _wrapper(arg_list, attrs=None):
        call_node, tags = codegen_fn(list(arg_list), attrs)
        return call_node, list(tags)

    _wrapper.__name__ = f"codegen_{full_op_name.replace('.', '_')}"
    CODEGEN_REGISTRY[full_op_name] = _wrapper


__all__ = [
    "CudaHelper",
    "build_cuda_header",
    "emit_func_call",
    "install_cuda_header_hook",
    "register_cuda_codegen",
    "register_cuda_header_tag",
]
