"""TIRx IR bridge: environment checks, C++↔TIRx type conversion, Op registration, and emission.

Solves the repetitive boilerplate every GPU communication binding hits when
integrating out-of-tree with ``tvm-tirx`` (and ``tirx-lite`` / ``txl``):

1. Optional ``tvm_tirx`` detection so offline codegen tests and host-side tools
   work without ``tvm_tirx`` installed.
2. Unified C++/TIRx scalar and pointer type parsing (:func:`parse_type_str` /
   :func:`to_tirx_type`).
3. Idempotent ``ir.Op.register`` with ``ir.DictAttrs`` and ``TCallEffectKind``.
4. Clean emission under any active ``IRBuilder``:
   - void calls auto-emit via TVM's ``MaybeEmitVoidCall``;
   - value-returning device calls eagerly bind via ``I.bind_`` so pure-Python
     tracing (``@txl.kernel``) executes them once at the call site.
"""

from __future__ import annotations

from typing import Any


def has_tvm_tirx() -> bool:
    """Return True if ``tvm_tirx`` and ``tvm_ffi`` are importable."""
    try:
        import tvm_ffi  # noqa: F401
        import tvm_tirx  # noqa: F401
    except ImportError:
        return False
    return True


def require_tvm_tirx():
    """Import and return ``(tvm_tirx, tvm_ffi)`` or raise a clear ImportError."""
    try:
        import tvm_ffi
        import tvm_tirx
    except ImportError as exc:
        raise ImportError(
            "tvm_tirx (and tvm_ffi) is required to build or compile TIRx IR. "
            "Offline CUDA codegen and host-shim utilities work without tvm_tirx."
        ) from exc
    return tvm_tirx, tvm_ffi


_CPP_TO_TIRX_DTYPE: dict[str, str] = {
    "void": "void",
    "bool": "bool",
    "int8_t": "int8",
    "signed char": "int8",
    "uint8_t": "uint8",
    "unsigned char": "uint8",
    "int16_t": "int16",
    "short": "int16",
    "signed short": "int16",
    "uint16_t": "uint16",
    "unsigned short": "uint16",
    "int32_t": "int32",
    "int": "int32",
    "signed int": "int32",
    "uint32_t": "uint32",
    "unsigned int": "uint32",
    "unsigned": "uint32",
    "int64_t": "int64",
    "long long": "int64",
    "signed long long": "int64",
    "intptr_t": "int64",
    "ptrdiff_t": "int64",
    "uint64_t": "uint64",
    "unsigned long long": "uint64",
    "size_t": "uint64",
    "uintptr_t": "uint64",
    "float": "float32",
    "double": "float64",
    "half": "float16",
    "__half": "float16",
    "nv_bfloat16": "bfloat16",
    "__nv_bfloat16": "bfloat16",
    "float2": "float32x2",
    "float4": "float32x4",
    "int2": "int32x2",
    "int4": "int32x4",
    "uint2": "uint32x2",
    "uint4": "uint32x4",
    "ulonglong2": "uint64x2",
}

_TYPE_QUALIFIERS = frozenset({"const", "volatile", "__restrict__", "restrict"})


def parse_type_str(type_str: str) -> tuple[str, int]:
    """Parse a C++ or TIRx scalar/pointer type string into ``(tirx_elem_dtype, ptr_depth)``."""
    if not isinstance(type_str, str) or not type_str.strip():
        raise ValueError(f"Expected non-empty type string, got {type_str!r}")
    s = type_str.replace("*", " * ").strip()
    ptr_depth = 0
    while True:
        tokens = s.rsplit(None, 1)
        if len(tokens) == 2 and tokens[1] in _TYPE_QUALIFIERS:
            s = tokens[0].rstrip()
            continue
        if s.endswith("*"):
            ptr_depth += 1
            s = s[:-1].rstrip()
            continue
        break
    words = [w for w in s.split() if w not in _TYPE_QUALIFIERS]
    if not words or "*" in words:
        raise ValueError(f"Invalid C++/TIRx type string: {type_str!r}")
    base = " ".join(words)
    return _CPP_TO_TIRX_DTYPE.get(base, base), ptr_depth


def to_tirx_type(type_str: str, *, scope: str = "global"):
    """Convert a C++ or TIRx scalar/pointer type string into a ``tvm_tirx.ir.Type``."""
    tvm_tirx, _ = require_tvm_tirx()
    ir = tvm_tirx.ir
    elem_dtype, ptr_depth = parse_type_str(type_str)
    ty = ir.PrimType(elem_dtype)
    for _ in range(ptr_depth):
        ty = ir.PtrType(ty, scope)
    return ty


def define_device_op(
    op_name: str,
    doc: str,
    args: list[tuple[str, str]],
    *,
    return_dtype: str = "void",
    effect: str = "opaque",
):
    """Idempotently register a ``DictAttrs``-carrying first-class TIRx Op.

    Parameters
    ----------
    return_dtype : str, default "void"
        C++ or TIRx scalar/pointer type string (e.g. ``"void"``, ``"int32"``,
        ``"uint64_t"``, ``"void*"``, ``"float*"``), converted via :func:`to_tirx_type`.
    effect : {"opaque", "pure", "read_state"}, default "opaque"
        Side-effect classification for TVM optimization passes.
    """
    tvm_tirx, _ = require_tvm_tirx()
    ir = tvm_tirx.ir
    effect_map = {
        "opaque": ir.CallEffectKind.Opaque.value,
        "pure": ir.CallEffectKind.Pure.value,
        "read_state": ir.CallEffectKind.ReadState.value,
    }
    if effect not in effect_map:
        raise ValueError(f"Invalid effect={effect!r}; expected one of {tuple(effect_map)}")
    if op_name in set(ir.Op.list_op_names()):
        return ir.Op.get(op_name)
    op = ir.Op.register(op_name, doc)
    op.set_signature(args=args)
    op.set_attrs_type_key("ir.DictAttrs")
    op.set_attr("TCallEffectKind", effect_map[effect])
    op.set_attr("TFixedReturnType", to_tirx_type(return_dtype))
    op.expose()
    return op


def make_op_call(op_name: str, operands: list[Any], attrs: dict[str, Any]):
    """Construct an ``ir.Call`` targeting a registered Op with ``ir.DictAttrs``."""
    tvm_tirx, _ = require_tvm_tirx()
    ir = tvm_tirx.ir
    return ir.Call(ir.Op.get(op_name), operands, attrs=ir.DictAttrs(dict=attrs))


def to_tir_expr(value: Any, dtype: str):
    """Wrap a Python scalar as a TIRx constant of ``dtype``; pass existing IR ``Expr``s through."""
    tvm_tirx, _ = require_tvm_tirx()
    if isinstance(value, tvm_tirx.ir.Expr):
        return value
    return tvm_tirx.ir.const(value, dtype)


def is_tir_expr(value: Any) -> bool:
    """Return True if ``value`` is a ``tvm_tirx.ir.Expr`` (False when ``tvm_tirx`` is absent)."""
    if not has_tvm_tirx():
        return False
    import tvm_tirx

    return isinstance(value, tvm_tirx.ir.Expr)


def get_attr(attrs: Any, key: str, default: Any = None) -> Any:
    """Read an attribute from a TVM ``DictAttrs`` or plain Python dict, unwrapping scalar IR values."""
    if attrs is None:
        return default
    if isinstance(attrs, dict):
        val = attrs.get(key, default)
    else:
        val = attrs.get(key, default) if hasattr(attrs, "get") else getattr(attrs, key, default)
    if hasattr(val, "value") and not isinstance(val, (str, int, float, bool)):
        return val.value
    return val


def emit_void_call(call):
    """Auto-emit a void ``ir.Call`` as ``Evaluate(call)`` when inside an active ``IRBuilder``."""
    from tvm_tirx.script.ir_builder.base import AlreadyEmitted, _ffi_api

    if _ffi_api.MaybeEmitVoidCall(call):
        return AlreadyEmitted(call)
    return call


def emit_value_call(call, *, name: str | None = None):
    """Eagerly bind a value-returning ``ir.Call`` inside an active ``IRBuilder``.

    Under pure-Python tracing (``@txl.kernel``), returning an unbound
    ``ir.Call`` would re-emit the call at every downstream reference. Binding
    immediately with ``I.bind_`` guarantees single evaluation at the call site.
    """
    from tvm_tirx.script.ir_builder import IRBuilder
    from tvm_tirx.tirx.script import ir_builder as I

    if IRBuilder.is_in_scope():
        return I.bind_(call, name=name)
    return call


__all__ = [
    "define_device_op",
    "emit_value_call",
    "emit_void_call",
    "get_attr",
    "has_tvm_tirx",
    "is_tir_expr",
    "make_op_call",
    "parse_type_str",
    "require_tvm_tirx",
    "to_tir_expr",
    "to_tirx_type",
]
