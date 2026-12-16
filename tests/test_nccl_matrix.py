"""Independent NCCL 2.32 ABI expectations for the full static specialization space."""

import inspect
import itertools
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

if __package__:
    from ._support import D
else:
    from _support import D

from tirx_distributed.nccl import barrier as bar
from tirx_distributed.nccl import ptr
from tirx_distributed.nccl.gin import codegen as cg
from tirx_distributed.nccl.gin import ops, spec

COOPS = ("thread", "warp", "cta")
SHARING = ("gpu", "cta", "thread")
TEAMS = ("rail", "world")
SCOPES = ("thread", "block", "device", "system")
LOAD = ("relaxed", "acquire", "seq_cst")
ORDERS = (*LOAD, "release", "acq_rel")
BOOL = (False, True)
FENCES = {
    "none": "ncclGinFenceLevel::None", "put": "ncclGinFenceLevel::Put",
    "get": "ncclGinFenceLevel::Get", "get|put": "(ncclGinFenceLevel::Get | ncclGinFenceLevel::Put)",
}
FLAGS = {
    "default": "ncclGinOptFlagsDefault",
    "aggregate_requests": "ncclGinOptFlagsAggregateRequests",
    "may_skip_credit_check": "ncclGinOptFlagsMaySkipCreditCheck",
    "aggregate_requests|may_skip_credit_check":
        "(ncclGinOptFlagsAggregateRequests | ncclGinOptFlagsMaySkipCreditCheck)",
}
SEGMENTS = {"device": [], "mixed": ["ncclGin_SegmentMixed{}"], "host_numa": ["ncclGin_SegmentHostNuma{}"]}
DTYPES = {**{f"{k}{b}": f"{k}{b}_t" for k in ("int", "uint") for b in (8, 16, 32, 64)},
          "float32": "float", "float64": "double"}
ACTIONS = tuple(f"{strength}_{kind}signal_{op}" for strength, kind, op in
                itertools.product(("strong", "weak"), ("", "va_"), ("inc", "add")))
LOCALS = ("none", "weak_counter_inc")
CTX = "const ncclDevComm& comm = *reinterpret_cast<const ncclDevComm*>(ctx);"
SID = "static_cast<ncclGinSignal_t>(signal_id)"
CID = "static_cast<ncclGinCounter_t>(counter_id)"
REQ = "reinterpret_cast<ncclGinRequest_t*>(req_ptr)"
NONE = "ncclGin_None{}"


def coop_cpp(coop):
    return "ncclCoop" + coop.title() + "{}"


def gin_init(sharing):
    return f"ncclGin gin(comm, static_cast<int>(context_id), NCCL_GIN_RESOURCE_SHARING_{sharing.upper()});"


def window(name):
    return f"reinterpret_cast<ncclWindow_t>(const_cast<void*>({name}))"


def size(name):
    return f"static_cast<size_t>({name})"


def location(role):
    return [window(role + "_win"), size(role + "_offset")]


def call(method, params, timeout=False, read=False):
    text = method + "(" + ", ".join(params) + ")"
    if timeout:
        return "return static_cast<int32_t>(" + text + ");"
    return ("return " if read else "") + text + ";"


def signature(names, value_type=None):
    def declare(name):
        if name == "value":
            ty = value_type
        elif name in ("ctx", "win") or name.endswith("_win"):
            ty = "const void*"
        elif name in ("peer", "lsa_peer", "context_id"):
            ty = "int32_t"
        elif name in ("index", "signal_id", "counter_id"):
            ty = "uint32_t"
        elif name == "req_ptr":
            ty = "void*"
        else:
            ty = "uint64_t"
        return f"{ty} {name}"
    return "(" + ", ".join(map(declare, names)) + ")"


def action(remote):
    if remote == "none":
        return NONE, []
    tag = remote.title().replace("_", "").replace("Va", "VA")
    if "_va_" in remote:
        names, args = ["signal_win", "signal_offset"], location("signal")
    else:
        names, args = ["signal_id"], [SID]
    if remote.endswith("_add"):
        names.append("signal_value")
        args.append("signal_value")
    return "ncclGin_" + tag + "{" + ", ".join(args) + "}", names


class TestSpecializations(unittest.TestCase):
    def setUp(self):
        self.seen = set()

    def check(self, h, names, body, indices=None, result="void", dtype=None, duplicate=False):
        # One name per distinct specialization. Inactive sharing for LSA/all-contexts
        # is checked separately below for intentional, byte-identical deduplication.
        self.assertRegex(h.helper_name, r"^tirx_dist_nccl_[a-z0-9_]+$")
        if not duplicate:
            self.assertNotIn(h.helper_name, self.seen)
            self.seen.add(h.helper_name)
        self.assertEqual(h.header_tags, ("nccl_device",))
        self.assertEqual(h.return_type, result)
        self.assertEqual(h.arg_indices, indices)
        self.assertEqual(h.c_signature, signature(names, dtype))
        self.assertEqual("".join(h.body.split()), "".join(body.split()), h.helper_name)

    def test_specialization_domain(self):
        for table, domain in ((spec.COOP_MAP, COOPS), (spec.SHARING_MAP, SHARING),
                              (spec.TEAM_MAP, TEAMS), (spec.MEMORY_ORDER_MAP, ORDERS),
                              (spec.LOAD_MEMORY_ORDER_MAP, LOAD), (spec.THREAD_SCOPE_MAP, SCOPES),
                              (spec.SEGMENT_MAP, SEGMENTS), (spec.REMOTE_ACTION_KINDS, ("none", *ACTIONS)),
                              (spec.LOCAL_ACTION_KINDS, LOCALS), (bar._FENCE_BIT_MAP, ("none", "get", "put")),
                              (spec.OPT_FLAG_MAP, list(FLAGS)[:3])):
            self.assertCountEqual(table, domain)
        self.assertEqual(spec.PUT_VALUE_DTYPE_TO_C, DTYPES)
        self.assertEqual(spec.ADD_REMOTE_ACTIONS, {a for a in ACTIONS if a.endswith("_add")})
        self.assertEqual(spec.VA_REMOTE_ACTIONS, {a for a in ACTIONS if "_va_" in a})
        self.assertEqual(spec.INDEXED_REMOTE_ACTIONS, set(ACTIONS) - spec.VA_REMOTE_ACTIONS)

    def test_pointer_calls(self):
        for op, method, extra, args in (
            ("local", "Local", [], []), ("lsa", "Lsa", ["lsa_peer"], ["static_cast<int>(lsa_peer)"]),
            ("peer", "Peer", ["peer"], ["static_cast<int>(peer)"]),
            ("lsa_multimem", "LsaMultimem", ["ctx"], ["comm"]),
        ):
            h = getattr(ptr, f"codegen_get_{op}_ptr")()
            self.assertEqual(h.helper_name, f"tirx_dist_nccl_get_{op}_ptr")
            body = call(f"ncclGet{method}Pointer", [window("win"), size("offset"), *args], read=True)
            self.check(h, ["win", "offset", *extra], (CTX if "ctx" in extra else "") + body,
                       result="void*")

    def test_barrier_constructors_fences_and_status(self):
        for coop, order, timeout in itertools.product(COOPS, ORDERS, BOOL):
            kw = dict(coop=coop, memory_order=order, with_timeout=timeout)
            names = ["ctx", "index"] + (["timeout_cycles"] if timeout else [])
            result = "int32_t" if timeout else "void"
            tail = ["timeout_cycles"] if timeout else []
            setup = f"auto coop = {coop_cpp(coop)};"
            args = ["coop", f"cuda::memory_order_{order}"]
            for mm in BOOL:
                h = bar.codegen_lsa_barrier_sync(multimem=mm, **kw)
                ctor = ("ncclLsaBarrierSession<decltype(coop)> bar(coop, comm, ncclTeamTagLsa{}, "
                        f"index, {str(mm).lower()});")
                self.check(h, names, CTX + setup + ctor + call("bar.sync", args + tail, timeout),
                           result=result)
            for team, fence, flag in itertools.product((*TEAMS, "lsa"), FENCES, BOOL):
                tag = "ncclTeamTag" + team.title() + "{}"
                sync = call("bar.sync", [*args, FENCES[fence], *tail], timeout)
                opts = dict(kw, team=team, fence=fence)
                for sharing in SHARING:
                    if team != "lsa":
                        h = bar.codegen_gin_barrier_sync(all_contexts=flag, sharing=sharing, **opts)
                        decl = "" if flag else gin_init(sharing)
                        target = "ncclGinAllContexts(comm)" if flag else "gin"
                        ctor = f"ncclGinBarrierSession<decltype(coop)> bar(coop, {target}, {tag}, index);"
                        params = names + ([] if flag else ["context_id"])
                        self.check(h, params, CTX + decl + setup + ctor + sync, tuple(range(len(params))),
                                   result, duplicate=flag and sharing != "gpu")
                        if flag:
                            self.assertEqual(h, bar.codegen_gin_barrier_sync(all_contexts=True, **opts))
                    if team == "rail" and flag:
                        continue
                    h = bar.codegen_hybrid_barrier_sync(multimem=flag, sharing=sharing, **opts)
                    decl = "" if team == "lsa" else gin_init(sharing)
                    target = "comm" if team == "lsa" else "gin"
                    suffix = "" if team == "rail" else ", " + str(flag).lower()
                    ctor = f"ncclBarrierSession<decltype(coop)> bar(coop, {tag}, {target}, index{suffix});"
                    params = names + (["context_id"] if decl else [])
                    hybrid_sync = sync
                    if team == "world" and fence in ("put", "get|put") and order in ("release", "acq_rel"):
                        proxy_order = ("(comm.ginNetDeviceTypes[gin.connectionId] == NCCL_NET_DEVICE_GIN_PROXY "
                                       f"? cuda::memory_order_seq_cst : cuda::memory_order_{order})")
                        hybrid_sync = call("bar.sync", ["coop", proxy_order, FENCES[fence], *tail], timeout)
                    self.check(h, params, CTX + setup + decl + ctor + hybrid_sync, tuple(range(len(params))),
                               result, duplicate=team == "lsa" and sharing != "gpu")
                    if team == "lsa":
                        self.assertEqual(h, bar.codegen_hybrid_barrier_sync(multimem=flag, **opts))

    def test_all_put_value_signal_and_get_combinations(self):
        # Build the expected C ABI by projecting operand *names* from the registered
        # IR layout. This also detects a swapped offset/window even for equal types.
        head = ["ctx", "peer"]
        dst = ["dst_win", "dst_offset"]
        payload = dst + ["src_win", "src_offset", "nbytes"]
        selectors = ["signal_id", "signal_win", "signal_offset", "signal_value"]
        for team, coop, sharing, flags in itertools.product(TEAMS, COOPS, SHARING, FLAGS):
            options = dict(team=team, coop=coop, sharing=sharing, opt_flags=flags)
            init = CTX + gin_init(sharing)
            prefix = [f"ncclTeam{team.title()}(comm)", "static_cast<int>(peer)"]
            tail = [coop_cpp(coop), NONE]
            for segment, extra in SEGMENTS.items():
                get = cg.codegen_gin_get(segment=segment, **options)
                args = prefix + location("remote") + location("local") + [size("nbytes")]
                params = head + ["remote_win", "remote_offset", "local_win", "local_offset",
                                 "nbytes", "context_id"]
                self.check(get, params, init + call("gin.get", args + tail + [FLAGS[flags]] + extra))
            h = cg.codegen_gin_flush_async(**options)
            args = [prefix[0], "static_cast<uint32_t>(peer)", REQ, coop_cpp(coop), FLAGS[flags]]
            self.check(h, head + ["req_ptr", "context_id"], init + call("gin.flushAsync", args))

            def check_transfer(h, base, active, method, args, dtype=None):
                fixed = head + base + ["context_id"]
                layout = fixed + selectors + ["counter_id"]
                names = fixed + active
                indices = tuple(layout.index(name) for name in names)
                self.check(h, names, init + call(method, prefix + args), indices, dtype=dtype)

            for remote, given, required in itertools.product(("none", *ACTIONS), SCOPES, SCOPES):
                opts = dict(options, remote_action=remote, given_release=given, required_release=required)
                act, active = action(remote)
                end = [*tail, "cuda::thread_scope_" + given, "cuda::thread_scope_" + required, FLAGS[flags]]
                if remote != "none":
                    check_transfer(cg.codegen_gin_signal(**opts), [], active, "gin.signal", [act, *end])
                for dtype, ty in DTYPES.items():
                    h = cg.codegen_gin_put_value(value_dtype=dtype, **opts)
                    check_transfer(h, dst + ["value"], active, "gin.putValue",
                                   [*location("dst"), "value", act, *end], ty)
                for local, segment in itertools.product(LOCALS, SEGMENTS):
                    h = cg.codegen_gin_put(local_action=local, segment=segment, **opts)
                    has_counter = local != "none"
                    local_arg = "ncclGin_WeakCounterInc{" + CID + "}" if has_counter else NONE
                    args = [*location("dst"), *location("src"), size("nbytes"), act, local_arg,
                            *end, *SEGMENTS[segment]]
                    check_transfer(h, payload, active + (["counter_id"] if has_counter else []),
                                   "gin.put", args)
        self.assertEqual(len(self.seen), 72 * (3 + 1 + 16 * (8 + 9 * (10 + 6))))

    def test_all_flush_and_request_wait_combinations(self):
        for coop, sharing, order, timeout in itertools.product(COOPS, SHARING, ORDERS, BOOL):
            kw = dict(coop=coop, sharing=sharing, memory_order=order, with_timeout=timeout)
            init = CTX + gin_init(sharing)
            result = "int32_t" if timeout else "void"
            names = (["timeout_cycles"] if timeout else []) + ["context_id"]
            completion = "cuda::memory_order_" + order
            if order in ("release", "acq_rel"):
                completion = ("(comm.ginNetDeviceTypes[gin.connectionId] == NCCL_NET_DEVICE_GIN_PROXY "
                              f"? cuda::memory_order_seq_cst : {completion})")
            args = [coop_cpp(coop), completion]
            args += [NONE, "timeout_cycles"] if timeout else []
            self.check(cg.codegen_gin_flush(**kw), ["ctx"] + names,
                       init + call("gin.flush", args, timeout), result=result)
            args = ["*" + REQ, coop_cpp(coop), NONE, completion]
            args += ["timeout_cycles"] if timeout else []
            self.check(cg.codegen_gin_wait_request(**kw), ["ctx", "req_ptr"] + names,
                       init + call("gin.wait", args, timeout), result=result)

    def test_all_signal_counter_shadow_widths_and_wait_variants(self):
        for sharing in SHARING:
            init = CTX + gin_init(sharing)
            self.check(cg.codegen_gin_increase_signal_shadow(sharing=sharing),
                       ["ctx", "signal_id", "delta", "context_id"],
                       init + call("gin.increaseSignalShadow", [SID, "delta"]))
            for kind in ("indexed", "va", "counter"):
                counter = kind == "counter"
                selectors = {"indexed": ["signal_id"], "va": ["signal_win", "signal_offset"],
                             "counter": ["counter_id"]}[kind]
                loc = {"indexed": [SID], "va": location("signal"), "counter": [CID]}[kind]
                suffix = "Counter" if counter else "Signal"
                opts = dict(sharing=sharing)
                if not counter:
                    opts["signal_kind"] = kind
                names = ["ctx", *selectors, "context_id"]
                indices = {"indexed": (0, 2, 1), "va": (0, 3, 4, 1), "counter": None}[kind]
                reset = cg.codegen_gin_reset_counter if counter else cg.codegen_gin_reset_signal
                read = cg.codegen_gin_read_counter if counter else cg.codegen_gin_read_signal
                wait = cg.codegen_gin_wait_counter if counter else cg.codegen_gin_wait_signal
                self.check(reset(**opts), names, init + call("gin.reset" + suffix, loc), indices)
                for bits, order in itertools.product(range(1, 57 if counter else 65), LOAD):
                    kw = dict(opts, memory_order=order, bits=bits)
                    tail = [str(bits), "cuda::memory_order_" + order]
                    self.check(read(**kw), names, init + call("gin.read" + suffix, loc + tail, read=True),
                               indices, "uint64_t")
                    for coop in COOPS:
                        group = [coop_cpp(coop)]
                        if kind == "indexed":
                            h = cg.codegen_gin_wait_signal_meet_shadow(
                                coop=coop, sharing=sharing, memory_order=order, bits=bits)
                            self.check(h, names, init + call("gin.waitSignalMeetShadow", group + loc + tail))
                        for timeout in BOOL:
                            extra = ["timeout_cycles"] if timeout else []
                            h = wait(coop=coop, with_timeout=timeout, **kw)
                            wait_names = ["ctx", *selectors, "least", *extra, "context_id"]
                            layout = ["ctx", "least", *extra, "context_id", "signal_id",
                                      "signal_win", "signal_offset"]
                            projection = None if counter else tuple(layout.index(n) for n in wait_names)
                            args = group + loc + ["least"] + tail + extra
                            self.check(h, wait_names, init + call("gin.wait" + suffix, args, timeout),
                                       projection, "int32_t" if timeout else "void")


class TestValidation(unittest.TestCase):
    def test_fence_and_opt_flags_powerset_permutations_and_repeats(self):
        for empty, bits, normalize, fmt, table, emit in (
            ("none", ("put", "get"), bar.normalize_fence, bar.format_fence_cpp, FENCES,
             lambda value: bar.codegen_gin_barrier_sync(fence=value)),
            ("default", ("aggregate_requests", "may_skip_credit_check"),
             spec.normalize_opt_flags, spec.format_opt_flags_cpp, FLAGS,
             lambda value: cg.codegen_gin_put(opt_flags=value)),
        ):
            for count in range(5):
                for parts in itertools.product((empty, *bits), repeat=count):
                    canonical = "|".join(sorted(set(parts) - {empty})) or empty
                    raw = " | ".join(parts) + "| "
                    if empty == "none":
                        raw = raw.upper()
                    self.assertEqual(normalize(raw), canonical)
                    self.assertEqual(normalize(iter(parts)), canonical)
                    self.assertEqual(fmt(canonical)[0], table[canonical])
                    self.assertEqual(emit(raw), emit(canonical))
            for raw in ("invalid", [empty, "bad"], f"{empty}|BAD"):
                with self.assertRaises(ValueError):
                    normalize(raw)

    def test_bad_static_options_in_helpers_and_public_builders(self):
        bad_options = dict(team=["lsa", "WORLD", None], coop=["block", True],
                           sharing=["warp", 4], segment=["host", 0],
                           remote_action=["signal_inc", True], local_action=["counter_inc", 1],
                           given_release=["cta", 1], required_release=["warp", None],
                           opt_flags=["DEFAULT", "default|x"], signal_kind=["id", False],
                           value_dtype=["float16", "bool", "uint128", "float32x2"],
                           multimem=[1, "true"], all_contexts=[0, None],
                           memory_order=["consume", None], fence=["all", "get|x"])
        for func in [v for k, v in vars(cg).items() if k.startswith("codegen_gin_")] + [
            bar.codegen_lsa_barrier_sync, bar.codegen_gin_barrier_sync, bar.codegen_hybrid_barrier_sync,
            bar.lsa_sync, bar.gin_sync, bar.sync,
            *(getattr(ops, name) for name in ops.__all__ if name != "NCCL_GIN_OP_NAMES"),
        ]:
            params = inspect.signature(func).parameters
            args = [0 for p in params.values() if p.default is inspect.Parameter.empty]
            defaults = {}
            if "signal_id" in params and params["signal_id"].default is None:
                if func in (ops.read_signal, ops.reset_signal, ops.wait_signal, ops.signal):
                    defaults["signal_id"] = 0
            invalid = dict(bad_options)
            if func in (bar.sync, bar.codegen_hybrid_barrier_sync):
                invalid["team"] = ["node", "WORLD", 1]
            if "bits" in params:
                invalid["memory_order"] = ["release", "acq_rel", "bogus", None]
                invalid["bits"] = [True, 0, -1, "1", 1.5, 57 if "counter" in func.__name__ else 65]
            if func in (ops.signal, cg.codegen_gin_signal):
                invalid["remote_action"] = ["none", "signal_inc", None]
            for key in params.keys() & invalid.keys():
                for value in invalid[key]:
                    with self.subTest(fn=func.__name__, key=key, value=value):
                        with self.assertRaisesRegex(ValueError, "dtype" if key == "value_dtype" else key):
                            func(*args, **defaults, **{key: value})
        for func, args in ((bar.sync, [1]), (bar.codegen_hybrid_barrier_sync, [])):
            with self.assertRaisesRegex(ValueError, "multimem"):
                func(*args, team="rail", multimem=True)

    def test_every_selector_presence_combination_and_addend(self):
        for indexed, win, off in itertools.product(BOOL, repeat=3):
            kw = dict(signal_id=0 if indexed else None, signal_win=1 if win else None,
                      signal_offset=0 if off else None)
            mode = {(True, False, False): "indexed", (False, True, True): "va",
                    (False, False, False): "none"}.get((indexed, win, off))
            if mode in ("indexed", "va"):
                self.assertEqual(spec.validate_signal_mode(**kw), mode)
            else:
                for fn, args in ((ops.wait_signal, (1, 1)), (ops.read_signal, (1,)),
                                 (ops.reset_signal, (1,))):
                    with self.assertRaisesRegex(ValueError, "signal"):
                        fn(*args, **kw)
            for remote in ("none", *ACTIONS):
                expected = "none" if remote == "none" else ("va" if "_va_" in remote else "indexed")
                for fn, n in ((ops.put, 7), (ops.put_value, 5), (ops.signal, 2)):
                    if expected != mode or (fn is ops.signal and remote == "none"):
                        with self.assertRaisesRegex(ValueError, "signal|remote_action"):
                            fn(*([1] * n), remote_action=remote, **kw)
                    elif remote.endswith("_add"):
                        with self.assertRaisesRegex(ValueError, "signal_value"):
                            fn(*([1] * n), remote_action=remote, signal_value=None, **kw)
        for local, counter in (("none", 0), ("weak_counter_inc", None)):
            with self.assertRaisesRegex(ValueError, "counter_id"):
                ops.put(*([0] * 7), local_action=local, counter_id=counter)


class TestOfflineLowering(unittest.TestCase):
    """Run the real binding -> DictAttrs -> registered emitter path, replacing only TVM."""

    def setUp(self):
        self.registry = {}
        self.definitions = {}
        self.visited = set()
        stack = ExitStack()
        self.addCleanup(stack.close)

        def define(name, doc, args, *, effect="opaque", return_dtype="void"):
            self.assertNotIn(name, self.definitions)
            self.definitions[name] = ([key for key, _ in args], effect, return_dtype)

        def register(name, fn):
            self.assertNotIn(name, self.registry)
            self.registry[name] = fn

        def lower(name, args, attrs):
            self.visited.add(name)
            names, effect, dtype = self.definitions[name]
            self.assertEqual(effect, "pure" if name in ptr.NCCL_PTR_OP_NAMES else "opaque")
            self.assertEqual(len(args), len(names), name)
            helper, forwarded = self.registry[name](args, attrs)
            self.assertEqual(D.common.ir.parse_type_str(helper.return_type),
                             D.common.ir.parse_type_str(dtype))
            self.assertEqual(forwarded, args)
            indices = range(len(names)) if helper.arg_indices is None else helper.arg_indices
            self.assertEqual([names[i] for i in indices],
                             [p.split()[-1] for p in helper.c_signature[1:-1].split(",")])
            return helper, dict(zip(names, args)), attrs

        for mod, flag in ((bar, "_BARRIER_OPS_REGISTERED"), (ptr, "_PTR_OPS_REGISTERED"),
                          (ops, "_NCCL_GIN_OPS_REGISTERED"), (cg, "_CODEGEN_REGISTERED")):
            stack.enter_context(mock.patch.object(mod, flag, False))
            if mod is not cg:
                stack.enter_context(mock.patch.multiple(
                    mod, require_tvm_tirx=lambda: None, define_device_op=define, make_op_call=lower,
                    to_tir_expr=lambda value, dtype: (value, dtype),
                    emit_value_call=lambda node, name: ("value", node),
                ))
            if mod is not ops:
                stack.enter_context(mock.patch.multiple(
                    mod, register_cuda_codegen=register, emit_func_call=lambda h, args: (h, args),
                ))
            if mod in (ops, bar):
                stack.enter_context(mock.patch.object(mod, "emit_void_call", lambda node: ("void", node)))
        stack.enter_context(mock.patch.object(ops, "is_tir_expr", lambda x: hasattr(x, "ty")))
        for _ in range(2):
            ptr.register_nccl_ptrs()
            bar.register_nccl_barriers()
            ops.register_nccl_gin()
        self.assertEqual(self.registry.keys(), self.definitions.keys())

    def test_all_registered_ops_arity_effect_projection_and_dispatch(self):
        common = dict(coop="warp", sharing="cta")
        for fn, args in ((ptr.get_local_ptr, ("w", 11)), (ptr.get_lsa_ptr, ("w", 11, 2)),
                         (ptr.get_peer_ptr, ("w", 11, 4)), (ptr.get_lsa_multimem_ptr, ("w", 11, "c"))):
            kind, (_, values, attrs) = fn(*args)
            self.assertEqual((kind, attrs, values["offset"]), ("value", {}, (11, "uint64")))
        for fn, args, opts in (
            (bar.lsa_sync, ("c", 2), dict(multimem=True)),
            (bar.gin_sync, ("c", 2), dict(all_contexts=True, fence="put|get")),
            (bar.sync, ("c", 2), dict(team="lsa", multimem=True)),
            (ops.flush, ("c",), common), (ops.wait_request, ("c", "req"), common),
            (ops.wait_counter, ("c", 2, 7), dict(bits=12)),
            (ops.wait_signal, ("c", 7), dict(signal_id=2)),
            (ops.wait_signal, ("c", 7), dict(signal_win="w", signal_offset=16)),
        ):
            for timeout in (None, 0, 2**35):
                kind, (helper, values, attrs) = fn(*args, timeout_cycles=timeout, **opts)
                if timeout is not None:
                    self.assertEqual((kind, helper.return_type), ("value", "int32_t"))
                    self.assertEqual(values["timeout_cycles"], (timeout, "uint64"))
                else:
                    self.assertEqual((kind, helper.return_type), ("void", "void"))
                    self.assertNotIn("timeout_cycles", values)
                if "fence" in opts:
                    self.assertEqual(attrs["fence"], "get|put")
        for sel in (dict(signal_id=0), dict(signal_win="w", signal_offset=24)):
            self.assertEqual(ops.read_signal("c", **sel)[0], "value")
            self.assertEqual(ops.reset_signal("c", **sel)[0], "void")
        for result in (ops.increase_signal_shadow("c", 1, 4), ops.wait_signal_meet_shadow("c", 1),
                       ops.reset_counter("c", 1), ops.flush_async("c", 1, "req")):
            self.assertEqual(result[0], "void")
        self.assertEqual(ops.read_counter("c", 1)[0], "value")
        _, (h, vals, _) = ops.get("c", 2, "r", 8, "l", 24, 13, context_id=1, segment="mixed")
        self.assertEqual(list(vals.values()), ["c", (2, "int32"), "r", (8, "uint64"), "l",
                                              (24, "uint64"), (13, "uint64"), (1, "int32")])
        self.assertEqual(h, cg.codegen_gin_get(segment="mixed"))
        for remote in ("none", *ACTIONS):
            sel = {} if remote == "none" else (dict(signal_win="s", signal_offset=16)
                                                if "_va_" in remote else dict(signal_id=5))
            kw = dict(common, remote_action=remote, team="rail", given_release="block",
                      required_release="system", opt_flags="may_skip_credit_check|aggregate_requests")
            kwargs = dict(kw, **sel, context_id=3, signal_value=7)
            _, (h, vals, attrs) = ops.put("c", 2, "d", 4, "src", 8, 13, local_action="weak_counter_inc",
                                         counter_id=9, segment="host_numa", **kwargs)
            self.assertEqual(h, cg.codegen_gin_put(local_action="weak_counter_inc",
                                                  segment="host_numa", **kw))
            self.assertEqual(attrs["opt_flags"], "aggregate_requests|may_skip_credit_check")
            self.assertEqual(list(vals.values()), [
                "c", (2, "int32"), "d", (4, "uint64"), "src", (8, "uint64"), (13, "uint64"),
                (3, "int32"), (sel.get("signal_id", 0), "uint32"), sel.get("signal_win", "d"),
                (sel.get("signal_offset", 0), "uint64"), (0 if remote == "none" else 7, "uint64"),
                (9, "uint32"),
            ])
            if remote != "none":
                self.assertEqual(ops.signal("c", 2, **kwargs)[1][0], cg.codegen_gin_signal(**kw))
            for dtype in DTYPES:
                _, (h, vals, _) = ops.put_value("c", 2, "d", 16, 12, value_dtype=dtype, **kwargs)
                self.assertEqual(h, cg.codegen_gin_put_value(value_dtype=dtype, **kw))
                self.assertEqual(vals["value"], (12, dtype))
        self.assertEqual(self.visited, set(self.registry))
        self.assertEqual(self.visited, set((*ptr.NCCL_PTR_OP_NAMES, *bar.NCCL_BARRIER_OP_NAMES,
                                            *ops.NCCL_GIN_OP_NAMES)))

    def test_put_value_default_inference_and_registry_fallback(self):
        expr = SimpleNamespace(ty=SimpleNamespace(dtype="int32"))
        for value, dtype in ((5, "uint64"), (expr, "int32")):
            _, (h, vals, attrs) = ops.put_value("c", 1, "d", 8, value)
            self.assertEqual(attrs["value_dtype"], dtype)
            self.assertEqual(h, cg.codegen_gin_put_value(value_dtype=dtype))
            if value is expr:
                self.assertIs(vals["value"], expr)
                fallback, _ = self.registry["dist.nccl.gin.put_value"](list(vals.values()), {})
                self.assertEqual(fallback, h)
