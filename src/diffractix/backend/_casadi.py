"""MX tracing, ca.Callback integration, and compiled numerical functions for the CasADi backend."""

from functools import partial, wraps
from math import prod
from threading import RLock
from weakref import WeakKeyDictionary

import numpy as np

from . import _Backend, _SolverCallbackCompiler

try:
    import casadi as ca
except ImportError as exc:
    raise ImportError(
        "Diffractix cannot import CasADi. Install it with "
        "'pip install \"diffractix[casadi]\"', or select another backend."
    ) from exc

from ._casadi_array import (
    MXArray,
    TracingError,
    _Array,
    _Complex,
    _as_mx,
    _check_integer_range,
    _contains_mx,
    _eval_const,
    _is_const,
    _parts,
    _register_callback,
    _trace_state,
    xp,
)


def require(condition, message):
    if isinstance(condition, MXArray):
        if condition.shape:
            raise ValueError("require() needs a scalar condition.")
        if not _is_const(condition.data):
            return
        condition = bool(float(_eval_const(condition.data).item()))
    if not bool(condition):
        raise ValueError(message)


def _signature(arg):
    if isinstance(arg, (MXArray, _Complex)):
        return arg.shape, arg.dtype
    array = np.asarray(arg)
    if array.dtype.kind not in "bifuc":
        raise TracingError(f"CasADi MX inputs must be numerical, got dtype {array.dtype}.")
    return array.shape, array.dtype


def _symbol(index, shape, dtype):
    size = prod(shape)
    symbol = ca.MX.sym(f"arg{index}", size, 1)
    if dtype.kind == "c":
        imag = ca.MX.sym(f"arg{index}_imag", size, 1)
        real_dtype = np.empty((), dtype=dtype).real.dtype
        return (symbol, imag), _Complex(MXArray(symbol, shape, real_dtype), MXArray(imag, shape, real_dtype))
    return (symbol,), MXArray(symbol, shape, dtype)


def _output(value):
    shape, dtype = _signature(value)
    if dtype.kind == "c":
        real, imag = _parts(value)
        return [_as_mx(real, shape).data, _as_mx(imag, shape).data], shape, dtype
    return [_as_mx(value, shape).data], shape, dtype


def _input(value, shape, dtype):
    if dtype.kind == "c":
        return [entry for part in _parts(value) for entry in _input(part, shape, np.dtype(float))]
    if isinstance(value, MXArray):
        return [_as_mx(value, shape).data]
    if dtype.kind in "iu":
        _check_integer_range(np.asarray(value))
    if shape == ():
        return [float(value)]
    array = np.asarray(value)
    if array.shape != shape:
        array = np.broadcast_to(array, shape)
    return [array.reshape(-1, 1)]


def _result(values, shape, dtype, symbolic):
    if symbolic:
        if dtype.kind == "c":
            real_dtype = np.empty((), dtype=dtype).real.dtype
            return _Complex(MXArray(values[0], shape, real_dtype), MXArray(values[1], shape, real_dtype))
        return MXArray(values[0], shape, dtype)
    if dtype.kind == "c":
        real, imag = (value.full().reshape(shape) for value in values)
        if not shape:
            return complex(real.item(), imag.item())
        result = np.empty(shape, dtype=dtype)
        result.real, result.imag = real, imag
        return result
    if not shape:
        scalar = float(values[0])
        return scalar if dtype == np.dtype(float) else dtype.type(scalar)
    return values[0].full().reshape(shape).astype(dtype, copy=False)


class _Transforms:
    def __init__(self, theta=None):
        self.theta = theta
        self.traces = WeakKeyDictionary()
        self.lock = RLock()

    def trace(self, function, signature, static):
        try:
            traces = self.traces.setdefault(function, {})
        except TypeError:
            traces = {}
        key = signature, _static_key(static)
        if key not in traces:
            symbols, args = [], []
            static_args = dict(static)
            for index, entry in enumerate(signature):
                if entry is None:
                    args.append(static_args[index])
                elif index == 0 and self.theta is not None and entry == _signature(self.theta):
                    symbols.append(self.theta.data)
                    args.append(self.theta)
                else:
                    inputs, arg = _symbol(index, *entry)
                    symbols.extend(inputs)
                    args.append(arg)
            prev_callbacks = getattr(_trace_state, "callbacks", None)
            collected = []
            _trace_state.callbacks = collected
            try:
                output = function(*args)
            finally:
                _trace_state.callbacks = prev_callbacks
            if prev_callbacks is not None:
                prev_callbacks.extend(collected)
            traces[key] = symbols, args, _output(output), collected
        return traces[key]

    def compile(self, function, kind, argnum, signature, static):
        symbols, inputs, (outputs, shape, dtype), callbacks = self.trace(function, signature, static)
        if kind != "jit":
            arg_shape, arg_dtype = signature[argnum]
            if arg_dtype.kind != "f" or dtype.kind not in "fiu":
                raise TracingError("CasADi derivatives require a real floating input and real output.")
            output, = outputs
            if kind in ("grad", "hessian") and shape:
                raise TracingError(f"CasADi {kind} requires a scalar output.")
            x = inputs[argnum].data
            if kind == "grad":
                outputs, shape = [ca.gradient(output, x)], arg_shape
            elif kind == "jacobian":
                outputs, shape = [ca.vec(ca.jacobian(output, x).T)], shape + arg_shape
            else:
                outputs, shape = [ca.vec(ca.hessian(output, x)[0].T)], arg_shape + arg_shape
            dtype = arg_dtype
        callback = ca.Function("diffractix", symbols, outputs, {"allow_free": True})
        return callback, symbols, outputs, shape, dtype, callback.has_free(), callbacks

    def transform(self, function, kind, argnum=0, static_argnums=()):
        if kind == "jit" and not static_argnums and getattr(function, "_casadi_compiled", False):
            return function
        if isinstance(static_argnums, int):
            static_argnums = (static_argnums,)
        if kind != "jit" and not isinstance(argnum, int):
            raise TypeError("CasADi derivatives support one integer argnum.")
        functions = {}

        @wraps(function)
        def compiled(*args):
            if static_argnums:
                static = tuple((i, args[i]) for i in range(len(args))
                               if i in static_argnums or i - len(args) in static_argnums)
                static_indices = {i for i, _ in static}
                signature = tuple(None if i in static_indices else _signature(arg)
                                  for i, arg in enumerate(args))
            else:
                static = ()
                signature = tuple(_signature(arg) for arg in args)
            key = signature, _static_key(static)
            try:
                entry = functions.get(key)
            except TypeError as error:
                raise TracingError("CasADi static arguments must be hashable.") from error
            if entry is None:
                with self.lock:
                    entry = functions.get(key)
                    if entry is None:
                        entry = self.compile(function, kind, argnum, signature, static)
                        functions[key] = entry
            callback, symbols, outputs, shape, dtype, has_free, _callbacks = entry
            symbolic = any(isinstance(arg, (MXArray, _Complex)) for arg in args)
            if has_free:
                if not symbolic and getattr(_trace_state, "callbacks", None) is None:
                    raise TracingError("Cannot evaluate a CasADi MX function that captures a traced value.")
                mx_vals = [
                    value if isinstance(value, ca.MX) else ca.MX(value)
                    for arg, spec in zip(args, signature) if spec is not None
                    for value in _input(arg, *spec)
                ]
                sub_outs = list(ca.substitute(outputs, symbols, mx_vals)) if symbols else list(outputs)
                return _result(sub_outs, shape, dtype, True)
            values = [value for arg, spec in zip(args, signature) if spec is not None
                      for value in _input(arg, *spec)]
            return _result(callback.call(values), shape, dtype, symbolic)

        compiled._casadi_compiled = True
        return compiled


class _OpticalResultTrace:
    """Trace propagation once using symbolic theta and cache requested result fields."""

    def __init__(self, initial_values):
        _, self.theta = _symbol(0, *_signature(initial_values))
        self._result = None
        self._quantities = {}
        self._callbacks = []
        self._lock = RLock()

    def bindings(self, keys, run, resolve):
        with self._lock:
            prev_callbacks = getattr(_trace_state, "callbacks", None)
            _trace_state.callbacks = self._callbacks
            try:
                if self._result is None:
                    self._result = run(self.theta)
                for key in keys:
                    if key not in self._quantities:
                        # The callback compiles this expression with its own goals.
                        self._quantities[key] = resolve(key, self._result)
            finally:
                _trace_state.callbacks = prev_callbacks
            return {key: self._quantities[key] for key in keys}


def _optical_callback_compiler(cache, initial_values, run, resolve):
    trace = cache.get(_OpticalResultTrace)
    if trace is None:
        trace = cache.setdefault(_OpticalResultTrace, _OpticalResultTrace(initial_values))
    transforms = _Transforms(trace.theta)

    def bind_traced_result(theta, keys):
        if theta is not trace.theta:
            return None
        return trace.bindings(keys, run, resolve)

    return _SolverCallbackCompiler(
        jit=partial(transforms.transform, kind="jit"),
        grad=partial(transforms.transform, kind="grad"),
        jacobian=partial(transforms.transform, kind="jacobian"),
        hessian=partial(transforms.transform, kind="hessian"),
        bind_traced_result=bind_traced_result,
    )


def _static_key(static):
    return tuple((index, type(value), value) for index, value in static)


# ---------------------------------------------------------------------------
# Tier 2: custom_vjp via ca.Callback on MX
# ---------------------------------------------------------------------------


def _probe_value(arg):
    if isinstance(arg, _Complex):
        shape = arg.shape
        re_mx = _as_mx(arg.real, shape)
        im_mx = _as_mx(arg.imag, shape)
        if _is_const(re_mx.data) and _is_const(im_mx.data):
            re = _eval_const(re_mx.data).reshape(shape)
            im = _eval_const(im_mx.data).reshape(shape)
            return (re + 1j * im).astype(arg.dtype, copy=False)
        return np.full(shape, 0.5 + 0.25j, dtype=arg.dtype)
    if isinstance(arg, MXArray):
        if _is_const(arg.data):
            return _eval_const(arg.data).reshape(arg.shape).astype(arg.dtype, copy=False)
        return np.full(arg.shape, 0.5, dtype=arg.dtype)
    return arg


def _pack_concrete_outputs(out, out_is_tuple, out_specs):
    items = out if out_is_tuple else (out,)
    cols = []
    for item, (shape, _dtype, is_complex) in zip(items, out_specs):
        arr = np.asarray(item)
        if arr.shape != shape:
            arr = np.broadcast_to(arr, shape)
        if is_complex:
            cols.append(np.real(arr).astype(float, copy=False).reshape(-1, 1))
            cols.append(np.imag(arr).astype(float, copy=False).reshape(-1, 1))
        else:
            cols.append(np.real(arr).astype(float, copy=False).reshape(-1, 1))
    return cols


def _flatten_vjp_tree(obj, mx_inputs, traced_specs, probe_out):
    """Recursively flatten tuple/list args for CasADi custom_vjp callbacks."""
    if isinstance(obj, _Array):
        shape = obj.shape
        dtype = obj.dtype
        is_complex = isinstance(obj, _Complex)
        idx = len(traced_specs)
        traced_specs.append((shape, dtype, is_complex))
        if is_complex:
            re, im = _parts(obj)
            mx_inputs.extend([_as_mx(re, shape).data, _as_mx(im, shape).data])
        else:
            mx_inputs.append(_as_mx(obj, shape).data)
        probe_out.append(_probe_value(obj))
        return ("leaf", idx)
    if isinstance(obj, (tuple, list)):
        child_specs = []
        child_probes = []
        for item in obj:
            child_specs.append(_flatten_vjp_tree(item, mx_inputs, traced_specs, child_probes))
        probe_out.append(type(obj)(child_probes))
        return ("seq", type(obj), tuple(child_specs))
    probe_out.append(obj)
    return ("const", obj)


def _unflatten_vjp_tree(spec, flat_leaves):
    kind = spec[0]
    if kind == "leaf":
        return flat_leaves[spec[1]]
    if kind == "seq":
        _, seq_type, child_specs = spec
        return seq_type(_unflatten_vjp_tree(c, flat_leaves) for c in child_specs)
    return spec[1]


def _extract_grad_leaves(grad_obj, spec, out_leaves):
    kind = spec[0]
    if kind == "leaf":
        out_leaves[spec[1]] = grad_obj
        return
    if kind == "seq":
        _, _, child_specs = spec
        if grad_obj is None:
            for c in child_specs:
                _extract_grad_leaves(None, c, out_leaves)
            return
        for g_item, c in zip(grad_obj, child_specs):
            _extract_grad_leaves(g_item, c, out_leaves)


def _unpack_dm_inputs(dm_args, arg_specs, traced_specs):
    flat_leaves = []
    slot = 0
    for shape, dtype, is_complex in traced_specs:
        if is_complex:
            re = np.asarray(dm_args[slot], dtype=float).reshape(shape)
            im = np.asarray(dm_args[slot + 1], dtype=float).reshape(shape)
            slot += 2
            flat_leaves.append((re + 1j * im).astype(dtype, copy=False))
        else:
            arr = np.asarray(dm_args[slot], dtype=float).reshape(shape)
            slot += 1
            flat_leaves.append(arr.astype(dtype, copy=False))
    return [_unflatten_vjp_tree(spec, flat_leaves) for spec in arg_specs]


class _CustomVJPReverse(ca.Callback):
    def __init__(self, name, fwd, bwd, arg_specs, traced_specs, in_sizes, out_is_tuple, out_specs, out_sizes, nadj, opts):
        ca.Callback.__init__(self)
        self.fwd = fwd
        self.bwd = bwd
        self.arg_specs = arg_specs
        self.traced_specs = traced_specs
        self.in_sizes = in_sizes
        self.out_is_tuple = out_is_tuple
        self.out_specs = out_specs
        self.out_sizes = out_sizes
        self.n_in_p = len(in_sizes)
        self.n_out_p = len(out_sizes)
        self.nadj = nadj
        self.construct(name, opts)

    def get_n_in(self):
        return self.n_in_p + 2 * self.n_out_p

    def get_n_out(self):
        return self.n_in_p

    def get_sparsity_in(self, i):
        if i < self.n_in_p:
            return ca.Sparsity.dense(self.in_sizes[i], 1)
        off = i - self.n_in_p
        if off < self.n_out_p:
            return ca.Sparsity.dense(self.out_sizes[off], 1)
        return ca.Sparsity.dense(self.out_sizes[off - self.n_out_p], self.nadj)

    def get_sparsity_out(self, i):
        return ca.Sparsity.dense(self.in_sizes[i], self.nadj)

    def eval(self, arg):
        primal_args = _unpack_dm_inputs(arg[: self.n_in_p], self.arg_specs, self.traced_specs)
        _, res = self.fwd(*primal_args)

        adj_mats = [np.asarray(arg[self.n_in_p + self.n_out_p + j], dtype=float) for j in range(self.n_out_p)]
        out_cols = [np.zeros((sz, self.nadj), dtype=float) for sz in self.in_sizes]

        for k in range(self.nadj):
            # Reconstruct output cotangent in real-bilinear convention (Autograd/JAX):
            # g_bilin = dL/du - 1j * dL/dv.
            cot_items = []
            slot = 0
            for shape, dtype, is_complex in self.out_specs:
                if is_complex:
                    re = adj_mats[slot][:, k].reshape(shape)
                    im = adj_mats[slot + 1][:, k].reshape(shape)
                    slot += 2
                    cot_items.append((re - 1j * im).astype(dtype, copy=False))
                else:
                    val = adj_mats[slot][:, k].reshape(shape)
                    slot += 1
                    cot_items.append(val.astype(dtype, copy=False))
            cotangent = tuple(cot_items) if self.out_is_tuple else cot_items[0]

            grads = self.bwd(res, cotangent)
            if not isinstance(grads, tuple):
                grads = (grads,)

            grad_leaves = [None] * len(self.traced_specs)
            for g_arg, spec in zip(grads, self.arg_specs):
                _extract_grad_leaves(g_arg, spec, grad_leaves)

            in_slot = 0
            for g_leaf, (shape, _dtype, is_complex) in zip(grad_leaves, self.traced_specs):
                if g_leaf is None:
                    in_slot += 2 if is_complex else 1
                    continue
                g_arr = np.asarray(g_leaf)
                if g_arr.shape != shape:
                    g_arr = np.broadcast_to(g_arr, shape)
                if is_complex:
                    # Convert real-bilinear cotangent back to CasADi (dL/dx, dL/dy):
                    # dL/dx = Re(g_bilin), dL/dy = -Im(g_bilin).
                    out_cols[in_slot][:, k] = np.real(g_arr).ravel()
                    out_cols[in_slot + 1][:, k] = -np.imag(g_arr).ravel()
                    in_slot += 2
                else:
                    out_cols[in_slot][:, k] = np.real(g_arr).ravel()
                    in_slot += 1

        return out_cols


class _CustomVJPCallback(ca.Callback):
    def __init__(self, fun, fwd, bwd, arg_specs, traced_specs, out_is_tuple, out_specs):
        ca.Callback.__init__(self)
        self.fun = fun
        self.fwd = fwd
        self.bwd = bwd
        self.arg_specs = arg_specs
        self.traced_specs = traced_specs
        self.out_is_tuple = out_is_tuple
        self.out_specs = out_specs
        self.in_sizes = []
        for shape, _dtype, is_complex in traced_specs:
            sz = prod(shape)
            self.in_sizes.extend([sz, sz] if is_complex else [sz])
        self.out_sizes = []
        for shape, _dtype, is_complex in out_specs:
            sz = prod(shape)
            self.out_sizes.extend([sz, sz] if is_complex else [sz])
        self._refs = []
        self.construct(f"diffractix_vjp_{id(self)}", {})

    def get_n_in(self):
        return len(self.in_sizes)

    def get_n_out(self):
        return len(self.out_sizes)

    def get_sparsity_in(self, i):
        return ca.Sparsity.dense(self.in_sizes[i], 1)

    def get_sparsity_out(self, i):
        return ca.Sparsity.dense(self.out_sizes[i], 1)

    def eval(self, arg):
        concrete_args = _unpack_dm_inputs(arg, self.arg_specs, self.traced_specs)
        out = self.fun(*concrete_args)
        return _pack_concrete_outputs(out, self.out_is_tuple, self.out_specs)

    def has_reverse(self, nadj):
        return True

    def get_reverse(self, nadj, name, inames, onames, opts):
        rev = _CustomVJPReverse(
            name, self.fwd, self.bwd, self.arg_specs, self.traced_specs, self.in_sizes,
            self.out_is_tuple, self.out_specs, self.out_sizes, nadj, opts,
        )
        self._refs.append(rev)
        return rev


def custom_vjp(fun, fwd, bwd):
    @wraps(fun)
    def wrapped(*args):
        if not _contains_mx(args):
            return fun(*args)

        arg_specs = []
        traced_specs = []
        mx_inputs = []
        probe_args = []
        for arg in args:
            arg_specs.append(_flatten_vjp_tree(arg, mx_inputs, traced_specs, probe_args))

        probe_out = fun(*probe_args)
        out_is_tuple = isinstance(probe_out, tuple)
        probe_items = probe_out if out_is_tuple else (probe_out,)
        out_specs = []
        for item in probe_items:
            arr = np.asarray(item)
            out_specs.append((arr.shape, arr.dtype, arr.dtype.kind == "c"))

        cb = _register_callback(_CustomVJPCallback(fun, fwd, bwd, arg_specs, traced_specs, out_is_tuple, out_specs))
        mx_outputs = cb.call(mx_inputs)

        wrapped_outs = []
        slot = 0
        for shape, dtype, is_complex in out_specs:
            if is_complex:
                real_dtype = np.empty((), dtype=dtype).real.dtype
                wrapped_outs.append(
                    _Complex(
                        MXArray(mx_outputs[slot], shape, real_dtype),
                        MXArray(mx_outputs[slot + 1], shape, real_dtype),
                    )
                )
                slot += 2
            else:
                wrapped_outs.append(MXArray(mx_outputs[slot], shape, dtype))
                slot += 1
        return tuple(wrapped_outs) if out_is_tuple else wrapped_outs[0]

    return wrapped


_transforms = _Transforms()


def grad(function, argnum=0):
    return _transforms.transform(function, "grad", argnum)


def jacobian(function, argnum=0):
    return _transforms.transform(function, "jacobian", argnum)


def hessian(function, argnum=0):
    return _transforms.transform(function, "hessian", argnum)


def jit(function, *, static_argnums=()):
    return _transforms.transform(function, "jit", static_argnums=static_argnums)


def _load_casadi() -> _Backend:
    return _Backend(
        name="casadi",
        xp=xp,
        grad=grad,
        jacobian=jacobian,
        hessian=hessian,
        jit=jit,
        custom_vjp=custom_vjp,
        require=require,
        tracing_errors=(TracingError,),
        optical_callback_compiler=_optical_callback_compiler,
    )
