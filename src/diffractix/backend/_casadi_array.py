"""Private NumPy-shaped values used while tracing with CasADi MX."""

from dataclasses import dataclass
from functools import wraps
from math import prod
import threading

import casadi as ca
import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin

from . import _TracingError as TracingError

# Stateless parameterized callbacks (FFT, Cholesky, eigh) live for process lifetime.
_CALLBACK_CACHE: dict = {}
# Persistent fallback store for custom_vjp callbacks created outside _Transforms.trace().
_PERSISTENT_CALLBACKS: list = []
_trace_state = threading.local()


def _register_callback(cb):
    active = getattr(_trace_state, "callbacks", None)
    if active is not None:
        active.append(cb)
    else:
        _PERSISTENT_CALLBACKS.append(cb)
    return cb


def _is_const(expr: ca.MX) -> bool:
    return expr.is_constant() or not ca.symvar(expr)


def _eval_const(expr: ca.MX) -> np.ndarray:
    return np.asarray(ca.evalf(expr), dtype=float)


class _Array(NDArrayOperatorsMixin):
    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return prod(self.shape)

    @property
    def T(self):
        return xp.transpose(self)

    def __len__(self):
        if not self.shape:
            raise TypeError("len() of a traced scalar")
        return self.shape[0]

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def __array__(self, dtype=None, copy=None):
        raise TracingError("Cannot convert a CasADi MX value to a NumPy array. Use backend.xp.")

    def __bool__(self):
        raise TracingError(
            "Cannot branch in Python on a CasADi MX value. Use backend.xp.where. "
            "CasADi traces derivatives even with jit=False."
        )

    def __float__(self):
        raise TracingError("Cannot convert a CasADi MX value to a Python float.")

    def __int__(self):
        raise TracingError("Cannot convert a CasADi MX value to a Python integer.")

    __index__ = __int__

    def __matmul__(self, other):
        return xp.matmul(self, other)

    def __rmatmul__(self, other):
        return xp.matmul(other, self)

    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        if method != "__call__" or kwargs:
            raise TracingError(f"Unsupported CasADi operation: {ufunc.__name__}.{method}.")
        if ufunc is np.matmul:
            return xp.matmul(*args)
        return _elementwise(ufunc.__name__, *args)

    def copy(self):
        return self

    def conj(self):
        return xp.conj(self)

    conjugate = conj

    def transpose(self, *axes):
        if not axes:
            return xp.transpose(self)
        if len(axes) == 1 and (axes[0] is None or isinstance(axes[0], (tuple, list))):
            return xp.transpose(self, axes[0])
        return xp.transpose(self, axes)

    def sum(self, axis=None, keepdims=False):
        return xp.sum(self, axis=axis, keepdims=keepdims)

    def mean(self, axis=None, keepdims=False):
        return xp.mean(self, axis=axis, keepdims=keepdims)

    def min(self, axis=None, keepdims=False):
        return xp.min(self, axis=axis, keepdims=keepdims)

    def max(self, axis=None, keepdims=False):
        return xp.max(self, axis=axis, keepdims=keepdims)

    def all(self, axis=None, keepdims=False):
        return xp.all(self, axis=axis, keepdims=keepdims)

    def any(self, axis=None, keepdims=False):
        return xp.any(self, axis=axis, keepdims=keepdims)


@dataclass(eq=False)
class MXArray(_Array):
    # Keep all data in a column in NumPy's row-major order.
    data: ca.MX
    shape: tuple[int, ...] = ()
    dtype: np.dtype = np.dtype(float)

    def __getitem__(self, key):
        indices = np.arange(self.size).reshape(self.shape)[key]
        flat = np.ravel(indices)
        data = ca.MX.zeros(0, 1) if flat.size == 0 else ca.vec(self.data[flat.tolist()])
        return MXArray(data, np.shape(indices), self.dtype)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        size = self.size
        shape = np.empty(size, dtype=np.uint8).reshape(shape).shape
        return MXArray(self.data, shape, self.dtype)

    def ravel(self):
        return MXArray(self.data, (self.size,), self.dtype)

    @property
    def real(self):
        return self

    @property
    def imag(self):
        return MXArray(ca.MX.zeros(self.size, 1), self.shape, self.dtype)

    def astype(self, dtype):
        target = np.dtype(dtype)
        if target == self.dtype:
            return self
        if target.kind == "c":
            real_dtype = np.empty((), dtype=target).real.dtype
            return _Complex(
                MXArray(self.data, self.shape, real_dtype),
                MXArray(ca.MX.zeros(self.size, 1), self.shape, real_dtype),
            )
        if target.kind == "b":
            return MXArray(self.data != 0, self.shape, target)
        return MXArray(self.data, self.shape, target)


# Preserve public/internal name used by existing tests.
SXArray = MXArray


@dataclass(eq=False)
class _Complex(_Array):
    real: object
    imag: object

    @property
    def dtype(self):
        return np.result_type(_dtype_operand(self.real), _dtype_operand(self.imag), np.complex64)

    @property
    def shape(self):
        return np.broadcast_shapes(np.shape(self.real), np.shape(self.imag))

    def __getitem__(self, key):
        return _Complex(_as_mx(self.real, self.shape)[key], _as_mx(self.imag, self.shape)[key])

    def ravel(self):
        return _Complex(_as_mx(self.real, self.shape).ravel(), _as_mx(self.imag, self.shape).ravel())

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _Complex(
            _as_mx(self.real, self.shape).reshape(shape),
            _as_mx(self.imag, self.shape).reshape(shape),
        )

    def astype(self, dtype):
        target = np.dtype(dtype)
        if target.kind == "c":
            real_dtype = np.empty((), dtype=target).real.dtype
            return _Complex(
                _as_mx(self.real, self.shape).astype(real_dtype),
                _as_mx(self.imag, self.shape).astype(real_dtype),
            )
        return _as_mx(self.real, self.shape).astype(target)


def _as_mx(value, shape):
    if isinstance(value, MXArray):
        if value.shape == shape:
            return value
        if prod(shape) == 0:
            return MXArray(ca.MX.zeros(0, 1), shape, value.dtype)
        indices = np.broadcast_to(np.arange(value.size).reshape(value.shape), shape)
        return MXArray(ca.vec(value.data[indices.ravel().tolist()]), shape, value.dtype)
    array = np.broadcast_to(np.asarray(value), shape)
    if array.dtype.kind not in "bifu":
        raise TracingError(f"CasADi MX needs real numerical values, got dtype {array.dtype}.")
    _check_integer_range(array)
    if array.size == 0:
        return MXArray(ca.MX.zeros(0, 1), shape, array.dtype)
    return MXArray(ca.MX(array.astype(float).reshape(-1, 1)), shape, array.dtype)


_as_sx = _as_mx


def _check_integer_range(array):
    # CasADi stores doubles. Beyond this bound consecutive integers lose precision.
    if array.dtype.kind in "iu" and array.dtype.itemsize >= 8:
        if np.any(array > 2**53) or (array.dtype.kind == "i" and np.any(array < -(2**53))):
            raise TracingError("CasADi cannot represent integers outside the exact double-precision range.")


def _parts(value):
    if isinstance(value, _Complex):
        return value.real, value.imag
    if isinstance(value, MXArray):
        return value, 0
    return np.real(value), np.imag(value)


def _is_complex(value):
    return isinstance(value, _Complex) or (not isinstance(value, MXArray) and np.iscomplexobj(value))


def _dtype_operand(value):
    if isinstance(value, _Array):
        return value.dtype
    return np.asarray(value) if isinstance(value, (tuple, list)) else value


def _complex_op(name, *args):
    a, b = _parts(args[0])
    if name == "negative":
        return _Complex(-a, -b)
    if name == "positive":
        return _Complex(a, b)
    if name == "absolute":
        norm2 = a * a + b * b
        nz = norm2 > 0
        return xp.where(nz, xp.sqrt(xp.where(nz, norm2, 1.0)), 0.0)
    if name == "square" or (
        name == "power"
        and not isinstance(args[1], _Array)
        and np.shape(args[1]) == ()
        and args[1] == 2
    ):
        return _Complex(a * a - b * b, 2 * a * b)
    if name == "conjugate":
        return _Complex(a, -b)
    if name == "exp":
        ea = xp.exp(a)
        return _Complex(ea * xp.cos(b), ea * xp.sin(b))
    if name == "log":
        norm2 = a * a + b * b
        nz = norm2 > 0
        r = xp.where(nz, xp.sqrt(xp.where(nz, norm2, 1.0)), 1.0)
        return _Complex(xp.where(nz, xp.log(r), -np.inf), xp.where(nz, xp.arctan2(b, a), 0.0))
    if name == "sqrt":
        norm2 = a * a + b * b
        nz = norm2 > 0
        r = xp.where(nz, xp.sqrt(xp.where(nz, norm2, 1.0)), 0.0)
        u_arg = 0.5 * (r + a)
        u_pos = u_arg > 0
        u = xp.where(u_pos, xp.sqrt(xp.where(u_pos, u_arg, 1.0)), 0.0)
        u_safe = xp.where(u_pos, u, 1.0)
        neg_a_pos = a < 0
        v_branch = xp.where(neg_a_pos, xp.sqrt(xp.where(neg_a_pos, -a, 1.0)), 0.0)
        v = xp.where(u_pos, b / (2.0 * u_safe), xp.where(b < 0, -v_branch, v_branch))
        return _Complex(u, v)
    if name == "sin":
        return _Complex(xp.sin(a) * xp.cosh(b), xp.cos(a) * xp.sinh(b))
    if name == "cos":
        return _Complex(xp.cos(a) * xp.cosh(b), -xp.sin(a) * xp.sinh(b))
    if name == "sinh":
        return _Complex(xp.sinh(a) * xp.cos(b), xp.cosh(a) * xp.sin(b))
    if name == "cosh":
        return _Complex(xp.cosh(a) * xp.cos(b), xp.sinh(a) * xp.sin(b))
    if name == "tan":
        return xp.sin(args[0]) / xp.cos(args[0])
    if name == "tanh":
        return xp.sinh(args[0]) / xp.cosh(args[0])
    if name in ("isfinite", "isinf", "isnan"):
        op = getattr(xp, name)
        return op(a) & op(b) if name == "isfinite" else op(a) | op(b)
    if len(args) == 2:
        c, d = _parts(args[1])
        if name == "add":
            return _Complex(a + c, b + d)
        if name == "subtract":
            return _Complex(a - c, b - d)
        if name == "multiply":
            if not _is_complex(args[1]):
                return _Complex(a * c, b * c)
            if not _is_complex(args[0]):
                return _Complex(a * c, a * d)
            return _Complex(a * c - b * d, a * d + b * c)
        if name in ("divide", "true_divide"):
            if not _is_complex(args[1]):
                return _Complex(a / c, b / c)
            norm = c * c + d * d
            nz = norm > 0
            safe_norm = xp.where(nz, norm, 1.0)
            re_num = a * c + b * d
            im_num = b * c - a * d
            return _Complex(
                xp.where(nz, re_num / safe_norm, re_num / norm),
                xp.where(nz, im_num / safe_norm, im_num / norm),
            )
        if name == "power":
            if not isinstance(args[1], _Array) and np.shape(args[1]) == () and not _is_complex(args[1]):
                if args[1] == 0:
                    shape = np.shape(args[0])
                    return _Complex(xp.ones(shape), xp.zeros(shape))
                if args[1] == 1:
                    return args[0]
                if args[1] == -1:
                    return 1.0 / args[0]
            return xp.exp(args[1] * xp.log(args[0]))
        if name == "equal":
            return (a == c) & (b == d)
        if name == "not_equal":
            return (a != c) | (b != d)
    raise TracingError(f"CasADi does not support {name} on traced complex values.")


def _divide(a, b):
    if a.numel() == 0:
        return a
    # CasADi simplifies 0 / x and x / x even at x == 0.
    result = ca.rdivide(a, b)
    if _is_const(b) and np.all(_eval_const(b) != 0):
        return result
    reciprocal = ca.rdivide(1, b)
    invalid = ca.if_else(a < 0, -reciprocal, ca.if_else(a > 0, reciprocal, np.nan))
    return ca.if_else(b == 0, invalid, result)


def _extreme(operation, a, b):
    # CasADi's fmin/fmax select the non-NaN operand. NumPy's minimum/maximum propagate NaN.
    valid = ca.logic_and(ca.fabs(a) <= np.inf, ca.fabs(b) <= np.inf)
    return ca.if_else(valid, operation(a, b), np.nan)


def _mod(a, b):
    return a - b * ca.floor(ca.rdivide(a, b))


_REAL_OPS = {
    "add": ca.plus, "subtract": ca.minus, "multiply": ca.times,
    "divide": _divide, "true_divide": _divide, "power": ca.power,
    "negative": ca.MX.__neg__, "positive": lambda x: x,
    "square": lambda x: x * x, "absolute": ca.fabs, "conjugate": lambda x: x,
    "sqrt": ca.sqrt, "exp": ca.exp, "log": ca.log,
    "log10": ca.log10, "log2": lambda x: ca.log(x) / np.log(2.0),
    "log1p": lambda x: ca.log(1.0 + x), "expm1": lambda x: ca.exp(x) - 1.0,
    "sin": ca.sin, "cos": ca.cos, "tan": ca.tan,
    "arcsin": ca.asin, "arccos": ca.acos, "arctan": ca.atan,
    "sinh": ca.sinh, "cosh": ca.cosh, "tanh": ca.tanh,
    "arcsinh": ca.asinh, "arccosh": ca.acosh, "arctanh": ca.atanh,
    "arctan2": ca.atan2,
    "floor": ca.floor, "ceil": ca.ceil, "rint": lambda x: ca.floor(x + 0.5),
    "remainder": _mod, "mod": _mod, "fmod": ca.fmod,
    "sign": ca.sign,
    "maximum": lambda a, b: _extreme(ca.fmax, a, b),
    "minimum": lambda a, b: _extreme(ca.fmin, a, b),
    "less": ca.MX.__lt__, "less_equal": ca.MX.__le__,
    "greater": ca.MX.__gt__, "greater_equal": ca.MX.__ge__,
    "equal": ca.MX.__eq__, "not_equal": ca.MX.__ne__,
    "logical_and": ca.logic_and, "logical_or": ca.logic_or, "logical_not": ca.logic_not,
    "bitwise_and": ca.logic_and, "bitwise_or": ca.logic_or, "invert": ca.logic_not,
    "isfinite": lambda x: ca.fabs(x) < np.inf,
    "isinf": lambda x: ca.fabs(x) == np.inf,
    "isnan": lambda x: ca.logic_not(ca.fabs(x) <= np.inf),
}
_PREDICATES = frozenset({
    "less", "less_equal", "greater", "greater_equal", "equal", "not_equal",
    "logical_and", "logical_or", "logical_not", "bitwise_and", "bitwise_or", "invert",
    "isfinite", "isinf", "isnan",
})


def _elementwise(name, *args):
    if any(_is_complex(arg) for arg in args):
        return _complex_op(name, *args)
    shape = np.broadcast_shapes(*(np.shape(arg) for arg in args))
    if name not in _REAL_OPS:
        raise TracingError(f"CasADi does not support {name} on traced values.")
    values = tuple(_as_mx(arg, shape) for arg in args)
    if name in ("bitwise_and", "bitwise_or", "invert") and any(value.dtype.kind != "b" for value in values):
        raise TracingError(f"CasADi supports {name} only on Boolean predicates.")
    dtype = np.dtype(bool) if name in _PREDICATES else np.result_type(*map(_dtype_operand, args))
    if dtype.kind in "biu" and name not in _PREDICATES:
        dtype = np.dtype(float)
    if prod(shape) == 0:
        return MXArray(ca.MX.zeros(0, 1), shape, dtype)
    return MXArray(_REAL_OPS[name](*(value.data for value in values)), shape, dtype)


def _assemble(values, operation, axis):
    if any(_is_complex(value) for value in values):
        real, imag = zip(*(_parts(value) for value in values))
        shapes = [np.shape(value) for value in values]
        return _Complex(
            _assemble([_as_mx(v, s) for v, s in zip(real, shapes)], operation, axis),
            _assemble([_as_mx(v, s) for v, s in zip(imag, shapes)], operation, axis),
        )
    arrays = [_as_mx(value, np.shape(value)) for value in values]
    offset = 0
    indices = []
    for array in arrays:
        indices.append(np.arange(offset, offset + array.size).reshape(array.shape))
        offset += array.size
    order = operation(indices, axis=axis)
    dtype = np.result_type(*(array.dtype for array in arrays))
    if order.size == 0:
        return MXArray(ca.MX.zeros(0, 1), order.shape, dtype)
    non_empty = [array.data for array in arrays if array.size > 0]
    data = ca.vertcat(*non_empty)[order.ravel().tolist()]
    return MXArray(ca.vec(data), order.shape, dtype)


def _gather(arr, flat_indices, out_shape):
    if isinstance(arr, _Complex):
        return _Complex(
            _gather(_as_mx(arr.real, arr.shape), flat_indices, out_shape),
            _gather(_as_mx(arr.imag, arr.shape), flat_indices, out_shape),
        )
    arr_mx = _as_mx(arr, np.shape(arr))
    if prod(out_shape) == 0:
        return MXArray(ca.MX.zeros(0, 1), out_shape, arr_mx.dtype)
    return MXArray(ca.vec(arr_mx.data[flat_indices.tolist()]), out_shape, arr_mx.dtype)


# What a run with plain numbers is made of. Every operation asks for it, so it is known by its type alone.
_PLAIN = frozenset((float, int, bool, complex, np.ndarray, np.float64, np.complex128, np.int64, np.bool_, str, type(None)))


def _contains_mx(value):
    if type(value) in _PLAIN:
        return False
    if isinstance(value, _Array):
        return True
    if isinstance(value, (tuple, list)):
        for item in value:
            if type(item) not in _PLAIN and _contains_mx(item):
                return True
    return False


_FLOATS = frozenset((float, complex, np.float64, np.complex128))


def _stack_plain(values, axis):
    """``np.stack``, by the shorter way that gives the same for a few numbers."""
    if axis == 0 and isinstance(values, (tuple, list)) and values and all(type(value) in _FLOATS for value in values):
        return np.array(values)
    return np.stack(values, axis=axis)


_contains_sx = _contains_mx


def _normalize_axes(axis, ndim):
    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, (int, np.integer)):
        axes = (int(axis),)
    else:
        axes = tuple(int(a) for a in axis)
    norm = []
    for a in axes:
        if a < -ndim or a >= ndim:
            raise np.exceptions.AxisError(a, ndim)
        norm.append(a % ndim)
    return tuple(dict.fromkeys(norm))


def _reduce_real(arr: MXArray, kind: str, axis=None, keepdims=False):
    axes = _normalize_axes(axis, arr.ndim)
    if keepdims:
        out_shape = tuple(1 if i in axes else arr.shape[i] for i in range(arr.ndim))
    else:
        out_shape = tuple(arr.shape[i] for i in range(arr.ndim) if i not in axes)

    if kind == "sum":
        out_dtype = np.sum(np.empty(0, dtype=arr.dtype)).dtype
    elif kind in ("all", "any"):
        out_dtype = np.dtype(bool)
    else:
        out_dtype = arr.dtype

    if not axes:
        return MXArray(arr.data, out_shape, out_dtype)

    if len(axes) == arr.ndim:
        if arr.size == 0:
            if kind == "sum":
                return MXArray(ca.MX(0.0), out_shape, out_dtype)
            if kind == "all":
                return MXArray(ca.MX(1.0), out_shape, out_dtype)
            if kind == "any":
                return MXArray(ca.MX(0.0), out_shape, out_dtype)
            raise ValueError(f"zero-size array to reduction operation {kind} which has no identity")
        if kind == "sum":
            val = ca.sum1(arr.data)
        elif kind == "min":
            val = ca.mmin(arr.data)
        elif kind == "max":
            val = ca.mmax(arr.data)
        elif kind == "all":
            val = ca.sum1(arr.data != 0) == arr.size
        elif kind == "any":
            val = ca.sum1(arr.data != 0) > 0
        else:
            raise TracingError(f"Unsupported reduction {kind}.")
        return MXArray(val, out_shape, out_dtype)

    kept_axes = [i for i in range(arr.ndim) if i not in axes]
    perm = tuple(kept_axes) + axes
    kept_size = prod(arr.shape[i] for i in kept_axes)
    red_size = prod(arr.shape[i] for i in axes)

    if kept_size == 0:
        return MXArray(ca.MX.zeros(0, 1), out_shape, out_dtype)
    if red_size == 0:
        if kind == "sum":
            return MXArray(ca.MX.zeros(kept_size, 1), out_shape, out_dtype)
        if kind == "all":
            return MXArray(ca.MX.ones(kept_size, 1), out_shape, out_dtype)
        if kind == "any":
            return MXArray(ca.MX.zeros(kept_size, 1), out_shape, out_dtype)
        raise ValueError(f"zero-size array to reduction operation {kind} which has no identity")

    arr_p = xp.transpose(arr, perm) if perm != tuple(range(arr.ndim)) else arr
    # Row-major (kept_size, red_size) -> column-major (red_size, kept_size).
    mat = ca.reshape(arr_p.data, red_size, kept_size)
    if kind == "sum":
        res = ca.sum1(mat).T
    elif kind == "all":
        res = (ca.sum1(mat != 0) == red_size).T
    elif kind == "any":
        res = (ca.sum1(mat != 0) > 0).T
    elif kind in ("min", "max"):
        op = ca.fmin if kind == "min" else ca.fmax
        acc = mat[0, :]
        for r in range(1, red_size):
            acc = _extreme(op, acc, mat[r, :])
        res = acc.T
    else:
        raise TracingError(f"Unsupported reduction {kind}.")
    return MXArray(res, out_shape, out_dtype)


# ---------------------------------------------------------------------------
# Matrix multiplication and general einsum
# ---------------------------------------------------------------------------


def _matmul_2d_real(a_mx: ca.MX, b_mx: ca.MX, m: int, k: int, n: int) -> ca.MX:
    if m * n == 0:
        return ca.MX.zeros(0, 1)
    if k == 0:
        return ca.MX.zeros(m * n, 1)
    a_mat = ca.reshape(a_mx, k, m).T
    b_mat = ca.reshape(b_mx, n, k).T
    return ca.vec((a_mat @ b_mat).T)


def _matmul_real(a, b):
    a_shape, b_shape = np.shape(a), np.shape(b)
    if not a_shape or not b_shape:
        raise ValueError("matmul: Input operand does not have enough dimensions (has 0, gufunc core with signature (n?,k),(k,m?)->(n?,m?) requires 1)")
    a_1d = len(a_shape) == 1
    b_1d = len(b_shape) == 1
    a_arr = _as_mx(a, a_shape)
    b_arr = _as_mx(b, b_shape)
    if a_1d:
        a_arr = a_arr.reshape((1, a_shape[0]))
    if b_1d:
        b_arr = b_arr.reshape((b_shape[0], 1))

    m, k = a_arr.shape[-2], a_arr.shape[-1]
    k2, n = b_arr.shape[-2], b_arr.shape[-1]
    if k != k2:
        raise ValueError(f"matmul: Input operand 1 has a mismatch in its core dimension 0 ({k} != {k2})")

    batch_shape = np.broadcast_shapes(a_arr.shape[:-2], b_arr.shape[:-2])
    a_b = _as_mx(a_arr, batch_shape + (m, k))
    b_b = _as_mx(b_arr, batch_shape + (k, n))
    batch_size = prod(batch_shape) if batch_shape else 1

    if batch_size == 0 or m == 0 or n == 0:
        out_data = ca.MX.zeros(0, 1)
    elif batch_size == 1:
        out_data = _matmul_2d_real(a_b.data, b_b.data, m, k, n)
    else:
        a_stride = m * k
        b_stride = k * n
        blocks = []
        for idx in range(batch_size):
            a_blk = a_b.data[idx * a_stride : (idx + 1) * a_stride]
            b_blk = b_b.data[idx * b_stride : (idx + 1) * b_stride]
            blocks.append(_matmul_2d_real(a_blk, b_blk, m, k, n))
        out_data = ca.vertcat(*blocks)

    out_shape = batch_shape + (() if a_1d else (m,)) + (() if b_1d else (n,))
    dtype = np.result_type(a_arr.dtype, b_arr.dtype, float)
    return MXArray(out_data, out_shape, dtype)


def _expand_einsum_ellipsis(subscripts: str, shapes: list[tuple[int, ...]]):
    subscripts = subscripts.replace(" ", "")
    if "->" in subscripts:
        in_str, out_str = subscripts.split("->")
        explicit_out = True
    else:
        in_str, out_str = subscripts, ""
        explicit_out = False
    in_terms = in_str.split(",")
    if len(in_terms) != len(shapes):
        raise ValueError("einsum: number of operands does not match subscripts.")

    used = set(subscripts.replace(".", "").replace(",", "").replace("-", "").replace(">", ""))
    pool = [ch for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if ch not in used]

    ell_ndim = 0
    for term, shp in zip(in_terms, shapes):
        if "..." in term:
            ell_ndim = max(ell_ndim, len(shp) - (len(term) - 3))
    ell_labels = "".join(pool[:ell_ndim])

    expanded_in = []
    for term, shp in zip(in_terms, shapes):
        if "..." in term:
            n_ell = len(shp) - (len(term) - 3)
            expanded_in.append(term.replace("...", ell_labels[ell_ndim - n_ell :]))
        else:
            expanded_in.append(term)

    if explicit_out:
        expanded_out = out_str.replace("...", ell_labels)
    else:
        counts: dict[str, int] = {}
        for term in expanded_in:
            for ch in term:
                counts[ch] = counts.get(ch, 0) + 1
        expanded_out = "".join(sorted(ch for ch, c in counts.items() if c == 1))
    return expanded_in, expanded_out


def _einsum_single(arr, in_sub: str, out_sub: str):
    # Handle repeated indices (diagonal) first.
    if len(set(in_sub)) < len(in_sub):
        unique_sub = []
        for ch in in_sub:
            if ch not in unique_sub:
                unique_sub.append(ch)
        shape = np.shape(arr)
        dim_map = {ch: shape[in_sub.index(ch)] for ch in unique_sub}
        new_shape = tuple(dim_map[ch] for ch in unique_sub)
        grids = np.meshgrid(*(np.arange(dim_map[ch]) for ch in unique_sub), indexing="ij")
        grid_map = dict(zip(unique_sub, grids))
        idx_tuple = tuple(grid_map[ch] for ch in in_sub)
        flat_idx = np.ravel_multi_index(idx_tuple, shape).ravel()
        arr = _gather(arr, flat_idx, new_shape)
        in_sub = "".join(unique_sub)

    sum_axes = tuple(i for i, ch in enumerate(in_sub) if ch not in out_sub)
    if sum_axes:
        arr = xp.sum(arr, axis=sum_axes)
        in_sub = "".join(ch for ch in in_sub if ch in out_sub)

    if in_sub != out_sub:
        perm = tuple(in_sub.index(ch) for ch in out_sub)
        arr = xp.transpose(arr, perm)
    return arr


def _einsum_pair(a, sub_a: str, b, sub_b: str, out_sub: str):
    # Reduce any repeated or unused-exclusive indices on each operand first.
    needed_a = "".join(dict.fromkeys(ch for ch in sub_a if ch in sub_b or ch in out_sub))
    if needed_a != sub_a:
        a = _einsum_single(a, sub_a, needed_a)
        sub_a = needed_a
    needed_b = "".join(dict.fromkeys(ch for ch in sub_b if ch in sub_a or ch in out_sub))
    if needed_b != sub_b:
        b = _einsum_single(b, sub_b, needed_b)
        sub_b = needed_b

    batch = [ch for ch in sub_a if ch in sub_b and ch in out_sub]
    contract = [ch for ch in sub_a if ch in sub_b and ch not in out_sub]
    free_a = [ch for ch in sub_a if ch not in sub_b and ch in out_sub]
    free_b = [ch for ch in sub_b if ch not in sub_a and ch in out_sub]

    shape_a, shape_b = np.shape(a), np.shape(b)
    dims = {}
    for ch, d in zip(sub_a, shape_a):
        dims[ch] = d
    for ch, d in zip(sub_b, shape_b):
        dims[ch] = d

    order_a = batch + free_a + contract
    order_b = batch + contract + free_b
    if "".join(order_a) != sub_a:
        a = xp.transpose(a, tuple(sub_a.index(ch) for ch in order_a))
    if "".join(order_b) != sub_b:
        b = xp.transpose(b, tuple(sub_b.index(ch) for ch in order_b))

    b_size = prod(dims[ch] for ch in batch) if batch else 1
    m_size = prod(dims[ch] for ch in free_a) if free_a else 1
    k_size = prod(dims[ch] for ch in contract) if contract else 1
    n_size = prod(dims[ch] for ch in free_b) if free_b else 1

    a_3d = xp.reshape(a, (b_size, m_size, k_size))
    b_3d = xp.reshape(b, (b_size, k_size, n_size))
    c_3d = xp.matmul(a_3d, b_3d)

    c_labels = batch + free_a + free_b
    c_shape = tuple(dims[ch] for ch in c_labels)
    c = xp.reshape(c_3d, c_shape)
    c_sub = "".join(c_labels)
    if c_sub != out_sub:
        c = xp.transpose(c, tuple(c_sub.index(ch) for ch in out_sub))
    return c


# ---------------------------------------------------------------------------
# Tier 2: ca.Callback implementations for FFT, Cholesky, and eigh
# ---------------------------------------------------------------------------


def _col_to_complex(re_dm, im_dm, shape):
    re = np.asarray(re_dm, dtype=float).reshape(shape)
    im = np.asarray(im_dm, dtype=float).reshape(shape)
    return re + 1j * im


def _complex_to_cols(arr: np.ndarray):
    return [np.real(arr).reshape(-1, 1), np.imag(arr).reshape(-1, 1)]


class _FFTReverseCallback(ca.Callback):
    def __init__(self, name, op_name, in_shape, out_shape, axes, norm, in_complex, nadj, opts):
        ca.Callback.__init__(self)
        self.op_name = op_name
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.axes = axes
        self.norm = norm
        self.in_complex = in_complex
        self.nadj = nadj
        self.in_size = prod(in_shape)
        self.out_size = prod(out_shape)
        self.n_in_primal = 2 if in_complex else 1
        self.n_out_primal = 2
        self.construct(name, opts)

    def get_n_in(self):
        return self.n_in_primal + 2 * self.n_out_primal

    def get_n_out(self):
        return self.n_in_primal

    def get_sparsity_in(self, i):
        if i < self.n_in_primal:
            return ca.Sparsity.dense(self.in_size, 1)
        if i < self.n_in_primal + self.n_out_primal:
            return ca.Sparsity.dense(self.out_size, 1)
        return ca.Sparsity.dense(self.out_size, self.nadj)

    def get_sparsity_out(self, i):
        return ca.Sparsity.dense(self.in_size, self.nadj)

    def eval(self, arg):
        g_re_mat = np.asarray(arg[self.n_in_primal + self.n_out_primal], dtype=float)
        g_im_mat = np.asarray(arg[self.n_in_primal + self.n_out_primal + 1], dtype=float)
        # Hermitian adjoint of fftn / ifftn.
        n_fft = prod(self.out_shape[a] for a in self.axes)
        is_fwd_fft = self.op_name in ("fft", "fft2", "fftn")
        out_re = np.empty((self.in_size, self.nadj), dtype=float)
        out_im = np.empty((self.in_size, self.nadj), dtype=float) if self.in_complex else None

        for k in range(self.nadj):
            g_y = (g_re_mat[:, k] + 1j * g_im_mat[:, k]).reshape(self.out_shape)
            if is_fwd_fft:
                if self.norm in (None, "backward"):
                    g_x = n_fft * np.fft.ifftn(g_y, axes=self.axes, norm="backward")
                elif self.norm == "ortho":
                    g_x = np.fft.ifftn(g_y, axes=self.axes, norm="ortho")
                elif self.norm == "forward":
                    g_x = np.fft.ifftn(g_y, axes=self.axes, norm="backward")
                else:
                    raise ValueError(f"Unsupported FFT norm {self.norm!r}")
            else:
                if self.norm in (None, "backward"):
                    g_x = (1.0 / n_fft) * np.fft.fftn(g_y, axes=self.axes, norm="backward")
                elif self.norm == "ortho":
                    g_x = np.fft.fftn(g_y, axes=self.axes, norm="ortho")
                elif self.norm == "forward":
                    g_x = np.fft.fftn(g_y, axes=self.axes, norm="backward")
                else:
                    raise ValueError(f"Unsupported FFT norm {self.norm!r}")

            if g_x.shape != self.in_shape:
                slices = tuple(slice(0, min(gs, ins)) for gs, ins in zip(g_x.shape, self.in_shape))
                buf = np.zeros(self.in_shape, dtype=np.complex128)
                buf[slices] = g_x[slices]
                g_x = buf

            out_re[:, k] = np.real(g_x).ravel()
            if self.in_complex:
                out_im[:, k] = np.imag(g_x).ravel()

        return [out_re, out_im] if self.in_complex else [out_re]


class _FFTCallback(ca.Callback):
    def __init__(self, op_name, in_shape, s, axes, norm, in_complex):
        ca.Callback.__init__(self)
        self.op_name = op_name
        self.in_shape = in_shape
        self.s = s
        self.axes = axes
        self.norm = norm
        self.in_complex = in_complex
        out_shape = list(in_shape)
        if s is not None:
            for ax, sz in zip(axes, s):
                out_shape[ax] = sz
        self.out_shape = tuple(out_shape)
        self.in_size = prod(in_shape)
        self.out_size = prod(self.out_shape)
        self._refs = []
        self.construct(f"diffractix_{op_name}_{id(self)}", {})

    def get_n_in(self):
        return 2 if self.in_complex else 1

    def get_n_out(self):
        return 2

    def get_sparsity_in(self, i):
        return ca.Sparsity.dense(self.in_size, 1)

    def get_sparsity_out(self, i):
        return ca.Sparsity.dense(self.out_size, 1)

    def eval(self, arg):
        if self.in_complex:
            x = _col_to_complex(arg[0], arg[1], self.in_shape)
        else:
            x = np.asarray(arg[0], dtype=float).reshape(self.in_shape)
        fn = np.fft.fftn if self.op_name in ("fft", "fft2", "fftn") else np.fft.ifftn
        y = fn(x, s=self.s, axes=self.axes, norm=self.norm)
        return _complex_to_cols(y)

    def has_reverse(self, nadj):
        return True

    def get_reverse(self, nadj, name, inames, onames, opts):
        rev = _FFTReverseCallback(
            name, self.op_name, self.in_shape, self.out_shape,
            self.axes, self.norm, self.in_complex, nadj, opts,
        )
        self._refs.append(rev)
        return rev


def _get_fft_callback(op_name, in_shape, s, axes, norm, in_complex):
    key = ("fft", op_name, in_shape, s, axes, norm, in_complex)
    cb = _CALLBACK_CACHE.get(key)
    if cb is None:
        cb = _FFTCallback(op_name, in_shape, s, axes, norm, in_complex)
        _CALLBACK_CACHE[key] = cb
    return cb


class _CholeskyReverseCallback(ca.Callback):
    def __init__(self, name, shape, is_complex, nadj, opts):
        ca.Callback.__init__(self)
        self.shape = shape
        self.is_complex = is_complex
        self.nadj = nadj
        self.size = prod(shape)
        self.n_slots = 2 if is_complex else 1
        self.construct(name, opts)

    def get_n_in(self):
        return 3 * self.n_slots

    def get_n_out(self):
        return self.n_slots

    def get_sparsity_in(self, i):
        return ca.Sparsity.dense(self.size, self.nadj if i >= 2 * self.n_slots else 1)

    def get_sparsity_out(self, i):
        return ca.Sparsity.dense(self.size, self.nadj)

    def eval(self, arg):
        s = self.n_slots
        if self.is_complex:
            L = _col_to_complex(arg[s], arg[s + 1], self.shape)
            g_re = np.asarray(arg[2 * s], dtype=float)
            g_im = np.asarray(arg[2 * s + 1], dtype=float)
        else:
            L = np.asarray(arg[s], dtype=float).reshape(self.shape)
            g_re = np.asarray(arg[2 * s], dtype=float)
            g_im = None

        n = self.shape[-1]
        diag_idx = np.arange(n)
        L_H = np.swapaxes(L.conj(), -1, -2)
        out_re = np.empty((self.size, self.nadj), dtype=float)
        out_im = np.empty((self.size, self.nadj), dtype=float) if self.is_complex else None

        for k in range(self.nadj):
            if self.is_complex:
                G_L = (g_re[:, k] + 1j * g_im[:, k]).reshape(self.shape)
            else:
                G_L = g_re[:, k].reshape(self.shape)
            P = np.tril(L_H @ G_L)
            P[..., diag_idx, diag_idx] *= 0.5
            X = np.linalg.solve(L_H, P)
            S = np.swapaxes(np.linalg.solve(L_H, np.swapaxes(X.conj(), -1, -2)).conj(), -1, -2)
            G_A = 0.5 * (S + np.swapaxes(S.conj(), -1, -2))
            out_re[:, k] = np.real(G_A).ravel()
            if self.is_complex:
                out_im[:, k] = np.imag(G_A).ravel()

        return [out_re, out_im] if self.is_complex else [out_re]


class _CholeskyCallback(ca.Callback):
    def __init__(self, shape, is_complex):
        ca.Callback.__init__(self)
        self.shape = shape
        self.is_complex = is_complex
        self.size = prod(shape)
        self.n_slots = 2 if is_complex else 1
        self._refs = []
        self.construct(f"diffractix_chol_{id(self)}", {})

    def get_n_in(self):
        return self.n_slots

    def get_n_out(self):
        return self.n_slots

    def get_sparsity_in(self, i):
        return ca.Sparsity.dense(self.size, 1)

    def get_sparsity_out(self, i):
        return ca.Sparsity.dense(self.size, 1)

    def eval(self, arg):
        if self.is_complex:
            A = _col_to_complex(arg[0], arg[1], self.shape)
            L = np.linalg.cholesky(A)
            return _complex_to_cols(L)
        A = np.asarray(arg[0], dtype=float).reshape(self.shape)
        return [np.linalg.cholesky(A).reshape(-1, 1)]

    def has_reverse(self, nadj):
        return True

    def get_reverse(self, nadj, name, inames, onames, opts):
        rev = _CholeskyReverseCallback(name, self.shape, self.is_complex, nadj, opts)
        self._refs.append(rev)
        return rev


class _EighReverseCallback(ca.Callback):
    def __init__(self, name, shape, is_complex, nadj, opts):
        ca.Callback.__init__(self)
        self.shape = shape
        self.w_shape = shape[:-1]
        self.is_complex = is_complex
        self.nadj = nadj
        self.a_size = prod(shape)
        self.w_size = prod(self.w_shape)
        self.n_in_p = 2 if is_complex else 1
        # Outputs of eigh: (w, V_re) or (w, V_re, V_im)
        self.n_out_p = 3 if is_complex else 2
        self.construct(name, opts)

    def get_n_in(self):
        return self.n_in_p + 2 * self.n_out_p

    def get_n_out(self):
        return self.n_in_p

    def get_sparsity_in(self, i):
        if i < self.n_in_p:
            return ca.Sparsity.dense(self.a_size, 1)
        off = i - self.n_in_p
        if off < self.n_out_p:
            return ca.Sparsity.dense(self.w_size if off == 0 else self.a_size, 1)
        adj_off = off - self.n_out_p
        return ca.Sparsity.dense(self.w_size if adj_off == 0 else self.a_size, self.nadj)

    def get_sparsity_out(self, i):
        return ca.Sparsity.dense(self.a_size, self.nadj)

    def eval(self, arg):
        p = self.n_in_p
        w = np.asarray(arg[p], dtype=float).reshape(self.w_shape)
        if self.is_complex:
            V = _col_to_complex(arg[p + 1], arg[p + 2], self.shape)
            gw_mat = np.asarray(arg[p + 3], dtype=float)
            gv_re = np.asarray(arg[p + 4], dtype=float)
            gv_im = np.asarray(arg[p + 5], dtype=float)
        else:
            V = np.asarray(arg[p + 1], dtype=float).reshape(self.shape)
            gw_mat = np.asarray(arg[p + 2], dtype=float)
            gv_re = np.asarray(arg[p + 3], dtype=float)
            gv_im = None

        n = self.shape[-1]
        diag_idx = np.arange(n)
        V_H = np.swapaxes(V.conj(), -1, -2)
        diff = w[..., None, :] - w[..., :, None]
        mask = np.abs(diff) > 1e-12
        F = np.where(mask, 1.0 / np.where(mask, diff, 1.0), 0.0)
        F[..., diag_idx, diag_idx] = 0.0

        out_re = np.empty((self.a_size, self.nadj), dtype=float)
        out_im = np.empty((self.a_size, self.nadj), dtype=float) if self.is_complex else None

        for k in range(self.nadj):
            g_w = gw_mat[:, k].reshape(self.w_shape)
            G_V = (gv_re[:, k] + 1j * gv_im[:, k]).reshape(self.shape) if self.is_complex else gv_re[:, k].reshape(self.shape)
            M = F * (V_H @ G_V)
            M[..., diag_idx, diag_idx] = M[..., diag_idx, diag_idx] + g_w
            G_A = V @ M @ V_H
            G_A = 0.5 * (G_A + np.swapaxes(G_A.conj(), -1, -2))
            out_re[:, k] = np.real(G_A).ravel()
            if self.is_complex:
                out_im[:, k] = np.imag(G_A).ravel()

        return [out_re, out_im] if self.is_complex else [out_re]


class _EighCallback(ca.Callback):
    def __init__(self, shape, is_complex):
        ca.Callback.__init__(self)
        self.shape = shape
        self.w_shape = shape[:-1]
        self.is_complex = is_complex
        self.a_size = prod(shape)
        self.w_size = prod(self.w_shape)
        self.n_in_p = 2 if is_complex else 1
        self.n_out_p = 3 if is_complex else 2
        self._refs = []
        self.construct(f"diffractix_eigh_{id(self)}", {})

    def get_n_in(self):
        return self.n_in_p

    def get_n_out(self):
        return self.n_out_p

    def get_sparsity_in(self, i):
        return ca.Sparsity.dense(self.a_size, 1)

    def get_sparsity_out(self, i):
        return ca.Sparsity.dense(self.w_size if i == 0 else self.a_size, 1)

    def eval(self, arg):
        if self.is_complex:
            A = _col_to_complex(arg[0], arg[1], self.shape)
            w, V = np.linalg.eigh(A)
            return [w.reshape(-1, 1), np.real(V).reshape(-1, 1), np.imag(V).reshape(-1, 1)]
        A = np.asarray(arg[0], dtype=float).reshape(self.shape)
        w, V = np.linalg.eigh(A)
        return [w.reshape(-1, 1), V.reshape(-1, 1)]

    def has_reverse(self, nadj):
        return True

    def get_reverse(self, nadj, name, inames, onames, opts):
        rev = _EighReverseCallback(name, self.shape, self.is_complex, nadj, opts)
        self._refs.append(rev)
        return rev


# ---------------------------------------------------------------------------
# xp.fft and xp.linalg namespaces
# ---------------------------------------------------------------------------


class _FFT:
    def __getattr__(self, name):
        return getattr(np.fft, name)

    @staticmethod
    def _run_fft(op_name, a, s, axes, norm):
        if not _contains_mx(a):
            return getattr(np.fft, op_name)(a, s=s, axes=axes, norm=norm) if op_name in ("fft2", "ifft2", "fftn", "ifftn") else getattr(np.fft, op_name)(a, n=None if s is None else s[0], axis=axes[0], norm=norm)
        in_shape = np.shape(a)
        ndim = len(in_shape)
        if axes is None:
            axes = tuple(range(ndim))
        else:
            axes = tuple(int(ax) % ndim for ax in axes)
        if s is not None:
            s = tuple(int(v) for v in s)
        in_complex = _is_complex(a)
        cb = _get_fft_callback(op_name, in_shape, s, axes, norm, in_complex)
        if in_complex:
            re, im = _parts(a)
            mx_in = [_as_mx(re, in_shape).data, _as_mx(im, in_shape).data]
        else:
            mx_in = [_as_mx(a, in_shape).data]
        out_re, out_im = cb.call(mx_in)
        return _Complex(
            MXArray(out_re, cb.out_shape, np.dtype(float)),
            MXArray(out_im, cb.out_shape, np.dtype(float)),
        )

    def fft(self, a, n=None, axis=-1, norm=None):
        if not _contains_mx(a):
            return np.fft.fft(a, n=n, axis=axis, norm=norm)
        return self._run_fft("fft", a, None if n is None else (n,), (axis,), norm)

    def ifft(self, a, n=None, axis=-1, norm=None):
        if not _contains_mx(a):
            return np.fft.ifft(a, n=n, axis=axis, norm=norm)
        return self._run_fft("ifft", a, None if n is None else (n,), (axis,), norm)

    def fft2(self, a, s=None, axes=(-2, -1), norm=None):
        if not _contains_mx(a):
            return np.fft.fft2(a, s=s, axes=axes, norm=norm)
        return self._run_fft("fft2", a, s, axes, norm)

    def ifft2(self, a, s=None, axes=(-2, -1), norm=None):
        if not _contains_mx(a):
            return np.fft.ifft2(a, s=s, axes=axes, norm=norm)
        return self._run_fft("ifft2", a, s, axes, norm)

    def fftn(self, a, s=None, axes=None, norm=None):
        if not _contains_mx(a):
            return np.fft.fftn(a, s=s, axes=axes, norm=norm)
        return self._run_fft("fftn", a, s, axes, norm)

    def ifftn(self, a, s=None, axes=None, norm=None):
        if not _contains_mx(a):
            return np.fft.ifftn(a, s=s, axes=axes, norm=norm)
        return self._run_fft("ifftn", a, s, axes, norm)

    @staticmethod
    def fftshift(x, axes=None):
        if not _contains_mx(x):
            return np.fft.fftshift(x, axes=axes)
        shape = np.shape(x)
        idx = np.fft.fftshift(np.arange(prod(shape)).reshape(shape), axes=axes)
        return _gather(x, idx.ravel(), shape)

    @staticmethod
    def ifftshift(x, axes=None):
        if not _contains_mx(x):
            return np.fft.ifftshift(x, axes=axes)
        shape = np.shape(x)
        idx = np.fft.ifftshift(np.arange(prod(shape)).reshape(shape), axes=axes)
        return _gather(x, idx.ravel(), shape)


class _Linalg:
    def __getattr__(self, name):
        return getattr(np.linalg, name)

    @staticmethod
    def norm(x, ord=None, axis=None, keepdims=False):
        if not _contains_mx(x):
            return np.linalg.norm(x, ord=ord, axis=axis, keepdims=keepdims)
        if ord is None or ord == 2:
            if _is_complex(x):
                re, im = _parts(x)
                return xp.sqrt(xp.sum(re * re + im * im, axis=axis, keepdims=keepdims))
            return xp.sqrt(xp.sum(x * x, axis=axis, keepdims=keepdims))
        if ord == 1:
            return xp.sum(xp.abs(x), axis=axis, keepdims=keepdims)
        if ord == np.inf:
            return xp.max(xp.abs(x), axis=axis, keepdims=keepdims)
        raise TracingError(f"CasADi xp.linalg.norm does not support ord={ord!r}.")

    @staticmethod
    def solve(a, b):
        if not _contains_mx((a, b)):
            return np.linalg.solve(a, b)
        a_shape, b_shape = np.shape(a), np.shape(b)
        if len(a_shape) < 2 or a_shape[-1] != a_shape[-2]:
            raise ValueError("solve requires a square matrix as first argument.")
        n = a_shape[-1]
        is_vec = len(b_shape) == len(a_shape) - 1
        if is_vec:
            b_exp = xp.expand_dims(b, axis=-1)
        else:
            b_exp = b
        k = np.shape(b_exp)[-1]
        batch_shape = np.broadcast_shapes(a_shape[:-2], np.shape(b_exp)[:-2])

        def _solve_2d(a2, b2):
            if _is_complex(a2) or _is_complex(b2):
                ar, ai = _parts(a2)
                br, bi = _parts(b2)
                Ar = ca.reshape(_as_mx(ar, (n, n)).data, n, n).T
                Ai = ca.reshape(_as_mx(ai, (n, n)).data, n, n).T
                Br = ca.reshape(_as_mx(br, (n, k)).data, k, n).T
                Bi = ca.reshape(_as_mx(bi, (n, k)).data, k, n).T
                A_blk = ca.vertcat(ca.horzcat(Ar, -Ai), ca.horzcat(Ai, Ar))
                B_blk = ca.vertcat(Br, Bi)
                X_blk = ca.solve(A_blk, B_blk)
                Xr = ca.vec(X_blk[:n, :].T)
                Xi = ca.vec(X_blk[n:, :].T)
                return _Complex(MXArray(Xr, (n, k), np.dtype(float)), MXArray(Xi, (n, k), np.dtype(float)))
            A_mat = ca.reshape(_as_mx(a2, (n, n)).data, n, n).T
            B_mat = ca.reshape(_as_mx(b2, (n, k)).data, k, n).T
            X_mat = ca.solve(A_mat, B_mat)
            return MXArray(ca.vec(X_mat.T), (n, k), np.dtype(float))

        if not batch_shape:
            sol = _solve_2d(a, b_exp)
        else:
            a_b = xp.broadcast_to(a, batch_shape + (n, n))
            b_b = xp.broadcast_to(b_exp, batch_shape + (n, k))
            b_size = prod(batch_shape)
            a_flat = xp.reshape(a_b, (b_size, n, n))
            b_flat = xp.reshape(b_b, (b_size, n, k))
            sol = xp.reshape(xp.stack([_solve_2d(a_flat[i], b_flat[i]) for i in range(b_size)], axis=0), batch_shape + (n, k))
        return sol[..., 0] if is_vec else sol

    @staticmethod
    def cholesky(a):
        if not _contains_mx(a):
            return np.linalg.cholesky(a)
        shape = np.shape(a)
        is_complex = _is_complex(a)
        key = ("chol", shape, is_complex)
        cb = _CALLBACK_CACHE.get(key)
        if cb is None:
            cb = _CholeskyCallback(shape, is_complex)
            _CALLBACK_CACHE[key] = cb
        if is_complex:
            re, im = _parts(a)
            out_re, out_im = cb.call([_as_mx(re, shape).data, _as_mx(im, shape).data])
            return _Complex(MXArray(out_re, shape, np.dtype(float)), MXArray(out_im, shape, np.dtype(float)))
        (out_re,) = cb.call([_as_mx(a, shape).data])
        return MXArray(out_re, shape, np.dtype(float))

    @staticmethod
    def eigh(a):
        if not _contains_mx(a):
            return np.linalg.eigh(a)
        shape = np.shape(a)
        is_complex = _is_complex(a)
        key = ("eigh", shape, is_complex)
        cb = _CALLBACK_CACHE.get(key)
        if cb is None:
            cb = _EighCallback(shape, is_complex)
            _CALLBACK_CACHE[key] = cb
        if is_complex:
            re, im = _parts(a)
            w_mx, v_re, v_im = cb.call([_as_mx(re, shape).data, _as_mx(im, shape).data])
            return (
                MXArray(w_mx, cb.w_shape, np.dtype(float)),
                _Complex(MXArray(v_re, shape, np.dtype(float)), MXArray(v_im, shape, np.dtype(float))),
            )
        w_mx, v_mx = cb.call([_as_mx(a, shape).data])
        return MXArray(w_mx, cb.w_shape, np.dtype(float)), MXArray(v_mx, shape, np.dtype(float))


# ---------------------------------------------------------------------------
# Main NumPy-compatible xp facade
# ---------------------------------------------------------------------------


class NumPy:
    """Delegate concrete NumPy calls and implement the traced operations explicitly."""

    fft = _FFT()
    linalg = _Linalg()

    def __getattr__(self, name):
        standard = getattr(np, name)
        if isinstance(standard, type) or not callable(standard):
            return standard

        @wraps(standard)
        def call(*args, **kwargs):
            if not _contains_mx(args) and not (kwargs and _contains_mx(tuple(kwargs.values()))):
                return standard(*args, **kwargs)
            if not kwargs:
                return _elementwise(standard.__name__, *args)
            raise TracingError(f"CasADi does not support the supplied arguments to xp.{name}.")

        # Found here from now on, without a new wrapper for each call.
        self.__dict__[name] = call
        return call

    def array(self, value, dtype=None, copy=None):
        if not _contains_mx(value):
            if copy is None:
                return np.array(value) if dtype is None else np.array(value, dtype=dtype)
            return np.array(value, dtype=dtype, copy=copy)
        if isinstance(value, _Array):
            result = value
        else:
            result = self.stack(tuple(self.array(item) for item in value))
        if dtype is not None:
            result = result.astype(dtype)
        return result

    def asarray(self, value, dtype=None):
        if not _contains_mx(value):
            return np.asarray(value) if dtype is None else np.asarray(value, dtype=dtype)
        return self.array(value, dtype=dtype)

    @staticmethod
    def ndim(value):
        return value.ndim if isinstance(value, _Array) else np.ndim(value)

    @staticmethod
    def shape(value):
        return value.shape if isinstance(value, _Array) else np.shape(value)

    @staticmethod
    def zeros_like(a, dtype=None, shape=None):
        out_shape = (a.shape if isinstance(a, _Array) else np.shape(a)) if shape is None else shape
        out_dtype = (a.dtype if isinstance(a, _Array) else np.asarray(a).dtype) if dtype is None else dtype
        return np.zeros(out_shape, dtype=out_dtype)

    @staticmethod
    def ones_like(a, dtype=None, shape=None):
        out_shape = (a.shape if isinstance(a, _Array) else np.shape(a)) if shape is None else shape
        out_dtype = (a.dtype if isinstance(a, _Array) else np.asarray(a).dtype) if dtype is None else dtype
        return np.ones(out_shape, dtype=out_dtype)

    @staticmethod
    def real(value):
        if isinstance(value, _Complex):
            return _as_mx(value.real, value.shape)
        return _parts(value)[0]

    @staticmethod
    def imag(value):
        if isinstance(value, _Complex):
            return _as_mx(value.imag, value.shape)
        if isinstance(value, MXArray):
            return MXArray(ca.MX.zeros(value.size, 1), value.shape)
        return _parts(value)[1]

    @staticmethod
    def angle(z, deg=False):
        if not _contains_mx(z):
            return np.angle(z, deg=deg)
        ang = xp.arctan2(xp.imag(z), xp.real(z))
        return ang * (180.0 / np.pi) if deg else ang

    @staticmethod
    def round(a, decimals=0):
        if not _contains_mx(a):
            return np.round(a, decimals=decimals)
        if decimals == 0:
            return _elementwise("rint", a)
        scale = 10.0 ** decimals
        return _elementwise("rint", a * scale) / scale

    around = round

    @staticmethod
    def clip(a, a_min, a_max):
        if not _contains_mx((a, a_min, a_max)):
            return np.clip(a, a_min, a_max)
        result = a
        if a_min is not None:
            result = xp.maximum(result, a_min)
        if a_max is not None:
            result = xp.minimum(result, a_max)
        return result

    @staticmethod
    def stack(values, axis=0):
        return _assemble(values, np.stack, axis) if _contains_mx(values) else _stack_plain(values, axis)

    @staticmethod
    def concatenate(values, axis=0):
        if _contains_mx(values):
            return _assemble(values, np.concatenate, axis)
        return np.concatenate(values, axis=axis)

    @staticmethod
    def ravel(value):
        return value.ravel() if isinstance(value, _Array) else np.ravel(value)

    @staticmethod
    def reshape(value, shape):
        return value.reshape(shape) if isinstance(value, _Array) else np.reshape(value, shape)

    @staticmethod
    def transpose(a, axes=None):
        if not _contains_mx(a):
            return np.transpose(a, axes=axes)
        shape = np.shape(a)
        idx = np.arange(prod(shape)).reshape(shape).transpose(axes)
        return _gather(a, idx.ravel(), idx.shape)

    @staticmethod
    def swapaxes(a, axis1, axis2):
        if not _contains_mx(a):
            return np.swapaxes(a, axis1, axis2)
        ndim = len(np.shape(a))
        ax1, ax2 = axis1 % ndim, axis2 % ndim
        axes = list(range(ndim))
        axes[ax1], axes[ax2] = axes[ax2], axes[ax1]
        return xp.transpose(a, tuple(axes))

    @staticmethod
    def moveaxis(a, source, destination):
        if not _contains_mx(a):
            return np.moveaxis(a, source, destination)
        ndim = len(np.shape(a))
        src = (source,) if isinstance(source, (int, np.integer)) else tuple(source)
        dst = (destination,) if isinstance(destination, (int, np.integer)) else tuple(destination)
        src = [int(s) % ndim for s in src]
        dst = [int(d) % ndim for d in dst]
        order = [n for n in range(ndim) if n not in src]
        for d, s in sorted(zip(dst, src)):
            order.insert(d, s)
        return xp.transpose(a, tuple(order))

    @staticmethod
    def expand_dims(a, axis):
        if not _contains_mx(a):
            return np.expand_dims(a, axis=axis)
        shape = list(np.shape(a))
        axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
        out_ndim = len(shape) + len(axes)
        norm_axes = sorted(ax % out_ndim for ax in axes)
        for ax in norm_axes:
            shape.insert(ax, 1)
        return xp.reshape(a, tuple(shape))

    @staticmethod
    def broadcast_to(array, shape):
        if not _contains_mx(array):
            return np.broadcast_to(array, shape)
        shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
        if isinstance(array, _Complex):
            return _Complex(_as_mx(array.real, shape), _as_mx(array.imag, shape))
        return _as_mx(array, shape)

    @staticmethod
    def repeat(a, repeats, axis=None):
        if not _contains_mx(a):
            return np.repeat(a, repeats, axis=axis)
        shape = np.shape(a)
        idx = np.repeat(np.arange(prod(shape)).reshape(shape), repeats, axis=axis)
        return _gather(a, idx.ravel(), idx.shape)

    @staticmethod
    def take(a, indices, axis=None):
        if not _contains_mx((a, indices)):
            return np.take(a, indices, axis=axis)
        if isinstance(indices, MXArray):
            if not _is_const(indices.data):
                raise TracingError("CasADi xp.take requires concrete integer indices.")
            indices = _eval_const(indices.data).reshape(indices.shape).astype(int)
        shape = np.shape(a)
        idx = np.take(np.arange(prod(shape)).reshape(shape), np.asarray(indices, dtype=int), axis=axis)
        return _gather(a, idx.ravel(), idx.shape)

    @staticmethod
    def pad(array, pad_width, mode="constant", **kwargs):
        if not _contains_mx(array):
            return np.pad(array, pad_width, mode=mode, **kwargs)
        shape = np.shape(array)
        if mode == "constant":
            cval = kwargs.get("constant_values", 0)
            if isinstance(array, _Complex) or _is_complex(cval):
                re, im = _parts(array)
                cre, cim = _parts(cval)
                return _Complex(
                    xp.pad(_as_mx(re, shape), pad_width, mode="constant", constant_values=cre),
                    xp.pad(_as_mx(im, shape), pad_width, mode="constant", constant_values=cim),
                )
            arr_mx = _as_mx(array, shape)
            c_mx = _as_mx(cval, ())
            buf = ca.vertcat(c_mx.data, arr_mx.data) if arr_mx.size > 0 else c_mx.data
            idx = np.pad(
                np.arange(1, arr_mx.size + 1).reshape(shape),
                pad_width,
                mode="constant",
                constant_values=0,
            )
            dtype = np.result_type(arr_mx.dtype, _dtype_operand(cval))
            data = ca.MX.zeros(0, 1) if idx.size == 0 else ca.vec(buf[idx.ravel().tolist()])
            return MXArray(data, idx.shape, dtype)
        idx = np.pad(np.arange(prod(shape)).reshape(shape), pad_width, mode=mode, **kwargs)
        return _gather(array, idx.ravel(), idx.shape)

    @staticmethod
    def meshgrid(*xi, indexing="xy", sparse=False):
        if not any(_contains_mx(x) for x in xi):
            return np.meshgrid(*xi, indexing=indexing, sparse=sparse)
        ndim = len(xi)
        if ndim == 0:
            return []
        if ndim == 1:
            return [xp.ravel(xi[0])]
        s0 = (1,) * ndim
        outputs = []
        for i, x in enumerate(xi):
            x_1d = xp.ravel(x)
            shp = list(s0)
            shp[i] = np.shape(x_1d)[0]
            outputs.append(xp.reshape(x_1d, tuple(shp)))
        if indexing == "xy":
            outputs[0] = xp.swapaxes(outputs[0], 0, 1)
            outputs[1] = xp.swapaxes(outputs[1], 0, 1)
        if not sparse:
            out_shape = np.broadcast_shapes(*(np.shape(o) for o in outputs))
            outputs = [xp.broadcast_to(o, out_shape) for o in outputs]
        return outputs

    @staticmethod
    def sum(value, axis=None, keepdims=False):
        if isinstance(value, MXArray):
            return _reduce_real(value, "sum", axis=axis, keepdims=keepdims)
        if isinstance(value, _Complex):
            return _Complex(
                xp.sum(xp.real(value), axis=axis, keepdims=keepdims),
                xp.sum(xp.imag(value), axis=axis, keepdims=keepdims),
            )
        return np.sum(value, axis=axis, keepdims=keepdims)

    @staticmethod
    def min(value, axis=None, keepdims=False):
        if isinstance(value, MXArray):
            return _reduce_real(value, "min", axis=axis, keepdims=keepdims)
        return np.min(value, axis=axis, keepdims=keepdims)

    @staticmethod
    def max(value, axis=None, keepdims=False):
        if isinstance(value, MXArray):
            return _reduce_real(value, "max", axis=axis, keepdims=keepdims)
        return np.max(value, axis=axis, keepdims=keepdims)

    @staticmethod
    def all(value, axis=None, keepdims=False):
        if isinstance(value, MXArray):
            return _reduce_real(value, "all", axis=axis, keepdims=keepdims)
        if isinstance(value, _Complex):
            return xp.all((xp.real(value) != 0) | (xp.imag(value) != 0), axis=axis, keepdims=keepdims)
        return np.all(value, axis=axis, keepdims=keepdims)

    @staticmethod
    def any(value, axis=None, keepdims=False):
        if isinstance(value, MXArray):
            return _reduce_real(value, "any", axis=axis, keepdims=keepdims)
        if isinstance(value, _Complex):
            return xp.any((xp.real(value) != 0) | (xp.imag(value) != 0), axis=axis, keepdims=keepdims)
        return np.any(value, axis=axis, keepdims=keepdims)

    @staticmethod
    def mean(value, axis=None, keepdims=False):
        if isinstance(value, _Array):
            axes = _normalize_axes(axis, value.ndim)
            count = prod(value.shape[i] for i in axes)
            return xp.sum(value, axis=axis, keepdims=keepdims) / float(count)
        return np.mean(value, axis=axis, keepdims=keepdims)

    @staticmethod
    def std(value, axis=None, keepdims=False):
        if isinstance(value, _Array):
            mean = xp.mean(value, axis=axis, keepdims=True)
            return xp.sqrt(xp.mean(xp.abs(value - mean) ** 2, axis=axis, keepdims=keepdims))
        return np.std(value, axis=axis, keepdims=keepdims)

    @staticmethod
    def dot(a, b):
        if not _contains_mx((a, b)):
            return np.dot(a, b)
        if _is_complex(a) or _is_complex(b):
            ar, ai = _parts(a)
            br, bi = _parts(b)
            if not _is_complex(b):
                return _Complex(xp.dot(ar, br), xp.dot(ai, br))
            if not _is_complex(a):
                return _Complex(xp.dot(ar, br), xp.dot(ar, bi))
            return _Complex(xp.dot(ar, br) - xp.dot(ai, bi), xp.dot(ar, bi) + xp.dot(ai, br))
        a_shape, b_shape = np.shape(a), np.shape(b)
        if not a_shape or not b_shape:
            return a * b
        if len(a_shape) > 2 or len(b_shape) > 2 or a_shape[-1] != b_shape[0]:
            raise TracingError("CasADi dot supports aligned vectors and matrices.")
        return _matmul_real(a, b)

    @staticmethod
    def matmul(a, b):
        if not _contains_mx((a, b)):
            return np.matmul(a, b)
        if _is_complex(a) or _is_complex(b):
            ar, ai = _parts(a)
            br, bi = _parts(b)
            if not _is_complex(b):
                return _Complex(_matmul_real(ar, br), _matmul_real(ai, br))
            if not _is_complex(a):
                return _Complex(_matmul_real(ar, br), _matmul_real(ar, bi))
            return _Complex(
                _matmul_real(ar, br) - _matmul_real(ai, bi),
                _matmul_real(ar, bi) + _matmul_real(ai, br),
            )
        return _matmul_real(a, b)

    @staticmethod
    def einsum(subscripts, *operands, **kwargs):
        if not _contains_mx(operands):
            return np.einsum(subscripts, *operands, **kwargs)
        shapes = [np.shape(op) for op in operands]
        in_subs, out_sub = _expand_einsum_ellipsis(subscripts, shapes)
        if len(operands) == 1:
            return _einsum_single(operands[0], in_subs[0], out_sub)
        acc, acc_sub = operands[0], in_subs[0]
        for idx in range(1, len(operands)):
            op, op_sub = operands[idx], in_subs[idx]
            if idx == len(operands) - 1:
                target_sub = out_sub
            else:
                future = set(out_sub)
                for rem in in_subs[idx + 1 :]:
                    future.update(rem)
                target_sub = "".join(dict.fromkeys(ch for ch in (acc_sub + op_sub) if ch in future))
            acc = _einsum_pair(acc, acc_sub, op, op_sub, target_sub)
            acc_sub = target_sub
        return acc

    @staticmethod
    def cross(a, b, axisa=-1, axisb=-1, axisc=-1, axis=None):
        if not _contains_mx((a, b)):
            return np.cross(a, b, axisa=axisa, axisb=axisb, axisc=axisc, axis=axis)
        if axis is not None:
            axisa = axisb = axisc = axis
        a_m = xp.moveaxis(a, axisa, -1)
        b_m = xp.moveaxis(b, axisb, -1)
        a_s, b_s = np.shape(a_m), np.shape(b_m)
        if a_s[-1] != 3 or b_s[-1] != 3:
            raise TracingError("CasADi xp.cross currently supports 3-component vectors.")
        batch = np.broadcast_shapes(a_s[:-1], b_s[:-1])
        a_b = xp.broadcast_to(a_m, batch + (3,))
        b_b = xp.broadcast_to(b_m, batch + (3,))
        c0 = a_b[..., 1] * b_b[..., 2] - a_b[..., 2] * b_b[..., 1]
        c1 = a_b[..., 2] * b_b[..., 0] - a_b[..., 0] * b_b[..., 2]
        c2 = a_b[..., 0] * b_b[..., 1] - a_b[..., 1] * b_b[..., 0]
        res = xp.stack((c0, c1, c2), axis=-1)
        return xp.moveaxis(res, -1, axisc)

    @staticmethod
    def where(condition, yes, no):
        if not _contains_mx((condition, yes, no)):
            return np.where(condition, yes, no)
        if _is_complex(yes) or _is_complex(no):
            a, b = _parts(yes)
            c, d = _parts(no)
            return _Complex(xp.where(condition, a, c), xp.where(condition, b, d))
        shape = np.broadcast_shapes(np.shape(condition), np.shape(yes), np.shape(no))
        dtype = np.result_type(_dtype_operand(yes), _dtype_operand(no))
        if prod(shape) == 0:
            return MXArray(ca.MX.zeros(0, 1), shape, dtype)
        condition, yes, no = (_as_mx(value, shape) for value in (condition, yes, no))
        return MXArray(ca.if_else(condition.data, yes.data, no.data), shape, dtype)

    @staticmethod
    def full(shape, value, dtype=None):
        if isinstance(value, _Array):
            shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
            res = xp.broadcast_to(value, shape)
            return res if dtype is None else res.astype(dtype)
        return np.full(shape, value) if dtype is None else np.full(shape, value, dtype=dtype)

    @staticmethod
    def linspace(start, stop, num=50):
        if _contains_mx((start, stop)):
            if np.shape(start) or np.shape(stop):
                raise TracingError("CasADi linspace needs scalar endpoints.")
            if num <= 1:
                return xp.full(num, start)
            weights = np.linspace(0.0, 1.0, num)
            return (1.0 - weights) * start + weights * stop
        return np.linspace(start, stop, num)


xp = NumPy()
