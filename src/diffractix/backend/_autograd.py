"""Autograd numerical backend."""

from functools import wraps
import threading
from typing import Any, Callable

from . import _Backend


def _identity_jit(fun: Callable[..., Any] | None = None, **_options: Any) -> Any:
    """Autograd's no-op equivalent of JAX's JIT decorator/function."""
    return fun


def _load_autograd() -> _Backend:
    try:
        import autograd
        import autograd.extend as ae
        import autograd.numpy as anp
        from autograd.builtins import tuple as ag_tuple
        from autograd.tracer import find_top_boxed_args, isbox
    except ImportError as exc:
        raise ImportError(
            "Diffractix requires Autograd for this backend. "
            "Install it with 'pip install autograd' (or install diffractix)."
        ) from exc

    def _eager_require(condition: Any, message: str) -> None:
        """Require a concrete scalar condition to be true."""
        if not bool(condition):
            raise ValueError(message)

    def _box_tuples(value: Any) -> Any:
        if isinstance(value, tuple):
            items = tuple(_box_tuples(item) for item in value)
            return ag_tuple(items) if any(isbox(item) for item in items) else items
        return value

    def _autograd_custom_vjp(fun: Callable[..., Any], fwd: Callable[..., Any], bwd: Callable[..., Any]) -> Callable[..., Any]:
        local = threading.local()

        @ae.primitive
        def _prim(*args: Any, **kwargs: Any) -> Any:
            ans, res = fwd(*args, **kwargs)
            if getattr(local, "depth", 0) > 0:
                local.cached_res = res
                local.has_cached_res = True
            return ans

        def _vjpmaker(argnums, ans, args, kwargs):
            if getattr(local, "has_cached_res", False):
                res = local.cached_res
                local.cached_res = None
                local.has_cached_res = False
            else:
                _, res = fwd(*args, **kwargs)

            def vjp(g):
                grads = bwd(res, g)
                if not isinstance(grads, tuple):
                    grads = (grads,)
                return tuple(grads[i] for i in argnums)

            return vjp

        ae.defvjp_argnums(_prim, _vjpmaker)

        @wraps(fun)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            boxed_args = tuple(_box_tuples(arg) for arg in args)
            top_boxed, _, _, _ = find_top_boxed_args(boxed_args)
            if not top_boxed:
                return fun(*args, **kwargs)
            local.depth = getattr(local, "depth", 0) + 1
            try:
                return _prim(*boxed_args, **kwargs)
            finally:
                local.depth -= 1

        return wrapped

    return _Backend(
        name="autograd",
        xp=anp,
        grad=autograd.grad,
        jacobian=autograd.jacobian,
        hessian=autograd.hessian,
        jit=_identity_jit,
        custom_vjp=_autograd_custom_vjp,
        require=_eager_require,
    )
