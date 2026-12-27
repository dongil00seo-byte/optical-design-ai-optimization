"""Vectorized Forward-Mode Automatic Differentiation (DualArray) in float64.

In optical lens optimization, the number of ray/aberration residuals M (hundreds
to thousands) typically far exceeds the number of design variables N (tens to
~100). Forward-Mode AD computes the exact machine-precision Jacobian (M x N) in
a single vectorized forward pass with zero finite-difference step-size error
and zero external ML framework dependency.

When PyTorch is installed (Phase 4 ML models), `pytorch_available()` can be
checked to bridge seamlessly to `torch.float64` tensors.
"""

from __future__ import annotations

import numpy as np


def pytorch_available() -> bool:
    """Return True if PyTorch is importable in the current environment."""
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _broadcast_pair(a: "DualArray | np.ndarray | float", b: "DualArray | np.ndarray | float"):
    """Broadcast values and Jacobians of two operands to a common leading shape."""
    if isinstance(a, DualArray) and isinstance(b, DualArray):
        if a.n_vars != b.n_vars:
            raise ValueError(f"Mismatched DualArray n_vars: {a.n_vars} vs {b.n_vars}")
        n_vars = a.n_vars
        av, bv = np.broadcast_arrays(a.val, b.val)
        target_jshape = av.shape + (n_vars,)
        aj = np.broadcast_to(a.jac, target_jshape)
        bj = np.broadcast_to(b.jac, target_jshape)
        return av, aj, bv, bj, n_vars

    if isinstance(a, DualArray):
        n_vars = a.n_vars
        b_arr = np.asarray(b, dtype=np.float64)
        av, bv = np.broadcast_arrays(a.val, b_arr)
        aj = np.broadcast_to(a.jac, av.shape + (n_vars,))
        bj = None
        return av, aj, bv, bj, n_vars

    if isinstance(b, DualArray):
        n_vars = b.n_vars
        a_arr = np.asarray(a, dtype=np.float64)
        av, bv = np.broadcast_arrays(a_arr, b.val)
        aj = None
        bj = np.broadcast_to(b.jac, bv.shape + (n_vars,))
        return av, aj, bv, bj, n_vars

    raise TypeError("At least one operand must be a DualArray.")


class DualArray:
    """Float64 array paired with its exact Jacobian wrt N design variables.

    Attributes:
        val: np.ndarray of dtype float64 with shape `S`.
        jac: np.ndarray of dtype float64 with shape `S + (N,)`.
    """

    __array_priority__ = 1000

    def __init__(self, val: np.ndarray | float, jac: np.ndarray):
        self.val = np.asarray(val, dtype=np.float64)
        self.jac = np.asarray(jac, dtype=np.float64)
        if self.jac.shape[:-1] != self.val.shape:
            raise ValueError(
                f"Jacobian leading shape {self.jac.shape[:-1]} does not match "
                f"value shape {self.val.shape}"
            )

    @property
    def shape(self) -> tuple[int, ...]:
        return self.val.shape

    @property
    def n_vars(self) -> int:
        return self.jac.shape[-1]

    @classmethod
    def constant(cls, val: np.ndarray | float, n_vars: int) -> "DualArray":
        arr = np.asarray(val, dtype=np.float64)
        return cls(arr, np.zeros(arr.shape + (n_vars,), dtype=np.float64))

    @classmethod
    def variable(cls, val: float, var_index: int, n_vars: int) -> "DualArray":
        jac = np.zeros((n_vars,), dtype=np.float64)
        jac[var_index] = 1.0
        return cls(np.asarray(val, dtype=np.float64), jac)

    def copy(self) -> "DualArray":
        return DualArray(self.val.copy(), self.jac.copy())

    def __getitem__(self, key) -> "DualArray":
        v = self.val[key]
        if isinstance(key, tuple):
            j_key = key + (slice(None),)
        else:
            j_key = (key, slice(None))
        return DualArray(v, self.jac[j_key])

    def __neg__(self) -> "DualArray":
        return DualArray(-self.val, -self.jac)

    def __pos__(self) -> "DualArray":
        return self

    def __add__(self, other) -> "DualArray":
        av, aj, bv, bj, _ = _broadcast_pair(self, other)
        if bj is None:
            return DualArray(av + bv, aj.copy())
        return DualArray(av + bv, aj + bj)

    def __radd__(self, other) -> "DualArray":
        return self.__add__(other)

    def __sub__(self, other) -> "DualArray":
        av, aj, bv, bj, _ = _broadcast_pair(self, other)
        if bj is None:
            return DualArray(av - bv, aj.copy())
        return DualArray(av - bv, aj - bj)

    def __rsub__(self, other) -> "DualArray":
        av, aj, bv, bj, _ = _broadcast_pair(other, self)
        if aj is None:
            return DualArray(av - bv, -bj)
        return DualArray(av - bv, aj - bj)

    def __mul__(self, other) -> "DualArray":
        av, aj, bv, bj, _ = _broadcast_pair(self, other)
        if bj is None:
            return DualArray(av * bv, aj * bv[..., None])
        return DualArray(av * bv, aj * bv[..., None] + bj * av[..., None])

    def __rmul__(self, other) -> "DualArray":
        return self.__mul__(other)

    def __truediv__(self, other) -> "DualArray":
        av, aj, bv, bj, _ = _broadcast_pair(self, other)
        inv_b = 1.0 / bv
        if bj is None:
            return DualArray(av * inv_b, aj * inv_b[..., None])
        inv_b2 = inv_b * inv_b
        return DualArray(
            av * inv_b,
            (aj * bv[..., None] - bj * av[..., None]) * inv_b2[..., None],
        )

    def __rtruediv__(self, other) -> "DualArray":
        av, aj, bv, bj, _ = _broadcast_pair(other, self)
        inv_b = 1.0 / bv
        inv_b2 = inv_b * inv_b
        if aj is None:
            return DualArray(av * inv_b, -bj * (av * inv_b2)[..., None])
        return DualArray(
            av * inv_b,
            (aj * bv[..., None] - bj * av[..., None]) * inv_b2[..., None],
        )

    def __pow__(self, exponent: float | int) -> "DualArray":
        if isinstance(exponent, DualArray):
            raise NotImplementedError("DualArray exponentiation by DualArray is not needed.")
        p = float(exponent)
        if p == 0.0:
            return DualArray.constant(np.ones_like(self.val), self.n_vars)
        if p == 1.0:
            return self.copy()
        if p == 2.0:
            return DualArray(self.val * self.val, (2.0 * self.val)[..., None] * self.jac)
        val = np.power(self.val, p)
        deriv = p * np.power(self.val, p - 1.0)
        return DualArray(val, deriv[..., None] * self.jac)

    def sqrt(self, eps: float = 1e-30) -> "DualArray":
        safe_v = np.maximum(self.val, eps)
        s = np.sqrt(safe_v)
        deriv = 0.5 / s
        return DualArray(s, deriv[..., None] * self.jac)

    def abs(self) -> "DualArray":
        sign = np.where(self.val >= 0.0, 1.0, -1.0)
        return DualArray(np.abs(self.val), sign[..., None] * self.jac)

    def sin(self) -> "DualArray":
        return DualArray(np.sin(self.val), np.cos(self.val)[..., None] * self.jac)

    def cos(self) -> "DualArray":
        return DualArray(np.cos(self.val), (-np.sin(self.val))[..., None] * self.jac)

    def tan(self) -> "DualArray":
        c = np.cos(self.val)
        return DualArray(np.tan(self.val), (1.0 / (c * c))[..., None] * self.jac)

    def arctan(self) -> "DualArray":
        deriv = 1.0 / (1.0 + self.val * self.val)
        return DualArray(np.arctan(self.val), deriv[..., None] * self.jac)

    def arcsin(self) -> "DualArray":
        clamped = np.clip(self.val, -1.0 + 1e-15, 1.0 - 1e-15)
        deriv = 1.0 / np.sqrt(1.0 - clamped * clamped)
        return DualArray(np.arcsin(clamped), deriv[..., None] * self.jac)

    def sum(self, axis=None, keepdims: bool = False) -> "DualArray":
        if axis is None:
            v = np.sum(self.val, keepdims=keepdims)
            j = np.sum(self.jac, axis=tuple(range(self.val.ndim)), keepdims=keepdims)
            return DualArray(v, j)
        v = np.sum(self.val, axis=axis, keepdims=keepdims)
        j = np.sum(self.jac, axis=axis, keepdims=keepdims)
        return DualArray(v, j)

    def mean(self, axis=None, keepdims: bool = False) -> "DualArray":
        if axis is None:
            v = np.mean(self.val, keepdims=keepdims)
            j = np.mean(self.jac, axis=tuple(range(self.val.ndim)), keepdims=keepdims)
            return DualArray(v, j)
        v = np.mean(self.val, axis=axis, keepdims=keepdims)
        j = np.mean(self.jac, axis=axis, keepdims=keepdims)
        return DualArray(v, j)

    def reshape(self, *shape) -> "DualArray":
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        v = self.val.reshape(shape)
        j = self.jac.reshape(v.shape + (self.n_vars,))
        return DualArray(v, j)


def d_sqrt(x, eps: float = 1e-30):
    if isinstance(x, DualArray):
        return x.sqrt(eps=eps)
    return np.sqrt(np.maximum(np.asarray(x, dtype=np.float64), eps))


def d_where(cond: np.ndarray, a, b):
    cond_arr = np.asarray(cond, dtype=bool)
    if isinstance(a, DualArray) or isinstance(b, DualArray):
        av, aj, bv, bj, n_vars = _broadcast_pair(a, b)
        c_val = np.broadcast_to(cond_arr, av.shape)
        if aj is None:
            aj = np.zeros(av.shape + (n_vars,), dtype=np.float64)
        if bj is None:
            bj = np.zeros(bv.shape + (n_vars,), dtype=np.float64)
        val = np.where(c_val, av, bv)
        jac = np.where(c_val[..., None], aj, bj)
        return DualArray(val, jac)
    return np.where(cond_arr, a, b)


def d_concatenate(items: list[DualArray], axis: int = 0) -> DualArray:
    vals = [it.val for it in items]
    jacs = [it.jac for it in items]
    return DualArray(np.concatenate(vals, axis=axis), np.concatenate(jacs, axis=axis))


def d_stack(items: list[DualArray], axis: int = 0) -> DualArray:
    vals = [it.val for it in items]
    jacs = [it.jac for it in items]
    return DualArray(np.stack(vals, axis=axis), np.stack(jacs, axis=axis))


def raw_val(x) -> np.ndarray:
    """Extract float64 NumPy value array from either DualArray or array-like."""
    if isinstance(x, DualArray):
        return x.val
    return np.asarray(x, dtype=np.float64)
