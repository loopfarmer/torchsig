"""Moving bodies and their orientation-dependent projected silhouettes.

A :class:`Body` is a union of convex parts in body axes (``x`` forward, ``y`` left, ``z`` up, metres). Its silhouette is the
exact union of the projected parts, returned as directed boundary edges (silhouette on the left) that
:func:`torchsig.world.occlusion.fresnel.shadow_field` integrates directly. Curved outlines are replaced by equal-area
polygons whose boundary error is below ``sagitta_m``. Projection is orthographic: valid when the body is small compared
with its distance to both ends of the link, which the paraxial diffraction model requires anyway.

Vehicle dimensions are rounded from public type data or, where a docstring says "generic", merely representative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from torchsig.world.occlusion.fresnel import polygon_segments, segment_area

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "Body",
    "Cylinder",
    "Ellipsoid",
    "FlappingWing",
    "Hull",
    "Rotor",
    "airliner",
    "balloon",
    "bird",
    "box",
    "building",
    "cylinder",
    "ellipsoid",
    "foliage_loss_db",
    "helicopter",
    "lattice_tower",
    "light_aircraft",
    "polygon_outline",
    "quadrotor",
    "sphere",
    "tree",
    "wind_turbine",
]

_MIN_SIDES, _MAX_SIDES = 24, 2048


# ----------------------------------------------------------------------------------------------------------------------
# Convex hull and polygon union
# ----------------------------------------------------------------------------------------------------------------------
@njit(cache=True, nogil=True)
def _hulls(pts: np.ndarray, out: np.ndarray) -> None:
    """Counter-clockwise convex hull of each row of ``(N, V, 2)``, padded by repeating the last vertex."""
    nv = pts.shape[1]
    idx = np.empty(2 * nv + 1, dtype=np.int64)
    for n in range(pts.shape[0]):
        p = pts[n]
        order = np.argsort(p[:, 0] + 0.0, kind="mergesort")
        for i in range(1, nv):  # break x ties by y (insertion sort on nearly sorted data)
            k = order[i]
            j = i - 1
            while j >= 0 and p[order[j], 0] == p[k, 0] and p[order[j], 1] > p[k, 1]:
                order[j + 1] = order[j]
                j -= 1
            order[j + 1] = k
        m = 0
        for side in range(2):
            base = m
            for i in range(nv):
                k = order[i] if side == 0 else order[nv - 1 - i]
                while m - base >= 2:  # noqa: PLR2004
                    a, b = p[idx[m - 2]], p[idx[m - 1]]
                    if (b[0] - a[0]) * (p[k, 1] - a[1]) - (b[1] - a[1]) * (p[k, 0] - a[0]) > 0.0:
                        break
                    m -= 1
                idx[m] = k
                m += 1
            m -= 1
        m = max(m, 1)
        for i in range(nv):
            out[n, i] = p[idx[min(i, m - 1)]]


@njit(cache=True, nogil=True)
def _inside_interval(px: float, py: float, qx: float, qy: float, poly: np.ndarray, earlier: bool, eps: float) -> tuple[float, float]:
    """Parameter interval of segment P->Q inside a convex counter-clockwise polygon (empty when lo >= hi)."""
    lo, hi = 0.0, 1.0
    nv = poly.shape[0]
    any_edge = False
    for k in range(nv):
        ax, ay = poly[k]
        bx, by = poly[(k + 1) % nv]
        ex, ey = bx - ax, by - ay
        length = math.hypot(ex, ey)
        if length <= eps:
            continue
        any_edge = True
        dp = (ex * (py - ay) - ey * (px - ax)) / length
        dq = (ex * (qy - ay) - ey * (qx - ax)) / length
        if abs(dp) <= eps and abs(dq) <= eps:  # collinear: shared edges count once, abutting edges cancel
            if earlier and ex * (qx - px) + ey * (qy - py) > 0.0:
                continue
            return 1.0, 0.0
        if dp <= 0.0 and dq <= 0.0:
            return 1.0, 0.0
        if dp < 0.0:
            lo = max(lo, dp / (dp - dq))
        elif dq < 0.0:
            hi = min(hi, dp / (dp - dq))
        if lo >= hi:
            return 1.0, 0.0
    return (lo, hi) if any_edge else (1.0, 0.0)


@njit(cache=True, nogil=True)
def _union_edges(polys: np.ndarray, start: np.ndarray, out: np.ndarray) -> int:
    """Boundary of the union of convex polygons per row; returns the edge capacity needed."""
    n_part = start.size - 1
    need = 0
    ivl = np.empty((n_part, 2))
    for n in range(polys.shape[0]):
        row = polys[n]
        lo_x, hi_x, lo_y, hi_y = np.empty(n_part), np.empty(n_part), np.empty(n_part), np.empty(n_part)
        for i in range(n_part):
            part = row[start[i] : start[i + 1]]
            lo_x[i], hi_x[i], lo_y[i], hi_y[i] = part[:, 0].min(), part[:, 0].max(), part[:, 1].min(), part[:, 1].max()
        eps = 1e-10 * max(hi_x.max() - lo_x.min(), hi_y.max() - lo_y.min())
        m = 0
        for i in range(n_part):
            nv = start[i + 1] - start[i]
            for k in range(nv):
                px, py = row[start[i] + k]
                qx, qy = row[start[i] + (k + 1) % nv]
                if px == qx and py == qy:
                    continue
                count = 0
                for j in range(n_part):
                    if j == i or max(px, qx) < lo_x[j] or min(px, qx) > hi_x[j] or max(py, qy) < lo_y[j] or min(py, qy) > hi_y[j]:
                        continue
                    a, b = _inside_interval(px, py, qx, qy, row[start[j] : start[j + 1]], j < i, eps)
                    if a < b:
                        c = count
                        while c > 0 and ivl[c - 1, 0] > a:
                            ivl[c] = ivl[c - 1]
                            c -= 1
                        ivl[c, 0], ivl[c, 1] = a, b
                        count += 1
                pos = 0.0
                for c in range(count + 1):
                    end = ivl[c, 0] if c < count else 1.0
                    if end > pos:
                        if m < out.shape[1]:
                            out[n, m, 0], out[n, m, 1] = px + pos * (qx - px), py + pos * (qy - py)
                            out[n, m, 2], out[n, m, 3] = px + end * (qx - px), py + end * (qy - py)
                        m += 1
                    if c < count:
                        pos = max(pos, ivl[c, 1])
        need = max(need, m)
    return need


def _union(polys: list[np.ndarray]) -> np.ndarray:
    """Union boundary ``(N, E, 4)`` of convex point clouds ``(N, V_i, 2)``."""
    start = np.concatenate([[0], np.cumsum([p.shape[1] for p in polys])]).astype(np.int64)
    hulls = np.empty((polys[0].shape[0], int(start[-1]), 2))
    for a, b, p in zip(start[:-1], start[1:], polys, strict=True):
        h = np.empty(p.shape)
        _hulls(np.ascontiguousarray(p, dtype=np.float64), h)
        hulls[:, a:b] = h
    cap = 2 * int(start[-1])
    while True:
        out = np.zeros((hulls.shape[0], cap, 4))
        need = _union_edges(hulls, start, out)
        if need <= cap:
            return out[:, : max(need, 1)]
        cap = need


def _sides(radius_m: float, sagitta_m: float) -> int:
    """Polygon sides keeping an equal-area approximation of a circle within ``sagitta_m`` of it."""
    return int(np.clip(math.ceil(math.pi * math.sqrt(radius_m / (3.0 * sagitta_m))), _MIN_SIDES, _MAX_SIDES))


def _circle(n: int) -> np.ndarray:
    """Equal-area regular polygon standing in for the unit circle."""
    a = 2.0 * math.pi * (np.arange(n) + 0.5) / n
    return math.sqrt(2.0 * math.pi / (n * math.sin(2.0 * math.pi / n))) * np.stack([np.cos(a), np.sin(a)], axis=-1)


def _frame(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit ``axis`` and two perpendicular unit vectors (right-handed ``u x v = axis``)."""
    w = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    u = np.cross(w, np.eye(3)[np.argmin(np.abs(w))])
    u /= np.linalg.norm(u)
    return u, np.cross(w, u), w


# ----------------------------------------------------------------------------------------------------------------------
# Parts
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Hull:
    """Convex hull of fixed body-frame points ``(V, 3)``."""

    points_m: np.ndarray
    max_speed_mps: float = 0.0

    @property
    def extent_m(self) -> float:
        """Largest distance of the part from the body origin."""
        return float(np.linalg.norm(self.points_m, axis=-1).max())

    def outlines(self, _t_s: np.ndarray, screen: np.ndarray, _sagitta_m: float) -> list[np.ndarray]:
        """Points ``(N, V, 2)`` in screen axes, or ``(N, V, 3)`` with depth when ``screen`` has a third row."""
        return [np.einsum("nij,vj->nvi", screen, np.asarray(self.points_m, dtype=np.float64))]


@dataclass(frozen=True)
class Ellipsoid:
    """Axis-aligned ellipsoid."""

    semi_axes_m: tuple[float, float, float]
    centre_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_speed_mps: float = 0.0

    @property
    def extent_m(self) -> float:
        """Upper bound of the distance of the part from the body origin."""
        return float(np.linalg.norm(self.centre_m)) + max(self.semi_axes_m)

    def outlines(self, _t_s: np.ndarray, screen: np.ndarray, sagitta_m: float) -> list[np.ndarray]:
        """Projected ellipse: the support function gives ``x = B B^T n / |B^T n|``, i.e. ``x = L u`` with ``L L^T = B B^T``."""
        b = screen[:, :2] * np.asarray(self.semi_axes_m)
        chol = np.linalg.cholesky(b @ np.swapaxes(b, -1, -2))
        circle = _circle(_sides(max(self.semi_axes_m), sagitta_m))
        out = np.repeat((screen @ np.asarray(self.centre_m))[:, None, :], len(circle), axis=1)  # one depth: that of the centre
        out[..., :2] += np.einsum("nij,vj->nvi", chol, circle)
        return [out]


@dataclass(frozen=True)
class Cylinder:
    """Circular cylinder or frustum between two axis points."""

    start_m: tuple[float, float, float]
    stop_m: tuple[float, float, float]
    radius_m: float
    stop_radius_m: float | None = None
    max_speed_mps: float = 0.0

    @property
    def extent_m(self) -> float:
        """Upper bound of the distance of the part from the body origin."""
        return max(float(np.linalg.norm(self.start_m)), float(np.linalg.norm(self.stop_m))) + max(self.radius_m, self.stop_radius_m or 0.0)

    def outlines(self, t_s: np.ndarray, screen: np.ndarray, sagitta_m: float) -> list[np.ndarray]:
        """Hull of the two projected end discs."""
        p0, p1 = np.asarray(self.start_m, dtype=np.float64), np.asarray(self.stop_m, dtype=np.float64)
        u, v, _ = _frame(p1 - p0)
        r1 = self.radius_m if self.stop_radius_m is None else self.stop_radius_m
        ring = _circle(_sides(max(self.radius_m, r1), sagitta_m)) @ np.stack([u, v])
        return Hull(np.concatenate([p0 + self.radius_m * ring, p1 + r1 * ring])).outlines(t_s, screen, sagitta_m)


@dataclass(frozen=True)
class Rotor:
    """Rigid rotor: rectangular blades turning about ``axis`` at ``rate_hz`` revolutions per second (sign: right-hand rule).

    ``edge_radius_m`` is the leading-edge radius of curvature used by :mod:`torchsig.world.occlusion.targets` for the blade
    flash. ``pitch_deg`` raises the leading edge towards ``+axis``, whichever way the rotor turns.
    """

    hub_m: tuple[float, float, float]
    axis: tuple[float, float, float]
    blades: int
    radius_m: float
    root_radius_m: float
    chord_m: float
    rate_hz: float
    edge_radius_m: float
    pitch_deg: float = 0.0
    phase_rad: float = 0.0

    def __post_init__(self) -> None:
        """Validate geometry."""
        if self.blades < 1 or not 0.0 <= self.root_radius_m < self.radius_m or min(self.chord_m, self.edge_radius_m) <= 0.0:
            raise ValueError("Rotor needs blades >= 1, 0 <= root_radius_m < radius_m and positive chord_m and edge_radius_m")

    @property
    def extent_m(self) -> float:
        """Upper bound of the distance of the part from the body origin."""
        return float(np.linalg.norm(self.hub_m)) + math.hypot(self.radius_m, self.chord_m)

    @property
    def max_speed_mps(self) -> float:
        """Blade-tip speed."""
        return 2.0 * math.pi * abs(self.rate_hz) * self.radius_m

    def _axes(self, t_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Radial and tangential unit vectors ``(blades, N, 3)`` and the rotor axis."""
        u, v, w = _frame(np.asarray(self.axis))
        a = 2.0 * math.pi * (np.mod(self.rate_hz * np.asarray(t_s, dtype=np.float64), 1.0) + np.arange(self.blades)[:, None] / self.blades) + self.phase_rad
        c, s = np.cos(a)[..., None], np.sin(a)[..., None]
        return c * u + s * v, c * v - s * u, w

    def lines(self, t_s: np.ndarray) -> np.ndarray:
        """Root and tip of every blade, ``(blades, N, 2, 3)`` in body axes."""
        radial, _, _ = self._axes(t_s)
        return np.asarray(self.hub_m) + radial[:, :, None, :] * np.array([self.root_radius_m, self.radius_m])[:, None]

    def peak_rcs_m2(self, wavelength_m: float) -> float:
        """Broadside RCS of one blade: conducting cylinder of the leading-edge radius, ``2*pi*a*L^2/lambda`` (Ruck, 4.3)."""
        return 2.0 * math.pi * self.edge_radius_m * (self.radius_m - self.root_radius_m) ** 2 / wavelength_m

    def outlines(self, t_s: np.ndarray, screen: np.ndarray, _sagitta_m: float) -> list[np.ndarray]:
        """One projected rectangular plate per blade."""
        _, tangential, w = self._axes(t_s)
        p = math.copysign(math.radians(self.pitch_deg), self.pitch_deg * self.rate_hz)  # the leading edge is on the side it moves to
        half = 0.5 * self.chord_m * (math.cos(p) * tangential + math.sin(p) * w)[:, :, None, :]
        ends = self.lines(t_s)
        return [np.einsum("nij,nvj->nvi", screen, np.concatenate([e - h, e + h], axis=1)) for e, h in zip(ends, half, strict=True)]


@dataclass(frozen=True)
class FlappingWing:
    """Pair of flat rectangular wings hinged at ``(0, +/-hinge_y, hinge_z)`` with sinusoidal elevation angle."""

    span_m: float  # one wing
    chord_m: float
    beat_hz: float
    amplitude_rad: float
    rcs_m2: float
    hinge_y_m: float = 0.0
    hinge_z_m: float = 0.0
    mean_rad: float = 0.0
    phase_rad: float = 0.0

    @property
    def extent_m(self) -> float:
        """Upper bound of the distance of the part from the body origin."""
        return math.hypot(self.hinge_y_m, self.hinge_z_m) + math.hypot(self.span_m, self.chord_m)

    @property
    def max_speed_mps(self) -> float:
        """Peak wing-tip speed."""
        return 2.0 * math.pi * self.beat_hz * self.amplitude_rad * self.span_m

    def lines(self, t_s: np.ndarray) -> np.ndarray:
        """Hinge and tip of both wings, ``(2, N, 2, 3)`` in body axes."""
        a = self.mean_rad + self.amplitude_rad * np.sin(2.0 * math.pi * self.beat_hz * np.asarray(t_s, dtype=np.float64) + self.phase_rad)
        r = np.array([0.0, self.span_m])
        y, z = self.hinge_y_m + np.cos(a)[:, None] * r, self.hinge_z_m + np.sin(a)[:, None] * r
        return np.stack([np.stack([np.zeros_like(y), side * y, z], axis=-1) for side in (1.0, -1.0)])

    def peak_rcs_m2(self, _wavelength_m: float) -> float:
        """Broadside RCS of one wing (caller-supplied: feathers have no simple closed form)."""
        return self.rcs_m2

    def outlines(self, t_s: np.ndarray, screen: np.ndarray, _sagitta_m: float) -> list[np.ndarray]:
        """One projected rectangle per wing."""
        half = np.array([0.5 * self.chord_m, 0.0, 0.0])
        return [np.einsum("nij,nvj->nvi", screen, np.concatenate([e - half, e + half], axis=1)) for e in self.lines(t_s)]


Part = Hull | Ellipsoid | Cylinder | Rotor | FlappingWing


# ----------------------------------------------------------------------------------------------------------------------
# Bodies
# ----------------------------------------------------------------------------------------------------------------------
def foliage_loss_db(freq_hz: np.ndarray | float, depth_m: np.ndarray | float) -> np.ndarray:
    """Loss through in-leaf foliage, Weissberger modified exponential decay (0.23-95 GHz, depth up to 400 m)."""
    f, d = np.asarray(freq_hz, dtype=np.float64) / 1e9, np.asarray(depth_m, dtype=np.float64)
    if np.any(f < 0.23) or np.any(f > 95.0) or np.any(d < 0.0) or np.any(d > 400.0):  # noqa: PLR2004 - published range
        raise ValueError("Weissberger model covers 0.23-95 GHz and 0-400 m of foliage")
    return np.where(d > 14.0, 1.33 * f**0.284 * d**0.588, 0.45 * f**0.284 * d)  # noqa: PLR2004


@dataclass(frozen=True)
class Body:
    """Union of opaque convex ``parts`` plus an optional partially transparent foliage ellipsoid.

    ``reference_m`` is the point whose distance along the link decides whether the body lies between its ends and to which
    crossing time and miss distance refer: the origin for vehicles, mid-height for standing structures.
    """

    name: str
    parts: tuple[Part, ...]
    canopy: Ellipsoid | None = None
    reference_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        """Require at least one part."""
        if not self.parts and self.canopy is None:
            raise ValueError("a Body needs at least one part")

    @property
    def extent_m(self) -> float:
        """Radius about the body origin that contains every part."""
        return max(p.extent_m for p in (*self.parts, *([self.canopy] if self.canopy else [])))

    @property
    def max_speed_mps(self) -> float:
        """Largest speed of any part relative to the body frame."""
        return max((p.max_speed_mps for p in self.parts), default=0.0)

    @property
    def movers(self) -> tuple[Rotor | FlappingWing, ...]:
        """Parts that move relative to the body frame."""
        return tuple(p for p in self.parts if isinstance(p, Rotor | FlappingWing))

    def silhouette(self, t_s: np.ndarray, screen: np.ndarray, sagitta_m: float = 1e-3) -> np.ndarray:
        """Directed union boundary ``(N, E, 4)`` [m] of everything, foliage included, about the projected body origin.

        ``screen`` ``(N, 2, 3)`` holds the two orthonormal screen axes in body coordinates.
        """
        parts = (*self.parts, *([self.canopy] if self.canopy else []))
        return _union([o for p in parts for o in p.outlines(t_s, screen, sagitta_m)])

    def layers(self, t_s: np.ndarray, frame: np.ndarray, sagitta_m: float, warp: Callable[[np.ndarray], np.ndarray]) -> list[tuple[np.ndarray | None, np.ndarray]]:
        """Warped silhouettes with the foliage depth [m] behind each: the screen blocks ``sum_i w_i * silhouette_i``.

        ``frame`` ``(N, 3, 3)`` is the screen basis plus the propagation direction; ``warp`` maps points ``(N, V, 3)`` in it to
        the plane in which the outline is wanted.

        A single opaque layer has depth ``None``. With foliage of amplitude transmission ``T``, the opacity is ``1`` on opaque
        parts and ``1 - T`` on the rest, i.e. ``(1 - T) * [all] + T * [opaque]``. ``T`` is uniform over the canopy, taken at
        its mean chord ``volume / projected area``: a real canopy also scatters incoherently, which is not modelled.
        """
        solid = [warp(o) for p in self.parts for o in p.outlines(t_s, frame, sagitta_m)]
        if self.canopy is None:
            return [(None, _union(solid))]
        crown = self.canopy.outlines(t_s, frame, sagitta_m)[0]
        depth = 4.0 / 3.0 * math.pi * float(np.prod(self.canopy.semi_axes_m)) / segment_area(polygon_segments(crown[..., :2]))
        out: list[tuple[np.ndarray | None, np.ndarray]] = [(depth, _union([*solid, warp(crown)]))]
        return [*out, (depth, _union(solid))] if solid else out


def _block(x: tuple[float, float], y: tuple[float, float], z: tuple[float, float]) -> Hull:
    return Hull(np.array([(a, b, c) for a in x for b in y for c in z], dtype=np.float64))


def _panel(root: tuple[float, float, float, float], tip: tuple[float, float, float, float], thickness_m: float, *, vertical: bool = False) -> list[Hull]:
    """Swept lifting surface from ``(leading x, chord, span position, height)`` at root and tip; mirrored unless ``vertical``."""
    sides = (1.0,) if vertical else (1.0, -1.0)
    out = []
    for side in sides:
        corners = [(x, span, height, dz) for lead, chord, span, height in (root, tip) for x in (lead, lead - chord) for dz in (-0.5 * thickness_m, 0.5 * thickness_m)]
        out.append(Hull(np.array([(x, dz, height + span) if vertical else (x, side * span, height + dz) for x, span, height, dz in corners])))
    return out


def sphere(radius_m: float) -> Body:
    """Sphere centred on the body origin."""
    return Body("sphere", (Ellipsoid((radius_m, radius_m, radius_m)),))


def ellipsoid(a_m: float, b_m: float, c_m: float) -> Body:
    """Ellipsoid with semi-axes along body x, y, z."""
    return Body("ellipsoid", (Ellipsoid((a_m, b_m, c_m)),))


def box(length_m: float, width_m: float, height_m: float) -> Body:
    """Rectangular box centred on the body origin."""
    return Body("box", (_block((-length_m / 2, length_m / 2), (-width_m / 2, width_m / 2), (-height_m / 2, height_m / 2)),))


def cylinder(radius_m: float, length_m: float) -> Body:
    """Circular cylinder about body z, centred on the origin."""
    return Body("cylinder", (Cylinder((0.0, 0.0, -length_m / 2), (0.0, 0.0, length_m / 2), radius_m),))


def polygon_outline(vertices_yz_m: np.ndarray) -> Body:
    """Thin flat plate with any simple (possibly concave) outline in the body ``y-z`` plane, facing ``x``.

    The outline is split into triangles by ear clipping; their shared edges cancel in the union.
    """
    v = np.asarray(vertices_yz_m, dtype=np.float64)
    if v.ndim != 2 or v.shape[0] < 3 or v.shape[1] != 2:  # noqa: PLR2004
        raise ValueError("vertices_yz_m must have shape (V >= 3, 2)")
    n_v = len(v)

    def cross(i: int, j: int, k: int) -> float:
        return float((v[j, 0] - v[i, 0]) * (v[k, 1] - v[i, 1]) - (v[j, 1] - v[i, 1]) * (v[k, 0] - v[i, 0]))

    for i in range(n_v):
        for j in range(i + 2, n_v - (i == 0)):  # pairs of edges that share no vertex
            a, b, c, d = i, i + 1, j, (j + 1) % n_v
            touching = np.all(np.maximum(v[a], v[b]) >= np.minimum(v[c], v[d])) and np.all(np.maximum(v[c], v[d]) >= np.minimum(v[a], v[b]))
            if touching and cross(a, b, c) * cross(a, b, d) <= 0.0 and cross(c, d, a) * cross(c, d, b) <= 0.0:
                raise ValueError("outline is self-intersecting")
    area = float(segment_area(polygon_segments(v)))
    if area == 0.0:
        raise ValueError("outline has zero area")
    ring = list(range(n_v) if area > 0.0 else range(n_v - 1, -1, -1))
    tris = []
    while len(ring) > 3:  # noqa: PLR2004
        for n, b in enumerate(ring):
            a, c = ring[n - 1], ring[(n + 1) % len(ring)]
            if cross(a, b, c) > 0.0 and not any(min(cross(a, b, p), cross(b, c, p), cross(c, a, p)) >= 0.0 for p in ring if p not in (a, b, c)):
                tris.append((a, b, c))
                ring.pop(n)
                break
        else:
            raise ValueError("outline is degenerate (repeated or collinear vertices)")
    tris.append(tuple(ring))
    return Body("polygon", tuple(Hull(np.column_stack([np.zeros(3), v[list(t)]])) for t in tris))


def airliner() -> Body:
    """Single-aisle twin jet: length 37.6 m, span 35.8 m, fuselage 3.95 m wide (A320 class)."""
    fus = (Ellipsoid((5.0, 1.98, 2.07), (13.8, 0.0, 0.0)), Cylinder((13.8, 0.0, 0.0), (-8.0, 0.0, 0.0), 2.0), Cylinder((-8.0, 0.0, 0.0), (-18.8, 0.0, 0.9), 2.0, 0.3))
    wing = _panel((6.0, 6.1, 1.5, -1.2), (-3.0, 1.6, 17.9, 0.2), 0.5)
    tail = _panel((-13.2, 4.0, 0.5, 0.9), (-16.6, 1.4, 6.2, 1.4), 0.25)
    fin = _panel((-10.8, 5.8, 1.5, 0.0), (-16.4, 2.0, 7.7, 0.0), 0.3, vertical=True)
    engines = (Cylinder((6.8, 5.75, -2.3), (2.4, 5.75, -2.3), 1.1), Cylinder((6.8, -5.75, -2.3), (2.4, -5.75, -2.3), 1.1))
    return Body("airliner", (*fus, *wing, *tail, *fin, *engines))


def light_aircraft() -> Body:
    """High-wing single-engine trainer: length 8.3 m, span 11 m, two-blade 1.9 m propeller at 2400 rev/min."""
    fus = (Ellipsoid((2.6, 0.55, 0.65), (0.6, 0.0, 0.0)), Cylinder((-1.0, 0.0, 0.0), (-5.0, 0.0, 0.2), 0.5, 0.15))
    wing = _panel((0.9, 1.6, 0.0, 0.75), (0.8, 1.1, 5.5, 0.85), 0.2)
    tail = _panel((-3.9, 1.1, 0.0, 0.2), (-4.1, 0.8, 1.7, 0.2), 0.08)
    fin = _panel((-3.7, 1.3, 0.2, 0.0), (-4.5, 0.6, 1.5, 0.0), 0.08, vertical=True)
    return Body("light_aircraft", (*fus, *wing, *tail, *fin, Rotor((3.25, 0.0, 0.0), (1.0, 0.0, 0.0), 2, 0.95, 0.12, 0.14, 40.0, 0.005, pitch_deg=20.0)))


def quadrotor() -> Body:
    """Generic 350 mm class quadrotor: four two-blade 0.24 m propellers near 90 rev/s, neighbours counter-rotating."""
    arm = 0.175 / math.sqrt(2.0)
    corners = ((arm, arm, 1.0), (arm, -arm, -1.0), (-arm, -arm, 1.0), (-arm, arm, -1.0))
    arms = tuple(Cylinder((0.0, 0.0, 0.0), (x, y, 0.02), 0.012) for x, y, _ in corners)
    rotors = tuple(Rotor((x, y, 0.05), (0.0, 0.0, 1.0), 2, 0.12, 0.012, 0.022, s * (90.0 + 1.7 * i), 0.001, pitch_deg=12.0, phase_rad=0.9 * i) for i, (x, y, s) in enumerate(corners))
    return Body("quadrotor", (_block((-0.11, 0.11), (-0.05, 0.05), (-0.04, 0.04)), *arms, *rotors))


def bird(wingspan_m: float = 1.2, beat_hz: float = 4.0) -> Body:
    """Generic bird: body 0.4 wingspans long, wings beating +/-40 degrees; one-wing RCS 1e-3 m^2 is nominal."""
    s = wingspan_m
    wing = FlappingWing(0.46 * s, 0.17 * s, beat_hz, math.radians(40.0), 1e-3, hinge_y_m=0.04 * s, mean_rad=math.radians(8.0))
    return Body("bird", (Ellipsoid((0.2 * s, 0.05 * s, 0.05 * s)), wing))


def balloon(envelope_radius_m: float = 1.0, train_m: float = 20.0, *, conducting_envelope: bool = False) -> Body:
    """Spherical balloon at the origin with a 0.2 m payload box ``train_m`` below on a thin (ignored) line.

    Latex and polyethylene envelopes are transparent at radio frequencies, so only the payload blocks by default; set
    ``conducting_envelope`` for metallised film.
    """
    r = envelope_radius_m
    payload = _block((-0.1, 0.1), (-0.1, 0.1), (-train_m - 0.1, -train_m + 0.1))
    return Body("balloon", (Ellipsoid((r, r, r)), payload) if conducting_envelope else (payload,))


def helicopter() -> Body:
    """Generic light helicopter: three-blade 5.35 m main rotor at 6.5 rev/s and a two-blade 0.93 m tail rotor at 34 rev/s."""
    fus = (Ellipsoid((2.4, 0.9, 1.0), (0.6, 0.0, 0.0)), Cylinder((-1.2, 0.0, 0.4), (-6.8, 0.0, 0.6), 0.35, 0.12))
    fin = _panel((-6.2, 0.9, 0.0, 0.2), (-6.7, 0.5, 1.2, 0.2), 0.08, vertical=True)
    main = Rotor((0.0, 0.0, 1.9), (0.0, 0.0, 1.0), 3, 5.35, 0.5, 0.3, 6.5, 0.01, pitch_deg=6.0)
    tail = Rotor((-6.8, 0.3, 0.8), (0.0, 1.0, 0.0), 2, 0.93, 0.1, 0.18, 34.0, 0.006, pitch_deg=8.0)
    return Body("helicopter", (*fus, *fin, main, tail))


def wind_turbine(hub_height_m: float = 90.0, rotor_radius_m: float = 50.0, rate_hz: float = 0.25) -> Body:
    """Generic three-blade turbine standing on the body origin with its rotor facing body ``+x``."""
    if hub_height_m <= rotor_radius_m:
        raise ValueError("hub_height_m must exceed rotor_radius_m")
    tower = Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, hub_height_m), 0.024 * hub_height_m, 0.014 * hub_height_m)
    nacelle = _block((-6.0, 3.5), (-1.8, 1.8), (hub_height_m - 1.9, hub_height_m + 1.9))
    rotor = Rotor((4.5, 0.0, hub_height_m), (1.0, 0.0, 0.0), 3, rotor_radius_m, 1.5, 0.045 * rotor_radius_m, rate_hz, 0.1, pitch_deg=5.0)
    return Body("wind_turbine", (tower, nacelle, rotor), reference_m=(0.0, 0.0, hub_height_m))


def lattice_tower(height_m: float = 40.0, base_m: float = 4.0, top_m: float = 1.2, bays: int = 10, member_m: float = 0.1) -> Body:
    """Square lattice mast standing on the body origin: four legs with cross-bracing of round members on every face."""
    if min(height_m, base_m, top_m, member_m) <= 0.0 or bays < 1:
        raise ValueError("lattice_tower dimensions must be positive")
    corners = np.array([(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)])

    def node(i: int, level: int) -> np.ndarray:
        half = 0.5 * (base_m + (top_m - base_m) * level / bays)
        return np.array([*(corners[i % 4] * half), height_m * level / bays])

    def member(a: np.ndarray, b: np.ndarray, size: float) -> Hull:
        u, v, _ = _frame(b - a)
        ring = 0.5 * size * _circle(8) @ np.stack([u, v])
        return Hull(np.concatenate([a + ring, b + ring]))

    parts = [member(node(i, 0), node(i, bays), member_m) for i in range(4)]
    for level in range(bays):
        for i in range(4):
            parts += [member(node(i, level), node(i + 1, level + 1), 0.6 * member_m), member(node(i + 1, level), node(i, level + 1), 0.6 * member_m)]
    return Body("lattice_tower", tuple(parts), reference_m=(0.0, 0.0, 0.5 * height_m))


def building(length_m: float, width_m: float, height_m: float) -> Body:
    """Box standing on the body origin; extended 10 heights below it so that no energy leaks under the ground floor.

    A building much wider than the Fresnel zone behaves as a corner or straight roof edge.
    """
    return Body("building", (_block((-length_m / 2, length_m / 2), (-width_m / 2, width_m / 2), (-10.0 * height_m, height_m)),), reference_m=(0.0, 0.0, 0.5 * height_m))


def tree(height_m: float = 12.0, crown_diameter_m: float = 7.0, trunk_diameter_m: float = 0.4) -> Body:
    """Tree standing on the body origin: opaque trunk under an ellipsoidal in-leaf canopy filling the upper 70 percent."""
    half = 0.35 * height_m
    canopy = Ellipsoid((crown_diameter_m / 2, crown_diameter_m / 2, half), (0.0, 0.0, height_m - half))
    return Body("tree", (Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, height_m - 1.6 * half), trunk_diameter_m / 2),), canopy, (0.0, 0.0, 0.5 * height_m))
