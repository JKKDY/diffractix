"""2D optical bench layout schematic in world (z, x) or (z, y) coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _pyplot
from ._utils import (
    PALETTE,
    frame_pos_mm,
    frame_rot,
    project_2d,
    style_axes,
    to_float,
    to_numpy,
    try_float,
)


@dataclass(frozen=True)
class _SegmentEdge:
    """Directed beam segment connecting two frames in world coordinates."""

    p_start: np.ndarray        # (3,) in metres
    p_end: np.ndarray          # (3,) in metres
    frame_start: Any
    frame_end: Any
    state_start: Any
    state_end: Any
    is_internal: bool = False


def _unit_2d(v: np.ndarray) -> np.ndarray:
    norm = float(np.hypot(v[0], v[1]))
    if norm < 1e-12:
        return np.array([1.0, 0.0], dtype=float)
    return v / norm


def _state_width_mm(state: Any, plane: str) -> float | None:
    """Extract a representative transverse beam half-width [mm] from any state, if available."""
    if state is None:
        return None
    t_idx = 0 if plane == "xz" else 1
    if hasattr(state, "Q_inv") and np.ndim(getattr(state, "Q_inv", None)) == 2:
        attr = "wx" if t_idx == 0 else "wy"
        val = try_float(getattr(state, attr, None))
        if val is not None and val > 0:
            return val * 1e3
    if hasattr(state, "ray_state"):
        rs = state.ray_state()
        X = to_numpy(rs.X, dtype=float)
        valid = getattr(state, "valid", None)
        if valid is not None:
            mask = to_numpy(valid, dtype=bool).reshape(-1)
            if np.any(mask):
                X = X[mask]
        if X.size > 0:
            return float(np.max(np.abs(X[:, t_idx]))) * 1e3
    if hasattr(state, "beam_width"):
        bw = getattr(state, "beam_width", None)
        try:
            arr = to_numpy(bw, dtype=float).reshape(-1)
            if arr.size >= 2:
                val = float(arr[t_idx])
                if np.isfinite(val) and val > 0:
                    return val * 1e3
            elif arr.size == 1 and np.isfinite(arr[0]) and arr[0] > 0:
                return float(arr[0]) * 1e3
        except Exception:
            pass
    for attr in ("wx" if t_idx == 0 else "wy", "w"):
        val = try_float(getattr(state, attr, None))
        if val is not None and val > 0:
            return val * 1e3
    return None


def _state_power(state: Any) -> float | None:
    """Best-effort total power extraction for brightness scaling on interferometer ports."""
    for attr in ("power", "total_power"):
        val = try_float(getattr(state, attr, None))
        if val is not None:
            return max(val, 0.0)
    return None


def _build_edges(result: Any) -> list[_SegmentEdge]:
    """Reconstruct directed optical path edges for linear or multi-branch DAG results."""
    stages = result.stages
    if not stages:
        return []

    has_splitter = any(
        st._record.element_data.type_name == "BeamSplitter" for st in stages
    )

    edges: list[_SegmentEdge] = []

    if not has_splitter:
        src = result.source
        p_src = to_numpy(src.frame.position(), dtype=float)
        p0 = to_numpy(stages[0].frame.position(), dtype=float)
        if np.linalg.norm(p0 - p_src) > 1e-9 and stages[0].before is not None:
            edges.append(
                _SegmentEdge(
                    p_start=p_src,
                    p_end=p0,
                    frame_start=src.frame,
                    frame_end=stages[0].before.frame,
                    state_start=src,
                    state_end=stages[0].before,
                )
            )
        for i, st in enumerate(stages):
            p_in = to_numpy(st.frame.position(), dtype=float)
            p_out = to_numpy(st.frame_out.position(), dtype=float)
            if np.linalg.norm(p_out - p_in) > 1e-9 and st.before is not None and st.after is not None:
                edges.append(
                    _SegmentEdge(
                        p_start=p_in,
                        p_end=p_out,
                        frame_start=st.before.frame,
                        frame_end=st.after.frame,
                        state_start=st.before,
                        state_end=st.after,
                        is_internal=True,
                    )
                )
            if i + 1 < len(stages):
                nxt = stages[i + 1]
                p_nxt = to_numpy(nxt.frame.position(), dtype=float)
                if np.linalg.norm(p_nxt - p_out) > 1e-9 and st.after is not None and nxt.before is not None:
                    edges.append(
                        _SegmentEdge(
                            p_start=p_out,
                            p_end=p_nxt,
                            frame_start=st.after.frame,
                            frame_end=nxt.before.frame,
                            state_start=st.after,
                            state_end=nxt.before,
                        )
                    )
        return edges

    # DAG / interferometer mode: match outgoing optical axes to nearest forward stage
    positions_in = [to_numpy(st.frame.position(), dtype=float) for st in stages]

    def _find_nearest_forward(
        p_origin: np.ndarray,
        direction: np.ndarray,
        exclude_idx: int | None = None,
    ) -> int | None:
        d_norm = float(np.linalg.norm(direction))
        if d_norm < 1e-12:
            return None
        d_hat = direction / d_norm
        best_idx: int | None = None
        best_dist = np.inf
        for j, p_target in enumerate(positions_in):
            if j == exclude_idx:
                continue
            diff = p_target - p_origin
            dist = float(np.linalg.norm(diff))
            if dist < 1e-7:
                continue
            cos_align = float(np.dot(diff, d_hat)) / dist
            if cos_align > 0.998 and dist < best_dist:
                best_dist = dist
                best_idx = j
        return best_idx

    seen: set[tuple[int, int]] = set()

    # Source -> first element
    src = result.source
    p_src = to_numpy(src.frame.position(), dtype=float)
    d_src = frame_rot(src.frame)[:, 2]
    j0 = _find_nearest_forward(p_src, d_src, exclude_idx=None)
    if j0 is not None:
        seen.add((-1, j0))
        edges.append(
            _SegmentEdge(
                p_start=p_src,
                p_end=positions_in[j0],
                frame_start=src.frame,
                frame_end=stages[j0].before.frame,
                state_start=src,
                state_end=stages[j0].before,
            )
        )

    for i, st in enumerate(stages):
        p_in = positions_in[i]
        p_out = to_numpy(st.frame_out.position(), dtype=float)
        if np.linalg.norm(p_out - p_in) > 1e-9:
            edges.append(
                _SegmentEdge(
                    p_start=p_in,
                    p_end=p_out,
                    frame_start=st.before.frame,
                    frame_end=st.after.frame,
                    state_start=st.before,
                    state_end=st.after,
                    is_internal=True,
                )
            )

        d_out = frame_rot(st.after.frame)[:, 2]
        out_dirs = [d_out]

        if st._record.element_data.type_name == "BeamSplitter":
            d_in = frame_rot(st.before.frame)[:, 2]
            n_bs = frame_rot(st.frame)[:, 2]
            d_refl = d_in - 2.0 * float(np.dot(d_in, n_bs)) * n_bs
            out_dirs.append(d_refl)

        for d_dir in out_dirs:
            j = _find_nearest_forward(p_out, d_dir, exclude_idx=i)
            if j is not None and (i, j) not in seen:
                seen.add((i, j))
                edges.append(
                    _SegmentEdge(
                        p_start=p_out,
                        p_end=positions_in[j],
                        frame_start=st.after.frame,
                        frame_end=stages[j].before.frame,
                        state_start=st.after,
                        state_end=stages[j].before,
                    )
                )

    return edges


def _gaussian_envelope_2d(
    edge: _SegmentEdge,
    plane: str,
    n_pts: int = 65,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute (z_upper, t_upper, z_lower, t_lower) [mm] along a segment for a GaussianBeam."""
    state = edge.state_end
    if not (hasattr(state, "Q_inv") and np.ndim(getattr(state, "Q_inv", None)) == 2):
        return None
    try:
        Q_inv_end = to_numpy(state.Q_inv, dtype=complex)
        wl = to_float(state.wavelength)
        n = to_float(state.n)
        centroid = (
            to_numpy(state.centroid, dtype=float)
            if getattr(state, "centroid", None) is not None
            else np.zeros(4, dtype=float)
        )
    except Exception:
        return None

    L = float(np.linalg.norm(edge.p_end - edge.p_start))
    if L < 1e-12:
        return None

    det = Q_inv_end[0, 0] * Q_inv_end[1, 1] - Q_inv_end[0, 1] * Q_inv_end[1, 0]
    if abs(det) < 1e-30:
        return None
    Q_end = np.array(
        [[Q_inv_end[1, 1], -Q_inv_end[0, 1]], [-Q_inv_end[1, 0], Q_inv_end[0, 0]]],
        dtype=complex,
    ) / det

    t_idx = 0 if plane == "xz" else 1
    # Propagate backward from p_end (u = s - L in [-L, 0]) so DAG branches use exact branch state
    s_grid = np.linspace(0.0, L, n_pts)
    waist_u = -float(np.real(Q_end[t_idx, t_idx]))
    waist_s = L + waist_u
    if 0.0 < waist_s < L:
        s_grid = np.unique(np.append(s_grid, waist_s))

    w_vals = np.empty_like(s_grid)
    c_vals = np.empty_like(s_grid)
    c_end = float(centroid[t_idx])
    th_end = float(centroid[t_idx + 2])
    prefac = -(np.pi * n / wl)

    for idx, s in enumerate(s_grid):
        u = s - L
        Q_u = Q_end + u * np.eye(2, dtype=complex)
        det_u = Q_u[0, 0] * Q_u[1, 1] - Q_u[0, 1] * Q_u[1, 0]
        if abs(det_u) < 1e-30:
            w_vals[idx] = 0.0
        else:
            Q_inv_u = np.array(
                [[Q_u[1, 1], -Q_u[0, 1]], [-Q_u[1, 0], Q_u[0, 0]]],
                dtype=complex,
            ) / det_u
            M_I = prefac * np.imag(Q_inv_u)
            det_m = M_I[0, 0] * M_I[1, 1] - M_I[0, 1] * M_I[1, 0]
            if det_m <= 1e-30:
                w_vals[idx] = 0.0
            else:
                diag_inv = M_I[1 - t_idx, 1 - t_idx] / det_m
                w_vals[idx] = np.sqrt(max(diag_inv, 0.0))
        c_vals[idx] = c_end + u * th_end

    p0_2d = project_2d(edge.p_start, plane) * 1e3
    p1_2d = project_2d(edge.p_end, plane) * 1e3
    d_2d = _unit_2d(p1_2d - p0_2d)
    perp_2d = np.array([-d_2d[1], d_2d[0]], dtype=float)

    frac = (s_grid / L)[:, None]
    spine = p0_2d[None, :] + frac * (p1_2d - p0_2d)[None, :]
    upper = spine + ((c_vals + w_vals) * 1e3)[:, None] * perp_2d[None, :]
    lower = spine + ((c_vals - w_vals) * 1e3)[:, None] * perp_2d[None, :]
    return upper[:, 0], upper[:, 1], lower[:, 0], lower[:, 1]


def _draw_beam_segments(
    ax: Any,
    edges: list[_SegmentEdge],
    plane: str,
    source_power: float | None,
) -> None:
    """Render beam envelopes, traced rays, or optical-axis tubes along all edges."""
    if not edges:
        return

    first_state = edges[0].state_end
    is_gaussian = hasattr(first_state, "Q_inv") and np.ndim(getattr(first_state, "Q_inv", None)) == 2
    is_rays = hasattr(first_state, "ray_state")

    ray_indices: np.ndarray | None = None
    if is_rays:
        n_rays = int(to_numpy(first_state.ray_state().X, dtype=float).shape[0])
        if n_rays > 41:
            ray_indices = np.linspace(0, n_rays - 1, 41, dtype=int)

    for edge in edges:
        p0_2d = project_2d(edge.p_start, plane) * 1e3
        p1_2d = project_2d(edge.p_end, plane) * 1e3

        # Relative power for bright vs dark interferometer ports
        rel_power = 1.0
        if source_power is not None and source_power > 0.0:
            p_seg = _state_power(edge.state_end)
            if p_seg is not None:
                rel_power = float(np.clip(p_seg / source_power, 0.0, 1.0))

        if is_gaussian:
            env = _gaussian_envelope_2d(edge, plane)
            if env is not None:
                zu, tu, zl, tl = env
                if rel_power < 1e-4:
                    ax.plot(
                        [p0_2d[0], p1_2d[0]],
                        [p0_2d[1], p1_2d[1]],
                        color=PALETTE["beam_edge"],
                        linestyle=":",
                        linewidth=1.0,
                        alpha=0.35,
                        zorder=2,
                    )
                else:
                    alpha_fill = 0.07 + 0.14 * np.sqrt(rel_power)
                    alpha_edge = 0.35 + 0.55 * np.sqrt(rel_power)
                    poly_z = np.concatenate([zu, zl[::-1]])
                    poly_t = np.concatenate([tu, tl[::-1]])
                    ax.fill(
                        poly_z,
                        poly_t,
                        facecolor=PALETTE["beam_fill"],
                        alpha=alpha_fill,
                        edgecolor="none",
                        zorder=2,
                    )
                    ax.plot(zu, tu, color=PALETTE["beam_edge"], lw=1.35, alpha=alpha_edge, zorder=3)
                    ax.plot(zl, tl, color=PALETTE["beam_edge"], lw=1.35, alpha=alpha_edge, zorder=3)
                    ax.plot(
                        [p0_2d[0], p1_2d[0]],
                        [p0_2d[1], p1_2d[1]],
                        color=PALETTE["axis"],
                        linestyle="--",
                        linewidth=0.65,
                        alpha=0.5,
                        zorder=1,
                    )
                continue

        if is_rays and hasattr(edge.state_start, "ray_state") and hasattr(edge.state_end, "ray_state"):
            rs0 = edge.state_start.ray_state()
            rs1 = edge.state_end.ray_state()
            X0 = to_numpy(rs0.X, dtype=float)
            X1 = to_numpy(rs1.X, dtype=float)
            valid0 = getattr(edge.state_start, "valid", None)
            valid1 = getattr(edge.state_end, "valid", None)
            mask = np.ones(X0.shape[0], dtype=bool)
            if valid0 is not None:
                mask &= to_numpy(valid0, dtype=bool).reshape(-1)
            if valid1 is not None:
                mask &= to_numpy(valid1, dtype=bool).reshape(-1)

            r0 = to_numpy(edge.frame_start.position(), dtype=float)
            R0 = frame_rot(edge.frame_start)
            r1 = to_numpy(edge.frame_end.position(), dtype=float)
            R1 = frame_rot(edge.frame_end)

            P0_w = r0[None, :] + X0 @ R0.T
            P1_w = r1[None, :] + X1 @ R1.T
            P0_2d = project_2d(P0_w, plane) * 1e3
            P1_2d = project_2d(P1_w, plane) * 1e3

            idxs = np.arange(X0.shape[0]) if ray_indices is None else ray_indices
            idxs = idxs[mask[idxs]]
            alpha = 0.45 if len(idxs) > 15 else 0.8
            for k in idxs:
                ax.plot(
                    [P0_2d[k, 0], P1_2d[k, 0]],
                    [P0_2d[k, 1], P1_2d[k, 1]],
                    color=PALETTE["ray"],
                    linewidth=1.05,
                    alpha=alpha,
                    zorder=3,
                )
            continue

        # Wave / PlaneWave / ModalBeam / Beamlets / MomentBeam / generic state
        w0 = _state_width_mm(edge.state_start, plane)
        w1 = _state_width_mm(edge.state_end, plane)
        d_2d = _unit_2d(p1_2d - p0_2d)
        perp_2d = np.array([-d_2d[1], d_2d[0]], dtype=float)

        if rel_power < 1e-4:
            ax.plot(
                [p0_2d[0], p1_2d[0]],
                [p0_2d[1], p1_2d[1]],
                color=PALETTE["wave"],
                linestyle=":",
                linewidth=1.1,
                alpha=0.35,
                zorder=2,
            )
            continue

        if w0 is not None and w1 is not None and (w0 > 0 or w1 > 0):
            poly = np.array([
                p0_2d + w0 * perp_2d,
                p1_2d + w1 * perp_2d,
                p1_2d - w1 * perp_2d,
                p0_2d - w0 * perp_2d,
            ])
            ax.fill(
                poly[:, 0],
                poly[:, 1],
                facecolor=PALETTE["wave"],
                alpha=0.14 * np.sqrt(rel_power) + 0.04,
                edgecolor="none",
                zorder=2,
            )
            ax.plot(
                [poly[0, 0], poly[1, 0]],
                [poly[0, 1], poly[1, 1]],
                color=PALETTE["wave"],
                lw=1.15,
                alpha=0.75 * np.sqrt(rel_power) + 0.2,
                zorder=3,
            )
            ax.plot(
                [poly[3, 0], poly[2, 0]],
                [poly[3, 1], poly[2, 1]],
                color=PALETTE["wave"],
                lw=1.15,
                alpha=0.75 * np.sqrt(rel_power) + 0.2,
                zorder=3,
            )

        ax.plot(
            [p0_2d[0], p1_2d[0]],
            [p0_2d[1], p1_2d[1]],
            color=PALETTE["wave"],
            linewidth=1.6,
            alpha=0.45 + 0.45 * np.sqrt(rel_power),
            zorder=3,
        )
        # Subtle midpoint direction arrow
        mid = 0.5 * (p0_2d + p1_2d)
        seg_len = float(np.linalg.norm(p1_2d - p0_2d))
        if seg_len > 1e-3:
            ax.annotate(
                "",
                xy=mid + 0.04 * seg_len * d_2d,
                xytext=mid - 0.04 * seg_len * d_2d,
                arrowprops={
                    "arrowstyle": "->",
                    "color": PALETTE["wave"],
                    "lw": 1.3,
                    "alpha": 0.8,
                },
                zorder=4,
            )


def _draw_element_glyph(
    ax: Any,
    stage: Any,
    plane: str,
    half_h: float,
    thick_z: float,
    is_2d: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw a recognizable optical glyph at the stage's world pose.

    Returns ``(center_2d, normal_2d, tangent_2d)`` for label placement.
    """
    rec = stage._record
    ed = rec.element_data
    tname = ed.type_name
    el = ed.element

    p_in = project_2d(frame_pos_mm(rec.frame), plane)
    p_out = project_2d(frame_pos_mm(rec.frame_out), plane)
    R_el = frame_rot(rec.frame)
    n_2d = _unit_2d(project_2d(R_el[:, 2], plane))
    t_2d = np.array([-n_2d[1], n_2d[0]], dtype=float)

    d_in = _unit_2d(project_2d(frame_rot(rec.before.frame)[:, 2], plane))
    center = 0.5 * (p_in + p_out)
    sep = float(np.linalg.norm(p_out - p_in))

    # Scale thickness sensibly in 1D vs 2D mode
    bulge = thick_z if not is_2d else min(0.24 * half_h, 3.0)

    if tname in ("ThinLens", "CylindricalLens"):
        s = np.linspace(-1.0, 1.0, 33)
        profile = (1.0 - s * s) * bulge
        arc_pos = p_in[None, :] + (s * half_h)[:, None] * t_2d[None, :] + profile[:, None] * n_2d[None, :]
        arc_neg = p_in[None, :] + (s * half_h)[:, None] * t_2d[None, :] - profile[:, None] * n_2d[None, :]
        poly = np.vstack([arc_pos, arc_neg[::-1]])
        ax.fill(
            poly[:, 0],
            poly[:, 1],
            facecolor=PALETTE["lens_fill"],
            alpha=0.22,
            edgecolor=PALETTE["lens_edge"],
            linewidth=1.4,
            zorder=5,
        )
        # Double-headed lens arrows at tips
        tip_top = p_in + half_h * t_2d
        tip_bot = p_in - half_h * t_2d
        ax.plot(
            [tip_bot[0], tip_top[0]],
            [tip_bot[1], tip_top[1]],
            color=PALETTE["lens_edge"],
            linewidth=0.9,
            alpha=0.65,
            zorder=5,
        )
        f_attr = getattr(el, "f", None)
        if f_attr is None:
            f_attr = getattr(el, "fx", None)
        f_val = try_float(f_attr)
        sign = -1.0 if (f_val is not None and f_val < 0) else 1.0
        ah = 0.14 * half_h
        aw = 0.65 * bulge
        for tip, d_tip in ((tip_top, t_2d), (tip_bot, -t_2d)):
            base = tip - sign * ah * d_tip
            ax.plot(
                [base[0] - aw * n_2d[0], tip[0], base[0] + aw * n_2d[0]],
                [base[1] - aw * n_2d[1], tip[1], base[1] + aw * n_2d[1]],
                color=PALETTE["lens_edge"],
                linewidth=1.35,
                zorder=6,
            )

    elif tname == "Mirror":
        # Back side faces along +d_in (away from incoming light)
        back_dir = n_2d if float(np.dot(n_2d, d_in)) >= 0.0 else -n_2d
        p_a = p_in - half_h * t_2d
        p_b = p_in + half_h * t_2d
        # Reflective front line
        ax.plot(
            [p_a[0], p_b[0]],
            [p_a[1], p_b[1]],
            color=PALETTE["mirror"],
            linewidth=2.6,
            solid_capstyle="butt",
            zorder=6,
        )
        # Hatched backing ticks
        hatch_len = 0.22 * half_h if is_2d else 1.1 * bulge
        for frac in np.linspace(-0.85, 0.85, 7):
            q0 = p_in + (frac * half_h) * t_2d
            q1 = q0 + hatch_len * back_dir - (0.14 * half_h) * t_2d
            ax.plot(
                [q0[0], q1[0]],
                [q0[1], q1[1]],
                color=PALETTE["mirror_back"],
                linewidth=1.0,
                alpha=0.8,
                zorder=5,
            )

    elif tname == "BeamSplitter":
        # 45-degree cube whose diagonal lies along t_2d
        c_half = half_h * 0.72
        # Cube axes rotated -45 deg from (n_2d, t_2d)
        inv_s2 = 1.0 / np.sqrt(2.0)
        u1 = inv_s2 * (n_2d + t_2d)
        u2 = inv_s2 * (t_2d - n_2d)
        corners = np.array([
            p_in - c_half * u1 - c_half * u2,
            p_in + c_half * u1 - c_half * u2,
            p_in + c_half * u1 + c_half * u2,
            p_in - c_half * u1 + c_half * u2,
        ])
        ax.fill(
            corners[:, 0],
            corners[:, 1],
            facecolor=PALETTE["bs_fill"],
            alpha=0.14,
            edgecolor=PALETTE["bs_edge"],
            linewidth=1.2,
            zorder=5,
        )
        # Dashed diagonal splitter interface
        d_a = p_in - (c_half * np.sqrt(2.0)) * t_2d
        d_b = p_in + (c_half * np.sqrt(2.0)) * t_2d
        ax.plot(
            [d_a[0], d_b[0]],
            [d_a[1], d_b[1]],
            color=PALETTE["bs_edge"],
            linestyle="--",
            linewidth=1.5,
            zorder=6,
        )

    elif tname in ("Interface", "Slab", "ThickLens", "GRIN"):
        if sep > 1e-3:
            # Thick refractive block from p_in to p_out
            R_out = frame_rot(rec.frame_out)
            n_out = _unit_2d(project_2d(R_out[:, 2], plane))
            t_out = np.array([-n_out[1], n_out[0]], dtype=float)
            poly = np.array([
                p_in - half_h * t_2d,
                p_in + half_h * t_2d,
                p_out + half_h * t_out,
                p_out - half_h * t_out,
            ])
            ax.fill(
                poly[:, 0],
                poly[:, 1],
                facecolor=PALETTE["glass_fill"],
                alpha=0.18,
                edgecolor=PALETTE["glass_edge"],
                linewidth=1.3,
                zorder=5,
            )
        else:
            # Curved or flat refractive interface arc
            t_idx = 0 if plane == "xz" else 1
            curv = 0.0
            surf = getattr(el, "surface", None)
            if surf is not None and hasattr(surf, "curvature"):
                try:
                    c_mat = to_numpy(surf.curvature(), dtype=float)
                    curv = float(c_mat[t_idx, t_idx])
                except Exception:
                    curv = 0.0
            s = np.linspace(-1.0, 1.0, 33)
            if abs(curv) > 1e-9:
                # Subtle sag arc scaled visibly without exploding
                sag_raw = 0.5 * curv * ((s * half_h * 1e-3) ** 2) * 1e3
                max_sag = float(np.max(np.abs(sag_raw)))
                sag_vis = (
                    sag_raw * (bulge / max_sag)
                    if max_sag > 1.8 * bulge
                    else sag_raw
                )
            else:
                sag_vis = np.zeros_like(s)
            pts = p_in[None, :] + (s * half_h)[:, None] * t_2d[None, :] + sag_vis[:, None] * n_2d[None, :]
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                color=PALETTE["glass_edge"],
                linewidth=2.0,
                zorder=6,
            )

    elif tname in ("Aperture", "GaussianAperture"):
        r_open = 0.42 * half_h
        for attr in ("radius", "a", "width" if plane == "xz" else "height"):
            val = try_float(getattr(el, attr, None))
            if val is not None and val > 0:
                val_mm = (0.5 * val if attr in ("width", "height") else val) * 1e3
                if 0.12 * half_h <= val_mm <= 0.88 * half_h:
                    r_open = val_mm
                break
        for sign in (-1.0, 1.0):
            q0 = p_in + sign * r_open * t_2d
            q1 = p_in + sign * half_h * t_2d
            ax.plot(
                [q0[0], q1[0]],
                [q0[1], q1[1]],
                color=PALETTE["aperture"],
                linewidth=3.0,
                solid_capstyle="butt",
                zorder=6,
            )
            # Small inward stop serif
            cap_a = q0 - 0.55 * bulge * n_2d
            cap_b = q0 + 0.55 * bulge * n_2d
            ax.plot(
                [cap_a[0], cap_b[0]],
                [cap_a[1], cap_b[1]],
                color=PALETTE["aperture"],
                linewidth=1.5,
                zorder=6,
            )

    elif tname == "Plane":
        p_a = p_in - half_h * t_2d
        p_b = p_in + half_h * t_2d
        ax.plot(
            [p_a[0], p_b[0]],
            [p_a[1], p_b[1]],
            color=PALETTE["detector"],
            linestyle="--",
            linewidth=1.8,
            zorder=6,
        )
        for tip in (p_a, p_b):
            tk0 = tip - 0.5 * bulge * n_2d
            tk1 = tip + 0.5 * bulge * n_2d
            ax.plot(
                [tk0[0], tk1[0]],
                [tk0[1], tk1[1]],
                color=PALETTE["detector"],
                linewidth=1.4,
                zorder=6,
            )

    else:
        p_a = p_in - 0.85 * half_h * t_2d
        p_b = p_in + 0.85 * half_h * t_2d
        ax.plot(
            [p_a[0], p_b[0]],
            [p_a[1], p_b[1]],
            color=PALETTE["plate"],
            linestyle="-.",
            linewidth=1.8,
            zorder=5,
        )

    return center, n_2d, t_2d


def plot_layout(
    result: Any,
    *,
    ax: Any = None,
    plane: str = "xz",
    show_labels: bool = True,
    show_beam: bool = True,
    title: str | None = None,
):
    """Plot a 2D optical bench schematic in world ``xz`` or ``yz`` coordinates [mm].

    Draws each recorded optical element at its true 2D world position and
    orientation using recognizable optical glyphs, and renders the beam path
    (Gaussian envelope, 3D projected ray bundle, or wave/DAG optical axis).

    Parameters
    ----------
    result : SimulationResult
        Concrete numerical simulation result.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. If ``None``, a new figure and axes are created.
    plane : {"xz", "yz"}, optional
        World plane to project onto. Defaults to ``"xz"``.
    show_labels : bool, optional
        Whether to annotate optical elements with non-overlapping labels.
    show_beam : bool, optional
        Whether to render the optical beam / ray paths.
    title : str, optional
        Custom axes title.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes)
    """
    if plane not in ("xz", "yz"):
        raise ValueError(f"plane must be 'xz' or 'yz', got {plane!r}.")

    plt = _pyplot()
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(9.0, 4.6), layout="constrained")
    else:
        fig = ax.figure

    stages = result.stages
    src_pos_2d = project_2d(frame_pos_mm(result.source.frame), plane)

    # Collect world coordinates to determine 1D vs 2D bench scale
    all_pts = [src_pos_2d]
    beam_widths: list[float] = []
    src_w = _state_width_mm(result.source, plane)
    if src_w is not None:
        beam_widths.append(src_w)

    for st in stages:
        all_pts.append(project_2d(frame_pos_mm(st.frame), plane))
        all_pts.append(project_2d(frame_pos_mm(st.frame_out), plane))
        for s_obj in (st.before, st.after):
            w = _state_width_mm(s_obj, plane)
            if w is not None:
                beam_widths.append(w)

    pts_arr = np.asarray(all_pts, dtype=float)
    span_z = float(np.ptp(pts_arr[:, 0]))
    span_t = float(np.ptp(pts_arr[:, 1]))
    is_2d = span_t > 1e-3 * max(span_z, 1.0)
    max_beam_w = max(beam_widths) if beam_widths else 0.0

    if is_2d:
        diag = float(np.hypot(span_z, span_t))
        half_h = float(np.clip(0.065 * diag, 2.0, 18.0))
        if max_beam_w > 0:
            half_h = max(half_h, min(1.35 * max_beam_w, 0.14 * diag))
        thick_z = 0.22 * half_h
    else:
        base_r = max_beam_w if max_beam_w > 0 else 4.0
        half_h = max(1.35 * base_r, 0.5)
        thick_z = max(0.016 * max(span_z, 10.0), 0.25)

    # Draw beam paths first (lower z-order)
    edges = _build_edges(result)
    if show_beam and edges:
        source_power = _state_power(result.source)
        _draw_beam_segments(ax, edges, plane, source_power)

    # Draw source emitter marker
    ax.scatter(
        [src_pos_2d[0]],
        [src_pos_2d[1]],
        s=36,
        color=PALETTE["source"],
        edgecolors="#ffffff",
        linewidths=0.9,
        zorder=7,
    )

    # Draw optical element glyphs and collect label anchors
    placed_labels: list[np.ndarray] = []
    seen_pos: list[np.ndarray] = []
    norm_z = max(span_z, 20.0)
    norm_t = max(span_t, 2.0 * half_h, 4.0)

    for st in stages:
        rec = st._record
        ed = rec.element_data
        center, n_2d, t_2d = _draw_element_glyph(ax, st, plane, half_h, thick_z, is_2d)

        if not show_labels:
            continue

        # Skip duplicate labels at identical coordinates (e.g. Michelson return-pass BS)
        if any(np.linalg.norm(center - prev) < 1e-2 for prev in seen_pos):
            continue
        seen_pos.append(center)

        label_text = ed.label or ed.type_name
        # Prefer offsetting perpendicular to element face or upward in 1D
        offset_dir = t_2d if t_2d[1] >= -0.15 else -t_2d
        if not is_2d:
            offset_dir = np.array([0.0, 1.0], dtype=float)

        candidate = center + (1.28 * half_h) * offset_dir
        # Collision avoidance against already-placed labels
        for attempt in range(6):
            too_close = any(
                np.hypot((candidate[0] - p[0]) / norm_z, (candidate[1] - p[1]) / norm_t) < 0.11
                for p in placed_labels
            )
            if not too_close:
                break
            if attempt == 0:
                candidate = center - (1.28 * half_h) * offset_dir
            elif attempt == 1:
                candidate = center + (1.85 * half_h) * offset_dir
            elif attempt == 2:
                candidate = center - (1.85 * half_h) * offset_dir
            elif attempt == 3:
                candidate = center + (1.45 * half_h) * n_2d + (0.65 * half_h) * offset_dir
            elif attempt == 4:
                candidate = center - (1.45 * half_h) * n_2d + (0.65 * half_h) * offset_dir
            else:
                candidate = center + (2.35 * half_h) * offset_dir

        placed_labels.append(candidate)
        ax.text(
            candidate[0],
            candidate[1],
            label_text,
            fontsize=8.5,
            fontweight="normal",
            color=PALETTE["text"],
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "#ffffff",
                "edgecolor": "none",
                "alpha": 0.78,
            },
            zorder=8,
        )

    style_axes(ax)
    t_axis = "x" if plane == "xz" else "y"
    ax.set_xlabel("z [mm]", fontsize=10)
    ax.set_ylabel(f"{t_axis} [mm]", fontsize=10)

    if title is None:
        src_name = type(result.source).__name__
        title = f"Optical Layout ({plane}-plane, {src_name})"
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=8)

    if is_2d:
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(x=0.14, y=0.16)
    else:
        ax.margins(x=0.08, y=0.22)

    return fig, ax
