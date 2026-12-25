"""Portable Sionna RT channel provider with immutable caching and convention self-check."""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from torchsig.geo.channels.base import C_LIGHT_MPS, EndpointPose, PathTable, SceneManifest
from torchsig.sessions.ledger import EffectKind, EffectLedger

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["SionnaRTChannelProvider"]


def _default_cache_dir() -> Path:
    return Path(tempfile.gettempdir()) / "torchsig_sionna_rt_cache"


_PREFERRED_MI_VARIANTS: tuple[str, ...] = (
    "metal_ad_mono_polarized",
    "cuda_ad_mono_polarized",
    "llvm_ad_mono_polarized",
)


def _resolve_mitsuba_variant(mi: Any, requested: str) -> str:
    """Resolve best available Mitsuba AD polarized variant without unnecessary global thrashing."""
    avail = set(mi.variants())
    req = str(requested)
    if req != "auto":
        if req not in avail:
            raise RuntimeError(f"Requested Mitsuba variant {req!r} not in available variants {sorted(avail)}")
        return req
    cur = mi.variant()
    if cur in avail and cur in _PREFERRED_MI_VARIANTS:
        return str(cur)
    for cand in _PREFERRED_MI_VARIANTS:
        if cand in avail:
            return cand
    for cand in sorted(avail):
        if "mono_polarized" in cand:
            return str(cand)
    return str(next(iter(sorted(avail))))


def _radio_material_kwargs(material: dict[str, Any], *, diffuse_reflection: bool, default_scattering_coefficient: float) -> dict[str, float]:
    """Arguments of ``sionna.rt.RadioMaterial`` for a scene material.

    Sionna's own default scattering coefficient is 0, which gives diffuse paths no energy. With ``diffuse_reflection`` the
    material's coefficient is passed on, or the default where the material has none; without it the coefficient stays 0,
    since it would only take energy out of the specular path.
    """
    scattering = float(material.get("scattering_coefficient", 0.0)) or default_scattering_coefficient
    if not 0.0 <= scattering <= 1.0:
        raise ValueError(f"scattering coefficient must be in [0, 1], got {scattering}")
    return {
        "relative_permittivity": float(material.get("relative_permittivity", 5.0)),
        "conductivity": float(material.get("conductivity", 0.03)),
        "thickness": float(material.get("thickness", 0.25)),
        "scattering_coefficient": scattering if diffuse_reflection else 0.0,
    }


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    tmp_path = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    tmp_path.write_bytes(data)
    tmp_path.replace(dest)


class SionnaRTChannelProvider:
    """Sionna RT 2.2+ physical ray-tracing provider implementing :class:`ChannelProvider`.

    Design guarantees:
      - Zero ``mitsuba``, ``sionna.rt``, ``trimesh``, or local ``pcl_sim`` imports at module load.
      - Explicitly sets ``DRJIT_CACHE_DIR`` to a writable cache path if unset.
      - Uses ``paths.cir(normalize_delays=False, out_type="numpy")`` and NEVER re-applies
        ``exp(-j * 2 * pi * f_c * tau)`` (verified via startup free-space + 1-bounce self-check).
      - Caches immutable :class:`PathTable` artifacts atomically keyed by geometry, materials, carrier,
        poses, solver flags, seed, variant, and backend package versions.

    ``default_scattering_coefficient`` is the field scattering coefficient ``S`` (scattered over incident reflected amplitude)
    of materials without one, used with ``diffuse_reflection`` only. The value 0.2 is a choice at the low end of what
    Degli-Esposti et al. (IEEE Trans. Antennas Propag. 55(1), 2007) report for building walls, not a standard.
    """

    provider_name = "sionna_rt"

    def __init__(
        self,
        *,
        variant: str = "auto",
        max_depth: int = 1,
        samples_per_src: int = 16384,
        los: bool = True,
        specular_reflection: bool = True,
        diffuse_reflection: bool = False,
        refraction: bool = False,
        diffraction: bool = False,
        edge_diffraction: bool = False,
        synthetic_array: bool = True,
        seed: int = 17,
        cache_dir: str | Path | None = None,
        run_startup_self_check: bool = True,
        default_scattering_coefficient: float = 0.2,
    ) -> None:
        if not 0.0 <= default_scattering_coefficient <= 1.0:
            raise ValueError(f"default_scattering_coefficient must be in [0, 1], got {default_scattering_coefficient}")
        self.default_scattering_coefficient = float(default_scattering_coefficient)
        self.variant = str(variant)
        self.max_depth = int(max_depth)
        self.samples_per_src = int(samples_per_src)
        self.los = bool(los)
        self.specular_reflection = bool(specular_reflection)
        self.diffuse_reflection = bool(diffuse_reflection)
        self.refraction = bool(refraction)
        self.diffraction = bool(diffraction)
        self.edge_diffraction = bool(edge_diffraction)
        self.synthetic_array = bool(synthetic_array)
        self.seed = int(seed)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
        self.run_startup_self_check = bool(run_startup_self_check)
        self._self_checked = False
        self._versions: dict[str, str] | None = None

    def register_effects(self, ledger: EffectLedger) -> None:
        """Claim single-ownership propagation effects on ``ledger``."""
        ledger.claim_many(
            (
                EffectKind.PATH_LOSS,
                EffectKind.PROPAGATION_DELAY,
                EffectKind.CARRIER_PHASE,
                EffectKind.MULTIPATH,
                EffectKind.ANTENNA_PATTERN,
            ),
            owner="sionna_rt",
            stage="channel",
        )

    def _ensure_backend(self) -> tuple[Any, Any, dict[str, str]]:
        if "DRJIT_CACHE_DIR" not in os.environ:
            drjit_dir = self.cache_dir / "drjit"
            drjit_dir.mkdir(parents=True, exist_ok=True)
            os.environ["DRJIT_CACHE_DIR"] = str(drjit_dir)

        import mitsuba as mi  # noqa: PLC0415

        resolved_variant = _resolve_mitsuba_variant(mi, self.variant)
        if mi.variant() != resolved_variant:
            mi.set_variant(resolved_variant)
        from sionna import rt  # noqa: PLC0415

        if self._versions is None:
            def _pkg_ver(name: str) -> str:
                try:
                    return importlib_metadata.version(name)
                except importlib_metadata.PackageNotFoundError:
                    return "unknown"

            self._versions = {
                **{pkg: _pkg_ver(pkg) for pkg in ("sionna-rt", "mitsuba", "drjit", "trimesh")},
                "mitsuba_variant": resolved_variant,
            }

        if self.run_startup_self_check and not self._self_checked:
            self._verify_cir_conventions(rt)
            self._self_checked = True
        return mi, rt, self._versions

    @staticmethod
    def _verify_cir_conventions(rt: Any) -> None:
        """Verify Sionna RT ``paths.cir(normalize_delays=False)`` free-space and 1-bounce reflection conventions."""
        import trimesh  # noqa: PLC0415

        scene = rt.load_scene(None)
        freq_hz = 2.4e9
        scene.frequency = freq_hz
        scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="H")
        scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="H")
        scene.add(rt.Transmitter(name="sc_tx", position=[0.0, 0.0, 1.0]))
        scene.add(rt.Receiver(name="sc_rx", position=[10.0, 0.0, 1.0]))
        paths = rt.PathSolver(deterministic=True)(
            scene,
            max_depth=0,
            samples_per_src=128,
            los=True,
            specular_reflection=False,
            diffuse_reflection=False,
            refraction=False,
        )
        a_cir, t_cir = paths.cir(normalize_delays=False, out_type="numpy")
        tau = float(np.asarray(t_cir).reshape(-1)[0])
        a = complex(np.asarray(a_cir).reshape(-1)[0])
        raw = complex(np.asarray(paths.a[0]).reshape(-1)[0] + 1j * np.asarray(paths.a[1]).reshape(-1)[0])
        expected_tau = 10.0 / C_LIGHT_MPS
        delay_tol_s = 1e-12
        phase_tol_rad = 1e-3
        if abs(tau - expected_tau) > delay_tol_s:
            raise RuntimeError(f"Sionna RT delay convention check failed: got {tau}, expected {expected_tau}")
        phase_err = abs(np.angle(a / (raw * np.exp(-2j * np.pi * freq_hz * tau))))
        if phase_err > phase_tol_rad:
            raise RuntimeError(f"Sionna RT phase convention mismatch: {phase_err} rad (> {phase_tol_rad} rad)")

        # Verify 1-bounce specular ground reflection geometry & finite reflected path
        with tempfile.TemporaryDirectory() as tmpdir:
            ply = Path(tmpdir) / "sc_ground.ply"
            trimesh.Trimesh(
                vertices=[[-5, -5, 0], [15, -5, 0], [15, 5, 0], [-5, 5, 0]],
                faces=[[0, 1, 2], [0, 2, 3]],
                process=False,
            ).export(str(ply))
            r_scene = rt.load_scene(None)
            r_scene.frequency = freq_hz
            r_scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="H")
            r_scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="H")
            mat = rt.RadioMaterial(name="sc_gnd_mat", relative_permittivity=5.0, conductivity=0.03, thickness=0.25)
            r_scene.add(rt.SceneObject(fname=str(ply), name="sc_gnd", radio_material=mat))
            r_scene.add(rt.Transmitter(name="sc_tx", position=[0.0, 0.0, 1.0]))
            r_scene.add(rt.Receiver(name="sc_rx", position=[10.0, 0.0, 1.0]))
            r_paths = rt.PathSolver(deterministic=True)(
                r_scene,
                max_depth=1,
                samples_per_src=512,
                los=True,
                specular_reflection=True,
                diffuse_reflection=False,
                refraction=False,
            )
            _, rt_cir = r_paths.cir(normalize_delays=False, out_type="numpy")
            rt_flat = np.sort(np.asarray(rt_cir).reshape(-1))
            if rt_flat.size < 2:  # noqa: PLR2004
                raise RuntimeError("Sionna RT 1-bounce reflection self-check failed to find reflected path")
            expected_refl_tau = math.hypot(10.0, 2.0) / C_LIGHT_MPS
            if abs(float(rt_flat[1]) - expected_refl_tau) > delay_tol_s:
                raise RuntimeError(f"Sionna RT 1-bounce reflection delay mismatch: {rt_flat[1]} vs {expected_refl_tau}")

    def _build_cache_key(
        self,
        scene: SceneManifest,
        transmitters: Sequence[EndpointPose],
        receivers: Sequence[EndpointPose],
        carrier_hz: float,
        versions: dict[str, str],
    ) -> str:
        payload = {
            "scene_digest": scene.digest,
            "carrier_hz": float(carrier_hz),
            "variant": self.variant,
            "flags": {
                "max_depth": self.max_depth,
                "samples_per_src": self.samples_per_src,
                "los": self.los,
                "specular_reflection": self.specular_reflection,
                "diffuse_reflection": self.diffuse_reflection,
                "refraction": self.refraction,
                "diffraction": self.diffraction,
                "edge_diffraction": self.edge_diffraction,
                "synthetic_array": self.synthetic_array,
                "seed": self.seed,
                "default_scattering_coefficient": self.default_scattering_coefficient,
            },
            "tx": [(t.entity_id, t.position_enu_m, t.antenna_pattern, t.polarization, t.num_elements) for t in transmitters],
            "rx": [(r.entity_id, r.position_enu_m, r.antenna_pattern, r.polarization, r.num_elements) for r in receivers],
            "versions": versions,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    def solve(
        self,
        scene: SceneManifest,
        transmitters: Sequence[EndpointPose],
        receivers: Sequence[EndpointPose],
        *,
        carrier_hz: float,
        epoch_s: float = 0.0,
    ) -> PathTable:
        """Solve propagation via Sionna RT (or load immutable cached result)."""
        if carrier_hz <= 0.0:
            raise ValueError("carrier_hz must be positive")
        _, rt, versions = self._ensure_backend()
        cache_key = self._build_cache_key(scene, transmitters, receivers, carrier_hz, versions)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.cache_dir / f"paths_{cache_key}.npz"
        meta_path = self.cache_dir / f"paths_{cache_key}.json"

        tx_ids = tuple(tx.entity_id for tx in transmitters)
        rx_ids = tuple(rx.entity_id for rx in receivers)

        if npz_path.is_file() and meta_path.is_file():
            with np.load(npz_path, allow_pickle=False) as zf:
                return PathTable(
                    tx_ids=tx_ids,
                    rx_ids=rx_ids,
                    carrier_hz=float(carrier_hz),
                    epoch_s=float(epoch_s),
                    delay_s=np.asarray(zf["delay_s"], dtype=np.float64),
                    coeff=np.asarray(zf["coeff"], dtype=np.complex128),
                    valid=np.asarray(zf["valid"], dtype=bool),
                    interactions=np.asarray(zf["interactions"], dtype=np.int32) if "interactions" in zf else None,
                    backend=self.provider_name,
                    backend_versions=versions,
                    includes_carrier_phase=True,
                    cache_digest=cache_key,
                )

        import trimesh  # noqa: PLC0415

        rt_scene = rt.load_scene(None)
        rt_scene.frequency = float(carrier_hz)
        tx_pols = {(t.polarization, t.antenna_pattern, t.num_elements) for t in transmitters}
        rx_pols = {(r.polarization, r.antenna_pattern, r.num_elements) for r in receivers}
        if len(tx_pols) > 1 or len(rx_pols) > 1:
            warnings.warn(
                "SionnaRTChannelProvider uses a shared scene tx_array/rx_array; heterogeneous per-endpoint configs use first endpoint.",
                RuntimeWarning,
                stacklevel=2,
            )
        tx_pol = transmitters[0].polarization if transmitters else "H"
        tx_pat = transmitters[0].antenna_pattern if transmitters else "iso"
        tx_nelem = max(1, int(transmitters[0].num_elements)) if transmitters else 1
        rx_pol = receivers[0].polarization if receivers else "H"
        rx_pat = receivers[0].antenna_pattern if receivers else "iso"
        rx_nelem = max(1, int(receivers[0].num_elements)) if receivers else 1
        rt_scene.tx_array = rt.PlanarArray(
            num_rows=1,
            num_cols=tx_nelem,
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            pattern=tx_pat,
            polarization=tx_pol,
        )
        rt_scene.rx_array = rt.PlanarArray(
            num_rows=1,
            num_cols=rx_nelem,
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            pattern=rx_pat,
            polarization=rx_pol,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            for idx, plane in enumerate(scene.planes):
                verts = plane["vertices"]
                faces = plane["faces"]
                ply_file = tmp_root / f"plane_{idx}.ply"
                trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(str(ply_file))
                mat = rt.RadioMaterial(
                    name=str(plane.get("name", f"mat_{idx}")) + "_material",
                    **_radio_material_kwargs(
                        plane.get("material", {}),
                        diffuse_reflection=self.diffuse_reflection,
                        default_scattering_coefficient=self.default_scattering_coefficient,
                    ),
                )
                rt_scene.add(rt.SceneObject(fname=str(ply_file), name=str(plane.get("name", f"obj_{idx}")), radio_material=mat))

            for tx in transmitters:
                rt_scene.add(rt.Transmitter(name=tx.entity_id, position=[float(v) for v in tx.position_enu_m]))
            for rx in receivers:
                rt_scene.add(rt.Receiver(name=rx.entity_id, position=[float(v) for v in rx.position_enu_m]))

            solver = rt.PathSolver(deterministic=True)
            paths = solver(
                rt_scene,
                max_depth=self.max_depth,
                samples_per_src=self.samples_per_src,
                synthetic_array=self.synthetic_array,
                seed=self.seed,
                los=self.los,
                specular_reflection=self.specular_reflection,
                diffuse_reflection=self.diffuse_reflection,
                refraction=self.refraction,
                diffraction=self.diffraction,
                edge_diffraction=self.edge_diffraction,
            )

        a_cir, tau_cir = paths.cir(normalize_delays=False, out_type="numpy")
        # Sionna 2.2 returns a: (n_rx, n_rx_ant, n_tx, n_tx_ant, n_paths[, n_t])
        a_arr = np.asarray(a_cir, dtype=np.complex128)
        if a_arr.ndim == 6:  # noqa: PLR2004
            a_arr = a_arr[..., 0]
        tau_arr = np.asarray(tau_cir, dtype=np.float64)
        # When synthetic_array=True, Sionna collapses antenna dims so tau_cir & valid are 3D: (n_rx, n_tx, n_paths).
        if tau_arr.ndim == 3:  # noqa: PLR2004
            tau_arr = np.broadcast_to(tau_arr[:, None, :, None, :], a_arr.shape).copy()
        elif tau_arr.shape != a_arr.shape:
            tau_arr = np.broadcast_to(tau_arr, a_arr.shape).copy()

        valid_arr = np.asarray(paths.valid, dtype=bool)
        if valid_arr.ndim == 3:  # noqa: PLR2004
            valid_arr = np.broadcast_to(valid_arr[:, None, :, None, :], a_arr.shape).copy()
        elif valid_arr.shape != a_arr.shape:
            valid_arr = np.broadcast_to(valid_arr, a_arr.shape).copy()

        valid_arr = valid_arr & np.isfinite(tau_arr) & (tau_arr >= 0.0) & (np.abs(a_arr) > 0.0)
        tau_arr = np.where(valid_arr, tau_arr, 0.0)
        a_arr = np.where(valid_arr, a_arr, 0.0 + 0.0j)
        inter_arr = np.asarray(paths.interactions, dtype=np.int32)

        tmp_npz = npz_path.with_name(f".{npz_path.stem}.tmp.{os.getpid()}.npz")
        np.savez(
            tmp_npz,
            delay_s=tau_arr,
            coeff=a_arr,
            valid=valid_arr,
            interactions=inter_arr,
        )
        tmp_npz.replace(npz_path)
        _atomic_write_bytes(
            meta_path,
            json.dumps({"cache_key": cache_key, "carrier_hz": carrier_hz, "versions": versions}, indent=2).encode("utf-8"),
        )
        return PathTable(
            tx_ids=tx_ids,
            rx_ids=rx_ids,
            carrier_hz=float(carrier_hz),
            epoch_s=float(epoch_s),
            delay_s=tau_arr,
            coeff=a_arr,
            valid=valid_arr,
            interactions=inter_arr,
            backend=self.provider_name,
            backend_versions=versions,
            includes_carrier_phase=True,
            cache_digest=cache_key,
        )
