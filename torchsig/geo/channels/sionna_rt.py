"""Portable Sionna RT channel provider with immutable caching and convention self-check."""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import tempfile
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


class SionnaRTChannelProvider:
    """Sionna RT 2.2+ physical ray-tracing provider implementing :class:`ChannelProvider`.

    Design guarantees:
      - Zero ``mitsuba``, ``sionna.rt``, ``trimesh``, or local ``pcl_sim`` imports at module load.
      - Explicitly sets ``DRJIT_CACHE_DIR`` to a writable cache path if unset.
      - Uses ``paths.cir(normalize_delays=False, out_type="numpy")`` and NEVER re-applies
        ``exp(-j * 2 * pi * f_c * tau)`` (verified via startup free-space self-check).
      - Caches immutable :class:`PathTable` artifacts keyed by geometry, materials, carrier,
        poses, solver flags, seed, and backend package versions.
    """

    provider_name = "sionna_rt"

    def __init__(
        self,
        *,
        variant: str = "llvm_ad_mono_polarized",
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
    ) -> None:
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

        if mi.variant() != self.variant:
            mi.set_variant(self.variant)
        from sionna import rt  # noqa: PLC0415

        if self._versions is None:
            def _pkg_ver(name: str) -> str:
                try:
                    return importlib_metadata.version(name)
                except importlib_metadata.PackageNotFoundError:
                    return "unknown"

            self._versions = {pkg: _pkg_ver(pkg) for pkg in ("sionna-rt", "mitsuba", "drjit", "trimesh")}

        if self.run_startup_self_check and not self._self_checked:
            self._verify_cir_conventions(rt)
            self._self_checked = True
        return mi, rt, self._versions

    @staticmethod
    def _verify_cir_conventions(rt: Any) -> None:
        """Verify Sionna RT ``paths.cir(normalize_delays=False)`` delay, loss, and phase once per provider."""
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
        tx_pol = transmitters[0].polarization if transmitters else "H"
        tx_pat = transmitters[0].antenna_pattern if transmitters else "iso"
        rx_pol = receivers[0].polarization if receivers else "H"
        rx_pat = receivers[0].antenna_pattern if receivers else "iso"
        rt_scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern=tx_pat, polarization=tx_pol)
        rt_scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern=rx_pat, polarization=rx_pol)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            for idx, plane in enumerate(scene.planes):
                verts = plane["vertices"]
                faces = plane["faces"]
                ply_file = tmp_root / f"plane_{idx}.ply"
                trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(str(ply_file))
                mat_cfg = plane.get("material", {})
                mat = rt.RadioMaterial(
                    name=str(plane.get("name", f"mat_{idx}")) + "_material",
                    relative_permittivity=float(mat_cfg.get("relative_permittivity", 5.0)),
                    conductivity=float(mat_cfg.get("conductivity", 0.03)),
                    thickness=float(mat_cfg.get("thickness", 0.25)),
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

        np.savez(
            npz_path,
            delay_s=tau_arr,
            coeff=a_arr,
            valid=valid_arr,
            interactions=inter_arr,
        )
        meta_path.write_text(
            json.dumps({"cache_key": cache_key, "carrier_hz": carrier_hz, "versions": versions}, indent=2),
            encoding="utf-8",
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
