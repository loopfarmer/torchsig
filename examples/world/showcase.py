"""Six figures from ``torchsig.world``: a balloon mesh, passive radar fixes, a ducted path, a satellite shadow, L5 pulses, an FM band.

Run ``python examples/world/showcase.py --out figures``. Everything is synthetic and takes about a minute.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from torchsig.protocols.gnss.l1_constellation import acquire_gnss, track_gnss
from torchsig.world.antennas import ArrayGeometry
from torchsig.world.atmosphere.profile import itu_regional, standard_atmosphere, surface_duct
from torchsig.world.catalogs import Station, Stations, synthetic_stations
from torchsig.world.epoch import SimEpoch
from torchsig.world.frames import ecef_to_enu
from torchsig.world.occlusion import make_target
from torchsig.world.scenarios import SERVICES, BalloonMesh, Illuminator, PassiveRadarSite, RegionalSpectrum
from torchsig.world.stress import hard_case
from torchsig.world.trajectories import WaypointTrajectory

EPOCH = SimEpoch.from_utc(datetime(2026, 6, 1, 12, tzinfo=timezone.utc))
ORIGIN = (35.0, -100.0, 300.0)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _axes(title: str, subtitle: str, size: tuple[float, float] = (8.0, 5.0)) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=size, dpi=160, layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    ax.set_title(subtitle, loc="left", fontsize=9.5, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    return fig, ax


def _dots(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str, label: str, marker: str = "o", size: float = 70.0) -> None:
    ax.scatter(x, y, s=size, color=color, marker=marker, edgecolor="white", linewidth=1.5, label=label, zorder=3)


def balloon_mesh() -> plt.Figure:
    """Relay tree of the default fleet."""
    mesh = BalloonMesh(EPOCH)
    nodes = mesh.nodes
    where = {n: ecef_to_enu(mesh.position(n), mesh.config.centre_lla) / 1e3 for n in (*mesh.balloons, *mesh.stations)}
    hops = max(n.hop or 0 for n in nodes.values())
    linked = sum(n.hop is not None for n in nodes.values())
    share = f"All {linked}" if linked == len(nodes) else f"{linked} of {len(nodes)}"
    fig, ax = _axes(f"{share} balloons reach the ground, in at most {hops} hops", "Relay tree chosen from the 1680 MHz link budget; positions are synthetic", (8.0, 5.4))
    for name, node in nodes.items():
        if node.parent is not None:
            a, b = where[name], where[node.parent]
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#b5b5b5", linewidth=1.2, zorder=1)
    direct = np.array([where[n] for n, k in nodes.items() if k.hop == 1])
    relayed = np.array([where[n] for n, k in nodes.items() if k.hop is not None and k.hop > 1])
    ground = np.array([where[g] for g in mesh.stations])
    _dots(ax, direct[:, 0], direct[:, 1], BLUE, "Balloon heard by the ground")
    if relayed.size:
        _dots(ax, relayed[:, 0], relayed[:, 1], ORANGE, "Balloon relayed by others")
    _dots(ax, ground[:, 0], ground[:, 1], AQUA, "Ground station", "s", 90.0)
    ax.set(xlabel="East of centre, km", ylabel="North of centre, km", aspect="equal")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left", bbox_to_anchor=(0.0, -0.12), ncols=3)
    return fig


def passive_radar() -> plt.Figure:
    """Two aircraft located from four broadcast stations."""
    ills = [Illuminator(f"T{i}", k, p, carrier_hz=SERVICES[k].carrier_hz + 4e6 * i) for i, (k, p) in enumerate(zip(["dab", "fm", "dab", "drm_plus"], [(-30e3, 8e3), (20e3, -25e3), (5e3, 32e3), (-12e3, -30e3)], strict=True))]
    paths = [WaypointTrajectory.at_speed([(35.08, -100.10, 5000.0), (35.20, -99.9, 5000.0)], 180.0), WaypointTrajectory.at_speed([(34.93, -99.88, 3000.0), (34.80, -99.95, 3000.0)], 120.0)]
    ring = np.radians([0.0, 90.0, 180.0, 270.0])
    array = ArrayGeometry(np.stack([0.5 * np.cos(ring), 0.5 * np.sin(ring), 0.0 * ring], axis=1))
    site = PassiveRadarSite(EPOCH, ills, [make_target("airliner", p) for p in paths], clutter_count=4, array=array)
    scene = site.scene(duration_s=0.3)
    fixes = site.locate({n: site.process(scene, n) for n in scene.transmitters}, strongest=3)
    enu = lambda p: ecef_to_enu(np.asarray(p), ORIGIN) / 1e3  # noqa: E731
    truth = np.array([enu(p.state_ecef(np.zeros(1))[0][0]) for p in paths])
    got = np.array([enu(f.position_ecef_m) for f in fixes])
    best = [min(np.linalg.norm(got - t, axis=1)) * 1e3 for t in truth]
    fig, ax = _axes(f"Passive radar places two airliners within {max(best):.0f} m", "0.3 s of IQ, using FM, DAB and DRM+ broadcasts as the illuminators", (7.0, 6.4))
    _dots(ax, truth[:, 0], truth[:, 1], BLUE, "True position", size=150.0)
    _dots(ax, got[:, 0], got[:, 1], ORANGE, "Fix from IQ", size=45.0)
    tx = np.array([i.enu_m for i in ills]) / 1e3
    _dots(ax, tx[:, 0], tx[:, 1], AQUA, "Broadcast station", "^", 100.0)
    _dots(ax, np.zeros(1), np.zeros(1), INK, "Receiver", "s", 80.0)
    for (x, y), i in zip(tx, ills, strict=True):
        ax.annotate({"fm": "FM", "dab": "DAB", "drm_plus": "DRM+"}[i.service], (x, y), xytext=(8, -4), textcoords="offset points", fontsize=9, color=INK)
    ax.set(xlabel="East, km", ylabel="North, km", aspect="equal", xlim=(-38, 38), ylim=(-38, 38))
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left", bbox_to_anchor=(0.0, -0.09), ncols=4)
    return fig


def ducted_path() -> plt.Figure:
    """Level of one television station against distance in two atmospheres."""
    distance = np.arange(20.0, 301.0, 10.0)
    air = {"Surface duct": (surface_duct(itu_regional("mid_latitude_summer", ORIGIN[2])), ORANGE), "Standard atmosphere": (standard_atmosphere(ORIGIN[2]), BLUE)}
    fig, ax = _axes("A surface duct lifts a distant station by tens of decibels", "560 MHz, 1 MW, 120 m mast to a 30 m antenna; median level", (8.0, 4.8))
    for name, (profile, color) in air.items():
        level = [
            RegionalSpectrum(EPOCH, Stations((Station("T", "ATSC1", 560e6, ORIGIN[0] + np.degrees(d * 1e3 / 6.36e6), ORIGIN[1], ORIGIN[2] + 120.0, 1e6, "H"),)), {"R": (*ORIGIN[:2], 330.0)}, profile=profile, aircraft=0).levels("R")[0].level_dbm
            for d in distance
        ]
        ax.plot(distance, level, color=color, linewidth=2)
        ax.annotate(name, (distance[-1], level[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK, annotation_clip=False)
    ax.axhline(-99.0, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=1)
    ax.annotate("Receiver noise, -99 dBm", (22, -99), xytext=(0, 5), textcoords="offset points", fontsize=9, color=MUTED)
    ax.set(xlabel="Distance, km", ylabel="Received level, dBm", xlim=(20, 300))
    return fig


def satellite_shadow() -> plt.Figure:
    """Tracked GPS power while an airliner crosses the line of sight, with the diffraction model."""
    case = hard_case("aircraft_shadow")
    cap = case.scene.capture("rx")
    link = case.scene.truth(np.array([0.0])).links["sat", "rx"]
    prn = case.truth["prn"]
    first = acquire_gnss(cap.iq[0], cap.rate_hz, "GPS_L1CA", prn, doppler_grid_hz=link.apparent_doppler_hz, noncoherent=10)
    out = track_gnss(cap.iq[0], cap.rate_hz, "GPS_L1CA", prn, delay_s=first["delay_s"], doppler_hz=first["doppler_hz"])
    power = np.convolve(np.abs(out["prompt"]) ** 2, np.ones(10) / 10, mode="valid")
    t = out["delay_s"][: power.size] + 5e-3
    los, free = case.scene.tracks("sat", "rx")[0], np.median(np.abs(case.control.tracks("sat", "rx")[0].gain))
    model = 20 * np.log10(np.abs(np.interp(t, los.t_s, np.abs(los.gain))) / free)
    fig, ax = _axes(f"An airliner 400 m away cuts a GPS satellite by {case.truth['peak_fade_db']:.0f} dB", "L1 C/A power tracked from IQ, 10 ms average, against the diffraction model", (8.0, 4.8))
    ax.plot(t, 10 * np.log10(power / np.median(power)), color=BLUE, linewidth=2, label="Tracked from IQ")
    ax.plot(t, model, color=ORANGE, linewidth=2, label="Diffraction model")
    ax.set(xlabel="Time, s", ylabel="Power relative to a clear sky, dB", xlim=(0.3, 1.7), ylim=(-25, 5))
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
    return fig


def pulsed_band() -> plt.Figure:
    """Envelope of the L5 band at 20 km altitude."""
    case = hard_case("pulsed_l5")
    cap = case.scene.capture("rx")
    n = round(1.2e-3 * cap.rate_hz)
    t = np.arange(n) / cap.rate_hz * 1e3
    level = 20 * np.log10(np.abs(cap.iq[0, :n]) + 1e-12) + 30.0
    r = case.compare()
    fig, ax = _axes(f"Pulses from ten DME/TACAN beacons cost a GPS L5 receiver {r['control'] - r['stressed']:.0f} dB", "Instantaneous power at 20 km altitude, 20 MHz around 1176.45 MHz", (8.0, 4.8))
    ax.plot(t, level, color=BLUE, linewidth=0.7)
    noise = 10 * np.log10(cap.noise_power_w) + 30.0
    ax.axhline(noise, color=INK, linewidth=1.5, dashes=(6, 4))
    ax.annotate(f"Mean noise, {noise:.0f} dBm", (1.2, noise), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=9, color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set(xlabel="Time, ms", ylabel="Power, dBm", xlim=(0, 1.2), ylim=(noise - 25, level.max() + 5))
    return fig


def fm_band() -> plt.Figure:
    """Spectrogram of the FM band of a synthetic region."""
    rate, centre = 20e6, 98e6
    region = RegionalSpectrum(EPOCH, synthetic_stations(ORIGIN, seed=1, radius_m=80e3), {"R": (*ORIGIN[:2], 330.0)}, aircraft=0)
    scene = region.scene(["R"], centre, rate, duration_s=0.04, start_s=0.01)  # past the switch-on at time 0
    x = scene.capture("R").iq[0]
    size = 2048
    frames = x[: x.size // size * size].reshape(-1, size) * np.hanning(size)
    p = np.abs(np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)) ** 2 / np.sum(np.hanning(size) ** 2) / size
    p = p[: p.shape[0] // 4 * 4].reshape(-1, 4, size).mean(axis=1)
    db = 10 * np.log10(p) + 30.0
    fig, ax = _axes(f"{len(scene.transmitters)} FM stations on {len({t.carrier_hz for t in scene.transmitters.values()})} channels at one receiver", "Spectrogram of 20 MHz of rendered IQ; synthetic region", (8.4, 4.8))
    ax.grid(visible=False)
    ramp = mpl.colors.LinearSegmentedColormap.from_list("blue", ["#ffffff", "#bcd8f7", "#257de0", "#0b2f5c"])
    low = np.percentile(db, 20)
    image = ax.imshow(db, aspect="auto", origin="lower", cmap=ramp, vmin=low, vmax=low + 70, extent=((centre - rate / 2) / 1e6, (centre + rate / 2) / 1e6, 0.0, 40.0), interpolation="nearest")
    bar = fig.colorbar(image, ax=ax, pad=0.01)
    bar.set_label(f"Power per {rate / size / 1e3:.0f} kHz, dBm", color=MUTED, fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set(xlabel="Frequency, MHz", ylabel="Time, ms")
    return fig


FIGURES = {f.__name__: f for f in (balloon_mesh, passive_radar, ducted_path, satellite_shadow, pulsed_band, fm_band)}


def main() -> None:
    """Write the chosen figures as PNG files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("names", nargs="*", help=f"default: all of {', '.join(FIGURES)}")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names or FIGURES:
        fig = FIGURES[name]()
        fig.savefig(args.out / f"{name}.png")
        plt.close(fig)
        print(args.out / f"{name}.png")


if __name__ == "__main__":
    main()
