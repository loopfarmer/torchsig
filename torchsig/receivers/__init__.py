"""Physical receiver modeling, power reference planes, and stateful TX hardware profiles."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchsig._lazy import lazy_dir, lazy_getattr

if TYPE_CHECKING:
    from . import chain as chain
    from . import frontend_impairments as frontend_impairments
    from . import power as power
    from . import tx_stateful as tx_stateful
    from .chain import ReceiverChain as ReceiverChain
    from .chain import ReceiverConfig as ReceiverConfig
    from .chain import ReceiverOutput as ReceiverOutput
    from .frontend_impairments import OOBBurstSpec as OOBBurstSpec
    from .frontend_impairments import RFLimiterConfig as RFLimiterConfig
    from .power import K_BOLTZMANN as K_BOLTZMANN
    from .power import PowerPlane as PowerPlane
    from .power import dbm_to_watts as dbm_to_watts
    from .power import eirp_fspl_rx_power_watts as eirp_fspl_rx_power_watts
    from .power import iq_dbfs as iq_dbfs
    from .power import iq_power_dbm as iq_power_dbm
    from .power import pfd_to_rx_power_watts as pfd_to_rx_power_watts
    from .power import scale_iq_to_power_watts as scale_iq_to_power_watts
    from .power import thermal_noise_power_watts as thermal_noise_power_watts
    from .power import watts_to_dbm as watts_to_dbm
    from .tx_stateful import StatefulTransmitterProfile as StatefulTransmitterProfile

_EXPORTS = {
    "chain": ("torchsig.receivers.chain", None),
    "frontend_impairments": ("torchsig.receivers.frontend_impairments", None),
    "power": ("torchsig.receivers.power", None),
    "tx_stateful": ("torchsig.receivers.tx_stateful", None),
    "ReceiverChain": ("torchsig.receivers.chain", "ReceiverChain"),
    "ReceiverConfig": ("torchsig.receivers.chain", "ReceiverConfig"),
    "ReceiverOutput": ("torchsig.receivers.chain", "ReceiverOutput"),
    "OOBBurstSpec": ("torchsig.receivers.frontend_impairments", "OOBBurstSpec"),
    "RFLimiterConfig": ("torchsig.receivers.frontend_impairments", "RFLimiterConfig"),
    "K_BOLTZMANN": ("torchsig.receivers.power", "K_BOLTZMANN"),
    "PowerPlane": ("torchsig.receivers.power", "PowerPlane"),
    "dbm_to_watts": ("torchsig.receivers.power", "dbm_to_watts"),
    "eirp_fspl_rx_power_watts": ("torchsig.receivers.power", "eirp_fspl_rx_power_watts"),
    "iq_dbfs": ("torchsig.receivers.power", "iq_dbfs"),
    "iq_power_dbm": ("torchsig.receivers.power", "iq_power_dbm"),
    "pfd_to_rx_power_watts": ("torchsig.receivers.power", "pfd_to_rx_power_watts"),
    "scale_iq_to_power_watts": ("torchsig.receivers.power", "scale_iq_to_power_watts"),
    "thermal_noise_power_watts": ("torchsig.receivers.power", "thermal_noise_power_watts"),
    "watts_to_dbm": ("torchsig.receivers.power", "watts_to_dbm"),
    "StatefulTransmitterProfile": ("torchsig.receivers.tx_stateful", "StatefulTransmitterProfile"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load receiver modules and symbols on first access."""
    return lazy_getattr(name, globals(), _EXPORTS)


def __dir__() -> list[str]:
    """List eagerly and lazily available attributes."""
    return lazy_dir(globals(), _EXPORTS)
