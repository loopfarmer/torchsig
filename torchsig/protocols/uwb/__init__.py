"""IEEE 802.15.4a/4z HRP UWB: waveform, receiver, ranging, channels and interference.

The Bluetooth hand-off builder lives in :mod:`torchsig.protocols.uwb.session` and is imported from there, because it needs
:mod:`torchsig.protocols.bluetooth`, which in turn shares this package's convolutional coder.
"""

from torchsig.protocols.uwb.channel import MultipathChannel, apply_multipath, body_blockage, saleh_valenzuela
from torchsig.protocols.uwb.interference import early_pulse_interference, wifi6e_center_hz, wifi6e_interference
from torchsig.protocols.uwb.phy import HrpConfig, UwbFrame, emission_levels, frame_chips, modulate, pulse_compliance
from torchsig.protocols.uwb.ranging import ds_twr, pdoa_angle, ss_twr, tdoa_position
from torchsig.protocols.uwb.receiver import FirstPathSearch, UwbReception, receive

__all__ = [
    "FirstPathSearch",
    "HrpConfig",
    "MultipathChannel",
    "UwbFrame",
    "UwbReception",
    "apply_multipath",
    "body_blockage",
    "ds_twr",
    "early_pulse_interference",
    "emission_levels",
    "frame_chips",
    "modulate",
    "pdoa_angle",
    "pulse_compliance",
    "receive",
    "saleh_valenzuela",
    "ss_twr",
    "tdoa_position",
    "wifi6e_center_hz",
    "wifi6e_interference",
]
