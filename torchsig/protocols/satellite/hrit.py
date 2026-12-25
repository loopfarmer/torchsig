"""GOES-R series HRIT/EMWIN downlink at 1694.1 MHz: LRIT/HRIT files over CCSDS concatenated-coded BPSK.

Layers: CGMS 03 "LRIT/HRIT Global Specification" file headers (primary type 0, image structure type 1, annotation type
4) and NOAA's mission header type 129; transport PDUs split into space packets with a CRC-16 each; AOS frames of 892
octets without insert zone; RS(255,223) interleave 4, randomiser, NRZ-M, rate 1/2 K=7 with G2 *not* inverted (unlike the
CCSDS code; goestools finds the coded sync marker as 03B10B02F33D2076 or DAFEF4FD0CC2DF89); BPSK at 927 ksym/s, root raised
cosine 0.3 (927 kHz x 1.3 is the published 1.205 MHz occupied bandwidth), linear polarisation.

Limits: files are sent uncompressed (the operational imagery is Rice coded or JPEG), no encryption header, and the
AOS spacecraft ID and the channel assignment (VCID, APID) are free parameters rather than NOAA's operational plan.
GOES GRB (DVB-S2) is not built: the repository's DVB-S2 generator carries no decodable FEC or PLS code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .ccsds import DecodedFrames, PSKStreamSource, SpacePacket, aos_frames, aos_packets, crc16_ccitt, decode_concatenated, encode_concatenated, receive_psk

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["HRIT_CARRIER_HZ", "HRIT_SYMBOL_RATE_HZ", "LRITFile", "hrit_files", "hrit_packets", "hrit_source", "lrit_image_file", "lrit_text_file", "receive_hrit"]

HRIT_CARRIER_HZ = 1694.1e6
HRIT_SYMBOL_RATE_HZ = 927_000.0
_ROLLOFF = 0.3
_SEGMENT = 8190  # user octets per packet; the CRC completes 8192
_PRIMARY, _IMAGE, _ANNOTATION, _NOAA = 0, 1, 4, 129
_FIRST, _LAST = 1, 2  # sequence flag bits


@dataclass(frozen=True)
class LRITFile:
    """An LRIT/HRIT file: type code, secondary header records ``(type, payload)`` and the data field (whole octets)."""

    file_type: int
    headers: tuple[tuple[int, bytes], ...]
    data: bytes

    def to_bytes(self) -> bytes:
        """Primary header, header records and data field."""
        records = b"".join(bytes([t]) + (len(p) + 3).to_bytes(2, "big") + p for t, p in self.headers)
        return bytes([_PRIMARY, 0, 16, self.file_type]) + (16 + len(records)).to_bytes(4, "big") + (8 * len(self.data)).to_bytes(8, "big") + records + self.data

    @classmethod
    def from_bytes(cls, raw: bytes) -> LRITFile:
        """Parse a file; raises ``ValueError`` when the header is inconsistent."""
        if len(raw) < 16 or raw[:3] != b"\0\0\x10":  # noqa: PLR2004
            raise ValueError("no LRIT primary header")
        total, bits = int.from_bytes(raw[4:8], "big"), int.from_bytes(raw[8:16], "big")
        if len(raw) != total + (bits + 7) // 8:
            raise ValueError("file length does not match its primary header")
        records, at = [], 16
        while at < total:
            size = int.from_bytes(raw[at + 1 : at + 3], "big")
            if size < 3:  # noqa: PLR2004
                raise ValueError("invalid header record")
            records.append((raw[at], raw[at + 3 : at + size]))
            at += size
        return cls(raw[3], tuple(records), raw[total:])

    @property
    def name(self) -> str:
        """Annotation text (file name) or an empty string."""
        return dict(self.headers).get(_ANNOTATION, b"").decode("ascii", "replace")

    @property
    def image(self) -> np.ndarray:
        """Uncompressed 8-bit image."""
        record = dict(self.headers).get(_IMAGE)
        if record is None or record[0] != 8 or record[5] != 0:  # noqa: PLR2004
            raise ValueError("file holds no uncompressed 8-bit image")
        columns, lines = int.from_bytes(record[1:3], "big"), int.from_bytes(record[3:5], "big")
        return np.frombuffer(self.data, dtype=np.uint8).reshape(lines, columns)


def lrit_image_file(image: np.ndarray, name: str, *, product_id: int = 16, product_subid: int = 13) -> LRITFile:
    """Image data file (type 0). ``product_id``/``product_subid`` go to the NOAA header (GOES-16, ABI band 13)."""
    img = np.asarray(image)
    if img.dtype != np.uint8 or img.ndim != 2 or max(img.shape) > 65_535:  # noqa: PLR2004
        raise ValueError("image must be a two-dimensional uint8 array of at most 65535 rows and columns")
    structure = bytes([8]) + img.shape[1].to_bytes(2, "big") + img.shape[0].to_bytes(2, "big") + b"\0"
    noaa = b"NOAA" + product_id.to_bytes(2, "big") + product_subid.to_bytes(2, "big") + b"\0\0\0"
    return LRITFile(0, ((_IMAGE, structure), (_ANNOTATION, name.encode("ascii")), (_NOAA, noaa)), img.tobytes())


def lrit_text_file(text: str, name: str) -> LRITFile:
    """Alphanumeric text file (type 2), e.g. an EMWIN-like bulletin."""
    return LRITFile(2, ((_ANNOTATION, name.encode("ascii")),), text.encode("ascii"))


def hrit_packets(files: Sequence[LRITFile], *, apid: int = 0) -> list[SpacePacket]:
    """Split files into transport packets of one APID: 10-octet file header (counter, bit length), 8190-octet segments, CRC-16."""
    out: list[SpacePacket] = []
    for counter, f in enumerate(files):
        raw = f.to_bytes()
        pdu = (counter % 65_536).to_bytes(2, "big") + (8 * len(raw)).to_bytes(8, "big") + raw
        pieces = [pdu[i : i + _SEGMENT] for i in range(0, len(pdu), _SEGMENT)]
        for i, piece in enumerate(pieces):
            flags = _FIRST * (i == 0) | _LAST * (i == len(pieces) - 1)
            out.append(SpacePacket(apid, len(out) % 16_384, piece + crc16_ccitt(piece).to_bytes(2, "big"), flags))
    return out


def hrit_files(packets: Sequence[SpacePacket]) -> list[LRITFile]:
    """Reassemble files from packets of any APID; a CRC error or sequence gap drops the file it belongs to."""
    out: list[LRITFile] = []
    open_files: dict[int, tuple[int, bytearray]] = {}
    for p in packets:
        body = p.data[:-2]
        if crc16_ccitt(body) != int.from_bytes(p.data[-2:], "big"):
            open_files.pop(p.apid, None)
            continue
        if p.sequence_flags & _FIRST:
            open_files[p.apid] = (p.sequence_count, bytearray(body[10:]))
        elif p.apid in open_files and p.sequence_count == (open_files[p.apid][0] + 1) % 16_384:
            open_files[p.apid] = (p.sequence_count, open_files[p.apid][1] + body)
        else:
            open_files.pop(p.apid, None)
            continue
        if p.sequence_flags & _LAST:
            out.append(LRITFile.from_bytes(bytes(open_files.pop(p.apid)[1])))
    return out


def hrit_source(channels: dict[int, Sequence[LRITFile]], *, sample_rate_hz: float, spacecraft_id: int = 0) -> tuple[PSKStreamSource, np.ndarray]:
    """HRIT source repeating the files of each virtual channel ``{vcid: files}``; also returns the frames as truth.

    Frames of the channels are interleaved in proportion to their length; the APID equals the VCID.
    """
    parts = [aos_frames(hrit_packets(files, apid=vcid), spacecraft_id=spacecraft_id, vcid=vcid) for vcid, files in channels.items()]
    order = np.argsort(np.concatenate([(np.arange(len(p)) + 0.5) / len(p) for p in parts]), kind="stable")
    frames = np.concatenate(parts)[order]
    symbols = encode_concatenated(frames, bits_per_symbol=1, interleave=4, invert_g2=False, nrzm=True)
    return PSKStreamSource(symbols, HRIT_SYMBOL_RATE_HZ, sample_rate_hz, _ROLLOFF), frames


def receive_hrit(iq: np.ndarray, sample_rate_hz: float, *, max_cfo_hz: float = 20e3) -> tuple[list[LRITFile], DecodedFrames]:
    """Demodulate and decode HRIT IQ into complete files (all virtual channels) and Reed-Solomon-checked frames."""
    symbols = receive_psk(iq, sample_rate_hz, HRIT_SYMBOL_RATE_HZ, bits_per_symbol=1, rolloff=_ROLLOFF, max_cfo_hz=max_cfo_hz)
    decoded = decode_concatenated(symbols, bits_per_symbol=1, block_bytes=1020, interleave=4, invert_g2=False, nrzm=True)
    good = decoded.good
    vcids = np.unique(good[:, 1] & 63) if len(good) else []
    return [f for v in vcids for f in hrit_files(aos_packets(good, int(v)))], decoded
