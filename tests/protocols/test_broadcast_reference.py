"""Transmitted cells and symbols against bit-serial reference encoders written from the text of the standards.

The encoders below are shift registers, queues and scalar index formulas that share nothing with the vectorised
implementation except the Reed-Solomon coder, which has its own test. The round-trip tests elsewhere cannot replace them:
a delay or bit order that is wrong in both the transmitter and the receiver passes a round trip.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import numpy as np
import pytest

from torchsig.protocols.broadcast import _coding as cc
from torchsig.protocols.broadcast import atsc1, atsc3, dab, drm, dvbt, hd_radio, isdbt

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

PAM = {2: {"0": 1, "1": -1}, 4: {"00": 3, "01": 1, "11": -1, "10": -3}, 6: {"000": 7, "001": 5, "011": 3, "010": 1, "110": -1, "111": -3, "101": -5, "100": -7}}
SCALE = {2: 2.0, 4: 10.0, 6: 42.0}


def _qam(word: str) -> complex:
    """EN 300 744 figure 9a: even bits I, odd bits Q."""
    return complex(PAM[len(word)][word[0::2]], PAM[len(word)][word[1::2]]) / SCALE[len(word)] ** 0.5


def _bits(data: Iterable[int]) -> Iterator[int]:
    for byte in data:
        for shift in range(7, -1, -1):
            yield (int(byte) >> shift) & 1


def _queues(data: Iterable[int], branches: int, depth: int) -> list[int]:
    """Commutated FIFO interleaver, empty at the start."""
    fifo = [deque([0] * (b * depth)) for b in range(branches)]
    out = []
    for i, value in enumerate(data):
        fifo[i % branches].append(int(value))
        out.append(fifo[i % branches].popleft())
    return out


def _dispersal_bits(count: int) -> list[int]:
    """1 + X^14 + X^15 loaded with 100101010000000 (EN 300 744 figure 2, STD-B31 figure 3-6)."""
    reg = [int(c) for c in "100101010000000"]
    out = []
    for _ in range(count):
        new = reg[13] ^ reg[14]
        reg = [new, *reg[:-1]]
        out.append(new)
    return out


def _mother_code(bits: Iterable[int], polys: tuple[str, ...]) -> Iterator[tuple[int, ...]]:
    """Generators as binary strings whose first digit taps the input."""
    reg = [0] * 7
    for bit in bits:
        reg = [bit, *reg[:-1]]
        yield tuple(sum(int(g) & r for g, r in zip(poly, reg, strict=True)) % 2 for poly in polys)


# Table 3 of EN 300 744 (table 3-8 of STD-B31): transmitted sequence after parallel-to-serial conversion
SEQUENCE = {"1/2": "X1 Y1", "2/3": "X1 Y1 Y2", "3/4": "X1 Y1 Y2 X3", "5/6": "X1 Y1 Y2 X3 Y4 X5", "7/8": "X1 Y1 Y2 Y3 Y4 X5 Y6 X7"}


def _punctured(bits: Iterable[int], rate: str) -> list[int]:
    period = int(rate[0])
    pairs = list(_mother_code(bits, ("1111001", "1011011")))
    sent = [("XY".index(s[0]), int(s[1]) - 1) for s in SEQUENCE[rate].split()]
    return [pairs[base + step][output] for base in range(0, len(pairs) - period + 1, period) for output, step in sent]


@pytest.mark.parametrize(("mode", "constellation", "rate"), [("2k", "64qam", "3/4"), ("4k", "16qam", "5/6"), ("8k", "qpsk", "7/8")])
def test_dvbt_cells_match_a_bit_serial_encoder(mode: str, constellation: str, rate: str) -> None:
    cfg = dvbt.DvbtConfig(mode, constellation, rate, "1/8")
    src = dvbt.DvbtSource(cfg, seed=7)
    symbols, v, n = 5, cfg.bits_per_cell, cfg.data_carriers
    per = cfg.packets_per_superframe
    superframe, lead, period = 1, 24, int(rate[0])
    needed = symbols * n * v // (8 * 204) + 2
    packets = np.concatenate([src.ts_packets(superframe - 1)[-lead:], src.ts_packets(superframe)[:needed]])
    prbs = _dispersal_bits(1503 * 8)
    stream = []
    for i, packet in enumerate(packets):
        phase = (superframe * per - lead + i) % 8
        clear = "".join(map(str, _bits(packet[1:])))
        offset = phase * 188 * 8
        scrambled = [int(b) ^ prbs[offset + j] for j, b in enumerate(clear)]
        stream.append(np.concatenate([[0xB8 if phase == 0 else 0x47], np.packbits(scrambled)]))
    coded_bytes = _queues(cc.rs_encode(np.array(stream), 16).reshape(-1), 12, 17)[(lead - period) * 204 :]
    x = _punctured(_bits(coded_bytes), rate)[204 * 8 * len(SEQUENCE[rate].split()) :]  # `period` packets of run-in

    # address generator of the symbol interleaver
    wires, taps, width = {
        "2k": ("0 7 5 1 8 2 6 9 3 4", (0, 3), 10),
        "4k": ("7 10 5 8 1 2 4 9 0 3 6", (0, 2), 11),
        "8k": ("5 11 3 0 10 8 6 9 2 4 1 7", (0, 1, 4, 6), 12),
    }[mode]
    address, reg = [], [0] * width
    for i in range(cfg.fft_len):
        if i == 2:
            reg = [1] + [0] * (width - 1)
        elif i > 2:
            reg = [*reg[1:], sum(reg[t] for t in taps) % 2]
        q = (i % 2) * 2**width + sum(reg[width - 1 - j] * 2 ** int(w) for j, w in enumerate(wires.split()))
        if q < n:
            address.append(q)

    grid = src.cells(superframe)[:symbols]
    reference = [1] * 11
    w_k = []
    for _ in range(cfg.num_carriers):
        w_k.append(reference[-1])
        reference = [reference[8] ^ reference[10], *reference[:-1]]
    tps = dvbt._TPS_8K[cfg.num_carriers > dvbt._TPS_8K]
    offsets = (0, 63, 105, 42, 21, 84)
    for s in range(symbols):
        block = x[s * n * v : (s + 1) * n * v]
        streams = [[0] * n for _ in range(v)]
        for di, bit in enumerate(block):
            streams[(di % v) // (v // 2) + 2 * (di % (v // 2))][di // v] = bit
        words = ["".join(str(streams[e][w // 126 * 126 + (w % 126 + offsets[e]) % 126]) for e in range(v)) for w in range(n)]
        cells = [""] * n
        for q, h in enumerate(address):
            if s % 2 == 0:
                cells[h] = words[q]
            else:
                cells[q] = words[h]
        pilots = set(range(3 * (s % 4), cfg.num_carriers, 12)) | set(dvbt._CONTINUAL_8K[cfg.num_carriers > dvbt._CONTINUAL_8K].tolist())
        expected = iter(cells)
        want = np.zeros(cfg.num_carriers, dtype=complex)
        for k in range(cfg.num_carriers):
            if k in pilots:
                want[k] = 4 / 3 * (1 - 2 * w_k[k])
            elif k not in tps:
                want[k] = _qam(next(expected))
        want[tps] = grid[s, tps]
        assert next(expected, None) is None
        assert np.allclose(grid[s], want, atol=1e-6)
    signs = np.sign(grid[:, tps].real) * (1 - 2 * np.array(w_k)[tps])
    assert np.array_equal(signs, np.outer(np.cumprod([1, 1, 1, -1, -1]), np.ones(tps.size)))  # DBPSK of s0 = 0 and s1..s4 = 0011


def test_atsc1_symbols_match_a_bit_serial_encoder() -> None:
    """Two frames, so the steered coder states at the frame boundary are checked as well."""
    src = atsc1.Atsc1Source(seed=3)
    # randomiser: X^16+X^13+X^12+X^11+X^7+X^6+X^3+X+1, stages X1..X16, output taps X1, X3, X4, X7, X11, X12, X13, X14 = D0..D7
    prbs, reg = [], {i: int(i in (8, 9, 13, 14, 15, 16)) for i in range(1, 17)}
    for _ in range(312 * 187):
        prbs.append(sum(reg[x] << d for d, x in enumerate((1, 3, 4, 7, 11, 12, 13, 14))))
        out = reg[16]
        reg = {i: (reg[i - 1] if i > 1 else 0) ^ (out if i in (1, 2, 4, 7, 8, 12, 13, 14) else 0) for i in reg}
    stream = []
    for frame in (-1, 0, 1):
        packets = src.ts_packets(frame)
        assert np.all(packets[:, 0] == 0x47)
        assert np.all((packets[:, 1] == 0x01) & (packets[:, 2] == 0x00) & (packets[:, 3] >> 4 == 1))  # steering leaves the headers alone
        stream.append(cc.rs_encode(packets[:, 1:] ^ np.tile(np.array(prbs, dtype=np.uint8), 2).reshape(624, 187), 20).reshape(-1))
    queue = iter(_queues(np.concatenate(stream), 52, 4)[624 * 207 :])

    pending = [deque() for _ in range(12)]
    z2, d1, d2 = [0] * 12, [0] * 12, [0] * 12
    levels = []
    for segment in range(2 * 624):
        for i in range(828):
            coder = (i + 4 * (segment % 3)) % 12
            if not pending[coder]:
                byte = next(queue)
                pending[coder].extend((byte >> s) & 3 for s in (6, 4, 2, 0))
            dibit = pending[coder].popleft()
            z2[coder] ^= dibit >> 1
            z1, z0 = dibit & 1, d2[coder]
            d1[coder], d2[coder] = z0, d1[coder] ^ z1
            levels.append(8 * z2[coder] + 4 * z1 + 2 * z0 - 7)
    symbols = np.concatenate([src.symbols(0), src.symbols(1)]).reshape(4, 313, 832)
    assert np.array_equal(symbols[:, 1:, 4:].reshape(-1), levels)
    assert np.array_equal(symbols[1:, 0, -12:], symbols[:-1, -1, -12:])  # field sync ends with the last 12 symbols before it
    # first and last chips of PN511 and the whole PN63 as printed in A/53 table 5.2, and the 8-VSB mode word
    chips = "".join("1" if x > 0 else "0" for x in symbols[0, 0, 4:820])
    assert chips.startswith("0000000101111111110010101010111001100110100010001001111000011101")
    assert chips[:511].endswith("0100100000001110")
    pn63 = "111001001011011101100110101011111100000100001100010100111101000"
    assert chips[511:] == pn63 * 3 + "000010100101111101011010" + (pn63 * 2)[:92]


def test_dab_symbols_match_a_bit_serial_encoder() -> None:
    sub = dab.DabSubchannel(5, 100, 24, "2-A")
    src = dab.DabSource(dab.DabConfig((sub,)), seed=9)
    frame = 4
    z = src.symbols(frame)

    # phase reference: h of table 43 by index i, and (i, n) of table 39 as listed in an independent open-source receiver
    h = ("0200001120002211", "0323013021232330", "0002021322022013", "0121033223212132")
    index = "012301230123012301230123" "032103210321032103210321"
    offset = "120132232123123322211312" "311122102233021333303011"
    phases = [(int(h[int(i)][j % 16]) + int(n)) % 4 for i, n in zip(index, offset, strict=True) for j in range(32)]
    assert np.allclose(z[0], 1j ** np.array(phases))

    def dispersal(count: int) -> list[int]:  # 1 + X^5 + X^9, all ones
        reg, out = [1] * 9, []
        for _ in range(count):
            reg = [reg[4] ^ reg[8], *reg[:-1]]
            out.append(reg[0])
        return out

    vectors = {  # table 29
        13: "1110 1110 1110 1100 1110 1100 1110 1100",
        14: "1110 1110 1110 1100 1110 1110 1110 1100",
        15: "1110 1110 1110 1110 1110 1110 1110 1100",
        16: "1110 1110 1110 1110 1110 1110 1110 1110",
    }

    def encode(data: np.ndarray, blocks: list[tuple[int, int]]) -> list[int]:
        bits = list(_bits(data))
        scrambled = [a ^ b for a, b in zip(bits, dispersal(len(bits)), strict=True)] + [0] * 6
        keep = "".join(vectors[pi].replace(" ", "") * 4 * count for count, pi in blocks) + "1100" * 6
        mother = [b for word in _mother_code(scrambled, ("1011011", "1111001", "1100101", "1011011")) for b in word]
        return [b for b, k in zip(mother, keep, strict=True) if k == "1"]

    fibs = dab._fibs(src.config, frame).reshape(4, -1)
    stream = [b for group in fibs for b in encode(group, [(21, 16), (3, 15)])]
    # 2-A at 24 kbit/s is n = 3: L1 = 2n - 3 blocks with PI = 14 and L2 = 4n + 3 with PI = 13
    words = {c: encode(src.logical_frame(5, c), [(3, 14), (15, 13)]) for c in range(4 * frame - 15, 4 * frame + 4)}
    size = 64 * sub.size_cu
    assert {len(w) for w in words.values()} == {size}
    padding = dispersal(55296)
    delay = (0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15)
    for cif in range(4 * frame, 4 * frame + 4):
        content = list(padding)
        content[6400 : 6400 + size] = [words[cif - delay[i % 16]][i] for i in range(size)]
        stream += content
    perm, order = 0, []
    for _ in range(2047):
        perm = (13 * perm + 511) % 2048
        if 256 <= perm <= 1792 and perm != 1024:
            order.append(perm - 1024)
    previous = {k: z[0, i] for i, k in enumerate([*range(-768, 0), *range(1, 769)])}
    for symbol in range(1, 76):
        p = stream[(symbol - 1) * 3072 : symbol * 3072]
        for n, k in enumerate(order):
            previous[k] *= complex(1 - 2 * p[n], 1 - 2 * p[n + 1536]) / 2**0.5
        assert np.allclose(z[symbol], [previous[k] for k in sorted(previous)], atol=1e-6)


@pytest.mark.parametrize("interleave", [1, 2])
def test_isdbt_cells_can_be_traced_back_to_the_packets(interleave: int) -> None:
    """Follow single carriers back through every interleaver of STD-B31 chapter 3 with scalar index arithmetic."""
    layers = (isdbt.IsdbtLayer(1, "qpsk", "2/3", 4), isdbt.IsdbtLayer(2, "16qam", "1/2", interleave), isdbt.IsdbtLayer(10, "64qam", "7/8", 0))
    src = isdbt.IsdbtSource(isdbt.IsdbtConfig("1/8", layers), seed=11)
    frame, history, tested = 1, 4, 24  # symbols looked at
    grid = src.cells(frame)
    adjust, bit_delay = {0: 0, 1: 109, 2: 14, 4: 28}, {2: (0, 120), 4: (0, 40, 80, 120), 6: (0, 24, 48, 72, 96, 120)}
    ascending = (11, 9, 7, 5, 3, 1, 0, 2, 4, 6, 8, 10, 12)

    coded = []
    prbs = _dispersal_bits(2**15 - 1)
    for number, layer in enumerate(layers):
        per = layer.packets_per_frame
        stream = []
        for f in range(frame - history, frame + 1):
            rs = cc.rs_encode(src.ts_packets(number, f), 16)
            body = np.concatenate([rs[:, 1:], rs[:, :1]], axis=1).reshape(-1)  # the frame begins behind a sync byte
            mask = np.packbits(np.resize(prbs, per * 204 * 8))
            mask[203::204] = 0
            stream.append(body ^ mask)
        # delay adjustment of N - 11 packets, then the interleaver
        delayed = np.concatenate([np.zeros((per - 11) * 204, dtype=np.uint8), *stream])[: (history + 1) * per * 204]
        num, den = map(int, layer.code_rate.split("/"))
        bits_per_symbol = 384 * layer.segments * layer.bits_per_cell * num // den
        longest = adjust[layer.interleave] + 95 * layer.interleave + 3
        first = (history * 204 - longest) * bits_per_symbol // 8 // (204 * num) * 204 * num  # whole puncturing periods
        last = (history * 204 + tested) * bits_per_symbol // 8 + num
        serial = _punctured(_bits(_queues(delayed, 12, 17)[first:last]), layer.code_rate)
        coded.append((serial, first * 8 * den // num))

    rng = np.random.default_rng(0)
    for _ in range(1500):
        symbol, position = int(rng.integers(tested)), int(rng.integers(13))
        segment = ascending[position]
        base = position * 432
        special = {int(c) for c in np.concatenate([isdbt._TMCC[:, position], isdbt._AC1[:, position]])}
        free = [c for c in range(432) if c not in special and (base + c) % 12 != 3 * (symbol % 4)]
        assert len(free) == 384
        i = int(rng.integers(384))
        carrier = base + free[isdbt._RANDOMISE[i]]  # carrier randomising: symbol i is moved to carrier table[i]
        i = (i + segment) % 384  # carrier rotation by the segment number
        combined = i if segment == 0 else 384 + 12 * i + segment - 1  # inter-segment interleaving without the one-seg part
        source_segment, i = divmod(combined, 384)
        number = 0 if source_segment == 0 else 1 if source_segment <= 2 else 2
        layer, v = layers[number], layers[number].bits_per_cell
        inside = source_segment - (0, 1, 3)[number]
        when = (history * 204 + symbol) - adjust[layer.interleave] - layer.interleave * (5 * i % 96)
        cell = when * 384 * layer.segments + inside * 384 + i
        total = 2 * 384 * layer.segments  # bit interleaver plus its delay adjustment
        serial, skipped = coded[number]
        word = "".join(str(serial[(cell - total + 120 - bit_delay[v][b]) * v + b - skipped]) for b in range(v))
        assert grid[symbol, carrier] == pytest.approx(_qam(word), abs=1e-6)


def test_hd_radio_symbols_match_a_bit_serial_encoder() -> None:
    """Interleaver and scrambler formulas in the form used by an open-source HD Radio receiver, applied to the radiated signal."""
    src = hd_radio.HdRadioSource(hd_radio.HdRadioConfig(analog=False), seed=5)
    frame = 1
    x = np.conj(src.frame(frame)).reshape(512, 2160).astype(complex)  # undo the spectral inversion
    ramp = np.sin(np.pi * np.arange(112) / 224)
    x[:, :112] = x[:, :112] * ramp + x[:, 2048:] * np.cos(np.pi * np.arange(112) / 224)  # matched pulse: sin^2 + cos^2 = 1
    spec = np.fft.fft(x[:, :2048], axis=1)

    partitions = [*range(-545, -356, 19), *range(357, 529, 19)]  # first data subcarrier of each of the 20 partitions
    soft = np.stack([spec[:, k + j] for k in partitions for j in range(18)], axis=1)
    assert np.allclose(np.abs(soft), np.abs(soft[0, 0]), rtol=1e-3)
    matrix = np.stack([soft.real, soft.imag], axis=-1).reshape(-1) > 0
    v = (10, 2, 18, 6, 14, 8, 16, 0, 12, 4, 11, 3, 19, 7, 15, 9, 17, 1, 13, 5)

    def expected(bits: np.ndarray) -> list[int]:
        reg, scrambled = 0x3FF, []
        for bit in bits.tolist():
            new = ((reg >> 9) ^ reg) & 1
            reg = (reg | new << 11) >> 1
            scrambled.append(bit ^ new)
        mother = list(_mother_code(scrambled[-6:] + scrambled, ("1011011", "1111001", "1110101")))[6:]  # tail biting
        return [b for i, word in enumerate(mother) for b in (word if i % 2 == 0 else word[:2])]

    def cell(block: int, partition: int, k: int) -> bool:
        return matrix[(block * 32 + k * 11 % 32) * 720 + partition * 36 + (k * 11 + k // 288) % 36]

    p1, pids = src.payload(frame)
    got = [cell((i // 20 + v[i % 20] * 7) % 16, v[i % 20], i // 320) for i in range(365440)]
    assert got == expected(p1)
    for block in range(16):
        got = [cell(block, v[i % 20], i // 20 % 10 + 1142) for i in range(200)]
        assert got == expected(pids[block])

    # Reference subcarriers after differential encoding: sync 0110010 becomes 0100011, then the subcarrier identification
    # (30 - index) mod 4 counted from either outer edge.
    for i in range(11):
        rsid = (30 - i) % 4
        for k in (-546 + 19 * i, 546 - 19 * i):
            chips = (spec[:32, k].real > 0).astype(int).tolist()
            assert chips[:7] == [0, 1, 0, 0, 0, 1, 1]
            assert chips[8:12] == [1, 0, rsid >> 1, (rsid >> 1) ^ (rsid & 1)]
            assert (chips[13:15], chips[20:23], chips[31]) == ([0, 0], [0, 1, 0], 0)


def test_atsc3_bootstrap_matches_the_defining_sum() -> None:
    """Zadoff-Chu root 137 times a mirrored PN sequence (x^16 + x^15 + x^14 + x + 1), advanced in time by the accumulated shifts."""
    words, seed = (0x2C, 0x81, 0x0F), 0x00E8  # minor version 3
    boot = atsc3.atsc3_bootstrap(words, minor_version=3, bsr_coefficient=2).reshape(4, 3456)
    reg, pn = seed, []
    for _ in range(4 * 749):
        pn.append(reg & 1)
        reg = (reg | ((reg ^ reg >> 1 ^ reg >> 14 ^ reg >> 15) & 1) << 16) >> 1
    shift = 0
    for n in range(4):
        if n:
            gray = 0
            for bit in f"{words[n - 1]:08b}":  # each shift bit is the parity of the signalling bits so far
                gray = gray << 1 | (gray & 1) ^ int(bit)
            shift += gray * 8 + 4
        k = np.array([*range(-749, 0), *range(1, 750)])
        value = [np.exp(-1j * np.pi * 137 * (q + 749) * (q + 750) / 1499) * (1 - 2 * pn[(n + 1) * 749 - abs(q)]) for q in k.tolist()]
        begin = 520 if n == 0 else 1024  # start of part A [6.144 MHz samples]
        for sample in (1170, 1999, 2801):
            t = sample * 16 / 18 - begin
            want = np.sum(value * np.exp(2j * np.pi * k * (t + shift) / 2048)) / 1498**0.5 * (-1 if n == 3 else 1)
            assert boot[n, sample] == pytest.approx(want, abs=1e-6)


def test_drm_fac_matches_a_bit_serial_encoder() -> None:
    cfg = drm.DrmConfig("B", 3)
    bits = drm._fac_bits(cfg, 1).tolist()
    reg, scrambled = [1] * 9, []
    for bit in bits:  # 1 + X^5 + X^9
        reg = [reg[4] ^ reg[8], *reg[:-1]]
        scrambled.append(bit ^ reg[0])
    mother = list(_mother_code([*scrambled, *[0] * 6], ("1011011", "1111001")))
    sent = [b for i, (b0, b1) in enumerate(mother) for b in ((b0, b1) if i % 3 != 1 else (b0,))]  # rate 3/5
    assert len(sent) == 130
    order = [0]  # 7.3.3: s = 2^ceil(log2 130) = 256, q = s/4 - 1, t0 = 21
    while len(order) < 130:
        value = order[-1]
        while True:
            value = (21 * value + 63) % 256
            if value < 130:
                break
        order.append(value)
    assert sorted(order) == list(range(130))
    word = [sent[i] for i in order]
    want = [_qam(f"{word[i]}{word[i + 1]}") for i in range(0, 130, 2)]
    cells = drm.DrmSource(cfg).cells(0)[15:30]
    first = (  # table 56, symbols 2 to 13 of a frame
        "13 25 43 55 67|15 27 45 57 69|17 29 47 59 71|19 31 49 61 73|9 21 33 51 63 75|11 23 35 53 65 77|13 25 37 55 67 79|"
        "15 27 39 57 69 81|17 29 41 59 71 83|19 31 43 61 73|21 33 45 63 75|23 35 47 65 77"
    )
    got = [cells[2 + s, int(k) + 103] for s, row in enumerate(first.split("|")) for k in row.split()]
    assert np.allclose(got, want)
