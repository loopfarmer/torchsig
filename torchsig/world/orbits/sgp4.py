# ruff: noqa: PLR2004 - the published theory consists of literal constants
"""SGP4/SDP4 analytic propagation kernel (Numba), scalar per satellite and time, batched over both.

Equations and names follow Vallado, Crawford, Hujsak and Kelso, "Revisiting Spacetrack Report #3" (AIAA 2006-6753) with
the "improved" operation mode and WGS-72 constants. Every evaluation restarts the deep-space resonance integrator at the
element epoch, so results do not depend on the order or chunking of calls. Output is TEME kilometres and km/s.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

__all__ = ["ERRORS", "RECORD", "WGS72_RE_KM", "init_records", "propagate"]

WGS72_RE_KM = 6378.135
_MU = 398600.8
_XKE = 60.0 / math.sqrt(WGS72_RE_KM**3 / _MU)
_VKMPERSEC = WGS72_RE_KM * _XKE / 60.0
_J2, _J3, _J4 = 0.001082616, -0.00000253881, -0.00000165597
_J3OJ2 = _J3 / _J2
_X2O3 = 2.0 / 3.0
_TWOPI = 2.0 * math.pi
_RPTIM = 4.37526908801129966e-3  # Earth rotation [rad/min] used by the resonance terms
_ZNS, _ZES, _ZNL, _ZEL = 1.19459e-5, 0.01675, 1.5835218e-4, 0.05490  # solar / lunar mean motion [rad/min], eccentricity
_STEP_MIN = 720.0

ERRORS = {
    1: "mean eccentricity outside [0, 1) or mean motion not positive",
    3: "perturbed eccentricity outside [0, 1]",
    4: "semi-latus rectum negative",
    6: "satellite has decayed",
}

_FIELDS = """
    # inputs: rad, rad/min, 1/Earth radii, UTC days since 1949-12-31
    no_kozai ecco inclo nodeo argpo mo bstar epoch
    # near-Earth constants
    no isimp deep con41 x1mth2 x7thm1 eta cc1 cc4 cc5 d2 d3 d4 delmo sinmao mdot argpdot nodedot omgcof xmcof nodecf
    t2cof t3cof t4cof t5cof xlcof aycof
    # deep-space periodics (solar 2/3, lunar) and secular rates
    zmos zmol se2 se3 si2 si3 sl2 sl3 sl4 sgh2 sgh3 sgh4 sh2 sh3
    ee2 e3 xi2 xi3 xl2 xl3 xl4 xgh2 xgh3 xgh4 xh2 xh3 dedt didt dmdt domdt dnodt
    # resonance
    gsto irez xfact xlamo del1 del2 del3 d2201 d2211 d3210 d3222 d4410 d4422 d5220 d5232 d5421 d5433
"""
RECORD = np.dtype([(name, np.float64) for line in _FIELDS.splitlines() if "#" not in line for name in line.split()])


@nb.njit(cache=True)
def _gstime(jdut1):
    t = (jdut1 - 2451545.0) / 36525.0
    s = -6.2e-6 * t**3 + 0.093104 * t * t + (876600.0 * 3600.0 + 8640184.812866) * t + 67310.54841
    return math.radians(s / 240.0) % _TWOPI


@nb.njit(cache=True)
def _init_near(s):
    """Un-Kozai the mean motion and set the near-Earth secular and drag coefficients."""
    ss = 78.0 / WGS72_RE_KM + 1.0
    qzms24 = ((120.0 - 78.0) / WGS72_RE_KM) ** 4
    e, eccsq = s.ecco, s.ecco**2
    omeosq = 1.0 - eccsq
    rteosq = math.sqrt(omeosq)
    cosio, sinio = math.cos(s.inclo), math.sin(s.inclo)
    cosio2 = cosio * cosio
    ak = (_XKE / s.no_kozai) ** _X2O3
    d1 = 0.75 * _J2 * (3.0 * cosio2 - 1.0) / (rteosq * omeosq)
    delta = d1 / (ak * ak)
    adel = ak * (1.0 - delta * delta - delta * (1.0 / 3.0 + 134.0 * delta * delta / 81.0))
    s.no = s.no_kozai / (1.0 + d1 / (adel * adel))
    ao = (_XKE / s.no) ** _X2O3
    po = ao * omeosq
    con42 = 1.0 - 5.0 * cosio2
    s.con41 = -con42 - 2.0 * cosio2
    rp = ao * (1.0 - e)
    s.isimp = 1.0 if rp < 220.0 / WGS72_RE_KM + 1.0 else 0.0
    sfour = ss
    perige = (rp - 1.0) * WGS72_RE_KM
    if perige < 156.0:
        sfour = perige - 78.0 if perige >= 98.0 else 20.0
        qzms24 = ((120.0 - sfour) / WGS72_RE_KM) ** 4
        sfour = sfour / WGS72_RE_KM + 1.0
    pinvsq = 1.0 / (po * po)
    tsi = 1.0 / (ao - sfour)
    s.eta = ao * e * tsi
    etasq = s.eta**2
    eeta = e * s.eta
    psisq = abs(1.0 - etasq)
    coef = qzms24 * tsi**4
    coef1 = coef / psisq**3.5
    cc2 = coef1 * s.no * (ao * (1.0 + 1.5 * etasq + eeta * (4.0 + etasq)) + 0.375 * _J2 * tsi / psisq * s.con41 * (8.0 + 3.0 * etasq * (8.0 + etasq)))
    s.cc1 = s.bstar * cc2
    cc3 = -2.0 * coef * tsi * _J3OJ2 * s.no * sinio / e if e > 1.0e-4 else 0.0
    s.x1mth2 = 1.0 - cosio2
    s.cc4 = (
        2.0 * s.no * coef1 * ao * omeosq
        * (
            s.eta * (2.0 + 0.5 * etasq) + e * (0.5 + 2.0 * etasq)
            - _J2 * tsi / (ao * psisq)
            * (-3.0 * s.con41 * (1.0 - 2.0 * eeta + etasq * (1.5 - 0.5 * eeta)) + 0.75 * s.x1mth2 * (2.0 * etasq - eeta * (1.0 + etasq)) * math.cos(2.0 * s.argpo))
        )
    )  # fmt: skip
    s.cc5 = 2.0 * coef1 * ao * omeosq * (1.0 + 2.75 * (etasq + eeta) + eeta * etasq)
    cosio4 = cosio2 * cosio2
    temp1 = 1.5 * _J2 * pinvsq * s.no
    temp2 = 0.5 * temp1 * _J2 * pinvsq
    temp3 = -0.46875 * _J4 * pinvsq * pinvsq * s.no
    s.mdot = s.no + 0.5 * temp1 * rteosq * s.con41 + 0.0625 * temp2 * rteosq * (13.0 - 78.0 * cosio2 + 137.0 * cosio4)
    s.argpdot = -0.5 * temp1 * con42 + 0.0625 * temp2 * (7.0 - 114.0 * cosio2 + 395.0 * cosio4) + temp3 * (3.0 - 36.0 * cosio2 + 49.0 * cosio4)
    xhdot1 = -temp1 * cosio
    s.nodedot = xhdot1 + (0.5 * temp2 * (4.0 - 19.0 * cosio2) + 2.0 * temp3 * (3.0 - 7.0 * cosio2)) * cosio
    s.omgcof = s.bstar * cc3 * math.cos(s.argpo)
    s.xmcof = -_X2O3 * coef * s.bstar / eeta if e > 1.0e-4 else 0.0
    s.nodecf = 3.5 * omeosq * xhdot1 * s.cc1
    s.t2cof = 1.5 * s.cc1
    s.xlcof = -0.25 * _J3OJ2 * sinio * (3.0 + 5.0 * cosio) / max(1.0 + cosio, 1.5e-12)
    s.aycof = -0.5 * _J3OJ2 * sinio
    s.delmo = (1.0 + s.eta * math.cos(s.mo)) ** 3
    s.sinmao = math.sin(s.mo)
    s.x7thm1 = 7.0 * cosio2 - 1.0
    s.deep = 1.0 if _TWOPI / s.no >= 225.0 else 0.0
    if s.deep:
        s.isimp = 1.0
    if not s.isimp:
        cc1sq = s.cc1**2
        s.d2 = 4.0 * ao * tsi * cc1sq
        temp = s.d2 * tsi * s.cc1 / 3.0
        s.d3 = (17.0 * ao + sfour) * temp
        s.d4 = 0.5 * temp * ao * tsi * (221.0 * ao + 31.0 * sfour) * s.cc1
        s.t3cof = s.d2 + 2.0 * cc1sq
        s.t4cof = 0.25 * (3.0 * s.d3 + s.cc1 * (12.0 * s.d2 + 10.0 * cc1sq))
        s.t5cof = 0.2 * (3.0 * s.d4 + 12.0 * s.cc1 * s.d3 + 6.0 * s.d2**2 + 15.0 * cc1sq * (2.0 * s.d2 + cc1sq))


@nb.njit(cache=True)
def _third_body(s, zcosg, zsing, zcosi, zsini, zcosh, zsinh, cc):
    """Third-body geometry (DSCOM loop body) for one perturber: ``(s1..s7, z1..z3, z11..z33)``."""
    em, emsq = s.ecco, s.ecco**2
    betasq = 1.0 - emsq
    rtemsq = math.sqrt(betasq)
    cosim, sinim = math.cos(s.inclo), math.sin(s.inclo)
    cosomm, sinomm = math.cos(s.argpo), math.sin(s.argpo)
    a1 = zcosg * zcosh + zsing * zcosi * zsinh
    a3 = -zsing * zcosh + zcosg * zcosi * zsinh
    a7 = -zcosg * zsinh + zsing * zcosi * zcosh
    a8 = zsing * zsini
    a9 = zsing * zsinh + zcosg * zcosi * zcosh
    a10 = zcosg * zsini
    a2 = cosim * a7 + sinim * a8
    a4 = cosim * a9 + sinim * a10
    a5 = -sinim * a7 + cosim * a8
    a6 = -sinim * a9 + cosim * a10
    x1 = a1 * cosomm + a2 * sinomm
    x2 = a3 * cosomm + a4 * sinomm
    x3 = -a1 * sinomm + a2 * cosomm
    x4 = -a3 * sinomm + a4 * cosomm
    x5, x6, x7, x8 = a5 * sinomm, a6 * sinomm, a5 * cosomm, a6 * cosomm
    z31 = 12.0 * x1 * x1 - 3.0 * x3 * x3
    z32 = 24.0 * x1 * x2 - 6.0 * x3 * x4
    z33 = 12.0 * x2 * x2 - 3.0 * x4 * x4
    z1 = 2.0 * (3.0 * (a1 * a1 + a2 * a2) + z31 * emsq) + betasq * z31
    z2 = 2.0 * (6.0 * (a1 * a3 + a2 * a4) + z32 * emsq) + betasq * z32
    z3 = 2.0 * (3.0 * (a3 * a3 + a4 * a4) + z33 * emsq) + betasq * z33
    z11 = -6.0 * a1 * a5 + emsq * (-24.0 * x1 * x7 - 6.0 * x3 * x5)
    z12 = -6.0 * (a1 * a6 + a3 * a5) + emsq * (-24.0 * (x2 * x7 + x1 * x8) - 6.0 * (x3 * x6 + x4 * x5))
    z13 = -6.0 * a3 * a6 + emsq * (-24.0 * x2 * x8 - 6.0 * x4 * x6)
    z21 = 6.0 * a2 * a5 + emsq * (24.0 * x1 * x5 - 6.0 * x3 * x7)
    z22 = 6.0 * (a4 * a5 + a2 * a6) + emsq * (24.0 * (x2 * x5 + x1 * x6) - 6.0 * (x4 * x7 + x3 * x8))
    z23 = 6.0 * a4 * a6 + emsq * (24.0 * x2 * x6 - 6.0 * x4 * x8)
    s3 = cc / s.no
    s2 = -0.5 * s3 / rtemsq
    s4 = s3 * rtemsq
    s1 = -15.0 * em * s4
    return s1, s2, s3, s4, x1 * x3 + x2 * x4, x2 * x3 + x1 * x4, x2 * x4 - x1 * x3, z1, z2, z3, z11, z12, z13, z21, z22, z23, z31, z32, z33


@nb.njit(cache=True)
def _secular(s, c, zn):
    """Secular rates ``(e, i, M, omega, node)`` caused by one perturber of mean motion ``zn``."""
    s1, s2, s3, s4, s5, _s6, _s7, z1, _z2, z3, z11, _z12, z13, z21, _z22, z23, z31, _z32, z33 = c
    sinim, cosim = math.sin(s.inclo), math.cos(s.inclo)
    node = 0.0
    if 5.2359877e-2 <= s.inclo <= math.pi - 5.2359877e-2:
        node = -zn * s2 * (z21 + z23) / sinim
    return s1 * zn * s5, s2 * zn * (z11 + z13), -zn * s3 * (z1 + z3 - 14.0 - 6.0 * s.ecco**2), s4 * zn * (z31 + z33 - 6.0) - cosim * node, node


@nb.njit(cache=True)
def _init_deep(s):
    """Lunar-solar periodics, secular rates and 12 h / 24 h resonance coefficients (DSCOM + DSINIT)."""
    s.gsto = _gstime(s.epoch + 2433281.5)
    snodm, cnodm = math.sin(s.nodeo), math.cos(s.nodeo)
    day = s.epoch + 18261.5
    xnodce = (4.5236020 - 9.2422029e-4 * day) % _TWOPI
    stem, ctem = math.sin(xnodce), math.cos(xnodce)
    zcosil = 0.91375164 - 0.03568096 * ctem
    zsinil = math.sqrt(1.0 - zcosil * zcosil)
    zsinhl = 0.089683511 * stem / zsinil
    zcoshl = math.sqrt(1.0 - zsinhl * zsinhl)
    gam = 5.8351514 + 0.0019443680 * day
    zx = gam + math.atan2(0.39785416 * stem / zsinil, zcoshl * ctem + 0.91744867 * zsinhl * stem) - xnodce
    s.zmol = (4.7199672 + 0.22997150 * day - gam) % _TWOPI
    s.zmos = (6.2565837 + 0.017201977 * day) % _TWOPI
    sun = _third_body(s, 0.1945905, -0.98088458, 0.91744867, 0.39785416, cnodm, snodm, 2.9864797e-6)
    moon = _third_body(s, math.cos(zx), math.sin(zx), zcosil, zsinil, zcoshl * cnodm + zsinhl * snodm, snodm * zcoshl - cnodm * zsinhl, 4.7968065e-7)
    emsq = s.ecco**2
    s1, s2, s3, s4, _s5, s6, s7, z1, z2, z3, z11, z12, z13, z21, z22, z23, z31, z32, z33 = sun
    s.se2, s.se3 = 2.0 * s1 * s6, 2.0 * s1 * s7
    s.si2, s.si3 = 2.0 * s2 * z12, 2.0 * s2 * (z13 - z11)
    s.sl2, s.sl3, s.sl4 = -2.0 * s3 * z2, -2.0 * s3 * (z3 - z1), -2.0 * s3 * (-21.0 - 9.0 * emsq) * _ZES
    s.sgh2, s.sgh3, s.sgh4 = 2.0 * s4 * z32, 2.0 * s4 * (z33 - z31), -18.0 * s4 * _ZES
    s.sh2, s.sh3 = -2.0 * s2 * z22, -2.0 * s2 * (z23 - z21)
    s1, s2, s3, s4, _s5, s6, s7, z1, z2, z3, z11, z12, z13, z21, z22, z23, z31, z32, z33 = moon
    s.ee2, s.e3 = 2.0 * s1 * s6, 2.0 * s1 * s7
    s.xi2, s.xi3 = 2.0 * s2 * z12, 2.0 * s2 * (z13 - z11)
    s.xl2, s.xl3, s.xl4 = -2.0 * s3 * z2, -2.0 * s3 * (z3 - z1), -2.0 * s3 * (-21.0 - 9.0 * emsq) * _ZEL
    s.xgh2, s.xgh3, s.xgh4 = 2.0 * s4 * z32, 2.0 * s4 * (z33 - z31), -18.0 * s4 * _ZEL
    s.xh2, s.xh3 = -2.0 * s2 * z22, -2.0 * s2 * (z23 - z21)
    a, b = _secular(s, sun, _ZNS), _secular(s, moon, _ZNL)
    s.dedt, s.didt, s.dmdt, s.domdt, s.dnodt = a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4]
    _init_resonance(s)


@nb.njit(cache=True)
def _init_resonance(s):
    em, nm = s.ecco, s.no
    emsq = em * em
    s.irez = 0.0
    if 0.0034906585 < nm < 0.0052359877:
        s.irez = 1.0
    elif 8.26e-3 <= nm <= 9.24e-3 and em >= 0.5:
        s.irez = 2.0
    if s.irez == 0.0:
        return
    aonv = (nm / _XKE) ** _X2O3
    cosim, sinim = math.cos(s.inclo), math.sin(s.inclo)
    cosisq, sini2 = cosim * cosim, sinim * sinim
    if s.irez == 2.0:
        eoc = em * emsq
        g201 = -0.306 - (em - 0.64) * 0.440
        if em <= 0.65:
            g211 = 3.616 - 13.2470 * em + 16.2900 * emsq
            g310 = -19.302 + 117.3900 * em - 228.4190 * emsq + 156.5910 * eoc
            g322 = -18.9068 + 109.7927 * em - 214.6334 * emsq + 146.5816 * eoc
            g410 = -41.122 + 242.6940 * em - 471.0940 * emsq + 313.9530 * eoc
            g422 = -146.407 + 841.8800 * em - 1629.014 * emsq + 1083.4350 * eoc
            g520 = -532.114 + 3017.977 * em - 5740.032 * emsq + 3708.2760 * eoc
        else:
            g211 = -72.099 + 331.819 * em - 508.738 * emsq + 266.724 * eoc
            g310 = -346.844 + 1582.851 * em - 2415.925 * emsq + 1246.113 * eoc
            g322 = -342.585 + 1554.908 * em - 2366.899 * emsq + 1215.972 * eoc
            g410 = -1052.797 + 4758.686 * em - 7193.992 * emsq + 3651.957 * eoc
            g422 = -3581.690 + 16178.110 * em - 24462.770 * emsq + 12422.520 * eoc
            g520 = -5149.66 + 29936.92 * em - 54087.36 * emsq + 31324.56 * eoc if em > 0.715 else 1464.74 - 4664.75 * em + 3763.64 * emsq
        if em < 0.7:
            g533 = -919.22770 + 4988.6100 * em - 9064.7700 * emsq + 5542.21 * eoc
            g521 = -822.71072 + 4568.6173 * em - 8491.4146 * emsq + 5337.524 * eoc
            g532 = -853.66600 + 4690.2500 * em - 8624.7700 * emsq + 5341.4 * eoc
        else:
            g533 = -37995.780 + 161616.52 * em - 229838.20 * emsq + 109377.94 * eoc
            g521 = -51752.104 + 218913.95 * em - 309468.16 * emsq + 146349.42 * eoc
            g532 = -40023.880 + 170470.89 * em - 242699.48 * emsq + 115605.82 * eoc
        f220 = 0.75 * (1.0 + 2.0 * cosim + cosisq)
        f221 = 1.5 * sini2
        f321 = 1.875 * sinim * (1.0 - 2.0 * cosim - 3.0 * cosisq)
        f322 = -1.875 * sinim * (1.0 + 2.0 * cosim - 3.0 * cosisq)
        f441 = 35.0 * sini2 * f220
        f442 = 39.3750 * sini2 * sini2
        f522 = 9.84375 * sinim * (sini2 * (1.0 - 2.0 * cosim - 5.0 * cosisq) + 0.33333333 * (-2.0 + 4.0 * cosim + 6.0 * cosisq))
        f523 = sinim * (4.92187512 * sini2 * (-2.0 - 4.0 * cosim + 10.0 * cosisq) + 6.56250012 * (1.0 + 2.0 * cosim - 3.0 * cosisq))
        f542 = 29.53125 * sinim * (2.0 - 8.0 * cosim + cosisq * (-12.0 + 8.0 * cosim + 10.0 * cosisq))
        f543 = 29.53125 * sinim * (-2.0 - 8.0 * cosim + cosisq * (12.0 + 8.0 * cosim - 10.0 * cosisq))
        q = 3.0 * nm * nm * aonv * aonv
        s.d2201, s.d2211 = q * 1.7891679e-6 * f220 * g201, q * 1.7891679e-6 * f221 * g211
        q *= aonv
        s.d3210, s.d3222 = q * 3.7393792e-7 * f321 * g310, q * 3.7393792e-7 * f322 * g322
        q *= aonv
        s.d4410, s.d4422 = 2.0 * q * 7.3636953e-9 * f441 * g410, 2.0 * q * 7.3636953e-9 * f442 * g422
        q *= aonv
        s.d5220, s.d5232 = q * 1.1428639e-7 * f522 * g520, q * 1.1428639e-7 * f523 * g532
        s.d5421, s.d5433 = 2.0 * q * 2.1765803e-9 * f542 * g521, 2.0 * q * 2.1765803e-9 * f543 * g533
        s.xlamo = (s.mo + 2.0 * s.nodeo - 2.0 * s.gsto) % _TWOPI
        s.xfact = s.mdot + s.dmdt + 2.0 * (s.nodedot + s.dnodt - _RPTIM) - s.no
    else:
        g200 = 1.0 + emsq * (-2.5 + 0.8125 * emsq)
        g310 = 1.0 + 2.0 * emsq
        g300 = 1.0 + emsq * (-6.0 + 6.60937 * emsq)
        f220 = 0.75 * (1.0 + cosim) ** 2
        f311 = 0.9375 * sini2 * (1.0 + 3.0 * cosim) - 0.75 * (1.0 + cosim)
        f330 = 1.875 * (1.0 + cosim) ** 3
        q = 3.0 * nm * nm * aonv * aonv
        s.del2 = 2.0 * q * f220 * g200 * 1.7891679e-6
        s.del3 = 3.0 * q * f330 * g300 * 2.2123015e-7 * aonv
        s.del1 = q * f311 * g310 * 2.1460748e-6 * aonv
        s.xlamo = (s.mo + s.nodeo + s.argpo - s.gsto) % _TWOPI
        s.xfact = s.mdot + s.argpdot + s.nodedot - _RPTIM + s.dmdt + s.domdt + s.dnodt - s.no


@nb.njit(cache=True)
def _resonance_rates(s, atime, xli, xni):
    """Resonance derivatives ``(xndt, xldot, xnddt)``."""
    xldot = xni + s.xfact
    if s.irez == 1.0:
        a1, a2, a3 = xli - 0.13130908, 2.0 * (xli - 2.8843198), 3.0 * (xli - 0.37448087)
        xndt = s.del1 * math.sin(a1) + s.del2 * math.sin(a2) + s.del3 * math.sin(a3)
        xnddt = s.del1 * math.cos(a1) + 2.0 * s.del2 * math.cos(a2) + 3.0 * s.del3 * math.cos(a3)
        return xndt, xldot, xnddt * xldot
    w = s.argpo + s.argpdot * atime
    g22, g32, g44, g52, g54 = 5.7686396, 0.95240898, 1.8014998, 1.0508330, 4.4108898
    one = (
        (s.d2201, 2.0 * w + xli - g22), (s.d2211, xli - g22), (s.d3210, w + xli - g32), (s.d3222, -w + xli - g32),
        (s.d5220, w + xli - g52), (s.d5232, -w + xli - g52),
    )  # fmt: skip
    two = ((s.d4410, 2.0 * w + 2.0 * xli - g44), (s.d4422, 2.0 * xli - g44), (s.d5421, w + 2.0 * xli - g54), (s.d5433, -w + 2.0 * xli - g54))
    xndt = xnddt = 0.0
    for d, a in one:
        xndt += d * math.sin(a)
        xnddt += d * math.cos(a)
    for d, a in two:
        xndt += d * math.sin(a)
        xnddt += 2.0 * d * math.cos(a)
    return xndt, xldot, xnddt * xldot


@nb.njit(cache=True)
def _deep_secular(s, t, em, inclm, argpm, nodem, mm):
    """Lunar-solar secular effects and the numerically integrated resonance (DSPACE)."""
    em += s.dedt * t
    inclm += s.didt * t
    argpm += s.domdt * t
    nodem += s.dnodt * t
    mm += s.dmdt * t
    nm = s.no
    if s.irez:
        theta = (s.gsto + t * _RPTIM) % _TWOPI
        atime, xli, xni = 0.0, s.xlamo, s.no
        delt = _STEP_MIN if t > 0.0 else -_STEP_MIN
        xndt, xldot, xnddt = _resonance_rates(s, atime, xli, xni)
        while abs(t - atime) >= _STEP_MIN:
            xli += xldot * delt + xndt * 0.5 * delt * delt
            xni += xndt * delt + xnddt * 0.5 * delt * delt
            atime += delt
            xndt, xldot, xnddt = _resonance_rates(s, atime, xli, xni)
        ft = t - atime
        nm = xni + xndt * ft + xnddt * ft * ft * 0.5
        xl = xli + xldot * ft + xndt * ft * ft * 0.5
        mm = xl - nodem - argpm + theta if s.irez == 1.0 else xl - 2.0 * nodem + 2.0 * theta
    return em, inclm, argpm, nodem, mm, nm


@nb.njit(cache=True)
def _deep_periodic(s, t, ep, xincp, nodep, argpp, mp):
    """Lunar-solar long-period periodics with the Lyddane form at low inclination (DPPER)."""
    zm = s.zmos + _ZNS * t
    zf = zm + 2.0 * _ZES * math.sin(zm)
    sz = math.sin(zf)
    f2, f3 = 0.5 * sz * sz - 0.25, -0.5 * sz * math.cos(zf)
    pe = s.se2 * f2 + s.se3 * f3
    pinc = s.si2 * f2 + s.si3 * f3
    pl = s.sl2 * f2 + s.sl3 * f3 + s.sl4 * sz
    pgh = s.sgh2 * f2 + s.sgh3 * f3 + s.sgh4 * sz
    ph = s.sh2 * f2 + s.sh3 * f3
    zm = s.zmol + _ZNL * t
    zf = zm + 2.0 * _ZEL * math.sin(zm)
    sz = math.sin(zf)
    f2, f3 = 0.5 * sz * sz - 0.25, -0.5 * sz * math.cos(zf)
    pe += s.ee2 * f2 + s.e3 * f3
    pinc += s.xi2 * f2 + s.xi3 * f3
    pl += s.xl2 * f2 + s.xl3 * f3 + s.xl4 * sz
    pgh += s.xgh2 * f2 + s.xgh3 * f3 + s.xgh4 * sz
    ph += s.xh2 * f2 + s.xh3 * f3
    xincp += pinc
    ep += pe
    sinip, cosip = math.sin(xincp), math.cos(xincp)
    if xincp >= 0.2:
        ph /= sinip
        return ep, xincp, nodep + ph, argpp + pgh - cosip * ph, mp + pl
    sinop, cosop = math.sin(nodep), math.cos(nodep)
    alfdp = sinip * sinop + ph * cosop + pinc * cosip * sinop
    betdp = sinip * cosop - ph * sinop + pinc * cosip * cosop
    nodep = np.fmod(nodep, _TWOPI)
    xls = mp + argpp + cosip * nodep + pl + pgh - pinc * nodep * sinip
    xnoh = nodep
    nodep = math.atan2(alfdp, betdp)
    if abs(xnoh - nodep) > math.pi:
        nodep += _TWOPI if nodep < xnoh else -_TWOPI
    mp += pl
    return ep, xincp, nodep, xls - mp - cosip * nodep, mp


@nb.njit(cache=True)
def _sgp4(s, t, r, v):
    """Propagate one record to ``t`` minutes from epoch; writes TEME km, km/s and returns the error code."""
    xmdf = s.mo + s.mdot * t
    argpdf = s.argpo + s.argpdot * t
    t2 = t * t
    argpm, mm = argpdf, xmdf
    nodem = s.nodeo + s.nodedot * t + s.nodecf * t2
    tempa = 1.0 - s.cc1 * t
    tempe = s.bstar * s.cc4 * t
    templ = s.t2cof * t2
    if not s.isimp:
        temp = s.omgcof * t + s.xmcof * ((1.0 + s.eta * math.cos(xmdf)) ** 3 - s.delmo)
        mm = xmdf + temp
        argpm = argpdf - temp
        t3 = t2 * t
        t4 = t3 * t
        tempa = tempa - s.d2 * t2 - s.d3 * t3 - s.d4 * t4
        tempe += s.bstar * s.cc5 * (math.sin(mm) - s.sinmao)
        templ += s.t3cof * t3 + t4 * (s.t4cof + t * s.t5cof)
    nm, em, inclm = s.no, s.ecco, s.inclo
    if s.deep:
        em, inclm, argpm, nodem, mm, nm = _deep_secular(s, t, em, inclm, argpm, nodem, mm)
    if nm <= 0.0:
        return 1
    am = (_XKE / nm) ** _X2O3 * tempa * tempa
    nm = _XKE / am**1.5
    em -= tempe
    if em >= 1.0 or em < -0.001:
        return 1
    em = max(em, 1.0e-6)
    mm += s.no * templ
    xlm = mm + argpm + nodem
    nodep = np.fmod(nodem, _TWOPI)
    argpp = argpm % _TWOPI
    mp = (xlm % _TWOPI - argpp - nodep) % _TWOPI
    ep, xincp = em, inclm
    aycof, xlcof, con41, x1mth2, x7thm1 = s.aycof, s.xlcof, s.con41, s.x1mth2, s.x7thm1
    if s.deep:
        ep, xincp, nodep, argpp, mp = _deep_periodic(s, t, ep, xincp, nodep, argpp, mp)
        if xincp < 0.0:
            xincp = -xincp
            nodep += math.pi
            argpp -= math.pi
        if ep < 0.0 or ep > 1.0:
            return 3
        sinip, cosip = math.sin(xincp), math.cos(xincp)
        aycof = -0.5 * _J3OJ2 * sinip
        xlcof = -0.25 * _J3OJ2 * sinip * (3.0 + 5.0 * cosip) / max(1.0 + cosip, 1.5e-12)
        cosisq = cosip * cosip
        con41, x1mth2, x7thm1 = 3.0 * cosisq - 1.0, 1.0 - cosisq, 7.0 * cosisq - 1.0
    sinip, cosip = math.sin(xincp), math.cos(xincp)
    axnl = ep * math.cos(argpp)
    temp = 1.0 / (am * (1.0 - ep * ep))
    aynl = ep * math.sin(argpp) + temp * aycof
    u = (mp + argpp + temp * xlcof * axnl) % _TWOPI
    eo1, tem5 = u, 9999.9
    for _ in range(10):
        if abs(tem5) < 1.0e-12:
            break
        sineo1, coseo1 = math.sin(eo1), math.cos(eo1)
        tem5 = (u - aynl * coseo1 + axnl * sineo1 - eo1) / (1.0 - coseo1 * axnl - sineo1 * aynl)
        tem5 = min(max(tem5, -0.95), 0.95)
        eo1 += tem5
    sineo1, coseo1 = math.sin(eo1), math.cos(eo1)
    ecose = axnl * coseo1 + aynl * sineo1
    esine = axnl * sineo1 - aynl * coseo1
    el2 = axnl * axnl + aynl * aynl
    pl = am * (1.0 - el2)
    if pl < 0.0:
        return 4
    rl = am * (1.0 - ecose)
    betal = math.sqrt(1.0 - el2)
    temp = esine / (1.0 + betal)
    sinu = am / rl * (sineo1 - aynl - axnl * temp)
    cosu = am / rl * (coseo1 - axnl + aynl * temp)
    sin2u, cos2u = 2.0 * cosu * sinu, 1.0 - 2.0 * sinu * sinu
    temp1 = 0.5 * _J2 / pl
    temp2 = temp1 / pl
    mrt = rl * (1.0 - 1.5 * temp2 * betal * con41) + 0.5 * temp1 * x1mth2 * cos2u
    su = math.atan2(sinu, cosu) - 0.25 * temp2 * x7thm1 * sin2u
    xnode = nodep + 1.5 * temp2 * cosip * sin2u
    xinc = xincp + 1.5 * temp2 * cosip * sinip * cos2u
    mvt = math.sqrt(am) * esine / rl - nm * temp1 * x1mth2 * sin2u / _XKE
    rvdot = math.sqrt(pl) / rl + nm * temp1 * (x1mth2 * cos2u + 1.5 * con41) / _XKE
    sinsu, cossu, snod, cnod = math.sin(su), math.cos(su), math.sin(xnode), math.cos(xnode)
    sini, cosi = math.sin(xinc), math.cos(xinc)
    xmx, xmy = -snod * cosi, cnod * cosi
    ux, uy, uz = xmx * sinsu + cnod * cossu, xmy * sinsu + snod * cossu, sini * sinsu
    vx, vy, vz = xmx * cossu - cnod * sinsu, xmy * cossu - snod * sinsu, sini * cossu
    r[0], r[1], r[2] = mrt * ux * WGS72_RE_KM, mrt * uy * WGS72_RE_KM, mrt * uz * WGS72_RE_KM
    v[0], v[1], v[2] = (mvt * ux + rvdot * vx) * _VKMPERSEC, (mvt * uy + rvdot * vy) * _VKMPERSEC, (mvt * uz + rvdot * vz) * _VKMPERSEC
    return 6 if mrt < 1.0 else 0


@nb.njit(cache=True)
def init_records(recs):
    """Fill every derived field of a :data:`RECORD` array whose eight input fields are set."""
    for i in range(recs.shape[0]):
        s = recs[i]
        _init_near(s)
        if s.deep:
            _init_deep(s)


@nb.njit(cache=True)
def propagate(recs, tsince_min):
    """TEME ``(position (S, N, 3) km, velocity (S, N, 3) km/s, error (S, N))`` at ``tsince_min`` ``(S, N)``."""
    n_sat, n_t = tsince_min.shape
    r, v, err = np.empty((n_sat, n_t, 3)), np.empty((n_sat, n_t, 3)), np.zeros((n_sat, n_t), dtype=np.int64)
    for i in range(n_sat):
        s = recs[i]
        for j in range(n_t):
            err[i, j] = _sgp4(s, tsince_min[i, j], r[i, j], v[i, j])
            if err[i, j]:
                r[i, j] = np.nan
                v[i, j] = np.nan
    return r, v, err
