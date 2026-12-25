"""Orbit-ready GNSS signal sources: any satellite, any signal, evaluated at arbitrary transmit time.

Every source implements ``torchsig.world.contracts.WaveformSource``. Sample ``k`` is what the satellite radiates when
ITS OWN clock reads ``gps_seconds + k / sample_rate_hz``; code phase, secondary codes and navigation symbols are computed
from that reading with integer arithmetic, so a source needs no per-scene storage and is exact after days. Satellite clock
error enters only through the scene's transmitter :class:`~torchsig.world.clocks.ClockModel`
(see :func:`broadcast_clock_model`), exactly as in orbit: a receiver that applies the broadcast correction gets GPS time.

Samples are the signal averaged over one sample interval centred on ``k / rate``. Chip edges therefore keep sub-sample
timing at any (even incommensurate) sample rate, without the common half-sample bias of point sampling. The full signal
has unit power; the averaged samples hold slightly less (0.83 at two samples per chip) because the outer spectrum is lost.
What folds back at two samples per chip makes a tracked C/A code delay wander by 1 to 3 m over seconds; a source at five
samples per chip and a receiver at 2.5 Msample/s or more bring that to centimetres.

Sources of the codes
--------------------
* GPS C/A, L2C: IS-GPS-200N tables 3-Ia, 3-IIa. L5: IS-GPS-705J table 3-Ia. L1C: IS-GPS-800J tables 3.2-2, 3.2-3.
* Galileo E1/E5: OS SIS ICD issue 2.0 (E1-B/C memory codes from its electronic annex C).
* BeiDou B1I: BDS-SIS-ICD-B1I-3.0. B2a: BDS-SIS-ICD-B2a-1.0. GLONASS L1OF: ICD L1, L2 edition 5.1.
* SBAS: G2 delays of IS-GPS-200N table 6-I (PRN 120-158); L5 code advances of IS-GPS-705J table 6-II.

Data channels whose message coding is not implemented (GPS CNAV-2 on L1C-D, BeiDou B-CNAV2 on B2a-D) carry
reproducible pseudo-random symbols instead; :attr:`GNSSSignalSpec.message` says which.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache, lru_cache
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numba import njit

from torchsig.protocols.gnss.gps_l1ca import compute_sv_ecef_and_clock, generate_ca_bits
from torchsig.protocols.gnss.nav_messages import CNAVMessage, D1Message, FNAVMessage, GNAVMessage, INAVMessage, LNAVMessage, glonass_minus_gps_s
from torchsig.protocols.gnss.sbas import SBASL1Message, SBASL5Message
from torchsig.sessions.clock import derive_seed
from torchsig.world.clocks import ClockModel

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "GNSS_SIGNALS",
    "GNSSComponent",
    "GNSSSignalSource",
    "GNSSSignalSpec",
    "NavMessage",
    "PseudoRandomSymbols",
    "acquire_gnss",
    "beidou_b1i_code",
    "beidou_b2a_code",
    "beidou_b2a_pilot_secondary",
    "broadcast_clock_model",
    "galileo_e1_code",
    "galileo_e5_code",
    "galileo_e5_secondary",
    "glonass_l1of_carrier_hz",
    "glonass_st_code",
    "gnss_carrier_hz",
    "gnss_signal_source",
    "gps_l1c_code",
    "gps_l1c_overlay",
    "gps_l2c_code",
    "gps_l5_code",
    "sbas_l1_code",
    "track_gnss",
]

_CHIP = 1_023_000
_NH10 = "0000110101"  # IS-GPS-705 section 3.2.1.1
_NH20 = "00000100110101001110"  # IS-GPS-705 section 3.2.1.2; also the BeiDou D1 secondary code
_E1C_CS25 = "0011100000001010110110010"  # 380AD90
_E5AI_CS20 = "10000100001011101001"  # 842E9
_E5BI_CS4 = "1110"
_B2AD_SECONDARY = "00010"
_GLONASS_L1_HZ = 1_602_000_000.0
_GLONASS_L1_STEP_HZ = 562_500.0

_L2CM_INIT_OCT = (
    "742417664 756014035 002747144 066265724 601403471 703232733 124510070 617316361 047541621 733031046 713512145 024437606 021264003 230655351 001314400 "
    "222021506 540264026 205521705 064022144 120161274 044023533 724744327 045743577 741201660 700274134 010247261 713433445 737324162 311627434 710452007 "
    "722462133 050172213"
)
_L2CL_INIT_OCT = (
    "624145772 506610362 220360016 710406104 001143345 053023326 652521276 206124777 015563374 561522076 023163525 117776450 606516355 003037343 046515565 "
    "671511621 605402220 002576207 525163451 266527765 006760703 501474556 743747443 615534726 763621420 720727474 700521043 222567263 132765304 746332245 "
    "102300466 255231716"
)
_L5I_XB_ADVANCE = (
    "266 365 804 1138 1509 1559 1756 2084 2170 2303 2527 2687 2930 3471 3940 4132 4332 4924 5343 5443 5641 5816 5898 5918 5955 6243 6345 6477 6518 6875 "
    "7168 7187"
)
_L5Q_XB_ADVANCE = (
    "1701 323 5292 2020 5429 7136 1041 5947 4315 148 535 1939 5206 5910 3595 5135 6082 6990 3546 1523 4548 4484 1893 3961 7106 5299 4660 276 4389 3783 1591 "
    "1601"
)
_L1CP_WEIL_IDX = (
    "5111 5109 5108 5106 5103 5101 5100 5098 5095 5094 5093 5091 5090 5081 5080 5069 5068 5054 5044 5027 5026 5014 5004 4980 4915 4909 4893 4885 4832 4824 "
    "4591 3706"
)
_L1CP_INS_IDX = (
    "412 161 1 303 207 4971 4496 5 4557 485 253 4676 1 66 4485 282 193 5211 729 4848 982 5955 9805 670 464 29 429 394 616 9457 4429 4771"
)
_L1CD_WEIL_IDX = (
    "5097 5110 5079 4403 4121 5043 5042 5104 4940 5035 4372 5064 5084 5048 4950 5019 5076 3736 4993 5060 5061 5096 4983 4783 4991 4815 4443 4769 4879 4894 "
    "4985 5056"
)
_L1CD_INS_IDX = (
    "181 359 72 1110 1480 5034 4622 1 4547 826 6284 4195 368 1 4796 523 151 713 9850 5734 34 6142 190 644 467 5384 801 594 4450 9437 4307 5906"
)
_L1CO_POLY_OCT = (
    "5111 5421 5501 5403 6417 6141 6351 6501 6205 6235 7751 6623 6733 7627 5667 5051 7665 6325 4365 4745 7633 6747 4475 4225 7063 4423 6651 4161 7237 4473 "
    "5477 6163"
)
_L1CO_INIT_OCT = (
    "3266 2040 1527 3307 3756 3026 0562 0420 3415 0337 0265 1230 2204 1440 2412 3516 2761 3750 2701 1206 1544 1774 0546 2213 3707 2051 3650 1777 3203 1762 "
    "2100 0571"
)
_E5AI_X2_OCT = (
    "30305 14234 27213 20577 23312 33463 15614 12537 01527 30236 27344 07272 36377 17046 06434 15405 24252 11631 24776 00630 11560 17272 27445 31702 13012 "
    "14401 34727 22627 30623 27256 01520 14211 31465 22164 33516 02737"
)
_E5AQ_X2_OCT = (
    "25652 05142 24723 31751 27366 24660 33655 27450 07626 01705 12717 32122 16075 16644 37556 02477 02265 06430 25046 12735 04262 11230 00037 06137 04312 "
    "20606 11162 22252 30533 24614 07767 32705 05052 27553 03711 02041"
)
_E5BI_X2_OCT = (
    "07220 26047 00252 17166 14161 02540 01537 26023 01725 20637 02364 27731 30640 34174 06464 07676 32231 10353 00755 26077 11644 11537 35115 20452 34645 "
    "25664 21403 32253 02337 30777 27122 22377 36175 33075 33151 13134"
)
_E5BQ_X2_OCT = (
    "03331 06143 25322 23371 00413 36235 17750 04745 13005 37140 30155 20237 03461 31662 27146 05547 02456 30013 00322 10761 26767 36004 30713 07662 21610 "
    "20134 11262 10706 34143 11051 25460 17665 32354 21230 20146 11362"
)
_CS100_HEX_E5A = (
    "83F6F69D8F6E15411FB8C9B1C 66558BD3CE0C7792E83350525 59A025A9C1AF0651B779A8381 D3A32640782F7B18E4DF754B7 B91FCAD7760C218FA59348A93 "
    "BAC77E933A779140F094FBF98 537785DE280927C6B58BA6776 EFCAB4B65F38531ECA22257E2 79F8CAE838475EA5584BEFC9B CA5170FEA3A810EC606B66494 "
    "1FC32410652A2C49BD845E567 FE0A9A7AFDAC44E42CB95D261 B03062DC2B71995D5AD8B7DBE F6C398993F598E2DF4235D3D5 1BB2FB8B5BF24395C2EF3C5A1 "
    "2F920687D238CC7046EF6AFC9 34163886FC4ED7F2A92EFDBB8 66A872CE47833FB2DFD5625AD 99D5A70162C920A4BB9DE1CA8 81D71BD6E069A7ACCBEDC66CA "
    "A654524074A9E6780DB9D3EC6 C3396A101BEDAF623CFC5BB37 C3D4AB211DF36F2111F2141CD 3DFF25EAE761739265AF145C1 994909E0757D70CDE389102B5 "
    "B938535522D119F40C25FDAEC C71AB549C0491537026B390B7 0CDB8C9E7B53F55F5B0A0597B 61C5FA252F1AF81144766494F 626027778FD3C6BB4BAA7A59D "
    "E745412FF53DEBD03F1C9A633 3592AC083F3175FA724639098 52284D941C3DCAF2721DDB1FD 73B3D8F0AD55DF4FE814ED890 94BF16C83BD7462F6498E0282 "
    "A8C3DE1AC668089B0B45B3579"
)
_CS100_HEX_E5B = (
    "CFF914EE3C6126A49FD5E5C94 FC317C9A9BF8C6038B5CADAB3 A2EAD74B6F9866E414393F239 72F2B1180FA6B802CB84DF997 13E3AE93BC52391D09E84A982 "
    "77C04202B91B22C6D3469768E FEBC592DD7C69AB103D0BB29C 0B494077E7C66FB6C51942A77 DD0E321837A3D52169B7B577C 43DEA90EA6C483E7990C3223F "
    "0366AB33F0167B6FA979DAE18 99CCBBFAB1242CBE31E1BD52D A3466923CEFDF451EC0FCED22 1A5271F22A6F9A8D76E79B7F0 3204A6BB91B49D1A2D3857960 "
    "32F83ADD43B599CBFB8628E5B 3871FB0D89DB77553EB613CC1 6A3CBDFF2D64D17E02773C645 2BCD09889A1D7FC219F2EDE3B 3E49467F4D4280B9942CD6F8C "
    "658E336DCFD9809F86D54A501 ED4284F345170CF77268C8584 29ECCE910D832CAF15E3DF5D1 456CCF7FE9353D50E87A708FA FB757CC9E18CBC02BF1B84B9A "
    "5686229A8D98224BC426BC7FC 700A2D325EA14C4B7B7AA8338 1210A330B4D3B507D854CBA3F 438EE410BD2F7DBCDD85565BA 4B9764CC455AE1F61F7DA432B "
    "BF1F45FDDA3594ACF3C4CC806 DA425440FE8F6E2C11B8EC1A4 EE2C8057A7C16999AFA33FED1 2C8BD7D8395C61DFA96243491 391E4BB6BC43E98150CDDCADA "
    "399F72A9EADB42C90C3ECF7F0"
)
_B1I_TAPS = (
    "1-3 1-4 1-5 1-6 1-8 1-9 1-10 1-11 2-7 3-4 3-5 3-6 3-8 3-9 3-10 3-11 4-5 4-6 4-8 4-9 4-10 4-11 5-6 5-8 5-9 5-10 5-11 6-8 6-9 6-10 6-11 8-9 8-10 8-11 "
    "9-10 9-11 10-11 1-2-7 1-3-4 1-3-6 1-3-8 1-3-10 1-3-11 1-4-5 1-4-9 1-5-6 1-5-8 1-5-10 1-5-11 1-6-9 1-8-9 1-9-10 1-9-11 2-3-7 2-5-7 2-7-9 3-4-5 3-4-9 "
    "3-5-6 3-5-8 3-5-10 3-5-11 3-6-9"
)
_B2AD_G2_INIT_OCT = (
    "10045 10064 10255 10517 10525 10656 10756 10773 11451 11732 12065 12104 12125 12133 12134 12243 12367 12401 12476 12653 12661 13123 13142 13230 13266 "
    "13362 13377 13422 13474 13641 13710 13724 13753 13763 14121 14224 14267 14421 14431 14653 14661 14722 15125 15164 15313 15527 16064 16203 16213 16243 "
    "16250 16473 16627 17110 17224 17231 17332 17370 17377 17665 02002 15765 01722"
)
_B2AP_G2_INIT_OCT = (
    "10045 10064 10255 10517 10525 10656 10756 10773 11451 11732 12065 12104 12125 12133 12134 12243 12367 12401 12476 12653 12661 13123 13142 13230 13266 "
    "13362 13377 13422 13474 13641 13710 13724 13753 13763 14121 14224 14267 14421 14431 14653 14661 14722 15125 15164 15313 15527 16064 16203 16213 16243 "
    "16250 16473 16627 17110 17224 17231 17332 17370 17377 17665 12206 02770 01525"
)
_B2AS_W = (
    "123 55 40 139 31 175 350 450 478 8 73 97 213 407 476 4 15 47 163 280 322 353 375 510 332 7 13 16 18 25 50 81 118 127 132 134 164 177 208 249 276 349 "
    "439 477 498 88 155 330 3 21 84 111 128 153 197 199 214 256 265 291 324 326 340"
)
_B2AS_P = (
    "138 570 351 77 885 247 413 180 3 26 17 172 30 1008 646 158 170 99 53 179 925 114 10 584 60 3 684 263 545 22 546 190 303 234 38 822 57 668 697 93 18 66 "
    "318 133 98 70 132 26 354 58 41 182 944 205 23 1 792 641 83 7 111 96 92"
)
_SBAS_G2_DELAY = (
    "145 175 52 21 237 235 886 657 634 762 355 1012 176 603 130 359 595 68 386 797 456 499 883 307 127 211 121 118 163 628 853 484 289 811 202 1021 463 568 "
    "904"
)
_E1B_B85 = (
    "_16#+1#?szoxM-l>9Pt9S<ytrOUIK{Inw7?5c^T&lnFWt8Qpou3|g4wWqPG}33qqsYs^Mb%yRPibli4s2d<;gwO8*#|5xUvj(}5G&XQMVku$N6fc?GuIK@&-f3e;Nm_kS?kl$GMBO%!!ABlPDv01WboSv1cZBs>T4fk9tLl)8EFp?ICC{!gn"
    "AEpeV$xhAzJ}QiqGePIs<)}tWI@AZ?u0~uwJ<+~ksKeC{gB3PF9(QZtDquqVN++*nKMed$O#wd<QxJHKXv*r-?99b81&8ZABB4c}$maacoZf_*QU&J>ZD!FWflX<R(C)wL<t)ZrT!il5Aai*D4i=p;geFmH#nHnbE*Pd>2d-{2{nsS1FqpHX"
    "L}-JF@4L0`t5}CZy9hgHokII2|96p|t0CS4iP@QSnE7X}1+NcGeiw8W;fzgQX@~7KkZB6hC)jfFN{>kcp(81CDwk;ZFDYB@IT(2<K024x6g8*tKG*x=b@2kIG6LK^=}Pp+66w$e(Sm6{mNJt*ZntxY4Dm;~BIiXp<XA6x<Ci0}$PPm7&P)iX"
    "&>|ta=FxXFfqh$391T1g=Od9HKmTg10_lJ1Y2$XUM`7kg9Ht-JFOi32F8tOy397b$cMKJi?%hxHDLenx-7GU_=vx$~RLC^8X_O(Lmbg}?DfNNTG*9nYcs2fDLq;XgckJ-lU%nAl>I5;Do?8D@O7)SWGX1Xkim~n3N2fnJ@mj9u>7ZPlg2kT0"
    "CGSk~WVo&JsOY*ylT^z~L0rWP@;R-%F|(=2dk90%JDzQ1YotGhVs@}of^Rw_G|XNu`=5^)TR1Lt?xsIjpld&ZqqWC;7y$j0nD_(bBtu&=5)iwDX$$QOyWwp%J35eMYIAZ9Cjf|2`+cm)C`1vlcXExDC&gfekc6X^rtun<t(~^CJ^*AZ01nYB"
    "{g!xW>ah@oQq51upS(bd&USdif$Wjp00S8kPPNtVQpC#1s@~%I1Y8!*NiBavbUdedB*%u9{J$@se>T|WBXuGG#{9e28oRcKe>`1oXF#h1iA9QQW<&^BveSbkPK7o`{wEY69qOK8mL(_^yKqV%zvWh}M^A~Eluit*yW$#T0JwYo&y#%;vVt91"
    "DT?&1H;)fOy^KL=JB^t<^L&d(k2|%~I?}27B&~aosFnS^1eQUP_qsp#P7XRlTV4JHE-@9#&naR|21V(~7gI_uydPF&<l(WrRv?YM*rI&PWOUWg;tZq*ES3&h&OyDScMbElf%3B$_W0q;7s7>eQ2SsBuGVGYJ12nGk{9<sta^$_1dXu!ii%JN"
    "&D@%MEvO}YneoeDS{NWe<$d9rK1z%dFUuX)SW7)Et~O1851d+_m3uh$B+JvR#gC)y2Mb<Ag?!6_KfDXLJ6#ogY*r*9<(53e-E}-guqIEA6KW3^bk}-RK19_X_{O<Fi*7qy?h{9;PZR9il-zbncIBlDOt7wXS5-Sl?fwJoEYmKi(Iuln;qCl)"
    "=Tk7&=dwM>IP1=SRcH0M$P7Id=RiwN5b(aR#+D|i6t9spL79e6$9@m>NZcxKrl%Y{1!3~Ah0F!$Q7$LB+olVX(G<9OHFs=|nrDz)LY+vzI<c^&Z?C`A*~r+)spXN2|0g{4=w?syxdRlvzuMKSj3S`qTo6vqb?QU@o803DrJ{=DWMYA1(n;6_"
    "U<L810F@XB%!VNN7ibkUHuphhdX6U@*@nlV<pgicbjQxS`JpLoZ1A%Gg}y;8hapR|Xy5c=tz?~ZB%v22BN4`A(>_hFy@L<D>u&qqbCJ}#+In|i(UhH-A7PeN+dLw=!%kY{5+aaX41R#t>L^DZz($8wQydATaqYe!1ajw(7Xkk1ZdYlki98Px"
    "=a6d#L_*+hA?=F|aIYwaki{~h&^tFi9sq^*FM6tFi&mUbgyY@B4$7#Dh;bNT7LkcBpH<@CdE}k{5!5uox;myrbt0$9ox&B$((M5h?PAN?>C+YDis4Nl6u0=`!2C>dp&%o=aFfVqb>BTNLdVYDVQ6+V3*;~pVY%F$|4$w4YGUDKl6&4yfS#6`"
    "tq4>%No%=T1aX)k^va66ptwvlux;1kXu1&NhWdTE{QTPTwy(NIsG^w_J5CW;FS>sy@SyqLL4yjjGc^V*SJ)lHVeS4&895LS$S3n+b9Mkj(ZgGG<7{kAz8x@lN7Y)ueTyM1ExKbWhN~6553l+|2L?pP<pv`eS~r%ej*V_kmQSGMNQzJkkYoG5"
    "u^>tgGse#-d8{j^$ZV@u<LIQ9gJG2BTwFQ1Q1P$BwT^`fUc;Y3kkwOB(Pb&kQnPLJqTFciAS<_6&l$x_4isV4N43ywFP*@gD-}hIF+he6Om9Er^cVg7?cfh_Aui!J=4PH&ns`M=45eiFT(oy62-aOINYn|p3B7v7_u`7E1kRnTI=fn1c8qEm"
    "OInvslRqpMa{pwjCb}(J7FR^$6z{Slio}JAi-K}Ju83tvj;bafHQh~^sla;63xX>D8q?=F%OOnXHyLm5Ezq#kTdYDkHD?RYal-5b%(;m}cwuwH3Fle@yLhLFrRMmk^atg8gad>co*&CPdbkZAWhr+KQo(cL#D3n?Kn-4IUNT<TMak&U=5N{-"
    "v3+6fyEAVhXpBD(ut23>Gqzu;^VDBkBE&_@`QEZ1>Xnu?do(@#G1Z4$!0AC3qc%}TE=O%RlGqV0w##k-QPc^=r4-!SIHz;Pj~KO(?~oU^?eG~Yx9ch0ZXSMfkikBi5Fnjbb@Q-h_p;l!Fn_d9a&6M{Xr=wWb-Hp$b}k;r<XD~Yqf?=6YdowR"
    "n$5VFknJo_M6d71W7|>D0wWAJ;q3`S&2K?=vh~4{8CZ!CtoRywDKZMxdBMM~(WedW8;1jNIIZLn;JcFbvlNZ`5%Ty<rob5zOOhxzP&%oCI+x@_rek>3%P}yg?3)E=4u#N_)#mmC2`pnSQT>n;{(rgfgh>4f@gbT=M9r^)znowLoPmYM=~bW3"
    "FdS_^Mxx~us?<$5iO9=N*F&51a2Xj-CPX$jaQM5>u9CL(^gO$@1E_@~ou)RBJxnG`Kk%Bjem~o%@5Vj{lD5?tH(BL<ifK&S6FW+tFdXjdmw-^Mnw~)bk*z7?iGrRlB)%RyB=l4aN@X+ar!I=sK)S9&pv!{!ar31e*MI5Zm2NKQRXzm@9T2&d"
    "Qr*?Ik1i-#aVRytD%P-wfpt4bGy4Q|4l`uZ%}F7-IXOOlsT+k)q2;LVdH)K7@e%igHAo#sE)E>L43Zrg3PV~Or&Z*)0un_0UOxsf@}cxOz$)e$IX+e-gG&YNeeLD&ug9banL<u=)b4p8km(|M%}-$2k8Y34K9XbGVEVB}s5Pp>>1#XV{|6C}"
    "GTz`)9CHyD=?p1Dvx(hnWyRtgH27~?dfo&FE&UXE>NZl1GzT`Y{?zs$d+GMi$#K={5qKKH+9liWwz&iEi?FN=(&C?#xXWjUN_%uc1Xoz#o}ghE8c^V?d(8L&RZa#(cniTdLvBB}cuW{5R;Q5GlsmOOv<(y1qW8EuTv8Boh&zz`jj_P_RM9e&"
    "JP8$Q37AWQAbI<b(3`+~9b-1f&aRBZ7AIi2gN&x5kI)29-wB>UZCAgaGo?`kKQ!z4x~T~P<}EFl5M}vyg&=bFl2cvYB<_huID1Z85AW;ORZ_wHGFo7Ycn6xA$Yk>K01%@vOtESvubA1t)40(nR1uJ}yY44iZ&SIvQ3x<;h3vbSJ67XQ7_^EK"
    "uB(VAA5VA;{rZF8UNylaWb`!!m&~r4M40uZMNP~y7}GOnV`oV;t;@?^r6`f>Bn&npNFr_KNSVGcb6;eY=}M*=zV<7CJXihDMYkmF8D_TU-`~nxHutdl&f3N;=-~?z-^fcEoa;b)-eb+RAd0)?;AX1wVi<muP%9S!vdo5o%VB48+ADhWlta(;"
    "DD+*|@>yAfXK|2>B^ehSuF|~R{OU$99(|dmuW^|bS90kqt%dVm+huPFneKvssUKGX0+t<O%51e!M6b;1^N|lTHr%i&&C8)=t*0k4cN=ca99ZO^Mv5!_BjLH0+Pb^1TC=3bNhTP3STg``i|>D&(C}I+3!B*oJWM%u=w=M(zky>+@Ut8}-GFLp"
    "3>CapD}$(KiOgqOZ4-Oqd&q6}kL+D0ff?(bmQrB;A6!<h_6mj~&8WmLB+IAuuzGYBk#cu3GZe4W?9mT&zUQ(n$6)WL`8E8RV?h&BcqK>r?$a)5r2AJ^!KXaU|Lx@uOD&sSF4e`Hno`&d(tDVjjj9yIY3F0WkJKYr%?3*?;8JD>$y050;bDHr"
    "1{LpK;xSLGDUf?%wjYL;%Yd;<Isr)Tyn<Yj6$%KVKgY9+S%Rtpp^NtE8#*5@?=}x;Dm1G$%KWWWXh8=*A(;^Oye|jNMd^=s^#pa_p5Nl!o;`Aa89iaEP<Ek6hw0fFJUfHMcRSw727IBsJw;)|sI=n%a;7GmQkP)L8(-<u+bdlX0?vyV>Eh@Q"
    "uk>*U7L7c9v&lfQqgovsmWo=Pz-VpQGj2(YBo82m76AX5Tb?r(ozKt9Sm#`n*e`@UV5bp}4SPTaN{T^t#TAZ*uM6bC)z>{71rai+T)<+4hOgFOP%2SfV^g+tvDD@lP{BTmI@FKh_@5vgD2k6nIA_AT!aQ(p=c3ZU#^4Ef<53nxGVY>Q?7j_8"
    "kIn+3cD)&9ZRt5S_o71lOn!%#kuggII=>xXn*cWLBC3)CjDQSHV!dWSLlJQ5cQF`c2Tf-R@`QS%e7Qx0r<3}E^%Zozd}6;8IByiA*W1x4{pL=sXX`c9;Xm>e*U@9QaMY)IV$dy!!2I+2Uc(0Ke}z+#1^O)I^*tCaSo^#jSI@lC()av|27Pa!"
    "yn{`vk2ebmaldT_jMUSkED^?8jqAGV1Z612?{+9C%!JSbgm7v47<4*-ngB#G=s6^~{qU@KX`7H*%>RPuKidAtWR3PfLj06CvSGJB1wl!Q%GP~wDz-7c&iH5zGtQ4s4C0%W6D5(OP~B*=XEeEeOFo3BWS92>F)u2EaNP20d_0c19oT7{NcB;5"
    "2NGyL1D6Ol6sF3<MSKsZ3$vg$#^Ap4PHP~#Rb{hL!td2<*+pOXa*N=4333SMJ><;{wBi-CWFut~Jl>=kvV>XH4u(s1B~<6Z*UI-jr_>JK_1Gk${u*qgbFg!8lPZc`L>=xtnqb>#;(DDvoPsH|PFq7vZ5XJ^+ie%TMikz@t!E5#6D;ESnaFW%"
    "5SYf2cj)Y_RBreHE>VKwUooRp-w`gC_;Wqd2$Qrh&2cd1p46cJO>8btq<H`yLhH%%Ze9I83*%a3xR*uXf*ZR(xgJm@I-YT?H=fmc?>S5?#g&J$&@+7JKmzWq7pq-ROUh`yu8?8F+pZ~v>*A8RzRA;6AQd8CMD08*Kl=k}QCsspp=l2^IQ=48"
    "P&5#1UrWqGFdpn8Mb|%L1CA<vn~eEdpV$-spmG1+LOu-VH<p!nzPSl@N{wx*o)x6}2xo&9Qo#1<s-v1?@UHJ-q%%is$2bIF?E8y<J1^+O#40}V&A15smq+_g1WP+dr0x94MmoE4#Z#HG_nzhc+9wTTSh9bFW|p1grSj&b^2E;w6TqKFjmdw&"
    "<=q8(iUU=4dufk~dA|ct#2^F{p<ZQ?-f*F{0^y(a6~o^)lUa16c1V@E<H{x`y*an7w}7hm;^`FV1j>>yiKQPnc4VA$$~-0`sL5Rs?@K?F9+z_Kq4aVR#%Az80Z^aznfFfKCm1Vkn6F9Ex~#MsGK!2e*66A=Q`$LVvU>y+mGWsai);HzI9$6C"
    "iBt3N36c)P$XNgbDGk;N$dPxuj7#@Z&T=~JqmsDU<>}-RJ<wwEl&5=csh~%GX?z67ht7DZEO0~#(|tF#vyu{qn9$hN$`Bs2i<0zb@YrtshgqRPV#>8&j75HeIVX^%z1)q`W;sOofXQCKFXc8n21X;9PUX}&Yz{=;Dm@}tFuGx2CkxFH3Y04V"
    "lAzwJsfS%k`uUn9!PW5&yXM~c%H^=gTPg$>!OUG6UvbTkic0}JKLIQX8SY9W5NxZ4V#T7VI+q;_Zb*N?Td!O-T9qKl6orJ(?LOTPIB9Mc9%MI+gB)0Gk$9laD4J*UI_8W5qs<eKpq=r`&>s5V$iHt?2e+FT(42yRM>cgW2%-K7>oxU6>GzlF"
    "Hrq)%sYj}UQ9iL@S~Y80q%eyML4)9M>q$*wfmzbjygacGs|?F7o^!Rg>sE1xVjgnYpC7k{Ws!R*MoM2P-HmUUw(W2*K%`3w&6n{|N#F_SQ$O1aZL;!ME^EJm*Rbl`k3b~|_PA3T(Ld3}S$L?Y4fNns-A7R}(@3r-SQBvU6r<qzZVhnSNk-o6"
    "2Vemd1pURdHp+Av&{&oA;Og$Yh{s7sb35sgpBT<?D2JxR-+UP-n}YjfV32|>sm+{rQ}($rqc@_DdP)J_48U|xB9;(E`0tHNFtC1J-(RUj?a#S{8jy&tf<#ZtZji9)#b>Avj6&>jJ$Mr@H?18dlEWO6((3Q?irG$F4V3vw^m~Y~JHhHsUdhMV"
    "-x=*7i;hJ9-mtbM_A|%Z9D-`8;lVJTTNI$(+j((K{mW7!9O~ETp+Mhw2Jt5qWO%Q>=_0u7^CH%3NWR20DVw`Cv%QcoMtgrQyWcf{uc!O0lQL}#Hlv7x8=2otQhUyPkZ||3YhV1{uycff8s+$EiIYv@J^m~j(HD7rPocY}7g!^-5oX)z(I)YG"
    "H(}z#QmZ*?TAa?LDqfzUzBHG>rMi(J+n4r1S*pj5V%OgPJM_<U_|LusT%9@O9bF)e%u7egC+Psg&5zMQjm6;g5l=7XSQpcL(M2ptXRN9r8T*Z3<>LK{f(;6-*o&0Z1U0~wR*L31O*@y!HM)k1g9tMg#GG~0ZvEI%WxjNz^0LwrmFvz3U7Sis"
    "SpC`0ak+orG`F@oUY3#D+PE~>eOpq>no|QW{(=*jVQ#4=CBoZdJ~xpWhX^`5NvLndV*3(gr&dFy`)-#OE*7lLH8LmuVW?T)l)^Qe#AI1UtrD(WImZuK>U&vwn=^94I;D6NXMv^>W63BMVtv`fzZZxIcp>@q)Ejl6@=>sBy*??c)E;u7)Pp0^"
    "PAb;%94$#_jKELNYYzQ0zHQvpMD@x7{uO}|V;^`dr?AEIV1C#KNn7~nEMBD=k}u+nfoR!;NLlBj?l3sT(bT(36F_V<2$bJOKxj5|o-xo6g1m%Cm6F;Hm{u^(#0LVSZQL*$I^pOL7l!`Z_fq-cbtrrzoEZEid0Wdzo$p!2j5jkAz$zQX@ncou"
    "wGR7Og;sEehbXxMWj@#dlsvAsfT})Y2UXuP^ak_;*RNhkrw}JiIESaI$m(ZAxQX)M%^)-0z_c`}SrSyBs%XW@zY)_{W$0@|beGspUCX=-3|I{5yin|8f~|Dh0>Z*Gx4Q>XeMkjjCdCD-^4%m)Yr3K{6V-54iw0goGIwYPj{UVg#AVt8jyoZ3"
    "nGWeuv*A5F9MxHwk9WM>(z#MAZym+qERim*^>nY+oFyNdB{EPNx%9KLB0Ud@AiY*A4K<1ss|^`#_A`APmd&(!{>Jzn?Mqj4hE1a{%+PC^#XJ%#EMq6;<?rGr-bj=G6}z$}f3B!D>6UixGQV%ZO;1+p85@c?a5qW_XT+Yc0bLwz2e^7Rzug_q"
    "@(!oC4ViqtEraV;F!JtibFkG10LY$CGDDA5K{f`1-x1nwdORL|vZ#0f*(6)=LU_rLsN9^`ZSOhD#?-t3{}a36GWpnMfvAx?=ZDY6oHZ~=BzT7w)h)+N>N%bU-eN&`1V_hBsOd)&O^Yw8mPpps^Guy!u32-ny8(xJZCIR--PdPUaq^4=tPnWR"
    "l2MojgUfL*X-#}v4O<=PY|##^PM}Ivx`+eUf=Ryh7Sn)di2((oG7{$~dHN=Li%$eqs2>;4)8*a8UR_V%4};-`CdPK!@D6IP%p=kX-r%tOY%1j579A4-dfQ!q<>wA~H_((pWmv#O*H}0{-&a-02_YehzINpwxiU%O5u=ah(0YCSB4g&`*xC=0"
    "8V05YxCGvM!~F?<UzYF84^&NJKi2d=xQyz2G#-!~)Ovm-s}vrYkK`PveAdp47;xFEwop6w=(br1ORpj~-^ouk$%ssUM7VJvzso6xmgW<|WopEUmw~BBY3yJ-O*m##H_C;Rs>nLnzRnOZE=xv~BYu|5)2*D<`0N9k9U4Lqabs~nOk6+nb;~+4"
    "Rht|dBcCorERL`<P#dz4Lrdp0iT4(kQ<IpKBF{}%<+St1YV*bDnVw;QQ8c;N#0&db(9r!b`GsfZZDB~(s$};{BE<^ioogP<Yqg*PtMiZY;zMU<xNF_#*<IG)DzN_s=e#1$$&FR2E5z5i95%B5pHf<MLNu7wNHK*8G7rqWrGloynQHb^gd+b9"
    "@L<5ab5^j03KN>ckwZ8Vdw6e4#f<A<WZH-mcA-b#^*m<)y%RBNSahdddzTa6RQt1&y85kudj}A}Nuai<w`!SIzhQ;CIoZQU(Rus1eNXLZ^nJCgjtxK(E~OkwABfU1Q{QD87z`@ZR;$<eQMOwm3Uazg`p`pTGUV=l+*M0`bx0oITs<^X*I?-h"
    "ozi<UP1sBf3{C7zXH6w2OBO*7m7l!{+20AyhgJdLzuU+v%TK)3sSH_X>o4tDdIDg7LSO<CiuALILdaV5M=LzPI~YGC4g{Me7ZY>}F%f?di8f;&(D58!c`{qpXL>9vBq?RC{1knYHHR>&cqEY^oW5WQcJ*K|bv(&=!a$*xWPI7`vE2iJ<(tQl"
    "UiU!5K^ocJasqt~J=Wf^_4C1xZEt(Un{|$UCMh?xS(`Xkd=!4tXq%$XBXex8Rko5?C*rpbN7I2kl*m$;y=zIydtCw{zMe5;w)#DluFq4i7YSww4;iMOb@7P3C04ZP`hCQ#Y&7*km%wZ)mfajhv@T(Fwdi<7X!ri`w!tLD0i3mWvviamg%!;F"
    "A@pq+i`^_DgvN-6np^Bp%(;KA;rCU5S9F-w3De#d8{!tobF!WnjNyIC%wC=%B+y>WgfG6Uf~Q)lAa<YF5i!rUonAFSl5@%sZ~G_qKlzu-P!AR#ZPTc~rE#ACPQiF!6)iH5l@@rRG34{pt2EF2t0`ygosS#2hm`{cy(o1ZD(bLb2O9`iPW+%A"
    "Q-<JAa(na>s3)G2lJB-nn(hFHe0InlyoMetNJ=d=<&vQ>a%`?)ya5Z9M<J*zmW;;pgxR~fn@)#>Z4kLm;~!*%YFISibEbMGdx=XN1|%(Y4;Ay_=un{?vf{B}RRE8XNjkH<ch8&UZ=JFL)=xbgwM^TQL)qs6y)id=z@4CE*{D`@%(XiVTSP{|"
    "A_<9M)$jdkg;R8f)$1m;;g9?Kj&AX6Ez-a)$H0BDT;nhmrZ(aw_e9BKzXnsNnn>}l1c9C>Iy&L?Q;OAe)l<cw-t>D_DOUq~%90sy$8FyCOQ3`8RW>(Zrg#Ptz;%{O2s=+_PM`rV(ccO1L|o@uX^2t@f(C|)*d!i1F`uZ?*lp(LV;%9XwQ>1p"
    "V<X^Va|ia=^=VUTb&ciis_pm>Lp9^C%Fusss@2U1%%SHSgw)x2G5I8{01&`|8FH+uK}(7M_mO^OJF^~~-^V4D25e?5+nc<W6)i@;PK*_((?|)#x!0I+z3{d_qLlL1XJSuo0uaqW$uArOJUxr>iSLEP^>NB_d~vcdD5<dj*9_{D!xsEaY1f+w"
    "kq7dU;4~$&RVwwW82!1ghUyt|wrdi0u#p)<eogz2jyZDK8k2!;y?u>wT(o}rbSXHnw4b7SDH{#y9q_pLcrzgb^jevdXqFfrQU7JenO|4J#Y=z!-v3mv>oGCzePII(Gqq4GNzXZt>`QhP(QnS9=;{)`vk}xLGa3e9Y^9)PaC}Pm(FBhirUqZW"
    "P;Carzztm`4kB`8RTyWcfo}yBU(4Pk)U6R)+L*84ixQ#pE_^E5fFJvKx&?Azood;Lo}e$urHM%?33b~KQ7*H5fmY0)5<<D;Un0yMZqdujY_dgx9Oo$}7D4^@sPl=s{c{nxy=a~SK%Z`mQUdg5G@hhp<vEKf$jcIKmH^n6m!NuS0RD}Yl^Fxt"
    "qd}NC!r9|qpH8d5OppfZSYK33abu%Bet6y}C2M<$c>V#5wJG=ao4;n<PYvwo3gg1fN1b@YNDfWn@N979{=NH7%I(7Ey@?vu$r^klM)9#bGz)QHcrR?lv|pEp&l?GaAT8el>{Tjl#1kd`jWMJ#Y!k(AaaR*hX5rBT%sQv*l^l`@PP9OtZhOR("
    "Lr<-MnVm-1B&DTukXevY0$+WkgO7a{sM^i1plugbM*7_zKY4W~QZV+w8=N1px2qp7-9x2!jy#C_>Tp+FqHUDYNoNjCpYo2zeHDV2cGtXTRMMim0aZ?4@WcApq03Zmiq+*YK?Bf+(Mr8A>XqHak-<Hd!OTBk{TR{~wsC>BGD^Ujm%zkcQ0{|("
    "?Lzk8Lk2lFK6hZp2qcc@*GMqwSwR$smq>^|Bz*;IE2&Bk#Z2t>^~S4B%Y6KdB2PfrhC+1&BR$*g&K3>t-~DOsD|K{joc9)X+(kdo95GtTmN!1rhp<4s>!<%b;0=*qkgjeQmX{xZQWgPJ=$L5}t$U)87>>l6V7@27wHQx*SP3<({}><~=(W{M"
    "(4orD5HGxnt@Dw@%2)@w?)2s4e{@;rM1|yz3_{X;t>%{p6#bXLkCl@B(}&1e{1U;;&%^8W5Y}(Kj6{qjqaw^$hxtlX)Q-wFENKrUgFHI}Dg=EJy`rtgf=VB5sWJ=gCzg(!``*S41RnJ`@pKFY82~@3iOoVJDKTf@Q$(4M)0Xb`80hs!nG3*b"
    "i+0fcZ>$q2MggmFk<Pdi#B4>*dq2RQ-w4|N6Knh3W9H6&OUtorU8ai18WNcOCpI%lqG7`F%8a*}=wM3Ua0x5h)}Tzd1!#9_Q+m;H7?HA3$4)~0u$8ht?{M*F=(L4vxA`tQL&u-=Lvmu>aJu=iY`<R+(XDk^s}GFs8=tKOj)eTfLfP=y`{W>f"
    "K;nTxWd<ZHp}5+zjp&Un0J<Tnf8D}aK+7rcC=vMFXi%o8eR9g5G<K&pN&8AAOA-Xk5@F}n62IrL&<PsV%MZJ^W&2wF`momllpUo=GX8>7ybSgkB)p=^BN`cOd@`d@teRh<h)soY{_fj-DPt~iiHo)?UQPi7_d2Gj#<<O>7KbPW*IvqG`C()b"
    "cd}W@)1EIp&7aS)=C<N#E~7&>sb}Sf^DarbVYw3#8HylH5r<1l>&C!M+gpOww?Wg++ykX*AQ!XJ#QVKK&)sWyuCg55)~}2-pKbX6i<Z2CMy7J1Zbh}wt9_XzaO_2;G`D{sKso*(4NP8qc>W}mA6I~vvKAM8iqzqROD<B_LnUns=uk}Z)wVg}"
    "%}^R|<C}`7+kNViOE_sRLm6GS<?>!76)o`lehp6cKbg&y_L<>jc5o|Y94S~fMF#*8vZ45llzXmxl+=!}dJ`?PjZfmYe(L)%ue3sO3(&4kVFKD|q*PIRZxoG}+xx6@1(%y$bl2BbiVUS}sGlR)GXh}(T*pEA*QC9(R<%UNjET&`!6o&_9vH;x"
    "5F<mbN<{YjX;={E@{ESRQ}oEVs^o3<0BaU`>*{#|X4KFsAe9G7+G9@U3~+ELTrqAR85_l@i-6X1@kG{JhYDr<li0MoDYy^SkDuvZS(Jx^2+GAdM}g$kqxI@4j@UHrThkpNSja>2F1L8Z!cjySJ*s8-wR-GIG)EKZ?fDb)%_$jcLgyQ?f~-3l"
    "V6WTp5h{kF3;Z1@)8N~>zc}deCQ-r%$x&rb=)}&;Y;Tk7Mn!F}{c|AR$k2~3aV+aif<S#?%tx~`_LC66ZsGf0*iVC$Uj@{teD$V{c(qe#fZjAi=mZ1~S)0X!ej*hNlgu7oaUYwAoOs6nh%JDHe)Jl=UlQq&1?I?<><f8r3S?J+G#tGHo{Vnb"
    "tEXA67P;7WkE|d+t@MBuGaY1^xXpCEajWao<v!U4CF2Etq<iIuU=J{jICMH_Zua^ZnoWk}qh7a|{UZl7U%e3ea1v$qL3RT+U(8JBV_76ZfoBn0qjD)sC!##&!hBF>1I4CciYqfjy2T2&{lc9#yuJM3)Qt#^{f?pDNi0+_lfw$PX+|f&8#7Gf"
    "Hj3*@vnGDK5SB#?-@;cJch~QD*5Zi#;5do|7&z=8F(i*))>+2^fMZG>#~EymkrBsRQN<61OzdOczn}gZxj<(%>@kNYZRg4_twM(ac~;3gj)b?s!>Pmf=qo+5UbfQCz5WLX{@r#=gPBzF%#cL3QqZ6sD7|Z)J=t^&t~shwS%3TzC;Hg8j<5VN"
    "zLcgip{jads#=~24WhO$ZN2@)4fgBd*_4(U{+lBLB#mr<9n#joANU|@lfbPa#+eLG?5EVd^K3FkrP9)~m@Ht9YSz8jT#{%my~*See~W*F5;?-9t$BCh9!{L6I#q?9t@p{o@v@3*O2;4|86yB=GatoRXI9Rk_(y?rprn>f0Ku#Ym5>!7C8W?5"
    "lEqEJRbCsTOnSgMIZYXPuA;wtD=Lh+)-H(?Ea~I3CGaDxZh;rhSFKAY9{UUzFTeQuY8RxCwtT0tUxr$W?(=q0rXo2Gg0IvV$FJ0Y&Z3q9xoXp>F=S~X01LnHECEW9Hrb(3pynD;`TQ=x!>IJgK4iV+X`?$#)>FYWTYSEwv#bOWwiH(<vD@|r"
    "YP{*%sIcBxt-?_Z0>WXMR4NmnqwjhHtu$veU6pge2cbTH%|pP|9kuKl3DgPNbw)3oaq!9GY$rm(dC3s)eEeMZ`HIwyXCo>t@|tG1f(cb~SERg=k}W}%+LbfSH39R8uWsVII?#*9)i4zWnTYkdzj!3jX578T9Hofd&knuhsb(_UqAZ}-aK;)P"
    ")^6H}Eds^*C`Xv#B9`c!MUZVVUj4d(Z`f(yhMHyFi=^POJVYMr1upZ@{X=d_#*X}So(%NI;Z>Q{QBD(Ty%S5OIG`?`!Tx5<n#;~mg2;10mb%;_^xAeI+4^!*V#E;=cs8PJv`n*w9aF`bxk_GVh9+g#2`od|w5>nl3yS*8?dc%&K=Z#<QqQlg"
    "1gF>Fsm`H|NpgbJM|k^vP;!GT3wOlDA5G8KtOwkBm}A?DIPt&(%Y`pt8NPrT(JPC`IXeJk4-#B+L`T~%*sw2uf5)Obg!_Q`%n0M}h=w%(w)Gy)>9Pumlpnt<Nij{m)_k|2wY`mEpQ9(QEW1awL7EDTxChe#Qu<Z~klU<D*04j>yq!_#EIS<Z"
    "?P=+k1q@{we?61p9KMm@(^$XA#;qO6PI1xo&{c^-LUo5)_|2lL%wz=C{I{aur%Y%9NGISXA;ApQ`xKwLH#*}j|MGRuIBY$71mpe?w(+L)cq>RFBrhpvE`)r}b_<{d)`coGS?5=3B})*gr;49}627CGrdXKI?Gbs_f)Uw{X;AG3Ii5K~I?aiW"
    "FKmbP`<<Clj`L(G)JL%I3|oDJO3$N+SBu|Z)Uo?o4DNj$VLQ3Go;KW;Hs=adJEp%2Iz)}V_ylQ5LOIm8#Fw3d=nM$&HtJ_q42EW1MSwugF}eVo&BF}KtWYJMM1|#W@sMFWun<;1Ytl?F9QQwJXhf@nP|`cRJriN)J<gP`gK2xX7rHiVm{q4#"
    "@51m0*_xI?C1@^hT=)CGXni6ZS`XMnM|v-Z)i)1BY4>1rsXFg?5+`5O_X{9E!778T<>lC7XiX8F$`5s}D^|ypmWpUrVv)BoSDFx2s80wxFmkuOTFKQQ_D={YwUUQc6TR3R5n?Md5{b!$0k9t7*b~6%eDi2{CJ%tWhzA`di=E&vKajM+E46IA"
    "a}`jv@7`^fp(sA@<{Z}L-!Ux@0aK$b)>{-l#-sAKPAiZ5N9yEj*(z?iti911EprV5dOqH*x>;ozkJX#Jg><%nxoXsfhUKw#B_$j5H%=(VtCehM7#Kg?5tNzW{%J!pGqwhM4y^I?d(*1fct4{LXh9Is6(m_BIF?792&s0sQ{=a`Dl}0NIhGJe"
    "x52ppkd-oghVtquAFLNN?Io7)8PG*2^VssELkbKT+G=p4eYV^KOP~ciSFE|`zz*5HYQYmZ>K2`yROWM=1se1Y=b8{S)+s_^;jjGG8=R#9Y*w<-7cHAAa)adV3I@m&o?0!cCOTatDZ;V*=UhREeb6oiZuoLWMgGSAf5Gn<1u3!Uly^My;^Emi"
    "@9E8gO_4=G7I}YKgmh&${?+j7@K`*B2<it#w3wMx>%{UEzCBS^hrHcg{i~Q1HH!xWjtsbIsKZZ@Z^n0X85ViQ3KgKEnc^hSuoi?lIBW{;k6!n2g{*{nX4y2$4%VYad^<R6r|}hse>Sw95gp{7K$K|nL#c^$^zR<--6$_}0Y1WVbr{=5#&sH4"
    "u09Q4ohz1YL}k2HmAo;saVp{AznK-x4g$(@K<l}nMfq9hef-+mwj_;Mw0pku$93NQVwx`P6(AZRt;$CW8q)|#B>KGCwy`g!ARa0sn&|Po*UUNo#wCa4jD)JeSvAyBVdJmsU;%3S2?E=g-2PZ)6aR4UPCrL?HZ|0BbxIYFtjWZ1k{_@bYu4`G"
    "{J!bP0}+T(_$;iyj0#js1!Cgja)!>O`>%tlTpyR9$2f1F^Pk<n>moYXxK`>ee>(o&8G2#yga3W<{cYk1=N@hlWBWIBww94KB=<;;{4AwTi)B9bytk<InNBe+&gq&lY%0G$--WpPo4rG3tG#<YJwrScaSD~|v(Wt7EjOe?)+&Qx+IXy|fzH51"
    "LeL%Ow#Ly+-A<<oCPGovY(lE^1PMZh+FSpQf%-3uRIze`5LEQe*dmAWo}<&Md5oO(#i<Fo`=&vt+2ar-iw~L;b<RzynCoIFYfkjv#fyh}bI=#Ddi{SNSkuzV)3>iL25FlJxR12!aMDo`kQIxxl8(`HT$DfwfD}&o?FQgrbmH=pCBdpOYDVbh"
    "7qiZhZ2a(AIFM4_5(Jnu9^z^zqt{oe=VJtGjJ$*sP$@44ulanJ2hLSt^}!k9|7;U*l=dZa>ww%7h9{T9F_Bo^)Mfj?Gs@T-`@6MGlxJC;bsL$0sjiFsXBEZjbcLR35ZgALUHCeZWm=k92qKF!vu{=2Rxky)hU+p+>_K4g(TO<e{z21{G{T+}"
    "xD?&Z6Ut;zcSrz|O9)7FTwUOH_HNvlKgc^1lZX+`n1?qMaI9U~g-8*F@fjYd!PBSQW#Q;9BN)*C44U>{p;2AjQ*2s`(62}riGz)$N;$e#&=lb!LSPEVjVP_GKm9fU=$1rSXa-FkD$gR|zfuCzS)DD~u3u7XYih)4)Vd7|rPrGsxRG-*4-U4E"
    "U7e(rstJMk0wgB(g&DO-v729v@MxyW6hg0e$UA+8N!%zK^f>ufZ+dZ>kSc}?p3a)-!AqEhn<yX<rQDF*<`S>()J_hbc4nkuu28~dYrr;Si-K&a!^g!tFqdOBu$RG;ka223{X=>nn7sNcDRuGc<-NOsk^)R16Ky3z{fYaJFO<NKc2Nl@o5bZ2"
    "cyyK{KNa;Yd^^MGifzN1`WP6wQ$F5u{jUNZESr67bmW_apEoNS6CX@dExtQrV_psuG{}A1Z#{E}Ju5@#eDR(@*0coWf#?V3>>8ByCLDi${Y>yf$qE{Nmqt(`tEwHs6^Q*PUU69cn`i7_=gH_mDd}P0Me9;0<Z@wD^zc{uGkdZP+9lBzGN+ka"
    "fd^y=PQBn7@N;tNg8Q%FLqq}m{sqpD<H8I9tn}%)>h#qNbJfHul~QcngA?1zZqBT<SJ`JZWueRpt|R?oVW^ZokGM?E#&%#DOE4;&tlr3(j@*QLQ?tts63DctiG5ap%M_#08{71PY&kgV?)m_Awn<FK6w|=nqV@NK&m*lZB}K@YhI|nfze-P4"
    "pJV2Ln3YvfzoGAUaaoS|Y6!r_G_sLrOSg6v5*zS?jj3&Jd{e*XrHVK&*>W7fzlj5*k&8dv2FkSWXJ32cmMquf#_eP?hVD~5J0zpoO)jF(xIYRsZ}Nv-uzRLQNi9dH2j~5l7ta#Bm$SjX6Jh0;g$p^=4EMfp1qX&Z#JlolAo{@_mlA+Uy_Ut`"
    "oyh+`Vr5-s59Vz#s|ycpPlO=j(&jV8ao7GT@ykv-?v>z@unzqvmZRSDcK2I;{JRtrH`p5GDLL4AR>T_~Lcz?WF?}(sPgC5L0;Ak_P6grZPzcSF9o@N&`e~L5YRyHq2$jV9qP?z*$J>m87ME3v9ttrL@m6z$3H=xhT1qprOkU)f8-x=)>8uEs"
    "B-Smd*@Aj11pE*-Qt}p{iC%cAV1_3M6vAnrM_ljLHIyjW#Ra?Q!KrO0lYk-_6ilYG?X*>rn>nND^Q&~$g<y>1^8x-iAS&PQQk>89YV&QvNmi%L2hO@xs!WOZkvfV?giqM<Qpl(y%b1Aczv`FQ<f{4y5?!SA9hXX7ukZw0&Rd3occ~lMGL|$^"
    "?k01nTBx_wlfCj=%r9iF!xasTK*%+#PhAUtC7tk@y>F@Y%NdJd0gDt!16<8C=jWmmk3)2j0$@<P<IXKi^z`tR%a>G+S23eF%Q*v4oof@IDRO@VdVK(pN>yx#H$_1MVEl)VcW`=fZB&}gYH*>Cp5UsAZsG_A2;mCA^^D#Q{v%fODX{YSr-qtA"
    "LZ%lnh~0IyaPiUX(t_l#y3rGG#k9=x$%Qr2eRIGO9}%cW5%)4g9<Iu^g!1s${ZGUP2T4~+BB=)GOEXZ-<&}NIi2b5F^j`&)8aX|pQ|k7Sln9r#dd_8DmN4*`R_AG0*1vm$4h*;$D&i*dok#<0hI{X)=dHTYd>XV;m&aGyO8>g%cd%A>)(zp="
    "b)@sx>oj4sB({5D0$QvkdTIZ147u9C2gM9&r>xt&;t;yj+%9681D%-X>H~UQG)r8r+}Z<QC}(;>)mjcdZb%Hv61eejVyT1l=25iw%OQWzYvgA~%~Tk`$Qc$!T2EGB6)QeRf!csT)Ff}4#B*l9W<2@YJF-XFBZza%+;7G$9gk+7`=li&5ij%y"
    "B4YRETI$0nhaKNXSc(b_(K<mn^b}YkrICMPONbl%HBUFT)tpvnBlanx9G5dB_ZEA@pS>&+9V&#A2+=*EqKQcBS@+(T<76T}7o!0gyT|lCA?MsMllM?iRjsQ=R2fQl!OXT8n1lf(MOr6Xj|UQS*ugn8kzF^O#sg)2na)6U!SURyV79$ttD&I_"
    "R05@!26=!2?=Y?HFEvg$&I?zN58Bfne`roq(3i9^J+)HmX7<xJ@|BcF4L!iTY|~+b5>Wt6)5SG=z`oDm*$8iZCn}>C#!LXOL&+rDU96Y*?mp5fVp9A^R{Z9Yi?9jQNQ;}Rb#xKCr7NcP8u1t$$GfRQS6M%yy(ZNv)d5UD8W=MCPjp4dySIFg"
    "(;SHK#nf|cN!;JQ?<<1=;}L~<JO78z+2;4)gwsQ-n7TC>sCr+KTfo<A0k3_*&PDOXC=1h_K0TDspeS#P+4__yNoGz6^1cg`#^bn<VHrQIp!$@B_AID>K4{_u7;f<xc0$%s7A{SWeV|G7Vm2*|lvA9l(3<3SjF#<eEUSPe>$Z>_yC#NS9~t@^"
    "89hhr<B+(4BQ<!H0d>e*l7)iRv^nnb^=gcMpptmxcR>XbBdi!CR>b-Q&?UXIKcNgr#}3IG#|h)h52N56&R^y1xdDMNsNP)#gYDLiqVFPlVJAqk_l2Vh0Rc<YdEUk)Y>L=~aQB_y;X^F0M2*)3o?CrQ^T~MjUT}<~b(*W4GMo|m*AfKb=_4ZJ"
    ">Knb;&@|$rI?DPX&q)fU;^Y|_eZH9nXT0)v?P0QHV=rk#lJ8RRqI@{ycqMx5jU_^pi|}zizF>Epm7wm(^D0sTs7cP~&JUSzFIigZgOxGV&$acY7HbCUWH@zFq4~UPxqF+L(VRUl9*&zZT~c0j6G?7B|4`3&)YRhC8y#6GgpacE{n}bN-k?-q"
    "u1-5JRtiwsRjWQ(|Me1tN+$r)*JIdSTtC>)@2u3&BfXMsKJw*Wv9p68B6jNs<-mJH{e5{eHkrQAfJ<kI75)ziEvcq2Y0Cl)q8T#z{rRsmE*n4$YkqiuP>zHRV*8+ef_fvOS6b$d6|6)`9OGT{!}rQb-tv}h^SX)1=?>N6LK<WT^6XKg=_)n|"
    "{Jm<~|DIfU7w4J`3I322_pB)tNG3i*M$5#yrs}`7n?)wJR0jZr^(%%?muVOs#_Ex^c9mn7&Q;9azCrm;UBhPQb;xSl9DsXf(1w<xzT{hw=yPOgqjB(ADcRZmG?)$GjsU&l%?_(-@)lioQJ;@3iAu)@K+-oWH$Z#ZO_V<09KAKn<k%BH%$Ic>"
    "R);ab3EyQ`A1Jr=fd;N;C!T}DpusTS3|nlO5pbDQhGEi>#LDx$VDE9BFMA;m%|n61IRvlYmfSjJSF|f`=#{kA1oilsUqwt&<0~wOPLPspyjajg)PvU2r^0M{#L<vbA9<NQ2eRle{<)j|unOqF2-_QWFF#6w)Do5b+BfqBYY`CC@Xt73pUi#~"
    "!%t^YqWc&1%|FDi4N>HvuYD-n4NYYcRv3~ANB~s$C~{`8%O=U_%F3X=T4~0XFaRadVENi9`RsXvi9to1dx2!C*;RL-#WL(J+chNsobb#5wRnx!L#6XQhv@oOGq*0=&0(rbjSGPxJ+&@=@p|bAH1+HU5v|dlh#bQ(_Ldi%8>D3a=GU-J>^M3>"
    "2EJI5#oZg%8LKxrsR^Tm`pQLKYWZdWtZ(=Uc!vPpD!Dz<C`dP1y^ub@0@T4LhzPf2@EGH_K=0TgrXO4CDM+SM1Rt{>ZCwrEphem?ZbT6*f)CgFmTN4})uw@J_)Wm0?zs8V@Tn45Z;{mt8sph8rhusXbTzhzUee{6xOJGP!U9DpY)NI};LkTJ"
    "ZqXr|ri`{m)8{=>W?HW<JseHw(qvbHnXzX24itic$angi6oH3X%lH3RQwQh^bCWfh*-ou5vA~Kj0Anz}3c>Nfr0#16`SUm$*W%=9=-QkuBG1602(^hM()pCHz$T9VAZ`ktx0|&bqHna26S<*q7vR8;pZshwo3XX7L3b2Gyk`#Uk=J&gn2@Qs"
    "4^qnkXX>wo53edxw@SMglIPC<Xu#8p0rEtw48ZRPG2^}5+PIzbc9%MS)zl_V=qxivas1Ps&2B9CX-PR0^D=gOzD5@Z7HW}XcWo*4?2?i71+OU*RM#<@rIfYvm({)S3%EeU-OEB>LnZBsw|-Z?$}~Z^loVlRacM57iiy%`3QJ$<Sox5>grkT`"
    "VEWx%rGDQ5hF^t(k(EXOxLa;@Ovv_tT8bIk5JVW+!8FLQ+t1b7uUc`u1bTD6+rg5gQ)f%YB$b=DZbZeiLPXSaZqxAd$z_l14W&bV0pTclUfp$*);7&^{1<?;dN>sVV?56;{h+(Fl)=#ae_$>6!h-c)I4I~El0}ZOYjlH9K-j6s^4;-(rWdeT"
    "BSf?}J{wYOmj<{)u+G%dU2`PH{m}C<Gr$BxV~%1;1{_wQ7S6|lFGUisuH`J~`AvmK_a+kRjC~diW%@hJlD+{+HwNrZUm!mV_*_!-7rOYbNe)mGH3eu~<~qf(bKrfAtFqKN#@raR8=Uif0?8`1!t#E|I<~Ui%X+-(FsWO-IqCfjyC@NeBlplW"
    "FCMqFU#7b{P$E4Idlcz)=VgOZypo8tit#jQRrFOKF3LyLBk#sNAZQR*<?ka+1{z*&BTmpCJ@O-<=(OJ5#Zt%IKF?-7P!ar)ezd30bZWWad?_inLVf<80I;Djh=GwNHK#7AnJ4o@>#Z_FYMYL+lS;y#dAoqCKH2roInm@iB^6|4LuJ}S`-%^`"
    "C-O3lf<#&#s_kdFCl(Zbg^*;dGHOEHc!1u5`gkh;`Nf~T&IpG__|Ds+h`fv}OGSr*%$w#qh8Bxw8|j(}@*#VBvZuU=WgHvMiVKM`YQN_zB61>guU83l*zN8>-9X(#f>GoF{E}?OmV=W)T~gH{rMooLCoOBowL=hMvr!VtaGVB!%dw8`1v;%_"
    "vN;@{omd58R2oG-**4COh~K6fh{`+eX3zhC7lq8|W9^(apiM2vbSi<$RT6tdF-o-NhwYLZNP){XI{Q4%ez$bvAYDa~lb+Ypz{Loo7luL~NoJlB4*}C%MteZ`UnErVKUp6;g9$f68(fNPAnJ#SajwZh{h7|GFYW;4+#+O{eY{kj|2|44uMDkp"
    "A;cwZ5PCj|2=;VPmJUuq{eCWl_f)#b9FJceZ)FYZK5qYDS%YRnAf7mY*S)6!hLQ-_<h+dr6b57z+dq@m>KJ)YC|^~(dK&_6q`%6vXB!7_NGR3I`Ew5ZndXj>@&1-%-={K{^47hSm)-=JET8jp3%2||q6IrYMcjY2hq@WF#<%By>R%<aTel|{"
    "O-$3Y0sa{VHVg2vU9mf2buWVKVj^m*$UGb-H*bSxyM&$FWtEEAX|h&S-tmML7@06LuSe>><I1X&ZyDl>AYVM)waUgx+iH+VI?H3CPNZ!)bqMaY+LY<YgX;uQ&^F?X!vobT8?zt(SSAJYK-5W4iCOI*;{OZMFW-0hXbo#tN7bHwY5+R$#;H(}"
    "@ZLkwB`&7k0P={u&OX`BCq2tgJE!Q;b5pqNqE7>${y4F$qh_?hUq9VV@Zcv;zWtyCE3yNm_F{h7;-5fMd9w1|!1J&w45tc|ne)zqxOM~jqer&|EVa=+o#;#vPV>0-BpCZ2J~vC5aVKVf*1V$P`P;xw%AJsm(|ls^j_Pkjv;DzIMp~!?ePyP|"
    "xwx~{>7)gC<?1@&Ae*F~UMj{F#hNW~tQG~ijya{~YKaF_$I-xk2HtpMC5O7&_xh^}Qku7s30<(K2)2>w*dHwFj|Z?+l~RkJ)o*vC$RM4$a{8^=c^jplN5F3+A5g$ypTJLqRx_Ro^D!|Gq}<Eu4qd`|T&A<F&=*SNvkJgMgCMNx|7iC<(H+6O"
    "p8_|%$6tR)zEO^|FkJGxiHkCq7W|&iewnopvoM$lb6?P>dlhpWBRQD)?C(b6%BJS+$k1DqI=vSHdVtn8<uwD3u0+-fuEjuVH!WgEk&^m^*hEqcXLQV1pY9f;rBsxa*=VY|tNu;7Pg>x`PGCK4rNaehX`p0@1vBc7q2<xdK@7;<OC5d>UwCpd"
    "Lz<+sksMvelI*y1=nz^OrW|5><$i#iXk!OH9vQ8Rn0@Jeh^QC)L#?}aQR8hN4tsF3b)9ag@-+<*uQ<ao;wJ;LwGcdzjvY0q=oI8zu7TX3QxC&ZT-HETf<?kvbB=VL8Cw8gfuW2=M_-U&mJ|rRQtBLPpEM1T39>kh!&tkb(_6NyXDXZ)^RJeR"
    "<Y7Ceu{{x6iEHN^{=}rOz`tE9v9;V8Kwm)S58pN(Y{O#B!i#md!wW`@JG*!D{9=ZmyJK2Edg^0B4Dq-MOE?p<BnyM=>6w6z6O`I0f!;0VEQb!kW37#WNnO4ybAz{z8LUuh?Vmf*C<=G-*~L}>zoJ;@XJI)JMbuw(B|L5vy5V7Yh))j=?}1RH"
    "MZOzar2gC?n9MnLIz6;=!OTKq&Mno4M19(8(4>~=-(ZED{M!D~?!~d^erWVb?C~k87dcy_lalLU4fIhoR~x*$CKfD%|L1)efne*;S&sJbl86=(pi8OrAzeb7wISy>_QM2=U6ry5!+&|InV~GuMv`bEgk!@Oq4OSN<aJ1p@(V>4(Rnl~b|4f2"
    "ybZFg2^w&;BP4S)Kk48AE?ERjUpsC+b7<Rsf1g6<q@k265n)v<T!c9Rm!&{?^>DR*j;NysS^rvL1c5^2HjPz6xoDPdRNMI-IdHk7qIkJc*7+19Z>7x4Al_4PJxDOBhSylFr>Jy)%|%-*G7tIX=l&eb{cm|Fh)=+?Uo;VmPJVA{U2Z?L<KK|Z"
    ">(1|;eOX#eMQk@bQ&#T{u;%#I9zj2V<ijO0x}%YBs^a`$YjOs|dBhb^F|Uz;;5r7MV<G_wr*bm#y7HYgS2wEu(&gyY$VRz0Cw<6+lG`m+2Rz_o_5a0jd$^lO8;pkR0f35yt=EMY&Jy2uY}4>9l#8d8Ayt{r%-OX5R^4bCS;rkDlwu_p9l?%A"
    "zo`a;0=hzpDR~a&BL>C%j1cD^Z#N+Y$wC@dI!&hp;2-^Q<ZCF#?i+mHmAs~>l<3dPYszZ-wtekf5@(?*M^YDTJRWQ>W>J*K@f;lH%!GlZsb+DTR}xI4J&wtSD&<I5h!ACBpuW91fUm?xo3Z^CQ)hvavjQ$A&WDJ`k032jZSa`Xp1S{cLCTh("
    "E7ptrPut>6G<OfX`0CkYe32V2YNrM8BVz#;EYh?ah`rCkr=G<|m?vQ-*6acklNJe>QY61oTGJvQwdkS5&dpKVO8;RYSF5IE2xi=EHUh*(xW?-5HJiwAJzn|#j>q-#Xk1g0Om81?QJxC5iSGM3IugKZkYob>3NO8RGIG2S9XnU?3R1yx<psA-"
    "DgeD*FMNKYh&c#DOcGgXrY{=_^e$J6;w%X0ixGBxm&Cx!(!1G(2(Q(V>kABoYL)wP6`ocforl{*ZkiddH;Zkw+{;P-jkQO!1P}cIakz3t&vT%3a)-A1A0A5Sl^E#7J-+IcD*pFdY2<kgb<B!UfyN2G`nEyhj0XrH*w@{XLgh?t&9bK#rt>l;"
    "sZCdu`U~7ZA5PdprO%|Qv|{%IBcEtZxw&3Z0j1nvXU7IA?UGr|vIcv|6~R}h;ZXQhd^%L!+UZVQR+=6O!-Jq=wgLGd?@g6|OUjNikt4lt+&gm<VTMe>IqT!bkL?dY`x1Sf9l&wlp;aopX9Gz}V=AFBNra-*x2U@^#Z|YR?g2VxbXwtFj$Td@"
    "o<yM;AT%ZNtMTwW>B}>~y~8M4->UT2wI0JC0@3DFyAbfrm+U?`oT@ZAfo8PT$^5)-m4E)p&g2IlknSla`pl2sh)l-+A8zr}%xE99PDRDfXd0~(B5nQ|;w<PAW%CG)89v(yiHNdf4!w<?W^j%kn1I|tr!UjiN0PBhp^Ovbamp9_MzS5L#h>~w"
    "&~=3^LgJ-(bVrix0{Np~hM5w(v`x%pjOGVjz4TY9s)-bcr9}_N8Fz;{uQEP|`C~p}8$eHRVNZ9)R+r}=C>C|dL&YO>3btof<l1;oRa;w4d3pw*uhUv--s*0Yi<>+uV%M?NXfoN%^=~GCrJ$n&e@+5YK|i=<Ao77+h$NR*G{A_ONNHoD$aG_c"
    "S>aE33V%K$7`TfpAP^TpP_NX!&MaT@(|f}Ic^^tKHsPE%KhFc?ao^1C8AlO<sXmeIKBkO7A~dTj0POZ4hw#`-fgVORu7D%ALk8Y>n%(iry7lyUh0lMQGxEhV2|6>Lu+`vP2V<fYMV$W)G0KuxKJo`l;<lk5-D|2mZ=nFvI+~;ty06+I_eRfj"
    "Rxh2f?=O7cCSgMHcW4~)?>LSwnxGOzp3I{%w|V4@q)t;{g4LWkQS78IX0`y*VjK1ISW8*l4YzK_Zr9Kblso<B1LxHR3Xdi;W|V?cvsYsg&WN;Qc^&$1KpMTz*ZM@USgM!r9Q}HT0%j^>KJAr&Qr_DVru#KJ@*+;mBO;T1<I|nbf@KRB{0qXo"
    "xXeXiLCN#`380W_!RvSB4vi)NLFBXlOY@~aezq<T#RKT$j~H6_mG*zm7iL=SDZLF<Ap%NpwiHInOwzO5Cr`d|sjeySXQCl}Y{(nfgBwv`<meJOvw5~x|Fn=Jut2ue1hR+rgrK0na|GtUq8^P3b}70t^YXl!Gv4Cr!J@(>V(JYf79~TJTX_3!"
    "Cb(`AVikyUTQa2ir2$v+3)^~2Z510oD6|R#&+9zOV^U$QqA6Q+lz$r?XK!o)O0#0Y^{%@^ov}C2G|&Z+BU^8c5yv&4!In!Y(*P|}LpMe!`$&oe?<8Ji^_c5w%ifEJ^88&I%@9;z!fVFi$K32LlH)&eE(&2fhBaeD>k%Cb7Ha;*$D~VvrU#-x"
)
_E1C_B85 = (
    "vy(u|9D#j-?@z8ymA^Fvr*M#o`$$#}o<8^j7!HN&A(Y@*0>;F}AR+#@>}35xYtFomIo3)`UgJe684;_31gMC@TO8BbG%8lbIAd)-tCes!(4L2y<@2MMH2b(pJ&jP1*MUMtwl18eg)`FZKs!&lNQ7tqmsqgTT8!_B7<wI8mxusBw!_6FPKBba"
    "6uk2FtHers9ZHAjy`WcSA%}DAPjL9r(0scdjHW4$WbSRnh;27XTcYi=;IOue+4BG~3y6u0-tW|eQ;adGysCEWtqc}meKHu3Sg?jJ>DLVEoiImL&VV<%Oh&?2F@bc7AudZR-30l(Bn22JJ;8js{~@40ks$hg${5vc(b=cv5XlVk84yE-^)d4A"
    "uhE6<wz(1cw}73P*l!h4Z~fcpy&U*vF1L5X`A(zxV%N8nN&2lhlT<0`EUs2J>AdvmO+h^;lSxuQnzc5*Kvl22Lom%AOH~Q)<@oQ(?7p7!ciw(C#Cf}&KIe2^MhUQ{(#6>>v&rHoj2|K)|B!W-s$L0d&xw%hsR!gb(;)Z(oVGPuE2w7<<)rju"
    "=;d#Z9X@|aB2f>vXyYtQ@;cZ_W0_-%30p^lJ`B4wmwvP4BrdOq4Tfe7YIFELMb_w~9^9jWP<dpPL|J@XL$=93>#bJ+(k|NcG5s_Ercac+N4-EZ$8AX@Fj)ueA7P6_$5UTC{0Tl<_1)FPGoL%Q*fq7n!Ua6j)oC+m)ZwSf#grw{{g!~7XDD3#"
    "Kfqf71w62KG9lL>S9k(1NPGF67Eo4e;)nfu=z^+_k5c8-<G{lCamoL1syBv_>)5U2T=ElwEeZVvBtMrX_Qsf#gkD#}dUiwMYj+MN^fCWw)Hf#?1=4Wqh1k+5*VuMq5+4ihvFMfUm5Hg(STjJ11Q~kC0$qi0t($e*ei<&HpovgPmg(GODRtO3"
    "Ghv+nfM$J*QI$5cM^Z?-f)mK3#%<=COE+}CkwQXTSMy3IvEqmko<ID?uWBI(f0LB(o!`Ae^DPCNjMNZHQJbbfc3oWFNe*K14ryP%(>%PLA_%22$m}KBD7efUXi%#|*|oq6ZgjVyNO>BtdoqnQa9GFYBR&|#?H4Sco|?}o*%RWSVN3i7lhl@e"
    "&@-~Ru4_^G2=UI<d=&obh0RTu5g}{m_n)S68-2{6GspoatZrY=SnEIq>?F%bhS!HRQ)1QU0~?zv!l-R?3fD9k9&$Q?AN3HV--dtzmp|w-h}Vv9o0LJ?^}Z=|qJ)px7sI^MMx-&4B1Y_mE=sLNeqg~}Vck3Qq6fQI+eO^1@8cm0=S!We$rz)Q"
    "MxQP$m8~8j8Ap_l;!j>c{U2#|04zDkafifCJt9uj-wS7T0R@yyWg1>rd5;!~6KcTwS$V|hN2n_xqUOY1v@Y_wFsKbOSG>$q?Wtz<+}W*1&$1@&*|sW&PM>51)ChN&p#Wb&F&7;=N053v)&jUatKgK<%L5o^-$j-4?OFYdO?K_><(@(;<;T#a"
    "_aMHM`Xt{4_gFNJt<~@88GLK9DK0A%+l+0pN~ug=@bwUFD^_4w(=1rFIu!?m_pl^**_S=k&(i2XS*{OH6Cia<e&|00r5tDP{4TM>0l>wLy6fpwbmK@$c2EHW!AwBA3w=5S*uAT^1;Ov1)TUNRG~UGv)rW#ZuILY!mhRUK;j!qoS0&$eM=cW6"
    "r=*9NpF-wvSQxSQ;YsOnQ>U<6g8DzcQFcCI7aC3ylN564Ov|TCz?6gElVU%{2}K7F-SeOeRu)h~eoNL(XImb#n6qB+SEg^!w2s@Wz0Fs{D!SxvT-^+@{PA~XC4x5d-ax%w3Ornwje*{<b7!j{vdXE0OO<vO98VzooES<0+>jxp=__$FGgRPP"
    "zNrCTTExa<66m*|3z8?A$L|?7yu%0rxIMGc6TbFDQp(q?_GeGpL;^Zy5E+CT5F6+Z+D<YMu6IsDI-0$g@^w;KuFfI%sKc?N)N%N9((cGxn<2amE-uLdZ-jhc?l`*k_7?=O6$!N=3I#Oea4(Y?3^^`zm}#|FE4QpoaUkNp&1M+QH*8EBNoDuh"
    "*E9fvPKc$)wYF=hj6MKm`C^Ki#<?08f*CKxQ{xl^Ns~<=X^fvK8&hzUiuTNq$Tzw3V1E<J{YfnE7b7=rYFmLiRxlfgsCktc%XUWdKas>t+voRa*WH^kI#2@A_k_d{8u<-wOj_Q32wZvSC)7R=-(#$Byx$Yt;71!sd|u0SE1W(c_g%dtH;~B_"
    "RjvJTnFt&Hpgn--Bt`5fG5b&yxL*7!Qgn)nzpNXhkWLqk`>Q6wbpj~KpfM0nSi3uskY3xKt@p6@-y*E*4e3PUcYvLDP<<Hc?Wz}NX>*uD5f#u%vg`atZkh0^R0M*goNCDbmE-whb4vs7Ifpuvw*+vsZ~x!i7092D;`C#CS^2-5S5n#du70Oo"
    "9<LlC$|vR3$w`(Z5M5!uDrp~)l+t%WMKY!4#yEBN@(s~EZs$7;HE2026r}_xLy}~2tD{5G#3y+nnYBZ{9Ydjb`lsymJD96=DA?h+xGYlHbIJrKV`T+{f0QUrjcZRyZ^fjGd05nF9iRqLxTm~U?1h{M9z&L(Uo%*XfQRqtV_sHXYg&qM+Hmy_"
    "%F(D^ZZ`i1wEH`e8SUV<5zna|olIE4^nqIkx$7O^%{S2d07K9;M5#IHHg>t%_43i0CKcn^ePT{xtgL{T37^}VS}#jF&mi|(Xa}XE@mIpY^m!GJN)Y==a)n<y;{D6s>;R<HaH`*5URM|xt!{@ciGD5IKp+N|THh8}D;@^1h8y?L$LG399C_$s"
    "B(G~EV;A=&`gGlccGf+4lm0I&yRz}xk~qfm|H|x8|6%4u`rfwSKZrPz#4ODD1aONIJd$yyaMaxV)&i9s67?ZDH_9vpt=^vFkdB$E=-M%r95&N!XB^kR72jaD2k;B_>%LTWl5GK2D5zIhzw=y5#X$3(b{j6!%8?f6Xbvd6IB;0t_LD`-YO}2t"
    "4xcN;)&zPPG~r!6dL$|-V>7^#mY5sAJB4@Txa}%7B!*!T_G6EURYMV#whUYdpO}~3@Y6~?#wX4*ddL!tD7HE|NeJY?gS^C2Ex68CAjDqxYbO>WUQ<9{%BrU-!I&atb=4wKmGK6_B%Vu$tOY1~I=*aCqNE-N^={3?ZkU>dXwz0{wI!zi%8=ZV"
    "(*ZeW_NDZ|BLB=6bsK2=4UZQ5k|~89{mcdkIQb*JM8U0asgvmItQKe5fcYC{`1P}O(^7R9jy!h)!Z9rB#j*`&yEH%q0lo3t{(0Y^>vQpQphyQHU8T;B9Vqe=WF*7eM6JzwmJ(q7ysI(b%AhULow>&$>ou!=WVoY;d1NOfCYYpsgDgK9)ZL)9"
    "l5hO!F`n+)6=m$O`X24HBtbzSs_4(qzKGP)NQs&Y&N2DE=cL?Cv%|3jMEcgP%;Jv@-+O?CHmvpQ1*+QVCX?<0$x$ml?*Iryx;5fPAfo7#Q&hM^EC<N_VO2D|{SA&gS1a<*2CXzXmst<!vP7dRzG)I$U3^|qI!QMq?x@;qu>bR{@x=&Qfgov2"
    "yg>TlrZR8W6o<?^=fMgzF<jsJjA4st>XXwjlvReXfH)rjb~PJ_fQR*KmY!{DF&f}J$Dj6w9&ucqsjlZy@gfFcSR8fS>;)B}$t9bd_~}H>#IbcwSPAKc*7QH*R}hIZLapG_xKAD#Lbs__NMRL~{?R{FY@r>v<)vCYJb1%-JZ6dEv#+)Gbta^M"
    "-;z35YImQMpq%+*Sx@w^qlbrXyFQPrh>Vx^cRqgu7qB?web><mR9moeW3j4)C`*RqfBTn&p>fdx=dh;Ji^}KbJ%W6hoApt0kNjjV=8&)*NNl$2?zz>-h!G`;>Rh~=-$~|mmQo`@ZEc_}BQw9$VMhkP6E`_?Abf<H4dfoW6Mx@%q3b2rPB714"
    "wRggJeeg#>x{R&k`Px;}@CZ)=fSxy0GCAO<9+`C>>mkcKK}do`89GR4%c&<|`yzEP_$$>X=15_lQ!REzrK`Oa+mWW{13muC#$5?oJ%g)v?b7r9#U@$HI?=wc3D=>?zqLdu9>K<Yb=_^N2ImYi#}t?`Io?V^?gzB<z&rJ3RfL4`nme|1ws~I-"
    "g*Uu0yp4J|vi}<{$hU<#vLzi3I9=p~uv$SBcW4?q=Tdsfi^7yT@y~w=tn%IDQwr#oz2PQr=@#fSp}@+bveNaKTGV?j4IMiBZcx;-+I{ZCI9_b1{vvh{l7M=}RaUC^mp*_Nt^Grzk&uYDXf+!US4oX6W{rFvjAKK9RsHwVY+ilvFUtJAl98em"
    "o_j)@G6K^n<b3T>>Q`}hE-;K+>!-OiS#?0zJ-)`nykV(sq{}UJFxl5&s+0pWjM-a)pBGeoT9DCU_qfggH|z8R$s7#~aK(wbhsx;RCeIWo9wS<4Y|Rkj)gY&0WyHdG4&TslUWxDH$y5Gz4dhyk@$%F2ZQ~YATf)yWAVMgu*TI79Rq+*y`jc3`"
    "7o2h`+VRl869%BQVi<*g#ljE)NuOcjb3`J6<%P56+~G*7m$qUnBfYNAm^<-?@v}){c1KvOJRrzGHU=F@$}_XW{NDrge|}TBK-;$A<f3N+p%~>Qsi5p4kcG)5(KB@p(6Ru_D4`Q5o#8{#)q|ZX_^?u504MWL^C1SHo?W4e8Bt8kgr1g{u1nFg"
    "7rQi)eFR~tYI^jg*1<6c|GC~c#pug?R)T_mSJ_U|=Y2N$@yi9|!p18d;#9}6%Oh{Z?Qp-1(eygUbHQpiIV*`@ixqWv#COPEQ~G?Ri{}lIhp%6H7}cTWWFs}?Y%h;Sk*@A)mXhKdmT2O@gW2?4Ewky7Sc|B73L}7rGVVF(v&eS7c_MsxF9+^F"
    "vj}SW6W1MakqQr1)+=4*;w1NlYC@!;vajQSf_vz0I3LbPZ_tX7vMbpg31MGBeiw{YljIu-7vOahIbf|QwB10K(dbL>6JrUD-jc$c)d<83r{{(AY#t5AE^?hYNfFwSo~HRt6jp!w++ohR+@gXT9Pmg-ek3#L+;NTO813%!0?o@^<Z@+gW{2EC"
    ">NLW;P4UVI+_^KpKJ>I16^o#@is&k2t<{BDAy3$fOtVdy_C_%Vm)e*tFVyY^ox#fxAtl2~iK`&-dv5kfs5D}8AVClIh#Ywtu1;~wu3v%x<s*|#gukel#7l{}ylcP`pMRI`4!}ve8vSR`4Avy4U-hE}6givZfE?`wdr6C(yYTCoL@8ZcYUyai"
    "xVzH1so{DsImP-lpwkMaOr$2ogHx0}-P8RTSe3xq?v(^p{1YEi3r4OHjC2Ojrz_?Xd{YN=3e-Wi{5>83g^Bn%Z(AHx%JQ*&OcgBeG=666c>~CJ@`61|+n#*Suj{!cx9+sA8|<SwpeN3b`InV-GWv%fHEshY?BKlPIiG<SoA-=deG^a^tHVIR"
    "zF5-+J=e{o!I6pqhq}*$42x+1)H`C}P4?(9&+nl-+g^t{Qhy{ee3jcvy|!F|q7Rjyf{$IUO~F1~taKOd2$TW)NqW8z6iz7WI6h(2skS>|il@$`Sc@qU>{uUAU}CUdd+%~OT1H%-zHs9cbvxcM0)$$5q6WWxnQuv=7gE(Uw?61QNWr2d_+L>2"
    "-MO~7I1gc}@@`zFL+fJd^@{%B(@9QGdQW63G*tBUYCvixK}i2ytey4oQNb>W?VV5Dz)r>R0xkH<uROeG&eDZHwD`q|OqR_6RS8h%>MAD43Uc35GH{^cKHI8I3+Xl1EXal7%;r<pY*FN#LzN&x;j+*}y`j(i9+;!}2J2XQPRXt*o7gzUi<`fE"
    "LJShJI-+?$pd^fwDv`Y1WF5;m@Uqt!eTjyWjr3qEI2)lmCNhx|MkxG|$nEJRl(UvlxOds99jc&Gl|_B~EM0;JyUqR<tXq>{4l}%$3pnA32(hO!h?5{SD^g1km0%NYU|lkJOrRf&5zu$Y9<6J7S3$@vcFym1Ptblg9a9^15Nh#PD$zGvE4sFT"
    "qv3i?tt!5D<1H9a7@7Fi4JkXZtUB9d_z_62R&*DT_<xIfEt+n2Me0zuRTRUNP>6)f`Qsq6O+nZsZnME-xeyXScWf~&wmdV4o;(s5Ls(Ep97RNi-+%Pd+zP4`m=8Hj$m@H8ieSY$FYGfFzOJ(XMYHBm2FB~MJ4dLXY3kHoGUsu*#AmcMp1Wuo"
    "w2X-wyLn|q7Lj-$JIqVQw4!+2@2utNI9vsjMxs5;paJ}zN6+rmyuH~+u_`})U--E<EtHq;8c>ak(>W{i&#hSS85<b(qX7S$xY-o_^Lt3YB*MkYcB|ja_%qcVNc@oCZhMz0M7+AuX(K9xDYg&`rDFH<#ad!o7;vY@*Swq5#CS4z&6Uu9iRb|i"
    "c!y<2`L4u6BCrCQk}D}9V@}NSyR>`wc?ran1eH+n=FmH}HBIV%cYjHpEn+#prNPgoHu%dH^xK}TmiRhK(@NsTi9XF~l*pccPvj=qS{V5|h|4v3mbm4kOhZ#X+aD;X7B9>118`5w&49xwbn`{iPJ!-$J@w3+oGFuH_(VFZ=^N1MxpZzr7zDNw"
    "pVKK8FgjNQBl;2_dg~}D@}&xb%FOoCbN{`1#{b2DcX84d^#?-t2^mKD6kriqiO7D7yU0K*OpBGl0?M^GL)C%$pBBLE&WS|j{7dw}oqHVc0+M0YTH){^+WLXd7IVqqw14u$eH$9|ZhDctUQ(QolkPjmPLi^8I;$Su7N$}=TZ&m6VSFFZ6%J$b"
    "x9<d$79=;Y{Z(3nqrJ5mv%4Uk_mWL(&E=UZrX+@tL@sj8Ubah2JwJV;IS`5%wi?)qzK6Sfg`=ZV*SLcHXgel1p?WQxu($LSR^0k#)+rP5MPLi6?&t5N2OK<}Z`}%Kd8aoAAEuUBc+1F_b~tMgjn^S>&XzBzdM2`;;O8<hoB<@T!Rek>Lgnh_"
    "Z~$8ej0t@f#fym}V>}rBu;~AcMi94&IC{%kEzq{Eehu_GYMzWciO1#EDAku)#f=BxXm}E?+V0!NJ5TO~B+(8_Ms}8!erJ)v=}QyJ+|cb{bu2Bhwq65Xr!R^8XOTG5V4u>X4o%UiMnQs8#(Jik2kW_ANptmL&Np*I00*YqcPAZRD>N*{=WY>E"
    "c=^Y%U<Fk5$CQ>Eu7RcLwjsI~g%Ak7*|k>WVWm_4o8SsSi5F1h>Ptsb7AQMY47k*J+;Ffa;CP85pI{eND!Jeu-e&{-9xYj~3vuA_+?qnH#ey>=zWh?k4b3I~ixA0~6)K}=YA|3eH3s*GQAcny+j_C0?ZO&w<q~tYvWWnQa6IqlPoAilfr)Ng"
    ";UuyAlrXt33<YTQplGN7@-T?w>Y%2&1khtTujo<(=&^#5Bl>G|4{h#enYAJE=rTKplhF6_yORa8?@wD#9JnHbZcUQN<dTYo8_sBhDc;I&a)sQ;QI+MrqqPILuIBO0f4dcgMCaa%_Nk-IqY-#_Rj4Pttv#h;83^i;JOdWFwJZAvt*!6zeK%&i"
    "MGe;zD4;bv3EU*!lh1>q<@t-L))E+dU=df=u|Vc^B8ynbIffX+zYP(hCgh1WVFJ0sT9IZ`@Y^<V8q1~gD>8pqiSzGBqd4SeZ%e|)p)iG)7a0T6swtf3<s-tY<gr?${798Shu{fygX;;D83b}fw38Di<&ryN6W$0yJ+KI7H%hzp!x{ioEV+E&"
    "xc3l7sw!>2*Wsre29DPbjeIg_>OKzdB4WLHk+#L3^l|q(PKEUP0bUkQoE82GrSx|z^42RR)9RvJ=svE+>os@EgQkIK`((rldKFm(%ckZ*S>;~5l8q8xRTf-hpHy1_aqc|vqxFkPl)Fpy3@aq^;BHFXkh~lTRH9edghVuYuFn%}6(lAzMm^7%"
    "OSW@nX5)_<MHLGheH<~~2J4(JK$q#+w9+2DpE{9%0Nx}?+_Uxl+&p(WWL@=O_uv!gN8&YYGw<=@6?i5%^?)?6pGP_Qi50)FvD^|yfk`h|0v2%4JilI#mLpN%>j(Mm@HLjL!lSqAZL!bE5$UAFBQ~XT3HP?cIFf?pSJ_L<ae{q(S2wZ6Fw&rh"
    "<Mjt5FFmEb8@#07i+H~59lw6NE}_pI`g!IDg}VA9WrUE)rb@;fMR%S0{A^XrT%Y7uzenU+Kko@H7mn0PTmx6MS?OA=f)g+C$OKPL$WFL|+!<Y*>6Wp~^&<(6o*Gxfd@d~t%MPkEu(faHpmcFCvFBQ;Blh`B4FXDk%_8Td?Ta88X2ch+hD0EC"
    "db1)s|5nCLPmfi7*--bz4VpQtEOad9hRFFVHE|gP#sI0*)7^vf-yYZ7fI`P>3w>Ri&29@-Bp6HiosA1m6qbLaij$)BP9k;fep&OG9{UWxE+(uWjhaEK<W@0xB}=1lD29G$$QP7UxVImxN!!u*i4aWtWXKW`Q8r84WV-lNu-YQHVhh*qJwpPh"
    "iV<In`=&|CsqTLDyp_+ZCQv$^CId5Yr0+bqrO=edGX<zKID1cnamM}`hfzzkSjBPX%U$*SkOnbjEkC40Pmdo15+FlB{jv!!aG%^!(r5=$6B@iTaVt*{XX+ftd_b~+=8_5R>_WmSh?NeU9Ox4bsVNwjzb%a&5NQ!~K6;&_Vj%jEpei)$3n)}F"
    "7lV^@>*t?9v$hf=Y>+NY&|Ko-z<)iV4l3@BICPZY>D4!=A>Q6nYeXBQB`1Y<n^fL*_$NpBV0(#D-<c04j02p<l88GTcEXp~9Bd5neW<!DaS;m^bQdUcSUJ->Swg%DRurRU26g?V*AFQbN<x}Kft_yNGE8JyZ<FXu$+F4XHy5gH|IGupTFGTY"
    "0t%lXBw_<o;Wkb~ApJy>H<|zNgXce8Ah<jCe!?VqWbEWZ!y!HCkS6&0@aba$>|h3dql{dj&6t#RAYY@1Y2!)!e|hVH_(go9(WrH((PqhRy7BXzh=E=rSn3)SlroswIqREqimFZkHThP03Y}Lcg;_+FF>O}sJvrg?@<Y_|VG-e!{8M^kU#_zI"
    "L;=dF?f{X`JhF>6Y_&vcZ95RFhP1JuaZM0^%)8YNu2KzFp%xwkgprc<31de4<rNEU1Oi%CN<*X4E7Z5)4b%o4;t!(i-8S}Xs@Lk4&AOoQW4IJ>cNp|?c=%Tjck{7Vnb6}@%%u&gIKv!tYZpi&m)XFH|2LFW{LHv>4T-TvD%n&fHwwdj<qLOP"
    "l_q1kdi%r!_V+2foWar^*q-N#@SXTokA7&gaT<M)b=^l)7f1s2EV*bu{&Zw<$K^x+IE?~BC((v%#mZ-O#flWy3O>x!@2gVzu58W}XJ)8DpS4Egp0)(^I~A*l$0tGf$Iz$#FGejk26ooq*PW4KLA&KEVZMS8pd~~1T1NveoD9JzQc7oDl-T#0"
    "X|{wb3|#+Q8p(|yg(;icuBLiH$0W)&wkKME(|6oDZnVhIwzz^pGfI^(3se8KMixCNiPy+q9TS(5PZDjXV1>T%F{WI7-(cPJ2y4?jMAA?t)`|Z?;KEkw67)4ao^meZc?YVC?Fw38V>6&JtZSMUVM0)mXIZx|=D~uC#=(|sp1jo*6Q_Sc_z1kB"
    "Q%c00vC}O#hmG~j3-8PcoL0*94U3ZJ&S7exCh8r5+<Lqh#Bg7mSD^Wyr%Ce<li#U=po8k>SS*BLp&Gh$u@+<PeP-)Vjp0uT4zbE@je*N+20A$((^TB*_uFy8chKo8OGY?z+`j*|n7zsu_y|Ss)$son3f;-qd43_}C!18g)VImh1KIjv0bomc"
    "tT%UnrA8E)aX^BUBNNYbtr17f5LX&8*eG$fv!GSg3~bs<-SdYZLGRk@=&QMvG)=ZPZZ*c`29SE!{B~n6nG#A^qb!Ct57ynkP%=%1X+;>UMDh9=W-Jcyz=jABwYhewZo;8No>Qmfpm`(d_*azjDC9xeDFc!&SA+8UA;xzl8*7cQD#GGIz{q7T"
    "3>V4cg^p6*c-(O-E!EPmnnK$yE9*bD;Q#SGxuM`JkA(d1KYUFs+zIlcfj*2N_~P2l*n)S|f|V6j##giB#oKx1q%{EdqR6uhg-yO;AFL3E`UBKCtVT7{k`dxGxGIq(jqY7f=6V9vt|i8H=1fRK<QeO;#MmFU2D!=zHuxZX(VY-%4k&*8kBzm#"
    "qoOE=!ggQnCbbxmQ)PR6N7Y#m5ymtCXSe`nn+2eRo6R5v-|lVsSTo7#LnzlTlO1W#yDQp(tb^TV3p*Fmx<DgI9qlqt#PTH&?4+d`OA<x&^ZqkUsln#IgQNQ}iF@TtXpJg-SVi<DhHoX^3Yb#5ZL0V~eb@`ka<k%CsRrH$nk_TzTwiG?P&=V9"
    "STJ4x)A(aWQbUv#8l_j(Bp_h&cDrk`RfhI5lq%0&2!qW(gOg~FHUlG|0JtmIloaX62boI(G}kb^ZG6z8zjfL55O{8b?wHid&miykZt25|jZ#HjifKz|pADL0E_!OlXI>c!60O%3(#A3-SGaikmnM80q+=C?HD_q+y&n_(FE{Jl(chN)lsQ7^"
    "r5J{0BU?pV;`eaLb()U{331D$mx**w()LZn+-?9nKb!1!7su}3YpkhFH$(tQoTh<1kf1&OEK_n}+LNKc_Sm|U(d%Eaa#i0bw}&@aFV=O?R;0vqryQv74R^Zh<zsgduA~1e0Y?Btj6HPY-zH6WGhp;w%riomacRk*lyn_`1+dCckdAA?NCBdb"
    "H8oN27imQs6oUHD1U+1GGZIGGtTROL`YtH_0O)Ht_25M>M#>Q$lF%DB>1IV;@i$0=+lvKUP4Zhp7$Si9Z4H8431Aq~l$%TZ>wB`urN5%bo+t4df15+43i&A5AE{jIhM^Q9E17s;axoAkXDYBuC6mRkP!J1o&{D1@kGh#F_lAyG@689IO(79?"
    "N;VN(98!BxlIoRLBI@W#?}LGV=viEr>MeHu&t!JkpJk$A*-JlOiKX6)8gn!6&He2c{v68Qx(yzCbLMoBv=gXe<4Q1%Tp<^S=Iw@q#^K%Tj^fgR7Hk9Or!9SZ*tmGmeIgdZ8--lWr)zt4-5V^pcIBUu@IcfnmjwVrNuAI9Wv_rfFLYJOW}VrI"
    "Z{hYLCzEaY1%p~-O)(P+IY*u6TTR3^9zh^2QPmC(OG_b&_w~y1WZckT!j|WE-yZF1=oEgNY^O1V!$teuiQY<?oI<Ncf!XRihTU}o8Z+G7fPas%PT<aAv0!Mg0nFz&jGdNQLq}@T8b+Oq46YTrkKjph{vO61I;}H?-*K})(6sX;^V(6548S!p"
    "g0t6b^zT}+Q2U;A!h$r*J&=0H9JbTBoly%&9v=iF*7TTvRTrzf?!bRWuFkq&71<i=59t(;=^t~QMp7lfgPH+GOGi3nqtWUl>oz{BrI7T!4n&gv#N*W4ScBw;JGvKHU-W@Ai9Z(g#H2P^#AJk`Xu~i&EyG3V$&b6H&}l~bmj_DWR)Fl3Bi2Sm"
    "h1rM%vs4yh;e+;61p~gq1azHP<J+Fk5y%YFqmPYd|K`k!06X0^^+)9co#~<<aHybrE!dlA<U2yb;31(I34wf6KZBlVVkV9_+~*Rs)SNk`17AIBp_<?*u5irtS8@lG{`N#Endd;wYW`w1@nun8+$5`SSB<h%oPcHE2v>j4i;dW$x@ViKyqa`+"
    "PA#k16#+s{L6Hf5Xqt2$wq#0o9IM;@Yjo{C(Q)66=0U;KA``jL_{!1YANDqI^;mx&xBrqSYP63rbsl<I8uaj%Z#fBwKIQ>dIcFQ(Jrj6!4`%h<7FiO{@ug1GV~|t?>wPp5?kf)so@<%xfoF=m(RiEK@z*Uq_;pGa+#v?IJ2F@Y;(N=|Dka*("
    "FDL5Cwxr8!x=hIpQv$wTm?yWZNV{okDFT;VNVBB6Mli8X57?kkuyKqiDK{JJS#yUMD+@7_@0E+u_m_V8qo&9WQ@oZF75RH{LQ}bO8UcIa${j-jPj%vJzL=a%QB46;iB|qgkiHkQKzmia2)a=EfPD@`i+rqQ>p%EbcPf)V3|~HPLEupVTyL9z"
    "y`r}-3$P|qY4MmKf3RWNDc(cl2uJ6@Vx@tn>r+V{r5jQ0({Gs_6|ae_QyGOfn1fLLU*C=ZFd4oPSU|bDRl+#K%f~DZB;rtzqt>OH>Ywcote&kvMH-c4mN@<ku=xMx8uhuTtAxIU#$KV}E}v#lt+kqhPGF9J(fm5WpFx3Xvxl6?Mix~O)v728"
    "=0vYH3_|y#?%yZlXyjyo<262K^)}!uGf-1Oy7QC}X;yo3J$w>ej|Oj=VpT(GuiUDPRZrUc3Yx8v@g_aSF8LaCkNYY0ellHUqmIi@C{dC<#_6{yU}O}Eo1)n`5n^V=m)YU*8b-bj^(G=)=TPwT<*=@|+#x{vI!L!8jSpIfAOLtQw)b@uL+olB"
    "f1&LHxvR|_9pwCl>9hsMg&7mZ4~1AO6)7ib)OD^>y@3_B=Q>kRZh8Vl;li8F^v@vA--t7kyE%})DiO0GJ80}m7HoIdB+stB!%Ri(351H7OU@tmsk?y3^~#UbO+Vj_?2D#VEF(_%+)_9#Qqr&+vNQzzMK>kK$tIe3U*Mc^ElS>Sa<*cX$_!)$"
    "*@d1HPrK7|e<@bo9dU}Ef<n%fy|Lt<CSJc8mutjsDfiwE<;a>tuPzXEh@@^CXJY2~<cp8Q^#7CWV3UiETsIj4EOiV+3H)NMr0D{H(m)|>TuN|sEUE*pkq(Gi$u3%uqf*O@MTC2-ca!1wS0L0$8R(X+MS<b{gP3pfHOYfZ?#iK6XOzB413r1w"
    "%-c=Id{O}DwxjNe9&igZjK2vkO+TgPNVXv3PDvemVu~N<;>1;kwpV^oc!r1Yg^UpQk2f17#}e%)V8hl0)a_3NE{kUTFpWChN}Go84CEz#?Fe43mHV;b6a2I+;VZTWVR)hm1I1mXaPNvGx_ZdB;WW6^<65zD$}`NDDN0^`SDTYzxhqMwJF%E2"
    "KmlF;!Dxb*oRNP})&1EPZ{YwRGJ?~^N+_&<*K^FkV@mhU@+J8}2f=C5^1F3@>s6CH&JXbx*Z;biFPaBhBst8pY1OsfMhvaV_{bfY=N3_}zrv{)#Zd??h4)r<&B)B5)8vNF`#S<%C&<=(MIYbKS;N1fW9xYlQaKKkh{goDxDjkJlvAmXdJsh?"
    "yk~R~15Cu0h7gWcn{}1p-N;!O*$ce0H-%VW*5q-F26@`Hm@Omxwq%ZlVf0JSn*}Y4SU5!^yjd)pe}YSvtr|J5y&^K!(@nu~===FIkO^S&2enm~b)6&O=af)&h7m$2qWlmH!T{2^V&6X|=F!PF19ScsTrzEpDg7@CFmbQdAy<LFwTboxCO`0H"
    "x24KIYN_5o*uPbYz2j0~j(1YUC<WaLay?=2yWkQn^>(ByTK)O)mZxUPv%lh&+!m;k`t0uAf>zS8u512OH`JnO7y|@5S%xbx){am4N(TVfHP7j1DVHSLooE68$e8ZY$A#y(&aqD&&Bs5+CHZHIKz0LIav;L}{t8FvD&IE3Z<HsO)(E<5IHRo^"
    "mU9*1^44XteNp33@O4uf7oD>1)m2C8VRjtSvz9N*G;(<neH?mqbhMxT36ZZ?Dk}_@DvEi44E<6{ubyN9#6@Xf4?*xmBHM`_CAs$$aWICv{SUHe=4wx|3<|#MG0^+_q6-dB|3E-dS#QSn$O$^o7zg@N1RT>a2eJjxT}Q8TIc7l`HuT51M$o<l"
    "n%p6{o}|tXx<O0;US{)etn<V>M@>iC*NVXu&=(v79sA^=U*V!A1I>B1yF`m;q~6?@CNF!2oK*9L^Jpw|PSve!3vL#9IUwe=S^_{2iEUr(`Vkz-@WW1Wi!$=W)LV+Cn_?QdtUaB1vy1Wt=+M!htVE}4pH@UtZU%*qcC+p+bgr?N9cylAxHoe-"
    "n!_Rk7DZ&S0<vs33ZLv}JSbY=(bL}}ok+GxD~W_|zSLog?34}0D)htu4OaZ0z9a5C3P_N;CS|COpFqU6r*QdW0yOOqqo@BoTg<wHZ$8|Mf*P@nOC3?!mMk)W=7Q<i=_+_Pf;^jd6w+t;&M6L`rpyY2GSl}^eXnfxfh20A!ZJK-Q@qCIJ2CW^"
    "LhfHqZ+YA{a(<YwZ36)9A@I*%D^b`mN>R|XnDoD+oB&C<5q+&QO-n8}XKutT{toS9vvO#1%=w`LBdDZSJLs$?ZU&bCNg>?M>Rs3jVpf0NzbgIkFc~N@ru~N>W7XQ)OD77c><Z3D=UdT`7|Vd0RE<w8B!e6{P13jrg)doa)c!Kcv!Q62(6IpN"
    "`E3TO%Z;ej9k8(W0Q0sKMjui*7>i!oXzF!4YRp(xo`f5(lFr~xZYCzN`_LPkXVEbm96e`3a+u=LlkjAIp?wzpf7YZ58{4xWq4oS^xp!HwPN^!cw^_B_FsCNzxa#^hFTI1y{{R5Wb@CahU1~huIJn=bC>9B#4&$41{=N30RW+1$&~xV%JINTq"
    "862Cc@Zj-bI8CjJ{4t~a9-gnHmEtWJz)_Uzg(-@#@IvHA-C}tJw?1xAR}$X=1u@8uX<ua!$BRTfa~*%&)-Jci0a~@yFue)RQYrdP#bhe+cEg=u{s#^AHOy2s6Ks3A#N30h(}KCXV`^+GI5<=(1l2o+C58TO$d(G4cX&M)ve^X&_0|cPU@GN9"
    "4u%3;h-8R7?AOjww4B0~Ix0ce?|>)qs5lk7?{8}$_Ps&`Bs{tl+M!w{Z@keswb*syi_8n7XjSG&Lrl<5Nt0YX2Tj$wF1RYOPJ+V;k)aiynGGE_+V_-&IwQoHt7|>LDv9tEF#~deHbeJ@zZui|j7C1?4WFoS2k9I}8q($8FUgiL(g0YL%XXL&"
    "F%kOw3|q<3=;%+(r5BoPn*KgEk|Ne<RQU}iXr+JN;0!Pd>Q0F8KLy0sX<Hy|>G$E(Ddpz2UH%2s$YJ#7giYI!V!*cBMzVU)Hi?q;N<@O4(HaG-m%57BROBeQe;~x=<hvj9fH(=LA1+J~m2v=QDW&9);Hp5nRrEO=pSM`=r<<4N)Dyh0Ei<4E"
    "rf^&Pt?g#d!V;0hl()kvI1m9Y%wa)ZV4c}|ul?(JUE^RTv|ugOMxm{fe;RG-%`=nrQw&I_mrf{x%QAZA0Ki&PTi#t2tWro>ST61@Vi`+w;1)wQo_i)G^Xs4I6Ll2rRGKlC|I5e+D^F|~%x9|l4%PyifL`#JelI7ZCJ%(1X!Gxp+NtGvsuumG"
    "n9LZihX&$|ZG_7|Su%6iW5Sl1GuZE?Waz+bLU;-0rKb07=g6>s^zGkl^0!$~X5X=2TyHoz-sVF5hP)p-?S9hcTV_$1ssl(D+q>ZYFy>;i77}*L*=hZtTK#QmR}3CJ_v0jEL_wH8C4MWQsWxK>M_(<C3@t?*N@buP<%$aNn|U3VI4;GSQekX#"
    "fVgh4(5OC>B1;YTJ>l2xZBYo1J0Q1{ery3m;M&S#B=E@P`Pn**x)4R>wF%eXm|>sY{nv>sFoM>Q2-(x^Y@8Ek+1q>sVjX<lidrR^?nStIg80sjU@1O&anTn5%9`;P)-c7`xOS=B<r%$YF%(3MXtHI2JYa-1xop-#q#&VRy0m9$DKWgKPamBl"
    "^}pT4xMdMJwWmJ>{`1;ox4l;6k~IdN<>;X{xgiA~9UOgGljiR3qSb|i6)N1=dZ?WBmMh3K9{HT>HiDwiXl4S=6bigA-+8Basn=Tn+qwY2y=sbz|C?POFvvGGa>yImSxAr&FGjValkF00Hm>%jZX+5bZ{N$)-qDz=#Z2>8tHyfBHh{oLlP!FZ"
    "D!1Dfl`A}z-%f;EMx$c?;i7!eID~`$q#C7TlQVI^7zjxD<G?!n9{|>?qMDU6C#2)q`qW`;g+|G*iTh0m)Fo*nw>GHukLp?peg;6nZV!KyE^2RFx^}w&*c@PNf9;TmiKagR`L+Ced*n3eS_(w62MgyKvbq5>+1Il!Eid9JVV{L$K6SJd9W_&i"
    "(V(A2bA(mAAz*NZ$Ggo-bNGGOK9F0^kH*En7$oTg#Pz~u7_$Dqj<9PYLvnDylGuCm^-Barz+O;}fceY7P%j9V*B8noAOtoqIZ6UM`~EW`!P7CX#zjxZR{KbHhLinVM%}ax%kfNdY$WYx*z@aQJE#i|InM`2-(u2OVKzY6f#8M1citR56r6)u"
    "KzuA}ybUK9qSPcgsOPhc*WB%Lu5}A5=#2nr`{_&8nwm>W)GzE_Wg0Q~YmnS8>#A?2<@Pp<Vhk5hCyn!y_r(KUM~Q#HU%Ww@VKV_W@<V0uJ!L(2$|*40uv$13{)6{hvAv5e;VLhx+|lh~GMrVof3qye^Rz99iGj2kB!JQNeCrHViF?{>oC?k!"
    "enpkz40C8OVnZN=MEvwuOh>SHC9+<^;*U&Fw?wms3pO3y(k+ylsZP32mtb$o*%Oqu{0?JF(OwCjX><d!u7u6?+ut_XAGj<F!7G?g?t{vnm%)_E--CkA%CAZ5JJd$@VEIfKj0a4^65)ov;PzNmHLy^^CS{tGw8WQ9qb%R^4ZgJArHID#koQ9^"
    "rTQcYyU8)?_71JrxRItD6>&$n-RGoVkekvCTM_`5gWf?2KqOz}=^D)UDMI9iu6I1vWsxCs>M4g>7b5s&j6qD$jKAOE-8F6&dYyY9zjQ%XF6b6RT6ntW<)!OQrmCzq^_0mzC{fpIY8bGvJ21^SxqdhhoJmYoc0<*Gx}tG!5nXc919(C2kvP$q"
    "GsngMK=4?pV1jOG0~J?y5bx$ovv!eIOFIi}SAC`f%sS2f7ll+Bts{^}Sf!ym+X0SoY1Db4`k*n&a{6s*>0v!<FM_KFPzy=lQ(uOsV^G0B`OPIMU2DSgj9nASl|bS)IAZW^+{A|1gqfSmgbU2CD!5Ns2Dz#ach*BMWieHQl4KlG{;!>m*lX|="
    "fix1IH0;oJi@+|_LM25Nr%9Q{xCJU7$CveT2RO!^*|Yzv-N;c~(s{B*>U?K)NgxA^T1<^F5gE?8U#ll&-Z|Z<L4eM>ufIul5sHIz|7*X;{=7W?s~x7D)7zdxj9E!g{ZaJUia9&0mH-rC@^)A>?Qq5m#bgH0%RYEaS-Bh;cs^&&Y=&_>L)_Yx"
    "60+wPI{YsAp>oO3-O~UKdYBYIt(i<Y+UEQVWLu#9N$jc_<#O#0taOgZH>cL}ij4q70{0xE3A>a7vK}deY+vY?CXL{8ZkS(|G2h)9#hp|U=7hcoFF_EFGt#*$Ek*5c`cmpGZQ&v7pPYzoq<Kb4o&A|`qy|YIGedIMw~00hT69^zukh&!3@mGH"
    "Vq!{pGf#(_T$09xwGVahOQvM(m5D#}4Px%HP0iAXa-9q*ef6ujJa_yN(CR+%jyuP~z-7wC6OhIbwUN?5n9cmU&{iZ47!Ndj0Ff^(n!ddCMomEr=A{G#xG?ub*N=Ud7z70SJIul;i+PcO3ngO2)d?UB;rYbhZOTkw4W87ToD^0R9D8w5K5~sg"
    "mkQ0c!COjBGJBebt*1R5M(YY8^7Tj@J3^BjQMZ8lQfw)?j%%E8OCSWFdIcpcyM(yoU?$rmdC6lc2tz||%W~0PqLm8G;f=k<->@6-kA4{*$c6D89gBO(ZkRT+l@O0;R8&xcrj*r}Ov7x7WrIl=Y#XSO+NfPW6>IzHOmn>073XCvIN^Az@E{cM"
    "=JGmDe)fs$^Q+v=)DA7|?J;i$;s+Lze2;q|JyF?L?ry6FE19gI(vAwX3sG#@EW4Yj12gA6Sl$auV?BZFlhIzh%z-}UJ!8EXQGZY9TsKCQbhr{Pxf6&IJ{?|wQD*ybS4mHWS@{Z2qu!oz+Ha@K#t3d>i``Gt<VbY}tj~n;;b)C;ONRQbSEjda"
    "2weKZ4diLQGUCz$#ydmsbKNBLq2M{WLFcJ|i?WMRVi!eHXtwXW4i`njJ#7-G%@gI)LiJ+xZ|NkKG#~({F~2>qr_&J!1>exv-us1STX!^k@5o}GH&-xEVJX^}MfOmi<I^qa`iAOHslSH*e8}e}!1|w)_=&`4WGr5kMFGC}?OAy`_<%~8QM9;#"
    "kZ){S9XrrE1As2?SvTSo=zCr-0fM?LC67e47VKu~%Wz%>>TUhCW&pTGIzk<=I#EUdk=Oo+o^7r&>=_vjauM*2H-v2Nb7Z#cz<d`#&Y1y0#N14<te+*y{HDB-5fCn`qEM~<P*MT^_BgW|cg*LZ?6PzD$nAveFF-sIky&a}>ewSf9>jgc=Z`zl"
    "GnF#Qeom?aOw5pOzqoM0MtnVlS{IJ6d=b8lSLE&LdfxG3l0KCoMH`15_TyLF?x*%3A`ow6eb}NfbgU4nV=PwOGP6ob7*DLmPF)_4){<#v1w-zl{a8U4qwCLNXf-ba606R9(u$MGuXb`TwWlBX<*Y?{qPjA<7#PjVV#j)Fj<NK^K{D$`I1;ld"
    "wz44ztTyK#I5Udlr7UA7mgG^1V=Ht0z`Zx5S0G1MCL4VG0pM%LXQg^yr_ba!l=f4YsY_1qoo&LXX&cbX0gJwSX5hnnsz)Ovdh<d{-XdX2nphfng6P6BF?hW#M&^+!FS6287#X2}Xq|s7n_OD_EzcZ(uCbDSx0-V65(B#r@qMcDeP#k7m5B?z"
    "+IVd7!)m|TYr}7$(xsrxJ$~*Q5Kzj50tt{jx&K0(e(B$wyeq4O&nWuuTeMo~Sc!0=i)-1f_}>#uAFB=GbhXDtEJ!w`bE0YsOcb|3#?=IBPyp=PRLFAj+(}O@>xe@D2g$yU!=L*Uj{x_E9fEgQn#eh-(+c<3qTu=Nf)}HlQWFvBy;-Ll#%4Nq"
    "IA)z~JF<Z!s0zLL1>fSyQ=HEXkE5RWPL?y)JK)1FJ1VLC+!(Al!@vn7>D5Vhy{=(F51DW{z6Nck$wk;Di+#~E?#rk)r>3Hid_x>kCK=RbLk?=s6$1}{x=%f8wMEL<R(R+bn9|-gjQ=@N$QVFov57F<sAq`?aj$PdGqjTYiA}yrrSarT(_zF`"
    "3cJlQ0ko=424B_#2zg!F>#e(BN<CP2U<S<xLy50RpzjG-WDo&dedPZB>*``+vNdtJJMI<DqPwOGY{x2n$;b?W$)aE5(MiXsyDxA{;SqQFE-dd0y%NB7ZD}0O2|Yz>{-hD8{$Cs#MDq|Ab`K2<!?JPv74>bOQKgi_Pv7|Xt;rRH?TvmLZL24;"
    "z8k&7NN=&oBJwu`yDs##A>b}T{mQ>-Sc?mtlB%aM7Se8xo=D!5_9k=`tb|l&S$j+$Dw>WSg217`Sycio--kG0nCkpn@t{C)YKgv6qiYm1c9L)?rD40kdiwMvl;2yx*->!VQ{2qUBK<bEly?&AHjsDFEBIRqPgiw**b5|nQX0lU(Xq}j`915t"
    "BZ<>wsJE9IQLm)+SE%72{m(Y$$U@Sq%<0&8Jq>z(w@H%f&hKntipSp6<X5q$2)-<WvWk^s^q`3UeX&NdYe%U7-$|tN`i|PK$_excuqDt=wsYYH;PqKqx0M|5>6y*;j;XUFGu!?J7SeJN9J|?*JgBXTrUG7Hng%U{1vE^r!^$}u*xtRxkAK_1"
    "L9<Da4moxS#~x0jsn|e#W9X*4?ymfj>B%`1c_8GDHQL6}Bicsf@Pm)nGUPwx?)JTC)vpYjqoB(uBR4~`k<{S;RQ8qJ5U5AyVe_0!6EcagddiDbPUGV2D2%a;K+T$tNU1Y;{ZQa{@4O+IWF)mYqnESNrpMk`5iIpyg6RJc_f>JBUBXD_w|u*i"
    "*uO1P<;3ZzTz<IwX%BS10-WKsY45E37KbcQ2!apBr_n03J_xk0^?l~FJ7GQeND9hTZYkH2#>gD8%T%UvMa6NTNo6K`p!v-|pp^@nTRA&QBML#}RVIAXmh>Wp@Z_9Y`U_L+dtkxC7wx0^<gsx&fYj@)GW=*<6J(r72G;$EdL*Rxu7DH;?<nwC"
    "vvCrpfcfdI1XeLlpGgCg$|ZMKm*mX(7*FuVqBpPljp4XVLJDDnvDBS!D#7M+=l$Vfs1=>gunmRqGVXTclN?2y={4Wvt!!ZsSsvwtmbfYwV-A8c3zZOv3*_e@l$KA)_G5|uIDjZTLQv-6pBY{Ly&(kr30dHTFpJ60+-_dc#I%b}%Ii<wUm;(<"
    "*jjAV(ZNP;Xr#{}uJWIElQl`BrvG})iniv)iSg*)3fQYCom?{lJ^2eEqGKS=j2!DM37^5+SaWt|g<Z`c)raABNIo;~6vzssb`NzP<+6lefgVv1{=?RZt}1Sk(4+C<CL`#DarD~Am8wFGLSs(BLgj4@SI%hHl$+r?@-!lzRBoMS)y0lc3-jv7"
    "w=)U87To6IC<>?oN7?P|(hdeGT$pyW61RrWeqRuCc_CO68u|b)=XDAf0a~0TfMjZ#4JtnZL$4aN{`)-wg#=YP`NhLc8cHwYxZR8R&aJ2_<~%W**O(ob6<VV41=l2~z>^Tw!xo2dVihDApa!e;YOU>b-wpF6)@H*U^&c5b{<AUX+VBJrHz}FY"
    "&|3mKEHG#0&Pqow?K_L%!CWNYze!f5ws8N?5{_CU1D9mJIm_i%Hn=u)1`9mTUiqiD>ac-2-smnT96~R*ikKh(cT=(EEA-63boY5}TObJjWkTExckH8q0U)dC`3vQfPL8fNT>`Vx-%g~cC*U(CI}twaSR>sz68kaZ#I$QCO>q_TOxk%pwyiAK"
    "yst|WxH79?TjVP!ckV7`v=L^GqMCiWTiI#3@ls=en}BiIZhbZzBx1^wbdBWG7e<#Yu2?G6_X-${v<xn8L4t_3rxWc<WN;I+>@mseVi(?3&=#SWdJ8C0Bodt5S*hhuK2Ve;j}gGhmG%dPVNO;DWHBt*Y-wq;Cqg#vU@rROlE4+@!<Q{@qNIAX"
    "ja*-7Hm{{mD9pe+wA!Gd+zrY<)AF%jvaQ(%)4z8a(b=ddN=L&FGI1)5)Ib!Ajs3V$|I%K{C}b52gD;C+!>7jqHy4GbVufHHmePg)h?IB)s!fPyTRs(b4Bj$-y&*X;Lb~=Z+~({-m0pK_%EK|$l<h!Ndj8W*K?fAhSNyc_9Ec`Sn#+asM=)%L"
    "y&I?)o(3V^2}K@{G#cc7f6pJ%-YWNw3i>Ccw%t*naSy@#N?DjAPTHZ=&j*ILdG<H%8gd1PbiuU0UJ_mFv?B&Z?D&2>Z`_gL(L<N|a%g9SfnAnVgPQ32Lxx8Q?hi^cZag`hq6;o%E-JBi8TlnYcP_W7=!1{#PQ1|g&6jn9z0T{sl2&&0YO4%3"
    "^WBkOW|5-}VAUfbZ?ZGXzTSV|x`K32<&~>ZBY&QE1&%=YV$-FmZc3xtbWk`F?eC=l<tE!}Ok^S=*Yi6D+06hWM;-NZ4EW-{=rqv?qE{)w!AMLXe$KGuS&3!pwIOXzd@xsfiTjJ}3lWb%<S>&Ke|M^)4*B$}eQ{jS=w(8nQaj%QR=m%#`j~oU"
    "W%vldJaOhUKJ*<f)WrR}v8x?nd%N3rZwIgdk}u1%agSf~Ca1gfz41sOWD)3P2L4>@j==Y-(c0s?Mo2GSh10Zc-;?yZ8Q-1#a11rv1B~?KnV?viTJUS`g*9UtW_22cR}yjNhkNEBYX26hE09L<tC1$*+^xSr#IumnGkMi4fWZu)P<hetT%wff"
    "_u|HDh)vtIEy!9$|EsdPZn;=#Xq1NC-Zw4G-^)ORmgYzEHFdk0{}!1codD8cis~9i&r;nXqt3JNL#pdQ>nHF+(sm+z3Cw~4Ficg_RIDP8^9lZqw@igY56_fA?;BB}87Bj=K+ZP<<%EQH`wP4-g4{T8Elg^7q!%f-?1uS?4y`tw<nmsvVcQE^"
    "4%cMtg#D|KPpzH4-n;0ZGmZ5xdT*?bq1RvmglGb@DCp7g5Fwk^yHO!X6as7gZZcwfX>56r^)->qff||#p%qF{SX+oK;IstSwS;ZG$i{9;pvSoj2+WqH&m&T%Su4s@V_C>!);Z0l57ILxVVaN>{fCaf^XEQ9B(O!x)duZ!O)^7rUinEKVP(@Y"
    "`x2N?BBvaE)Z_U=uUy|FmiEI&2#&6aQ(hY(+K+oK9unM&H*<p!B!~#PmoP!#^|`qqL54<Z_7(}ug==doGuHJc?;cC!+^QZBRq!(hD>wnRLT~~}z$8ISG8fTcQ9fFLOFHO6SW?elx%C|;0r|iA_2f}1MeUDaT4r%ERgm7p7a%xwGo;{<WN#NF"
    "PPK8{*5;uIkpCHgos(K#h$4+bPx9qU8aG#L1)6nYkh-p=<7&xwQe!#I|B+gDJ1o#;e>y!lT3wPxYDAa{*rBxHSv|pb;zWAeQ?csdT9LhH1LSW3u94Qm7Qx$?Hi%biJ1eUw5Al}Ozf@OM335rr7vU!o0^@~bb)(5sB={$m9oMKQaGj!(OCgk-"
    "Yw$8>U4Z=(0f6>}3;Z}<ayg%b3xMTPUgrym;l(7?fH@6FeGJnY^U79{27BA+;^`g$ne~?d&HVlNv#h?nwjHuMDCi76Mm?TWGK@FxkMPv|y(oDy$Qgb0e(TBIvYsGD$NUtR51%*A(|wDum4Q_mEQOWgsWzEJ+Vzjj9iAD7+)t-^%Oz@M+IY7!"
    "7mw`}+CDx(+kl8k6E3h`NW7pv)S06c$XEY-d>_cYBzR*}mc4%^F4=^^0^&baMGsf4$LhrjSGSAw`G{6p7cPf}IIXeSl5jl>w?bfEw{ARzF`rg_ak=v30#WX{HnSt%m`P$OvG}Q$u1{<XFS|P;MDx5?>p#$E^)(P6r}7jr?~HY!>2f<CyI?M~"
    "xhv)TjpqS_Wtv5!9^J%dL+uiWrk%)kV?r_0ua)x9FUi2iySoxGoV~x_Y`>J`dIca#u}Vn{Z@RqmDYdZg*uwfKgjZxy1|&I){p}ki00aA`8fVfHbx{8YruyQ`TaW7_(uw*bTeOv*h()qg1*cjt=g?hy-nSvY)Tx--rtzgm5|9;9;|*br$Pcae"
    "%Xnkz+kWnFj}TC+1rVuL!^d!ER<_QsVIKlzY&@*L+2l}q!nC)I4zRy<be70Wa$w4rFAqhdlc<`)y>RhfVw7{%ANnb}7^G;})Uo$1-}#mZte$FZYLYSXLx`CkfcxgDCYsjM5rXHEHK5}>{^{dVZ@_4&B{zvcdicuh;Y-6e{NN)qwlXB99+5L="
    "%Qj>hbmH46lEmpbr2!|~@9lI}_vRE-`cM|8w_ag0ut9t%V6yf=?T+RxQ2^=}E5DDhE+8V(o%1{;WlWa%`y&OnDv}Uh0(3;~4<~k+My7sP*`jLD6odSvyxL3vs1cquT<0@KLrL6&5w4h1pk$LD){R+<0^o8=6aQn_gcki>1F2%Q*!Pu&=9a{S"
    "*YbyVI8lQhzca8Ek5R~+Njwo@SJDmUZ#j?#5jFM8#Asr?{iW*zB6&O3t{8@xqT$}%_ZI@T%K_{w--T!Z`z$~L7d;*ofr$(hXDlBhE{YQ}Wl;$7Pk7}vIPdJE+R=>}`?2X9YNU1$7uz@bcJ~Xr#K`CYQ-s`}p7Bg-<_+apbks=Oj5e?^-BsUS"
    "#`eW+sLPwWtoC?DD7I;lI(sP=GII<OaSeVL6ao8FU+AfzxD|NLR1!LDIG0Idb<KQWyG{kI7QNKVk7XoC;{p!fO;P_|yPv5#bPDHrL68EOLr67@*MfRuy1duKP#pNI*LorV1)cv}7z+QtJmn!X$3+~`2(O&T`Z7X_>8r(EiQ$tTW(O7v`Ct{0"
    "9l)2hVww5#SlhmmAH97Iv^<<!`E+Q3JPO7#(_Dp(gM`B_z3!7dkT>i$(lRep`wcwv1%MsoD^9$%_&+^A%o_D+5VxgA^$&#*dA88fVrOAR!hN%1uQ)I_|E*p-CcPk)6gxH_f<jj`gf1ad#q=oHow`NuS-qX{{u`-5@p7hx@QfI@Yif_&hVIga"
    "dRMPV-~?xxIArf|*bL=W3|`*|UX(*#%8B+-JtL)JHFK3T$9KVd#@u`M;7i)6u*pnKdhs@lYfGIxm(p4$uvY`?#L@VMoL$;Aofw}=K2(iUb04%R^HXSm%Gv%C_YJV1fVoM-V`dS{{|{tJx{FrQ#_5Q&IVyBgsL16nB8XN4F{h7A@FCKq8!pRW"
)
_SBAS_L5I_XB_ADVANCE = (
    "2797 934 3023 3632 1330 4909 4867 1183 3990 6217 1224 1733 2319 3928 2380 841 5049 7027 1197 "
    "7208 8000 152 6762 3745 4723 5502 4796 123 8142 5091 7875 330 5272 4912 374 2045 6616 6321 7605"
)
_SBAS_FIRST = 120
_GALILEO_COUNT = 36
_E5_TABLES: dict[str, tuple[str, int, int]] = {  # start values of register 2, feedback polynomials (ICD table 14, octal)
    "aI": (_E5AI_X2_OCT, 0o40503, 0o50661),
    "aQ": (_E5AQ_X2_OCT, 0o40503, 0o50661),
    "bI": (_E5BI_X2_OCT, 0o64021, 0o51445),
    "bQ": (_E5BQ_X2_OCT, 0o64021, 0o43143),
}

def _oct(table: str, prn: int, what: str) -> int:
    return int(_entry(table, prn, what), 8)


def _entry(table: str, prn: int, what: str) -> str:
    vals = table.split()
    if not 1 <= int(prn) <= len(vals):
        raise ValueError(f"{what} is defined here for PRN 1..{len(vals)}, got {prn}")
    return vals[int(prn) - 1]


def _bits(text: str) -> np.ndarray:
    return np.array([int(c) for c in text], dtype=np.uint8)


def _bipolar(bits: np.ndarray) -> np.ndarray:
    """Logic 0 -> +1, logic 1 -> -1 (the convention of every ICD used here)."""
    out = (1 - 2 * np.asarray(bits, dtype=np.int8)).astype(np.int8)
    out.flags.writeable = False
    return out


def _reverse(value: int, width: int) -> int:
    return int(f"{value:0{width}b}"[::-1], 2)


@njit(cache=True)
def _fibonacci(n: int, state: int, taps: int, width: int) -> np.ndarray:
    """Right-shifting Fibonacci register: output bit 0, feed the parity of ``state & taps`` into the top stage."""
    out = np.empty(n, dtype=np.uint8)
    for i in range(n):
        out[i] = state & 1
        x = state & taps
        p = 0
        while x:
            p ^= x & 1
            x >>= 1
        state = (state >> 1) | (p << (width - 1))
    return out


@njit(cache=True)
def _galois_l2c(n: int, state: int) -> np.ndarray:
    """L2C modular register of IS-GPS-200N figure 3-13 (27 stages), output = last stage."""
    out = np.empty(n, dtype=np.uint8)
    for i in range(n):
        b = state & 1
        out[i] = b
        state = (state >> 1) ^ (0o445112474 * b)
    return out


@cache
def _legendre(n: int) -> np.ndarray:
    seq = np.zeros(n, dtype=np.uint8)
    seq[np.unique(np.arange(1, n, dtype=np.int64) ** 2 % n)] = 1
    return seq


@lru_cache(maxsize=64)
def gps_l2c_code(prn: int, component: str) -> np.ndarray:
    """L2 CM (10230 chips) or CL (767250 chips) at 511.5 kchip/s, +/-1, PRN 1-32."""
    if component not in {"CM", "CL"}:
        raise ValueError("component must be 'CM' or 'CL'")
    table, n = (_L2CM_INIT_OCT, 10_230) if component == "CM" else (_L2CL_INIT_OCT, 767_250)
    return _bipolar(_galois_l2c(n, _oct(table, prn, "GPS L2C")))


@lru_cache(maxsize=256)
def gps_l5_code(prn: int, component: str) -> np.ndarray:
    """L5 I5 or Q5 code, 10230 chips at 10.23 Mchip/s, +/-1. PRN 1-32, or 120-158 (SBAS) for I5."""
    if component not in {"I", "Q"}:
        raise ValueError("component must be 'I' or 'Q'")
    if component == "I" and _SBAS_FIRST <= int(prn) < _SBAS_FIRST + len(_SBAS_L5I_XB_ADVANCE.split()):
        advance = int(_entry(_SBAS_L5I_XB_ADVANCE, int(prn) - _SBAS_FIRST + 1, "SBAS L5"))
    else:
        advance = int(_entry(_L5I_XB_ADVANCE if component == "I" else _L5Q_XB_ADVANCE, prn, "GPS L5"))
    xa = _fibonacci(8190, 0x1FFF, 0b0000000011011, 13)  # 1 + x^9 + x^10 + x^12 + x^13, short-cycled to 8190
    xb = _fibonacci(8191, 0x1FFF, 0b1011011100011, 13)  # 1 + x + x^3 + x^4 + x^6 + x^7 + x^8 + x^12 + x^13
    k = np.arange(10_230)
    return _bipolar(xa[k % 8190] ^ xb[(k + advance) % 8191])


@lru_cache(maxsize=64)
def gps_l1c_code(prn: int, component: str) -> np.ndarray:
    """L1C-P or L1C-D ranging code: Weil code of length 10223 with a 7-chip insertion, 10230 chips, +/-1, PRN 1-32."""
    if component not in {"P", "D"}:
        raise ValueError("component must be 'P' or 'D'")
    weil, ins = (_L1CP_WEIL_IDX, _L1CP_INS_IDX) if component == "P" else (_L1CD_WEIL_IDX, _L1CD_INS_IDX)
    w, p = int(_entry(weil, prn, "GPS L1C")), int(_entry(ins, prn, "GPS L1C"))
    leg = _legendre(10_223)
    code = leg ^ np.roll(leg, -w)
    return _bipolar(np.concatenate([code[: p - 1], _bits("0110100"), code[p - 1 :]]))


@lru_cache(maxsize=64)
def gps_l1c_overlay(prn: int) -> np.ndarray:
    """L1C-O overlay code: 1800 bits at 100 bit/s on the L1C pilot, +/-1, PRN 1-32."""
    poly = _oct(_L1CO_POLY_OCT, prn, "GPS L1C-O")
    init = _oct(_L1CO_INIT_OCT, prn, "GPS L1C-O")
    return _bipolar(_fibonacci(1800, _reverse(init, 11), _reverse(poly >> 1, 11), 11))


@lru_cache(maxsize=128)
def galileo_e1_code(prn: int, component: str) -> np.ndarray:
    """E1-B or E1-C primary memory code, 4092 chips at 1.023 Mchip/s, +/-1, SVID 1-36."""
    if component not in {"B", "C"}:
        raise ValueError("component must be 'B' or 'C'")
    if not 1 <= int(prn) <= _GALILEO_COUNT:
        raise ValueError(f"Galileo codes are tabulated for SVID 1..{_GALILEO_COUNT}, got {prn}")
    raw = base64.b85decode(_E1B_B85 if component == "B" else _E1C_B85)
    return _bipolar(np.unpackbits(np.frombuffer(raw, dtype=np.uint8)[512 * (int(prn) - 1) : 512 * int(prn)])[:4092])


@lru_cache(maxsize=256)
def galileo_e5_code(prn: int, component: str) -> np.ndarray:
    """E5 primary code for ``component`` in ``aI, aQ, bI, bQ``: 10230 chips at 10.23 Mchip/s, +/-1, SVID 1-36."""
    if component not in _E5_TABLES:
        raise ValueError(f"component must be one of {sorted(_E5_TABLES)}")
    table, poly1, poly2 = _E5_TABLES[component]
    x1 = _fibonacci(10_230, 0x3FFF, _reverse(poly1 >> 1, 14), 14)
    x2 = _fibonacci(10_230, _reverse(_oct(table, prn, "Galileo E5"), 14), _reverse(poly2 >> 1, 14), 14)
    return _bipolar(x1 ^ x2)


@lru_cache(maxsize=256)
def galileo_e5_secondary(prn: int, component: str) -> np.ndarray:
    """E5 secondary code, one chip per 1 ms primary period (+/-1): CS20, CS100, CS4 or CS100."""
    if component == "aI":
        return _bipolar(_bits(_E5AI_CS20))
    if component == "bI":
        return _bipolar(_bits(_E5BI_CS4))
    if component not in {"aQ", "bQ"}:
        raise ValueError("component must be one of aI, aQ, bI, bQ")
    text = _entry(_CS100_HEX_E5A if component == "aQ" else _CS100_HEX_E5B, prn, "Galileo E5")
    return _bipolar(_bits(f"{int(text, 16):0100b}"))


@lru_cache(maxsize=64)
def beidou_b1i_code(prn: int) -> np.ndarray:
    """B1I (also B2I) balanced Gold code truncated to 2046 chips at 2.046 Mchip/s, +/-1, PRN 1-63."""
    taps = [int(v) for v in _entry(_B1I_TAPS, prn, "BeiDou B1I").split("-")]
    g1 = _fibonacci(2046, 0b01010101010, 0b10000011111, 11)
    seq = _fibonacci(2046 + 11, 0b01010101010, 0b11111001101, 11)  # stage s of G2 holds output sample k + 11 - s
    g2 = np.zeros(2046, dtype=np.uint8)
    for s in taps:
        g2 ^= seq[11 - s : 11 - s + 2046]
    return _bipolar(g1 ^ g2)


@lru_cache(maxsize=128)
def beidou_b2a_code(prn: int, component: str) -> np.ndarray:
    """B2a data (``D``) or pilot (``P``) primary code, 10230 chips at 10.23 Mchip/s, +/-1, PRN 1-63."""
    if component not in {"D", "P"}:
        raise ValueError("component must be 'D' or 'P'")
    table, t1, t2 = (_B2AD_G2_INIT_OCT, 0b1000100000101, 0b0010100010111) if component == "D" else (_B2AP_G2_INIT_OCT, 0b0010011000001, 0b1000101100011)
    g1 = _fibonacci(8190, 0x1FFF, t1, 13)  # G1 is reset to all ones after 8190 chips
    g2 = _fibonacci(10_230, _oct(table, prn, "BeiDou B2a"), t2, 13)
    return _bipolar(g1[np.arange(10_230) % 8190] ^ g2)


@lru_cache(maxsize=64)
def beidou_b2a_pilot_secondary(prn: int) -> np.ndarray:
    """B2a pilot secondary code: 100 chips cut from a length-1021 Weil code, one per 1 ms, +/-1."""
    w, p = int(_entry(_B2AS_W, prn, "BeiDou B2a")), int(_entry(_B2AS_P, prn, "BeiDou B2a"))
    leg = _legendre(1021)
    k = np.arange(100) + p - 1
    return _bipolar(leg[k % 1021] ^ leg[(k + w) % 1021])


@lru_cache(maxsize=1)
def glonass_st_code() -> np.ndarray:
    """GLONASS standard-accuracy code (all satellites): 511-chip m-sequence ``1 + x^5 + x^9``, 7th stage, +/-1."""
    seq = _fibonacci(511 + 2, 0x1FF, 0b000010001, 9)
    return _bipolar(seq[2:])


@lru_cache(maxsize=64)
def sbas_l1_code(prn: int) -> np.ndarray:
    """SBAS L1 C/A Gold code, +/-1, PRN 120-158 (G2 delays of IS-GPS-200N table 6-I)."""
    delay = int(_entry(_SBAS_G2_DELAY, int(prn) - _SBAS_FIRST + 1, "SBAS (PRN - 119)"))
    # generate_ca_bits(1) = G1 xor (G2 delayed by 5 chips), so the G1 sequence alone recovers any other delay.
    g1 = _fibonacci(1023, 0x3FF, 0b0010000001, 10)
    g2 = np.roll(generate_ca_bits(1) ^ g1, -5)
    return _bipolar(g1 ^ np.roll(g2, delay))


class NavMessage(Protocol):
    """Navigation symbol stream indexed by satellite system time."""

    def symbols(self, first: int, count: int) -> np.ndarray:
        """+/-1 symbols ``first .. first+count-1``; symbol 0 starts at system time 0."""
        ...


@dataclass(frozen=True)
class PseudoRandomSymbols:
    """Reproducible random data symbols for channels whose message structure is not modelled."""

    seed: int
    tag: str
    _BLOCK = 4096

    def symbols(self, first: int, count: int) -> np.ndarray:
        """+/-1 symbols, independent of how reads are split."""
        lo, hi = first // self._BLOCK, (first + max(count, 1) - 1) // self._BLOCK
        parts = [np.random.default_rng(derive_seed(self.seed, "gnss_symbols", self.tag, b)).integers(0, 2, self._BLOCK, dtype=np.int8) for b in range(lo, hi + 1)]
        return _bipolar(np.concatenate(parts)[first - lo * self._BLOCK :][:count])


@dataclass(frozen=True)
class GNSSComponent:
    """One coherent signal component: a complex table spanning one primary code period times per-period +/-1 factors.

    ``overlays`` are secondary codes (one chip per code period); ``data`` are ``(message, periods_per_symbol)`` pairs.
    """

    table: np.ndarray
    overlays: tuple[np.ndarray, ...] = ()
    data: tuple[tuple[NavMessage, int], ...] = ()

    def period_factors(self, first: int, count: int) -> np.ndarray:
        """Product of all secondary codes and data symbols for ``count`` code periods from absolute period ``first``."""
        out = np.ones(count)
        periods = [first + i for i in range(count)]
        for ov in self.overlays:
            out *= ov[[p % ov.size for p in periods]]
        for msg, per in self.data:
            s0 = first // per
            sym = msg.symbols(s0, periods[-1] // per - s0 + 1)
            out *= sym[[p // per - s0 for p in periods]]
        return out


@njit(cache=True, nogil=True)
def _average(table: np.ndarray, factors: np.ndarray, base: int, num: int, den: int, edge0: int, n: int, out: np.ndarray) -> None:
    """Mean of the piecewise-constant signal over ``n`` consecutive sample intervals.

    Interval ``i`` runs from ``(edge0 + i*num)/den`` to ``(edge0 + (i+1)*num)/den`` table steps after step ``base``.
    """
    size = table.size
    a = edge0
    for i in range(n):
        b = a + num
        acc = 0.0 + 0.0j
        pos = a
        step = a // den
        while pos < b:
            end = min((step + 1) * den, b)
            j = base + step
            acc += (end - pos) * factors[j // size] * table[j % size]
            pos = end
            step += 1
        out[i] += acc / num
        a = b


_GRID = 32_768


@dataclass(frozen=True)
class GNSSSignalSource:
    """Random-access unit-power complex baseband of one satellite signal (a ``WaveformSource``).

    ``step_rate_hz`` is the rate of the component tables (chip rate times sub-chips). ``system_seconds`` is the integer
    system time (GPST, GST, BDT or GLONASS time, seconds) at sample 0; symbol and secondary-code phase follow from it.
    Negative sample indices are earlier times, not zeros, because satellites never stop transmitting.
    """

    components: tuple[GNSSComponent, ...]
    step_rate_hz: int
    sample_rate_hz: float
    system_seconds: int
    carrier_hz: float
    name: str = ""
    _ratio: Fraction = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate rates and freeze the exact table-steps-per-sample ratio."""
        if self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        if int(self.system_seconds) != self.system_seconds:
            raise ValueError("system_seconds must be a whole number of seconds")
        ratio = Fraction(int(self.step_rate_hz)) / Fraction(float(self.sample_rate_hz)).limit_denominator(1_000_000)
        if ratio.numerator * 2 * (_GRID + 1) >= 1 << 62:
            raise ValueError("sample rate is too incommensurate with the chip rate for exact arithmetic")
        object.__setattr__(self, "_ratio", ratio)

    def read(self, start: int, count: int) -> np.ndarray:
        """``count`` complex64 samples from absolute sample ``start``; identical for any split of a capture."""
        start, count = int(start), int(count)
        out = np.zeros(count, dtype=np.complex128)
        num, den = self._ratio.numerator, 2 * self._ratio.denominator
        origin = int(self.system_seconds) * int(self.step_rate_hz)
        done = 0
        while done < count:
            k = start + done
            n = min(count - done, _GRID - k % _GRID)
            first_edge = (2 * k - 1) * num  # lower edge of sample k, in table steps times den
            whole, edge0 = divmod(first_edge, den)
            step0 = origin + whole
            for comp in self.components:
                size = comp.table.size
                period0, base = divmod(step0, size)
                last = base + (edge0 + 2 * num * n) // den
                factors = comp.period_factors(period0, last // size + 1)
                _average(comp.table, factors, base, 2 * num, den, edge0, n, out[done : done + n])
            done += n
        return out.astype(np.complex64)


@dataclass(frozen=True)
class GNSSSignalSpec:
    """Catalogue entry of one GNSS signal.

    ``min_power_dbw`` is the interface document's minimum received power of the whole signal near the ground at 5 deg
    elevation (GPS III / BeiDou MEO values where satellite types differ): 3 dBi linear reference antenna, except Galileo
    (0 dBi). ``message`` states what modulates the data channel.
    """

    system: str
    carrier_hz: float
    chip_rate_hz: float
    code_period_s: float
    symbol_rate_hz: float
    modulation: str
    min_rate_hz: float
    min_power_dbw: float
    message: str


GNSS_SIGNALS: dict[str, GNSSSignalSpec] = {
    "GPS_L1CA": GNSSSignalSpec("GPS", 1_575_420_000.0, 1.023e6, 1e-3, 50.0, "BPSK(1)", 2.046e6, -158.5, "LNAV"),
    "GPS_L1C": GNSSSignalSpec("GPS", 1_575_420_000.0, 1.023e6, 1e-2, 100.0, "BOC(1,1) + TMBOC(6,1,4/33)", 4.092e6, -157.0, "pseudo-random (CNAV-2 LDPC not implemented)"),
    "GPS_L2C": GNSSSignalSpec("GPS", 1_227_600_000.0, 0.5115e6, 2e-2, 50.0, "BPSK(1) time-multiplexed CM/CL", 2.046e6, -158.5, "CNAV"),
    "GPS_L5": GNSSSignalSpec("GPS", 1_176_450_000.0, 10.23e6, 1e-3, 100.0, "QPSK(10)", 20.46e6, -154.0, "CNAV"),
    "GAL_E1": GNSSSignalSpec("GAL", 1_575_420_000.0, 1.023e6, 4e-3, 250.0, "CBOC(6,1,1/11)", 4.092e6, -157.25, "I/NAV"),
    "GAL_E5A": GNSSSignalSpec("GAL", 1_176_450_000.0, 10.23e6, 1e-3, 50.0, "QPSK(10)", 20.46e6, -155.25, "F/NAV"),
    "GAL_E5B": GNSSSignalSpec("GAL", 1_207_140_000.0, 10.23e6, 1e-3, 250.0, "QPSK(10)", 20.46e6, -155.25, "I/NAV"),
    "GAL_E5": GNSSSignalSpec("GAL", 1_191_795_000.0, 10.23e6, 1e-3, 250.0, "AltBOC(15,10)", 51.15e6, -152.25, "F/NAV + I/NAV"),
    "BDS_B1I": GNSSSignalSpec("BDS", 1_561_098_000.0, 2.046e6, 1e-3, 50.0, "BPSK(2)", 4.092e6, -163.0, "D1 (MEO/IGSO)"),
    "BDS_B2A": GNSSSignalSpec("BDS", 1_176_450_000.0, 10.23e6, 1e-3, 200.0, "QPSK(10)", 20.46e6, -156.0, "pseudo-random (B-CNAV2 LDPC not implemented)"),
    "GLO_L1OF": GNSSSignalSpec("GLO", _GLONASS_L1_HZ, 0.511e6, 1e-3, 100.0, "BPSK(0.5) FDMA", 1.022e6, -161.0, "GNAV"),
    "SBAS_L1": GNSSSignalSpec("SBAS", 1_575_420_000.0, 1.023e6, 1e-3, 500.0, "BPSK(1)", 2.046e6, -161.0, "SBAS L1"),
    "SBAS_L5": GNSSSignalSpec("SBAS", 1_176_450_000.0, 10.23e6, 1e-3, 500.0, "BPSK(10)", 20.46e6, -158.0, "SBAS L5 (DFMC)"),
}


def glonass_l1of_carrier_hz(channel: int) -> float:
    """L1OF FDMA carrier ``1602 MHz + k * 562.5 kHz`` for frequency number ``k`` in ``-7..+6``."""
    if not -7 <= int(channel) <= 6:  # noqa: PLR2004
        raise ValueError("GLONASS frequency number must be in -7..6")
    return _GLONASS_L1_HZ + int(channel) * _GLONASS_L1_STEP_HZ


def gnss_carrier_hz(signal: str, *, glonass_channel: int = 0) -> float:
    """Carrier frequency of ``signal`` (``glonass_channel`` applies to GLO_L1OF only)."""
    if signal not in GNSS_SIGNALS:
        raise ValueError(f"unknown GNSS signal {signal!r}; choose from {sorted(GNSS_SIGNALS)}")
    return glonass_l1of_carrier_hz(glonass_channel) if signal == "GLO_L1OF" else GNSS_SIGNALS[signal].carrier_hz


# System letter an ephemeris must carry; SBAS L5 orbits are Keplerian with GPS constants, and KeplerEphemeris has no "S".
_RINEX = {"GPS": "G", "GAL": "E", "BDS": "C", "GLO": "R", "SBAS_L1": "S", "SBAS_L5": "G"}
_BOC11 = np.repeat([1.0, -1.0], 6)
_BOC61 = np.tile([1.0, -1.0], 6)


def _e5_altboc_components(prn: int, data_a: NavMessage, data_b: NavMessage) -> tuple[GNSSComponent, ...]:
    """The eight terms of Galileo OS SIS ICD equation 3 on a 12-steps-per-chip grid (8 steps per sub-carrier period)."""
    code = {c: galileo_e5_code(prn, c).astype(np.float64) for c in _E5_TABLES}
    ovl = {c: galileo_e5_secondary(prn, c) for c in _E5_TABLES}
    data = {"aI": ((data_a, 20),), "bI": ((data_b, 4),), "aQ": (), "bQ": ()}
    r2 = math.sqrt(2.0)
    single = 0.5 * np.array([r2 + 1, 1, -1, -r2 - 1, -r2 - 1, -1, 1, r2 + 1])
    product = 0.5 * np.array([1 - r2, 1, -1, r2 - 1, r2 - 1, -1, 1, 1 - r2])
    step = np.arange(12 * 10_230) % 8
    comps = []
    for term, members in (("aI", ("aI",)), ("aQ", ("aQ",)), ("bI", ("bI",)), ("bQ", ("bQ",)), ("aI", ("aQ", "bI", "bQ")), ("aQ", ("aI", "bI", "bQ")), ("bI", ("bQ", "aI", "aQ")), ("bQ", ("bI", "aI", "aQ"))):
        sc = single if len(members) == 1 else product
        side = -1j if term[0] == "a" else 1j
        sub = (1j if term[1] == "Q" else 1.0) * (sc[step] + side * sc[(step - 2) % 8]) / (2.0 * r2)
        chips = np.prod([code[m] for m in members], axis=0)
        comps.append(GNSSComponent(np.repeat(chips, 12) * sub, tuple(ovl[m] for m in members), sum((data[m] for m in members), ())))
    return tuple(comps)


def gnss_signal_source(
    signal: str,
    prn: int,
    *,
    sample_rate_hz: float,
    gps_seconds: int,
    ephemeris: Any | None = None,
    message: NavMessage | None = None,
    glonass_channel: int = 0,
    seed: int = 0,
) -> GNSSSignalSource:
    """Build the signal of one satellite for a scene that starts at absolute GPS second ``gps_seconds``.

    ``ephemeris`` is an ``LNAVEphemeris`` or an ephemeris of ``torchsig.world.orbits`` (``GlonassEphemeris`` for GLO_L1OF,
    ``SbasEphemeris`` for SBAS_L1, else ``KeplerEphemeris``, with system "G" for SBAS_L5) that is encoded into the genuine navigation message.
    ``message`` overrides it, e.g. with an ``SBASL1Message`` that carries corrections.
    With neither, the data channel carries reproducible pseudo-random symbols derived from ``seed``.
    GNSS system times are taken as synchronous with GPST: GST = GPST, BDT = GPST - 14 s, GLONASS time = UTC + 3 h.
    """
    carrier = gnss_carrier_hz(signal, glonass_channel=glonass_channel)
    letter = _RINEX.get(signal) or _RINEX[signal[:3]]
    if ephemeris is not None and (int(ephemeris.prn) != int(prn) or getattr(ephemeris, "system", letter) != letter):
        raise ValueError(f"the ephemeris does not belong to satellite {int(prn)} of {signal}")
    rnd = PseudoRandomSymbols(seed, f"{signal}/{int(prn)}")

    def nav(factory: Callable[[object], NavMessage]) -> NavMessage:
        if message is not None:
            return message
        return rnd if ephemeris is None else factory(ephemeris)

    if int(gps_seconds) != gps_seconds:
        raise ValueError("gps_seconds must be a whole number of seconds")
    t, step = int(gps_seconds), _CHIP
    if sample_rate_hz < GNSS_SIGNALS[signal].min_rate_hz:
        raise ValueError(f"{signal} needs at least {GNSS_SIGNALS[signal].min_rate_hz:.4g} samples/s to avoid folding its main lobes")
    if signal == "GPS_L1CA":
        comps = (GNSSComponent(_bipolar(generate_ca_bits(prn)).astype(np.complex128), data=((nav(LNAVMessage), 20),)),)
    elif signal == "GPS_L1C":
        step = 12 * _CHIP
        tmboc = np.isin(np.arange(10_230) % 33, (0, 4, 6, 29))[:, None]  # IS-GPS-800J section 3.3
        pilot = gps_l1c_code(prn, "P")[:, None] * np.where(tmboc, _BOC61, _BOC11)
        comps = (
            GNSSComponent(0.5 * (gps_l1c_code(prn, "D")[:, None] * _BOC11).ravel().astype(np.complex128), data=((nav(lambda _: rnd), 1),)),
            GNSSComponent(math.sqrt(0.75) * pilot.ravel().astype(np.complex128), (gps_l1c_overlay(prn),)),
        )
    elif signal == "GPS_L2C":
        cm, cl = np.zeros(20_460, dtype=np.complex128), np.zeros(1_534_500, dtype=np.complex128)
        cm[0::2], cl[1::2] = gps_l2c_code(prn, "CM"), gps_l2c_code(prn, "CL")
        comps = (GNSSComponent(cm, data=((nav(lambda e: CNAVMessage(e, "L2C")), 1),)), GNSSComponent(cl))
    elif signal == "GPS_L5":
        step = 10 * _CHIP
        r = math.sqrt(0.5)
        comps = (
            GNSSComponent(r * gps_l5_code(prn, "I").astype(np.complex128), (_bipolar(_bits(_NH10)),), ((nav(lambda e: CNAVMessage(e, "L5")), 10),)),
            GNSSComponent(-1j * r * gps_l5_code(prn, "Q"), (_bipolar(_bits(_NH20)),)),  # Q5 lags I5 by 90 deg
        )
    elif signal == "GAL_E1":
        step = 12 * _CHIP
        a, b = math.sqrt(10 / 22), math.sqrt(1 / 22)
        eb = galileo_e1_code(prn, "B")[:, None] * (a * _BOC11 + b * _BOC61)
        ec = -galileo_e1_code(prn, "C")[:, None] * (a * _BOC11 - b * _BOC61)
        comps = (
            GNSSComponent(eb.ravel().astype(np.complex128), data=((nav(lambda e: INAVMessage(e, "E1B")), 1),)),
            GNSSComponent(ec.ravel().astype(np.complex128), (_bipolar(_bits(_E1C_CS25)),)),
        )
    elif signal in {"GAL_E5A", "GAL_E5B"}:
        step = 10 * _CHIP
        r, x = math.sqrt(0.5), signal[-1].lower()
        msg, per = (nav(FNAVMessage), 20) if x == "a" else (nav(lambda e: INAVMessage(e, "E5B")), 4)
        comps = (
            GNSSComponent(r * galileo_e5_code(prn, x + "I").astype(np.complex128), (galileo_e5_secondary(prn, x + "I"),), ((msg, per),)),
            GNSSComponent(1j * r * galileo_e5_code(prn, x + "Q"), (galileo_e5_secondary(prn, x + "Q"),)),
        )
    elif signal == "GAL_E5":
        if message is not None:
            raise ValueError("GAL_E5 carries two messages; pass ephemeris instead of message")
        step = 120 * _CHIP
        rnd_b = PseudoRandomSymbols(seed, f"{signal}b/{int(prn)}")
        comps = _e5_altboc_components(prn, *((rnd, rnd_b) if ephemeris is None else (FNAVMessage(ephemeris), INAVMessage(ephemeris, "E5B"))))
    elif signal == "BDS_B1I":
        if not 6 <= int(prn) <= 58:  # noqa: PLR2004
            raise ValueError("B1I is implemented for the D1 message of MEO/IGSO satellites, PRN 6..58")
        step, t = 2 * _CHIP, t - 14
        comps = (GNSSComponent(beidou_b1i_code(prn).astype(np.complex128), (_bipolar(_bits(_NH20)),), ((nav(D1Message), 20),)),)
    elif signal == "BDS_B2A":
        step, t = 10 * _CHIP, t - 14
        r = math.sqrt(0.5)
        comps = (
            GNSSComponent(r * beidou_b2a_code(prn, "D").astype(np.complex128), (_bipolar(_bits(_B2AD_SECONDARY)),), ((nav(lambda _: rnd), 5),)),
            GNSSComponent(1j * r * beidou_b2a_code(prn, "P"), (beidou_b2a_pilot_secondary(prn),)),
        )
    elif signal == "GLO_L1OF":
        step, t = 511_000, t + glonass_minus_gps_s(t)
        comps = (GNSSComponent(glonass_st_code().astype(np.complex128), data=((nav(GNAVMessage), 10),)),)
    elif signal == "SBAS_L1":
        comps = (GNSSComponent(sbas_l1_code(prn).astype(np.complex128), data=((nav(SBASL1Message), 2),)),)
    else:  # SBAS_L5
        step = 10 * _CHIP
        comps = (GNSSComponent(gps_l5_code(prn, "I").astype(np.complex128), (_bipolar(_bits("01")),), ((nav(SBASL5Message), 2),)),)
    return GNSSSignalSource(comps, step, float(sample_rate_hz), t, carrier, f"{signal}/{int(prn)}")


def broadcast_clock_model(ephemeris: Any, gps_seconds: int, *, signal: str | None = None) -> ClockModel:
    """Transmit clock whose error equals the broadcast correction, for use as the renderer's ``tx_clock``.

    ``dt_sv = af0 + af1 (t - toc) + af2 (t - toc)^2 + F e sqrt(A) sin E - T`` (IS-GPS-200N 20.3.3.3.3) is expanded to
    second order about scene time 0; the neglected third-order relativistic term stays below 3 ps for 10 minutes.
    ``ephemeris`` is an ``LNAVEphemeris`` (whose ``T_GD`` is always applied) or a ``torchsig.world.orbits`` ephemeris, for
    which ``signal`` selects the entry of ``group_delay_s`` to subtract (``None``: no group delay).
    """
    h = 60.0
    if hasattr(ephemeris, "clock"):
        x = ephemeris.clock(np.array([-h, 0.0, h]) + (gps_seconds - ephemeris.toe_gps_s))[0]
        m, z, p = x - (0.0 if signal is None else ephemeris.group_delay_s[signal])
    else:
        m, z, p = (compute_sv_ecef_and_clock(ephemeris, gps_seconds + d)[1] for d in (-h, 0.0, h))
    return ClockModel(offset_s=float(z), ffo=float(p - m) / (2 * h), drift_per_s=float(p - 2 * z + m) / h**2)


def _primary_replica(signal: str, prn: int) -> tuple[np.ndarray, int]:
    """Complex table and step rate of the component a receiver acquires (data-free sign, no secondary code)."""
    src = gnss_signal_source(signal, prn, sample_rate_hz=GNSS_SIGNALS[signal].min_rate_hz, gps_seconds=0)
    return src.components[0].table, src.step_rate_hz


def _averaged_replicas(table: np.ndarray, steps_per_sample: float, start: np.ndarray, n: int) -> np.ndarray:
    """Means of the periodic replica over ``n`` consecutive sample intervals, the first of row ``m`` from sample position ``start[m]``."""
    turns, steps = np.divmod((start[:, None] + np.arange(n + 1)) * steps_per_sample, table.size)
    total = np.concatenate([[0.0], np.cumsum(table)])
    return np.diff(turns * total[-1] + np.interp(steps, np.arange(total.size), total)) / steps_per_sample


def acquire_gnss(iq: np.ndarray, sample_rate_hz: float, signal: str, prn: int, *, doppler_grid_hz: np.ndarray, noncoherent: int = 1) -> dict[str, float]:
    """FFT code/Doppler search on received IQ centred on the signal's carrier.

    Coherent time is one primary code period. Each correlation takes one zero-padded period of code against two periods of
    signal, so at the right delay no data or secondary-code sign change falls inside it; ``noncoherent`` sums need
    ``noncoherent + 1`` periods of IQ. Returns ``delay_s`` (arrival time of a code epoch, modulo the code period, relative to
    sample 0; the mean over the IQ used, during which it drifts by ``-doppler / carrier``), ``doppler_hz`` and ``peak_to_mean``
    power ratio.
    """
    table, step = _primary_replica(signal, prn)
    fs = float(sample_rate_hz)
    period = fs * table.size / step  # samples per code period, rarely an integer
    n = round(period)
    x = np.asarray(iq, dtype=np.complex128)
    begin = np.arange(noncoherent) * period
    first = np.rint(begin).astype(np.int64)
    pick = first[:, None] + np.arange(2 * n)
    if x.size <= pick[-1, -1]:
        raise ValueError(f"need at least {pick[-1, -1] + 1} samples, got {x.size}")
    x = x[pick]
    # A period starts between two samples, so each replica is shifted by the rounding of its first sample. Replica intervals
    # start, rather than are centred, on the samples: at whole numbers of samples per chip they then end on the chip edges and
    # the correlation peak is a true triangle. This puts the peak half a sample late, which the returned delay takes off.
    ref = np.conj(np.fft.fft(_averaged_replicas(table, step / fs, first - begin, n), 2 * n, axis=1))
    best = (-1.0, 0.0, 0.0, 1.0)
    for fd in np.asarray(doppler_grid_hz, dtype=np.float64):
        w = x * np.exp((-2j * np.pi * fd / fs) * np.arange(2 * n))
        power = np.sum(np.abs(np.fft.ifft(np.fft.fft(w, axis=1) * ref, axis=1)) ** 2, axis=0)
        k = int(np.argmax(power[:n]))
        if power[k] > best[0]:
            early, peak, late = np.sqrt(power[[k - 1, k, k + 1]])
            shift = 0.5 * (late - early) / (peak - min(early, late))  # exact for a triangle; a rounded tip (other rates) costs below 0.1 sample
            best = (float(power[k]), k + float(shift) - 0.5, float(fd), float(np.mean(power[:n])))
    return {"delay_s": best[1] % period / fs, "doppler_hz": best[2], "peak_to_mean": best[0] / best[3]}


_PULL_IN_PERIODS = 40


@njit(cache=True, nogil=True)
def _integral(total: np.ndarray, u: float) -> complex:
    """Integral of the periodic replica from step 0 to position ``u``; ``total`` holds its running sum with a leading zero."""
    size = total.size - 1
    turns = np.floor(u / size)
    v = u - turns * size
    j = min(int(v), size - 1)
    return turns * total[size] + total[j] + (v - j) * (total[j + 1] - total[j])


@njit(cache=True, nogil=True)
def _track(
    x: np.ndarray, fs: float, table: np.ndarray, step_rate: float, carrier: float, tau: float, fd: float, spacing: float, slope: float, bn_pll: float, bn_dll: float, n_out: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Correlate period by period. ``slope`` converts ``(E - L) / (E + L)`` into a timing error in table steps.

    Replicas are averaged over each sample interval like the sources; point samples would be blind to delays below one sample
    when the rate is a small multiple of the chip rate.
    """
    size = table.size
    total = np.zeros(size + 1, dtype=np.complex128)
    total[1:] = np.cumsum(np.conj(table))
    period = size / step_rate
    prompt = np.zeros(n_out, dtype=np.complex128)
    delay = np.zeros(n_out)
    freq = np.zeros(n_out)
    w = bn_pll / 0.53
    k1, k2 = 1.414 * w, w * w
    phase = 0.0  # carrier phase in cycles at the start of the current epoch
    f = fd
    epoch = tau
    for m in range(n_out):
        rate = 1.0 + f / carrier
        length = period / rate
        i0, i1 = int(np.ceil(epoch * fs)), int(np.ceil((epoch + length) * fs))
        if i1 > x.size:
            return prompt[:m], delay[:m], freq[:m]
        e = p = q = 0.0 + 0.0j
        width = rate * step_rate / fs  # table steps per sample
        edge = ((i0 - 0.5) / fs - epoch) * rate * step_rate
        e0, p0, q0 = _integral(total, edge + spacing), _integral(total, edge), _integral(total, edge - spacing)
        for i in range(i0, i1):
            s = x[i] * np.exp(-2j * np.pi * (phase + f * (i / fs - epoch)))
            edge += width
            e1, p1, q1 = _integral(total, edge + spacing), _integral(total, edge), _integral(total, edge - spacing)
            e += s * (e1 - e0)
            p += s * (p1 - p0)
            q += s * (q1 - q0)
            e0, p0, q0 = e1, p1, q1
        prompt[m] = p / ((i1 - i0) * width)
        delay[m] = epoch
        freq[m] = f
        phase += f * length
        err = np.arctan(p.imag / p.real) / (2.0 * np.pi) if p.real != 0.0 else 0.0
        if m < _PULL_IN_PERIODS:  # frequency-locked start on the phase step between periods, blind to sign flips
            turn = p * np.conj(prompt[m - 1]) if m else 0.0j
            if turn.real != 0.0:
                f += np.arctan(turn.imag / turn.real) / (np.pi * length * (m + 1))  # gain 2 / (m + 1) forgets the start as 1 / m^2
            if m == _PULL_IN_PERIODS - 1:
                phase += err
        else:
            phase += k1 * length * err
            f += k2 * length * err
        phase -= np.floor(phase)
        ae, aq = abs(e), abs(q)
        code_err = (ae - aq) / (ae + aq) * slope if ae + aq > 0.0 else 0.0  # table steps, early arrival positive
        epoch += length - 4.0 * bn_dll * length * code_err / step_rate
    return prompt, delay, freq


def track_gnss(
    iq: np.ndarray, sample_rate_hz: float, signal: str, prn: int, *, delay_s: float, doppler_hz: float, glonass_channel: int = 0, pll_bandwidth_hz: float = 18.0, dll_bandwidth_hz: float = 1.0
) -> dict[str, np.ndarray]:
    """Carrier-aided DLL + Costas PLL on the first component of ``signal`` (one update per primary code period).

    ``delay_s``/``doppler_hz`` come from :func:`acquire_gnss`; the Doppler must be right to a quarter of the code repetition
    rate (250 Hz for 1 ms codes, 12.5 Hz for L2C) because the first 40 periods only lock the frequency. Returns per-period ``prompt`` (complex), ``delay_s`` (arrival time of each code epoch in
    receiver time from sample 0) and ``doppler_hz``. Symbol signs carry the usual Costas 180-degree ambiguity.
    """
    table, step = _primary_replica(signal, prn)
    half_chip = 0.5 * step / GNSS_SIGNALS[signal].chip_rate_hz
    # Early and late replicas: half a chip off the peak of a BPSK triangle (one AltBOC side band is one too), or 1/12 chip off
    # the BOC(1,1) peak, whose sides fall three times as fast: 1 - k|x| gives (E - L) / (E + L) = k * error / (1 - k * spacing).
    spacing, slope = (1.0, 3.0) if signal in {"GPS_L1C", "GAL_E1"} else (half_chip, half_chip)
    x = np.ascontiguousarray(iq)
    n_out = int((x.size / float(sample_rate_hz) - delay_s) * step / table.size) + 1
    carrier = gnss_carrier_hz(signal, glonass_channel=glonass_channel)
    prompt, delay, freq = _track(x, float(sample_rate_hz), table, float(step), carrier, float(delay_s), float(doppler_hz), spacing, slope, float(pll_bandwidth_hz), float(dll_bandwidth_hz), n_out)
    return {"prompt": prompt, "delay_s": delay, "doppler_hz": freq}
