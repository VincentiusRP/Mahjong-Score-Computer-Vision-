"""Perbaikan tangan: foto yang di-scan selalu tangan menang yang valid.

Kalau tile hasil deteksi tidak membentuk tangan valid, coba ganti satu/dua tile dengan
kelas alternatifnya (kandidat lain di kotak yang sama), lalu pilih kombinasi valid dengan
total confidence tertinggi. Kalau tidak ada yang valid, hasil deteksi dikembalikan apa adanya.

Port Dart: scorer/lib/src/repair.dart (pakai decompose() dari scorer).
"""
from __future__ import annotations

import itertools
from collections import Counter
from functools import lru_cache

from postprocess import Det, iou

SUITS = "msp"
HONORS = ["east", "south", "west", "north", "white", "green", "red"]
ORPHANS = {"1m", "9m", "1s", "9s", "1p", "9p", *HONORS}


def _idx(code: str) -> int:
    if code in HONORS:
        return 27 + HONORS.index(code)
    return SUITS.index(code[1]) * 9 + int(code[0]) - 1


@lru_cache(maxsize=None)
def _melds(counts: tuple, kongs: int, sets: int, pair: int) -> bool:
    """Bisa dipecah jadi `sets` set (tepat `kongs` di antaranya kong) + `pair` pasang?"""
    i = next((k for k, c in enumerate(counts) if c), None)
    if i is None:
        return sets == 0 and pair == 0 and kongs == 0
    c = list(counts)

    def go(*takes, dk=0, ds=0, dp=0):
        cc = c[:]
        for t, n in takes:
            if t >= 34 or cc[t] < n:
                return False
            cc[t] -= n
        return _melds(tuple(cc), kongs - dk, sets - ds, pair - dp)

    if pair and c[i] >= 2 and go((i, 2), dp=1):
        return True
    if sets and kongs and c[i] >= 4 and go((i, 4), dk=1, ds=1):
        return True
    if sets and sets > kongs and c[i] >= 3 and go((i, 3), ds=1):
        return True
    if sets > kongs and i < 27 and i % 9 <= 6 and go((i, 1), (i + 1, 1), (i + 2, 1), ds=1):
        return True
    return False


def is_valid_hand(codes: list[str]) -> bool:
    tiles = [c for c in codes if c != "bunga"]
    n = len(tiles)
    if n < 14 or n > 18:
        return False
    cnt = Counter(tiles)
    if any(v > 4 for v in cnt.values()):
        return False
    counts = [0] * 34
    for t, v in cnt.items():
        counts[_idx(t)] = v
    if _melds(tuple(counts), n - 14, 4, 1):
        return True
    if n == 14:
        if all(v % 2 == 0 for v in cnt.values()):  # tujuh pasang (4 sama = 2 pasang)
            return True
        if set(cnt) == ORPHANS:  # 13 yatim
            return True
    return False


def alternatives(kept: list[Det], candidates: list[Det], iou_thr: float = 0.5, top: int = 3):
    """Untuk tiap kotak terpilih: kelas lain dari kandidat yang menumpuk, conf terbaik per kelas."""
    out = []
    for d in kept:
        best: dict[int, float] = {}
        for c in candidates:
            if c.cls != d.cls and iou(c, d) >= iou_thr:
                best[c.cls] = max(best.get(c.cls, 0.0), c.conf)
        out.append(sorted(best.items(), key=lambda kv: -kv[1])[:top])
    return out


def best_valid(options: list[list[tuple[int, float]]], names, max_changes: int = 2):
    """options[i] = pilihan kelas tile ke-i, urut skor turun (pilihan 0 = tebakan utama).

    Return daftar kelas terpilih: tebakan utama kalau sudah valid, kalau tidak kombinasi valid dengan
    paling banyak `max_changes` tile diganti dan total skor tertinggi. None kalau tidak ada.
    """
    top = [o[0][0] for o in options]
    if is_valid_hand([names[c] for c in top]):
        return top
    base = sum(o[0][1] for o in options)
    for k in range(1, max_changes + 1):
        best = None
        for idxs in itertools.combinations(range(len(options)), k):
            if any(len(options[i]) < 2 for i in idxs):
                continue
            for choice in itertools.product(*(options[i][1:] for i in idxs)):
                score = base + sum(sc - options[i][0][1] for i, (_, sc) in zip(idxs, choice))
                if best is not None and score <= best[0]:
                    continue
                trial = top[:]
                for i, (cls, _) in zip(idxs, choice):
                    trial[i] = cls
                if is_valid_hand([names[c] for c in trial]):
                    best = (score, trial)
        if best:
            return best[1]
    return None


def repair(kept: list[Det], candidates: list[Det], names, max_changes: int = 2) -> list[Det]:
    """Versi satu tahap: alternatif dari kandidat detektor yang menumpuk."""
    options = [[(d.cls, d.conf)] + alt for d, alt in zip(kept, alternatives(kept, candidates))]
    chosen = best_valid(options, names, max_changes)
    if chosen is None:
        return kept
    return [d if c == d.cls else Det(d.x1, d.y1, d.x2, d.y2, dict(o)[c], c)
            for d, c, o in zip(kept, chosen, options)]
