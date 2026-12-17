"""
Schnelle, NumPy-vektorisierte Berechnung der RLE-Dateigroesse gemaess rletest (Format v2).
"""

import numpy as np

HEADER_SIZE = 16  # rletest v2 Container-Header (16 Bytes, segment_size = 0)


def extract_run_lengths(data: bytes, word_bits: int, stride: int) -> np.ndarray:
    """Zerlegt einen Bytestrom MSB-first in Woerter, wendet Stride an und liefert alle Run-Laengen."""
    if word_bits not in (1, 2, 4, 8):
        raise ValueError(f"word_bits muss 1, 2, 4 oder 8 sein, erhalten: {word_bits}")
    if stride < 1:
        raise ValueError(f"stride muss >= 1 sein, erhalten: {stride}")
    if not data:
        return np.empty(0, dtype=np.int64)

    raw = np.frombuffer(data, dtype=np.uint8)
    if word_bits == 8:
        words = raw
    elif word_bits == 4:
        words = np.column_stack((raw >> 4, raw & 0x0F)).ravel()
    elif word_bits == 2:
        words = np.column_stack(
            ((raw >> 6) & 0x03, (raw >> 4) & 0x03, (raw >> 2) & 0x03, raw & 0x03)
        ).ravel()
    else:
        words = np.unpackbits(raw)

    if stride > 1 and words.size > 1:
        step = min(stride, int(words.size))
        strided = np.concatenate([words[offset::step] for offset in range(step)])
    else:
        strided = words

    changes = np.flatnonzero(strided[1:] != strided[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [strided.size]))
    return np.diff(boundaries).astype(np.int64)


def compressed_size_from_runs(
    runs: np.ndarray, word_bits: int, count_bits: int, packbits: bool
) -> int:
    """Berechnet aus vorab extrahierten Run-Laengen die exakte rletest-Container-Groesse in Bytes."""
    if not (2 <= count_bits <= 32):
        raise ValueError(f"count_bits muss zwischen 2 und 32 liegen, erhalten: {count_bits}")
    if runs.size == 0:
        return HEADER_SIZE

    if not packbits:
        if word_bits == 1:
            max_count = (1 << count_bits) - 1
            fields = int(np.sum(1 + 2 * ((runs - 1) // max_count)))
            total_bits = 1 + fields * count_bits
        else:
            max_run = 1 << count_bits
            chunks = int(np.sum((runs + max_run - 1) // max_run))
            total_bits = chunks * (count_bits + word_bits)
        return HEADER_SIZE + (total_bits + 7) // 8

    # PackBitsEngine-Logik (rletest): Runs >= min_run bilden Run-Bloecke, Rest wird in Literal-Bloecke gepackt.
    k = count_bits - 1
    max_literals = 1 << k
    max_run = (1 << k) + 1
    min_run = 2 if word_bits >= 8 else 3

    barriers = np.flatnonzero(runs >= min_run)
    if barriers.size == 0:
        total_lits = int(np.sum(runs))
        n_lit_blocks = (total_lits + max_literals - 1) // max_literals
        total_bits = n_lit_blocks * count_bits + total_lits * word_bits
        return HEADER_SIZE + (total_bits + 7) // 8

    b_lens = runs[barriers]
    b_rem = b_lens % max_run
    n_run_blocks = int(np.sum(b_lens // max_run + (b_rem >= min_run)))
    # Ueberhang eines langen Runs mit Rest < min_run wandert in den nachfolgenden Literal-Abschnitt.
    carry_lits = np.where((b_rem > 0) & (b_rem < min_run), b_rem, 0)

    prefix = np.concatenate(([0], np.cumsum(runs, dtype=np.int64)))
    starts = np.concatenate(([0], barriers + 1))
    ends = np.concatenate((barriers, [runs.size]))
    seg_lits = prefix[ends] - prefix[starts]
    seg_lits[1:] += carry_lits

    pos_lits = seg_lits[seg_lits > 0]
    n_lit_blocks = int(np.sum((pos_lits + max_literals - 1) // max_literals))
    total_lit_words = int(np.sum(pos_lits))
    total_bits = (
        n_run_blocks * (count_bits + word_bits)
        + n_lit_blocks * count_bits
        + total_lit_words * word_bits
    )
    return HEADER_SIZE + (total_bits + 7) // 8


def calculate_rle_size(
    data: bytes, word_bits: int, stride: int, count_bits: int, packbits: bool
) -> int:
    """Berechnet die vollstaendige rletest-Ausgabegroesse (inkl. 16-Byte-Header) in Bytes."""
    runs = extract_run_lengths(data, word_bits, stride)
    return compressed_size_from_runs(runs, word_bits, count_bits, packbits)


def _value_histogram(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Liefert eindeutige Werte und deren Haeufigkeiten (schnell via bincount bis 65536)."""
    if values.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    max_val = int(values.max())
    if max_val <= 65536:
        hist = np.bincount(values)
        nz = np.flatnonzero(hist)
        return nz.astype(np.int64), hist[nz].astype(np.int64)
    uniq, counts = np.unique(values, return_counts=True)
    return uniq.astype(np.int64), counts.astype(np.int64)


def _unpack_words_fast(raw: np.ndarray, word_bits: int) -> np.ndarray:
    """Entpackt Rohbytes MSB-first in Woerter (optimiert fuer wiederholte Stride-Laeufe)."""
    if word_bits == 8:
        return raw
    if word_bits == 4:
        words = np.empty(raw.size * 2, dtype=np.uint8)
        words[0::2] = raw >> 4
        words[1::2] = raw & 0x0F
        return words
    if word_bits == 2:
        words = np.empty(raw.size * 4, dtype=np.uint8)
        words[0::4] = (raw >> 6) & 0x03
        words[1::4] = (raw >> 4) & 0x03
        words[2::4] = (raw >> 2) & 0x03
        words[3::4] = raw & 0x03
        return words
    if word_bits == 1:
        return np.unpackbits(raw)
    raise ValueError(f"word_bits muss 1, 2, 4 oder 8 sein, erhalten: {word_bits}")


def find_optimal_rle_config(
    data: bytes,
    word_bits_list: tuple[int, ...] = (1, 2, 4, 8),
    strides: range | tuple[int, ...] = range(1, 9),
    count_bits_list: range | tuple[int, ...] = range(4, 13),
) -> dict:
    """Sucht exakt ueber den gesamten Parameterraum nach der kleinsten rletest-Dateigroesse."""
    if not data:
        return {
            "compressed_bytes": HEADER_SIZE,
            "word_bits": 8,
            "stride": 1,
            "count_bits": 8,
            "packbits": True,
        }

    raw = np.frombuffer(data, dtype=np.uint8)
    count_list = tuple(count_bits_list)
    min_max_run = (1 << (min(count_list) - 1)) + 1
    best: tuple[int, int, int, int, bool] | None = None

    def update_best(sz: int, w: int, s: int, c: int, pb: bool) -> None:
        nonlocal best
        if best is None or sz < best[0]:
            best = (sz, w, s, c, pb)

    for w in word_bits_list:
        words = _unpack_words_fast(raw, w)
        n_words = words.size
        min_run = 2 if w >= 8 else 3

        for s in strides:
            if s > 1 and n_words > 1:
                step = min(s, n_words)
                strided = np.concatenate([words[o::step] for o in range(step)])
            else:
                strided = words

            changes = np.flatnonzero(strided[1:] != strided[:-1]) + 1
            runs = np.empty(changes.size + 1, dtype=np.int64)
            if changes.size == 0:
                runs[0] = n_words
            else:
                runs[0] = changes[0]
                runs[1:-1] = np.diff(changes)
                runs[-1] = n_words - changes[-1]

            nz, nz_counts = _value_histogram(runs)

            # Classic RLE fuer alle count_bits ueber Run-Histogramm
            for c in count_list:
                if w == 1:
                    max_count = (1 << c) - 1
                    fields = int(np.dot(nz_counts, 1 + 2 * ((nz - 1) // max_count)))
                    total_bits = 1 + fields * c
                else:
                    max_run = 1 << c
                    chunks = int(np.dot(nz_counts, (nz + max_run - 1) // max_run))
                    total_bits = chunks * (c + w)
                update_best(HEADER_SIZE + (total_bits + 7) // 8, w, s, c, False)

            # PackBits RLE fuer alle count_bits
            barriers = np.flatnonzero(runs >= min_run)
            if barriers.size == 0:
                total_lits = n_words
                for c in count_list:
                    max_literals = 1 << (c - 1)
                    n_lit_blocks = (total_lits + max_literals - 1) // max_literals
                    total_bits = n_lit_blocks * c + total_lits * w
                    update_best(HEADER_SIZE + (total_bits + 7) // 8, w, s, c, True)
                continue

            b_lens = runs[barriers]
            b_nz, b_cnt = _value_histogram(b_lens)

            prefix = np.empty(runs.size + 1, dtype=np.int64)
            prefix[0] = 0
            np.cumsum(runs, out=prefix[1:])
            starts = np.empty(barriers.size + 1, dtype=np.int64)
            starts[0] = 0
            starts[1:] = barriers + 1
            ends = np.empty(barriers.size + 1, dtype=np.int64)
            ends[:-1] = barriers
            ends[-1] = runs.size
            base_seg_lits = prefix[ends] - prefix[starts]

            s_nz, s_cnt = _value_histogram(base_seg_lits[base_seg_lits > 0])
            base_total_lits = int(np.dot(s_cnt, s_nz))

            long_mask = b_lens > min_max_run
            has_long = bool(np.any(long_mask))
            long_idx = np.flatnonzero(long_mask) if has_long else None
            long_lens = b_lens[long_idx] if has_long else None

            for c in count_list:
                k = c - 1
                max_literals = 1 << k
                base_lit_blocks = int(np.dot(s_cnt, (s_nz + max_literals - 1) // max_literals))

                if not has_long:
                    n_run_blocks = int(b_lens.size)
                    n_lit_blocks = base_lit_blocks
                    total_lit_words = base_total_lits
                else:
                    max_run = (1 << k) + 1
                    b_rem = b_nz % max_run
                    n_run_blocks = int(np.dot(b_cnt, b_nz // max_run + (b_rem >= min_run)))

                    l_rem = long_lens % max_run
                    carry_mask = (l_rem > 0) & (l_rem < min_run)
                    if np.any(carry_mask):
                        c_idx = long_idx[carry_mask] + 1
                        c_val = l_rem[carry_mask]
                        old_v = base_seg_lits[c_idx]
                        new_v = old_v + c_val
                        old_blocks = np.where(old_v > 0, (old_v + max_literals - 1) // max_literals, 0)
                        new_blocks = (new_v + max_literals - 1) // max_literals
                        n_lit_blocks = base_lit_blocks + int(np.sum(new_blocks - old_blocks))
                        total_lit_words = base_total_lits + int(np.sum(c_val))
                    else:
                        n_lit_blocks = base_lit_blocks
                        total_lit_words = base_total_lits

                total_bits = (
                    n_run_blocks * (c + w)
                    + n_lit_blocks * c
                    + total_lit_words * w
                )
                update_best(HEADER_SIZE + (total_bits + 7) // 8, w, s, c, True)

    assert best is not None
    return {
        "compressed_bytes": best[0],
        "word_bits": best[1],
        "stride": best[2],
        "count_bits": best[3],
        "packbits": best[4],
    }
