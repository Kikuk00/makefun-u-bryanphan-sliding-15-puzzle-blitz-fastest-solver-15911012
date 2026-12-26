"""Exact 15-puzzle solver: A* with additive (disjoint) pattern databases.

Tiles are partitioned into three groups of five:
    {1,2,5,6,9}, {3,4,7,8,12}, {10,11,13,14,15}
For each group a pattern database holds, for every placement of the group's
tiles plus the blank, the fewest moves of that group's tiles that bring
them home (moves of other tiles cost 0 in that group's abstract space).
Every real move slides exactly one tile, so it is charged to exactly one
group; the sum of the three table values is therefore an admissible
lower bound on the number of moves still needed.  A* expands boards in
order of (moves made + bound), deepest first on ties, and stops only
when the solved board is expanded, so the answer is proven minimal.

Table storage: a group's value always has the same parity as the
Manhattan distance of its tiles and is at least that distance, so the
table stores (value - manhattan) // 2, a small number, nibble-packed,
deflated and base85-encoded in table.txt.  The first two groups are
mirror images of each other, so one table serves both (positions are
mirrored left-right for the second group).  Summing over groups, the
bound is:  total Manhattan distance + 2 * (sum of stored deltas).
"""
import base64
import os
import zlib

ADJ = []
for _c in range(16):
    _r, _col = divmod(_c, 4)
    _a = []
    if _r > 0:
        _a.append(_c - 4)
    if _r < 3:
        _a.append(_c + 4)
    if _col > 0:
        _a.append(_c - 1)
    if _col < 3:
        _a.append(_c + 1)
    ADJ.append(tuple(_a))
ADJ = tuple(ADJ)

MD = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    _g = _t - 1
    for _c in range(16):
        MD[_t][_c] = abs(_c // 4 - _g // 4) + abs(_c % 4 - _g % 4)

# group of each tile: 0 = {1,2,5,6,9}, 1 = {3,4,7,8,12}, 2 = {10,11,13,14,15}
GOF = [0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 2, 2, 1, 2, 2, 2]
POP = [bin(i).count("1") for i in range(16)]


def rank6(a, b, c, d, e, f):
    """Factoradic rank of six distinct cells a..f (table index)."""
    u = 1 << a
    r = a * 360360 + (b - (u & ((1 << b) - 1)).bit_count()) * 24024
    u |= 1 << b
    r += (c - (u & ((1 << c) - 1)).bit_count()) * 1716
    u |= 1 << c
    r += (d - (u & ((1 << d) - 1)).bit_count()) * 132
    u |= 1 << d
    r += (e - (u & ((1 << e) - 1)).bit_count()) * 11
    u |= 1 << e
    r += f - (u & ((1 << f) - 1)).bit_count()
    return r


def load_tables():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "table.txt"), "rb") as fh:
        enc = fh.read().replace(b"\n", b"")
    raw = zlib.decompress(base64.b85decode(enc))
    half = len(raw) // 2
    return raw[:half], raw[half:]


TAB0, TAB1 = load_tables()


def solve(board):
    """Fewest moves to solve one board (list of 16 ints, 0 = blank)."""
    pos = [0] * 16
    packed = 0
    for cell, t in enumerate(board):
        pos[t] = cell
        packed |= t << (4 * cell)
    blank = pos[0]
    man = 0
    for t in range(1, 16):
        man += MD[t][pos[t]]
    if man == 0:
        return 0
    posp = 0
    for t in range(16):
        posp |= pos[t] << (4 * t)
    # initial ranks/masks/deltas; group tile order:
    #   g0: 1,2,5,6,9   g1: 4,3,8,7,12 (mirrored)   g2: 10,11,13,14,15
    pl0 = (pos[1], pos[2], pos[5], pos[6], pos[9])
    pl1 = (pos[4] ^ 3, pos[3] ^ 3, pos[8] ^ 3, pos[7] ^ 3, pos[12] ^ 3)
    pl2 = (pos[10], pos[11], pos[13], pos[14], pos[15])
    m0 = m1 = m2 = 0
    for p in pl0:
        m0 |= 1 << p
    for p in pl1:
        m1 |= 1 << p
    for p in pl2:
        m2 |= 1 << p
    r0 = rank6(pl0[0], pl0[1], pl0[2], pl0[3], pl0[4], blank)
    r1 = rank6(pl1[0], pl1[1], pl1[2], pl1[3], pl1[4], blank ^ 3)
    r2 = rank6(pl2[0], pl2[1], pl2[2], pl2[3], pl2[4], blank)
    dsum = ((TAB0[r0 >> 1] >> ((r0 & 1) << 2)) & 15) \
        + ((TAB0[r1 >> 1] >> ((r1 & 1) << 2)) & 15) \
        + ((TAB1[r2 >> 1] >> ((r2 & 1) << 2)) & 15)
    h0 = man + 2 * dsum
    st = r0 | r1 << 23 | r2 << 46 | m0 << 69 | m1 << 85 | m2 << 101
    # A* frontier bucketed by f = h0 + 2*fi, sub-bucketed by g (deepest first)
    buckets = [[[] for _ in range(64)]]
    buckets[0][0].append((packed, posp, blank, man, st, -1))
    best = {packed: 0}
    tab0 = TAB0
    tab1 = TAB1
    adj = ADJ
    md = MD
    gof = GOF
    pop = POP
    rk6 = rank6
    fi = 0
    while fi < len(buckets):
        bucket = buckets[fi]
        g = 63
        while g >= 0:
            stack = bucket[g]
            if not stack:
                g -= 1
                continue
            packed, posp, blank, man, st, prev = stack.pop()
            if best.get(packed, -1) < g:
                continue
            if man == 0:
                return g
            r0 = st & 0x7FFFFF
            r1 = (st >> 23) & 0x7FFFFF
            r2 = (st >> 46) & 0x7FFFFF
            m0 = (st >> 69) & 0xFFFF
            m1 = (st >> 85) & 0xFFFF
            m2 = (st >> 101) & 0xFFFF
            ng = g + 1
            for cell in adj[blank]:
                if cell == prev:
                    continue
                t = (packed >> (4 * cell)) & 15
                npacked = packed ^ (t << (4 * blank)) ^ (t << (4 * cell))
                if best.get(npacked, 999) <= ng:
                    continue
                nposp = (posp & ~(15 << (4 * t)) & ~15) | (blank << (4 * t)) | cell
                md_t = md[t]
                nman = man + md_t[blank] - md_t[cell]
                gi = gof[t]
                # blank-only rank updates (blank is last in the rank order,
                # so only its digit changes); group gi is recomputed below.
                if cell > blank:
                    dd = cell - blank
                    nr0 = r0 + dd - pop[(m0 >> blank) & ((1 << dd) - 1)]
                    nr2 = r2 + dd - pop[(m2 >> blank) & ((1 << dd) - 1)]
                else:
                    dd = blank - cell
                    nr0 = r0 - dd + pop[(m0 >> cell) & ((1 << dd) - 1)]
                    nr2 = r2 - dd + pop[(m2 >> cell) & ((1 << dd) - 1)]
                c1 = cell ^ 3
                b1 = blank ^ 3
                nr1 = r1 + (c1 - (m1 & ((1 << c1) - 1)).bit_count()) \
                    - (b1 - (m1 & ((1 << b1) - 1)).bit_count())
                nm0, nm1, nm2 = m0, m1, m2
                if gi == 0:
                    nr0 = rk6((nposp >> 4) & 15, (nposp >> 8) & 15,
                                (nposp >> 20) & 15, (nposp >> 24) & 15,
                                (nposp >> 36) & 15, cell)
                    nm0 = m0 ^ (1 << cell) ^ (1 << blank)
                elif gi == 1:
                    nr1 = rk6(((nposp >> 16) & 15) ^ 3, ((nposp >> 12) & 15) ^ 3,
                                ((nposp >> 32) & 15) ^ 3, ((nposp >> 28) & 15) ^ 3,
                                ((nposp >> 48) & 15) ^ 3, c1)
                    nm1 = m1 ^ (1 << c1) ^ (1 << b1)
                else:
                    nr2 = rk6((nposp >> 40) & 15, (nposp >> 44) & 15,
                                (nposp >> 52) & 15, (nposp >> 56) & 15,
                                (nposp >> 60) & 15, cell)
                    nm2 = m2 ^ (1 << cell) ^ (1 << blank)
                ndsum = ((tab0[nr0 >> 1] >> ((nr0 & 1) << 2)) & 15) \
                    + ((tab0[nr1 >> 1] >> ((nr1 & 1) << 2)) & 15) \
                    + ((tab1[nr2 >> 1] >> ((nr2 & 1) << 2)) & 15)
                nf = ng + nman + 2 * ndsum
                nfi = (nf - h0) >> 1
                while nfi >= len(buckets):
                    buckets.append([[] for _ in range(64)])
                nst = nr0 | nr1 << 23 | nr2 << 46 | nm0 << 69 | nm1 << 85 | nm2 << 101
                best[npacked] = ng
                buckets[nfi][ng].append((npacked, nposp, cell, nman, nst, blank))
                if nfi == fi and ng > g:
                    g = ng
        fi += 1
    return -1


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for fn in os.listdir(in_dir):
        if fn.endswith(".in"):
            name = fn
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    answers = []
    for i in range(0, len(nums), 16):
        answers.append(str(solve(nums[i:i + 16])))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
