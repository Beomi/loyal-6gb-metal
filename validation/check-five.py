"""Independent integer encoder and bit-sliced decoder for five ternary rows."""
from itertools import product
from random import Random

if not __debug__:
    raise SystemExit('Run Python without -O')

def encode(w):
    x, y, z, a, b = [int(t != 0) for t in w]
    p, q, r, s, t = [int(t < 0) for t in w]
    if r:
        if not x:
            p = 1
        elif not y:
            q = 1
        else:
            x, y, z, p = int(not p and q), p, 0, 1
    if not (a or b):
        return 0, 0, z, x, y, p, 1, q
    if a and b:
        return x, y, z, 1, s ^ t, p, q, s
    return x, y, z, 0, a, p, q, s | t

def decode(planes):
    x, y, z, a, b, p, q, c = planes
    empty = q & ~(x | y)
    x |= empty & a
    y |= empty & b
    q &= ~(empty & ~c)
    last = (p & ~x) | (q & ~y)
    full = last & ~z
    m = (x | full, y | full, z | full, (a | b) & ~empty, (a | ~b) & ~empty)
    n = (p ^ (full & ~y), q, last, c, b ^ c)
    return tuple((a & 0xffffffff, b & 0xffffffff) for a, b in zip(m, n))

def verify(rows, act):
    perm = [(i >> 1) | ((i & 1) << 4) for i in range(32)]
    packed = [sum(q << i for i, q in enumerate(bits))
              for bits in zip(*(encode([r[i] for r in rows]) for i in perm))]
    codes = [(act[i] & 255) - (act[i] < 0) for i in perm]
    planes = [sum((q >> j & 1) << i for i, q in enumerate(codes)) for j in range(8)]
    for w, (m, n) in zip(rows, decode(packed)):
        value = sum(bin((q ^ n) & m).count('1') * (-127 if j == 7 else 1 << j)
                    for j, q in enumerate(planes))
        assert value == sum(t * x for t, x in zip(w, act))
        n &= m
        lo = (m & 0x55555555) | ((n << 1) & 0xaaaaaaaa)
        hi = ((m >> 1) & 0x55555555) | (n & 0xaaaaaaaa)
        assert [(v >> j) & 3 for v in (lo, hi) for j in range(0, 32, 2)] == [t & 3 for t in w]

words = list(product((-1,0,1),repeat=5))
codes = [encode(w) for w in words]
assert len(set(codes)) == 243
for i, j in product(range(243), repeat=2):
    planes = [a*0x55555555 | b*0xaaaaaaaa for a,b in zip(codes[i],codes[j])]
    for row,(m,n) in enumerate(decode(planes)):
        assert m == (int(words[i][row]!=0)*0x55555555 | int(words[j][row]!=0)*0xaaaaaaaa)
        assert (n & m) == (int(words[i][row]<0)*0x55555555 | int(words[j][row]<0)*0xaaaaaaaa)
rng = Random(34397)
for q in range(-127, 128):
    verify([[-1]*32, [0]*32, [1]*32, [-1,0]*16, [1,-1]*16], [q]*32)
for _ in range(6000):
    verify([rng.choices((-1,0,1),k=32) for j in range(5)], rng.choices(range(-127,128),k=32))
print('PASS: 243 codes, 59049 neighboring pairs, all 255 signed inputs and 30000 random dots with exact matrix codes')
