"""Sampling plan, independent of all intensities, labels and outcomes.

Run this module without scans to regenerate and verify the episode structure.
Depth is the integer in the original filename. Slice intervals in the protocol
are inclusive. Training data always come from a single rock and a single scan.
"""

from __future__ import annotations
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import numpy as np

CORES = "PBW"
SCANS = dict(P="P", A="P", N6="P", N12="P", B="B", W="W", WM="W")
NAME = dict(
    P="Pak WI",
    A="Pak Oil",
    N6="Pak NPI-006",
    N12="Pak NPI-012",
    B="Bentheimer Core 1",
    W="WF1 base",
    WM="WF1 middle",
)
SPACING = dict(P=13.25, B=3.45, W=5.0)
DOMAIN = dict(P=(1024, 1024), B=(1014, 992), W=(1033, 1030))
RESERVE = dict(P=tuple(range(12, 68)), B=tuple(range(592, 648)), W=tuple(range(684, 740)))
PILOT = dict(P=tuple(range(625, 746, 8)), B=tuple(range(682, 758, 5)), W=tuple(range(809, 960, 10)))
TRANSFER = dict(P=("A", "N6", "N12"), B=(), W=("WM",))
START = 120
END = 520
MASTER = 738205373
PROTOCOL = 1


def scan_test(scan):
    stone = SCANS[scan]
    v = RESERVE[stone]
    return v if scan == stone else v[::4]


def rng_for(core, episode, stream=0):
    # Number of requested labels does not alter the draw or the learner seed.
    ss = np.random.SeedSequence([MASTER, PROTOCOL, CORES.index(core), int(episode), stream])
    return np.random.Generator(np.random.PCG64(ss))


def nested(core, episode):
    """Uniform per stratum at 1/2/4/8/16, with subset inclusion.

    Randomize one position in each of 16 non-overlapping intervals of length
    25, then keep a fair random half in each adjacent pair going backwards.
    Which depth is selected within a pair is independent of the depths drawn.
    """
    r = rng_for(core, episode)
    v = np.arange(START, END, 25) + r.integers(25, size=16)
    out = {16: tuple(map(int, v))}
    for n in [8, 4, 2, 1]:
        v = v[np.arange(0, 2 * n, 2) + r.integers(2, size=n)]
        out[n] = tuple(map(int, v))
    return out


def dense(core, episode, n):
    edges = np.linspace(START, END, n + 1, dtype=int)
    r = rng_for(core, episode, stream=4)
    return tuple(map(int, r.integers(edges[:-1], edges[1:])))


@dataclass(frozen=True)
class Episode:
    core: str
    draw: int
    seed: int
    support: tuple[int, ...]

    @property
    def labels(self):
        return len(self.support)

    @property
    def key(self):
        return f"{self.core}{self.labels:03d}_{self.draw:03d}"

    def verify(self):
        c = self.core
        n = self.labels
        assert c in CORES and n > 0 and self.draw >= 0
        assert len(set(self.support)) == n
        assert all(START <= z < END for z in self.support)
        assert set(self.support).isdisjoint(RESERVE[c] + PILOT[c])
        if n <= 16 and n in (1, 2, 4, 8, 16):
            assert tuple((z - START) // ((END - START) // n) for z in self.support) == tuple(
                range(n)
            )

    def properties(self):
        return dict(key=self.key, **asdict(self))


def episode(c, i, n=4):
    if n not in (1, 2, 4, 8, 16, 32, 64, 104):
        raise ValueError(f"unplanned number of labels: {n}")
    seed = int(rng_for(c, i, stream=1).integers(10**6, 2**30))
    support = nested(c, i)[n] if n <= 16 else dense(c, i, n)
    e = Episode(c, i, seed, support)
    e.verify()
    return e


def support_table(episodes):
    sink = io.StringIO()
    writer = csv.writer(sink, lineterminator="\n")
    writer.writerow(["block", "target", "n", "seed", "position", "slice"])
    for e in episodes:
        for i, z in enumerate(e.support):
            writer.writerow([e.draw, e.core, e.labels, e.seed, i, z])
    return sink.getvalue()


def validate(n=128):
    seen = set()
    for c in CORES:
        assert len(RESERVE[c]) == 56
        assert len(PILOT[c]) == 16
        assert set(PILOT[c]).isdisjoint(RESERVE[c])
        assert all(len(scan_test(q)) == 14 and SCANS[q] == c for q in TRANSFER[c])
        for i in range(n):
            episodes = [episode(c, i, m) for m in (1, 2, 4, 8, 16, 32, 64, 104)]
            for a, b in zip(episodes[:4], episodes[1:5]):
                assert set(a.support).issubset(b.support)
            assert len({a.seed for a in episodes}) == 1
            assert episodes[0].seed not in seen
            seen.add(episodes[0].seed)
        d = min(abs(i - j) for i in range(START, END) for j in RESERVE[c])
        print(c, "minimum training-evaluation separation:", d, "sections;", d * SPACING[c], "um")
    txt = support_table(episode(c, i, m) for i in range(n) for c in CORES for m in (1, 2, 4, 8, 16))
    print("Nested support table SHA256:", hashlib.sha256(txt.encode()).hexdigest())


if __name__ == "__main__":
    validate()
