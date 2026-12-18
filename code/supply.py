"""All augmentations are materialized as (radiograph, integer label) pairs.

The reader receives only CT. Nothing here executes on an evaluation image.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import corpus, guided, learner, mix, canvas, policy
import storefront as st


@dataclass
class Batch:
    pairs: list | None = None
    warp: str | None = None
    record: dict = field(default_factory=dict)


def summary(batch):
    if not batch.pairs:
        return {}
    vals = []
    hashes = []
    shapes = []
    for x, y in batch.pairs:
        if x.ndim != 2 or x.shape != y.shape or y.dtype != np.uint8 or y.max() > 7:
            raise ValueError("Unexpected training-pair type or dimensions")
        if not np.isfinite(x).all():
            raise ValueError("invalid intensities")
        vals.append(np.bincount(y.ravel(), minlength=8))
        hashes.append(st.signature((x, y)))
        shapes.append(st.signature((np.where(y >= 3, y, 0),)))
    return dict(size=len(vals), pixels=vals, hashes=hashes, oil_geometry=st.fingerprint(shapes))


def views(t, n):
    # At n >= |t| give each support member equal weight where possible.
    # For larger budgets, use a spaced subset of masks for the fixed-mask control.
    return [t[int((i + 0.5) * len(t) / n)] for i in range(n)]


class Bank:
    def __init__(self, e, save=None, cache=None, options=None):
        self.e = e
        self.support = t = corpus.support(e)
        self.scale = learner.estimate(t)
        self.real = [(self.scale(a.x), a.y) for a in t]
        self.seed = e.seed
        self.options = options or {}
        self.n = self.options.get("naux", 8)
        self.save = Path(save) if save else None
        self.cache = cache
        self.renderers = {}
        self.memo = {}
        self.inputs = corpus.inventory(t)
        self.generators = {}
        self.library = None
        self.nested = None

    def renderer(self, key, factory):
        """Fit once per support. No method, reader or evaluation output used in fitting."""
        if key not in self.renderers:
            tic = st.stamp()
            net = factory()
            curve = net.fit()
            seconds = st.stamp() - tic
            net.net.eval()
            info = dict(
                fit_s=seconds,
                trace=np.array([a.mean(0) for a in np.array_split(curve, min(len(curve), 20))]),
                params=sum(p.numel() for p in net.net.parameters()),
                steps=net.steps,
                seed=self.seed,
                weights=st.network_hash(net.net),
            )
            if self.save:
                name = "generator_" + key + ".pt"
                info["sha256"] = st.tensor_file(self.save / name, net.net.state_dict())
            self.renderers[key] = net
            self.generators[key] = info
        return self.renderers[key]

    def fixed(self, key, labels):
        net = self.renderer(
            "mask_" + key,
            lambda: guided.Guided(
                self.real,
                self.seed,
                8,
                key,
                self.options.get("guide_steps", 1600),
                self.options.get("guide_reverse", 24),
            ),
        )
        return guided.sample(net, labels, self.seed), self.generators["mask_" + key]

    def recompose(self, amount=2.0, beta=0.5):
        tag = ("relocate", float(amount), float(beta))
        if tag not in self.memo:
            a, v = canvas.prepare_panels(self.support, self.seed, beta, amount, self.n)
            self.library = v
            self.memo[tag] = (
                a,
                dict(
                    size=len(v),
                    load=amount,
                    power=beta,
                    counts=[len(p.provenance) for p in a],
                    placement_id=st.fingerprint([p.provenance for p in a]),
                ),
            )
        return self.memo[tag]

    def make(self, method):
        if method == "d4":
            return Batch()
        if method in ("elastic", "strong", "style", "balance"):
            return Batch(warp=method)
        if method.startswith("medaug"):
            level = int(method[6:] or "3")
            aux, meta = policy.draw(self.support, self.scale, self.seed, self.n, level)
            return Batch(aux, record=dict(views=meta, level=level))
        if method in ("cutmix", "classmix", "paste", "seal", "plus"):
            rule = dict(cutmix="cut", classmix="class").get(method, method)
            aux, info = mix.draw(self.real, self.seed, rule, self.n)
            return Batch(aux, record=dict(views=info))
        if method in ("fixed", "epsilon"):
            y = [r.y for r in views(self.support, self.n)]
            a, m = self.fixed("v" if method == "fixed" else "eps", y)
            return Batch(a, record=dict(generator=m))
        if method in ("bits", "sequence"):
            import joint

            net = self.renderer(
                method,
                lambda: joint.Joint(
                    self.real,
                    self.seed,
                    method,
                    self.options.get("guide_steps", 1600),
                    self.options.get("guide_reverse", 24),
                ),
            )
            a = net.generate(views(self.real, self.n))
            m = dict(generator=self.generators[method])
            if method == "sequence":
                a, m["painter"] = self.fixed("v", [y for _, y in a])
            return Batch(a, record=m)
        if method in ("material", "material_placed"):
            import material_bridge

            return material_bridge.generate(self, method.endswith("_placed"))
        if method == "inpaint":
            import inpaint

            return inpaint.generate(self)
        if method == "additive":
            ps, lib = canvas.prepare_panels(
                self.support,
                self.seed,
                self.options.get("power", 0.5),
                self.options.get("load", 2) - 1,
                self.n,
                keep=True,
            )
            return Batch(
                [(self.scale(p.intensity), p.labels) for p in ps],
                record=dict(donors=len(lib), added=[len(p.provenance) for p in ps]),
            )
        name, *args = method.split("_")
        if name in ("layout", "wide", "attenuate", "redraw", "screen", "blur"):
            factor = self.options.get("load", 2.0)
            beta = self.options.get("power", 0.5)
            for opt in args:
                if opt.startswith("x"):
                    factor = float(opt[1:])
                elif opt.startswith("b"):
                    beta = float(opt[1:])
                else:
                    raise ValueError(method)
            ps, info = self.recompose(factor, beta)
            if name in ("screen", "blur"):
                import harmonic

                return Batch([harmonic.fix(p, self.scale, name) for p in ps], record=info)
            if name in ("wide", "attenuate"):
                import carry

                radius = self.options.get("context_width", 8)
                aux = carry.backgrounds(
                    self.support, self.library, ps, self.scale, radius, name == "attenuate"
                )
                return Batch(aux, record=dict(**info, radius=radius, feather=name == "attenuate"))
            if name == "layout":
                return Batch([(self.scale(p.intensity), p.labels) for p in ps], record=info)
            a, m = self.fixed("v", [p.labels for p in ps])
            return Batch(a, record=dict(**info, generator=m))
        if name == "fiber":
            import fibre

            return fibre.generate(self, args)
        if name == "graft":
            import graft

            return graft.generate(self, args)
        if name == "lift":
            import posthoc

            return posthoc.generate(self, args)
        raise ValueError(f"Unknown augmentation: {method}")
