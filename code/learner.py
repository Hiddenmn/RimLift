"""Fully convolutional segmentation. Input tensors use pixel units after support scaling."""

from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dataclasses import dataclass
import cv2


class PlainBlock(nn.Module):
    def __init__(self, c, d, batch=False):
        super().__init__()

        def norm():
            return nn.BatchNorm2d(d) if batch else nn.GroupNorm(8, d)

        self.block = nn.Sequential(
            nn.Conv2d(c, d, 3, padding=1, bias=False),
            norm(),
            nn.SiLU(inplace=True),
            nn.Conv2d(d, d, 3, padding=1, bias=False),
            norm(),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class PlainUNet(nn.Module):
    def __init__(self, base=32, batch=False):
        super().__init__()
        c = 1
        for j in range(1, 5):
            d = base * (2 ** (j - 1))
            setattr(self, f"enc{j}", PlainBlock(c, d, batch))
            c = d
        self.bottleneck = PlainBlock(c, c * 2, batch)
        self.pool = nn.MaxPool2d(2)
        for j in range(4, 0, -1):
            d = base * (2 ** (j - 1))
            setattr(self, f"up{j}", nn.ConvTranspose2d(2 * d, d, 2, 2))
            setattr(self, f"dec{j}", PlainBlock(2 * d, d, batch))
        self.head = nn.Conv2d(base, 8, 1)

    def forward(self, x):
        saved = []
        for j in range(1, 5):
            y = getattr(self, f"enc{j}")(x)
            saved.append(y)
            x = self.pool(y)
        x = self.bottleneck(x)
        for j in range(4, 0, -1):
            x = getattr(self, f"up{j}")(x)
            x = getattr(self, f"dec{j}")(torch.cat((x, saved.pop()), 1))
        return self.head(x)


class Block(nn.Module):
    def __init__(self, c, d, stride=1):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv2d(c, d, 3, stride, padding=1, bias=False),
            nn.GroupNorm(d // 8, d),
            nn.SiLU(),
            nn.Conv2d(d, d, 3, padding=1, bias=False),
            nn.GroupNorm(d // 8, d),
        )
        self.shortcut = (
            nn.Conv2d(c, d, 1, stride, bias=False) if c != d or stride != 1 else nn.Identity()
        )

    def forward(self, x):
        return F.silu(self.path(x) + self.shortcut(x))


class ResidualUNet(nn.Module):
    def __init__(self, widths=(24, 48, 96, 160)):
        super().__init__()
        self.down = nn.ModuleList(
            Block(c, d, 1 if i == 0 else 2) for i, (c, d) in enumerate(zip((1,) + widths, widths))
        )
        self.mid = Block(widths[-1], widths[-1])
        self.up = nn.ModuleList(Block(d + c, c) for c, d in reversed(list(zip(widths, widths[1:]))))
        self.head = nn.Conv2d(widths[0], 8, 1)

    def forward(self, x):
        skips = []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
        x = self.mid(skips.pop())
        for layer in self.up:
            x = layer(
                torch.cat((F.interpolate(x, scale_factor=2.0, mode="nearest"), skips.pop()), 1)
            )
        return self.head(x)


def make_net(arch, seed):
    torch.manual_seed(seed)
    if arch == "unet":
        net = PlainUNet()
    elif arch == "lr":
        from readers import LRASPP

        net = LRASPP()
    elif arch == "resbn":
        net = ResidualUNet()
        for mod in net.modules():
            if isinstance(mod, Block):
                for j in [1, 4]:
                    mod.path[j] = nn.BatchNorm2d(mod.path[j].num_channels)
    else:
        raise ValueError(arch)
    return net.to("cuda", memory_format=torch.channels_last)


@dataclass
class Scale:
    rock: float
    unit: float
    polarity: int

    def __call__(self, x):
        return np.clip((x - self.rock) / self.unit, -4.0, 4.0).astype("f4")


def estimate(records):
    m = [
        float(np.median(np.concatenate([r.x[np.minimum(r.y, 3) == k] for r in records])))
        for k in (1, 2, 3)
    ]
    if not np.isfinite(m).all():
        raise ValueError("missing material in calibration")
    return Scale(
        m[0], max(0.005, (abs(m[1] - m[0]) + abs(m[2] - m[0])) / 2), 1 if m[2] > m[0] else -1
    )


def class_weights(support):
    n = sum(np.bincount(s.y.ravel(), minlength=8) for s in support)
    v = (np.maximum(n / n.sum(), 0.001)) ** (-0.4)
    return torch.tensor(v / v.mean(), device="cuda", dtype=torch.float32)


def objective(logit, labels, w, eye, meter=None):
    # Standard weighted cross-entropy and soft Dice, aggregated over each minibatch.
    ll = F.log_softmax(logit.float().permute(0, 2, 3, 1).reshape(-1, 8), dim=-1)
    hot = eye.index_select(0, labels.reshape(-1))
    probs = ll.exp()
    freq = hot.sum(0)
    if meter is not None:
        # Actual numbers of labelled pixels after crop selection and all online transforms.
        meter.copy_(freq)
    ce = -((hot * ll).sum(0) * w).sum() / (freq * w).sum().clamp(min=1.0)
    dice = (2 * (probs * hot).sum(0) + 1.0) / ((probs.sum(0) + freq) + 1.0)
    return ce + 1.0 - dice.mean()


class Crops:
    """Same random stream for every arm. The second half of a mixed batch is reserved for augmentation."""

    def __init__(self, pairs, batch, patch, device="cuda"):
        self.batch = batch
        self.patch = patch
        self.device = device
        assert patch % 8 == 0 and batch % 2 == 0
        self.shape = np.asarray([y.shape for x, y in pairs], dtype=np.int64)
        self.starts = np.r_[0, np.prod(self.shape, 1).cumsum()[:-1]]
        # packed row-major arrays; images need not have the same dimensions
        self.x = torch.from_numpy(np.concatenate([a.ravel() for a, _ in pairs])).to(
            device, dtype=torch.float32
        )
        self.y = torch.from_numpy(np.concatenate([b.ravel() for _, b in pairs])).to(
            device, dtype=torch.uint8
        )
        self.sites = [np.flatnonzero(y.ravel() >= 3) for x, y in pairs]
        self.sy = torch.arange(patch, device=device, dtype=torch.int32)[None, :, None]
        self.sx = torch.arange(patch, device=device, dtype=torch.int32)[None, None, :]
        if len(self.x) >= 2**31 or len(self.x) != len(self.y):
            raise ValueError("bank size")

    def schedule(self, seed, steps, nreal, kind="half"):
        if kind == "fade":
            # Same total exposure as 1:1 mixing. Gradually replace auxiliary
            # slots by real slots, with the same stream for each alternative.
            if steps % 2:
                raise ValueError("fade requires an even schedule")
            real = self.schedule(seed, steps, nreal, "only")
            plans = self.schedule(seed, steps, nreal, "half")
            plans[: steps // 2] = self.schedule(seed, steps, nreal, "tune")[: steps // 2]
            t = (np.arange(steps) + 0.5) / steps
            choose = np.arange(self.batch)[None, :] >= np.rint(t * self.batch)[:, None]
            assert 2 * choose.sum() == self.batch * steps
            return torch.where(torch.as_tensor(choose[:, None, :], device=self.device), plans, real)
        rng = np.random.default_rng(321141 + seed)
        m, p = self.batch, self.patch
        idx = np.empty((steps, m), dtype=np.int64)
        # Independent streams make the real slots invariant to auxiliary pool size.
        u = rng.random((steps, m, 6))
        ix = (u[:, :, 0] * nreal).astype(int)
        idx[:] = ix
        idx[:, m // 2 :] = (nreal + (len(self.shape) - nreal) * u[:, m // 2 :, 0]).astype(int)
        if kind == "only":
            idx[:] = ix
        elif kind == "tune":
            a = steps // 2
            idx[:a, :] = (nreal + (len(self.shape) - nreal) * u[:a, :, 0]).astype(int)
            idx[a:, :] = ix[a:, :]
        elif kind != "half":
            raise ValueError(kind)
        h, w = self.shape[idx].transpose(2, 0, 1)
        top = (u[:, :, 1] * (h - p + 1)).astype(int)
        left = (u[:, :, 2] * (w - p + 1)).astype(int)
        for k, s in enumerate(self.sites):
            if len(s):
                use = (idx == k) & (u[:, :, 3] < 0.5)
                yy, xx = np.divmod(s[(u[:, :, 4][use] * len(s)).astype(int)], self.shape[k, 1])
                top[use] = np.clip(yy - (u[:, :, 1][use] * p).astype(int), 0, h[use] - p)
                left[use] = np.clip(xx - (u[:, :, 2][use] * p).astype(int), 0, w[use] - p)
        d = (u[:, :, 5] * 8).astype(int)
        flip = (d & 1) != 0
        flop = (d & 2) != 0
        rot = (d & 4) != 0
        start = self.starts[idx] + (top + (p - 1) * flip) * w + left + (p - 1) * flop
        ax = w * np.where(flip, -1, 1)
        bx = np.where(flop, -1, 1)
        args = np.stack((start, np.where(rot, bx, ax), np.where(rot, ax, bx)), axis=1)
        return torch.tensor(args, dtype=torch.int32, device=self.device)

    def get(self, code):
        o, a, b = code[:, :, None, None].unbind(0)
        idx = (o + self.sy * a + self.sx * b).flatten()
        shape = (self.batch, 1, self.patch, self.patch)
        return self.x.index_select(0, idx).view(shape), self.y.index_select(0, idx).view(
            shape
        ).long()


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def infer(net, x):
    h, w = x.shape[-2:]
    y = F.pad(x, (0, (-w) % 32, 0, (-h) % 32), mode="reflect")
    with amp():
        z = net(y)
    return z.float()[:, :, :h, :w]


def scores_from(cm):
    cm = np.asarray(cm, dtype=np.float64).reshape(-1, 8, 8).sum(0)
    den = cm.sum(1) + cm.sum(0) - cm.diagonal()
    # The list of scoreable classes depends only on the reference region.
    ious = np.divide(np.diag(cm), den, where=cm.sum(1) > 0, out=np.full_like(den, np.nan)) * 100
    tp = cm[3:, 3:].sum()
    u = cm[3:, :].sum() + cm[:, 3:].sum() - tp
    return dict(
        iou=[float(z) if np.isfinite(z) else None for z in ious],
        oil5=float(np.nanmean(ious[3:])),
        all8=float(np.nanmean(ious)),
        oil=float(100 * tp / max(1, u)),
        type_accuracy=float(100 * np.trace(cm[3:, 3:]) / max(1, tp)),
        oil_bias=float(100 * (cm[:, 3:].sum() - cm[3:].sum()) / max(1, cm[3:].sum())),
    )


def lr_plan(steps, peak, warm):
    i = np.arange(1, steps + 1)
    return peak * np.where(
        i <= warm,
        i / warm,
        0.05 + 0.95 * (0.5 + 0.5 * np.cos(math.pi * (i - warm) / (steps - warm))),
    )


def training_loop(net, forward, feed, steps, peak, weight_decay, report=0, graphs=True, meter=None):
    """Warmup steps really update the model. Capture records one graph but does not execute it."""
    net.train()
    lr = torch.tensor(0.0, device="cuda")
    opt = torch.optim.AdamW(
        net.parameters(), lr=lr, weight_decay=weight_decay, capturable=True, fused=True
    )
    sched = torch.tensor(
        lr_plan(steps, peak, min(80, steps // 5)), device="cuda", dtype=torch.float32
    )

    def update():
        opt.zero_grad(set_to_none=True)
        val = forward()
        val.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 5.0, foreach=True)
        opt.step()
        row = torch.stack((val.detach(), norm.detach()))
        return row if meter is None else torch.cat((row, meter))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        trace = torch.empty(steps, 2 if meter is None else 2 + meter.numel(), device="cuda")
        for j in range(steps):
            feed(j)
            lr.copy_(sched[j])
            if j < 5 or not graphs:
                v = update()
            else:
                if j == 5:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        v = update()
                g.replay()
            trace[j].copy_(v)
            if report and (j + 1) % report == 0:
                print("updates", j + 1, trace[max(0, j - 24) : j + 1].mean(0).tolist(), flush=True)
        check = trace.cpu().numpy()
    torch.cuda.current_stream().wait_stream(stream)
    if not np.isfinite(check).all():
        raise FloatingPointError(f"nonfinite trace {np.where(~np.isfinite(check))[0][:4]}")
    assert int(opt.state[next(net.parameters())]["step"].item()) == steps
    return check


def train(
    net,
    pairs,
    support,
    seed,
    steps,
    batch,
    patch,
    kind="half",
    peak=0.0015,
    report=0,
    graphs=True,
    augment=None,
    crops=None,
):
    if crops is None:
        crops = Crops(pairs, batch, patch)
    w = class_weights(support)
    eye = torch.eye(8, device="cuda")
    tape = crops.schedule(seed, steps, len(support), kind)
    meter = torch.empty(8, dtype=torch.float32, device="cuda")
    code = torch.zeros_like(tape[0])

    def feed(i):
        code.copy_(tape[i])
        if augment is not None:
            augment.feed(i)

    def forward():
        u, v = crops.get(code)
        if augment is not None:
            u, v = augment(u, v)
        with amp():
            z = net(u)
        loss = objective(z, v, w, eye, meter)
        return loss

    return training_loop(net, forward, feed, steps, peak, 1e-4, report, graphs, meter)


def lower(x, y, factor):
    # For a centred box average on intensity and nearest sample on label, match shapes at all sizes.
    if factor == 1:
        return x, y
    u = (-len(x)) % factor
    v = (-x.shape[1]) % factor
    a = cv2.copyMakeBorder(x, 0, u, 0, v, cv2.BORDER_REFLECT_101)
    dst = cv2.resize(a, None, fx=1.0 / factor, fy=1.0 / factor, interpolation=cv2.INTER_AREA)
    if y is None:
        return dst, None
    return dst, y[::factor, ::factor].copy()


@dataclass(frozen=True)
class Settings:
    arch: str = "unet"
    shrink: int = 2
    steps: int = 900
    rate: float = 0.0007
    patch: int = 160
    batch: int = 6
    mixing: str = "half"


def fit(config, real, support, seed, aux=None, warp=None, **kwargs):
    mixed = aux is not None
    pairs = real + aux if mixed else real
    small = [lower(x, y, config.shrink) for x, y in pairs]
    model = make_net(config.arch, seed)
    crops = Crops(small, config.batch, config.patch)
    if warp == "balance":
        from readers import resample

        resample(crops, small, seed)
        warp = None
    elif isinstance(warp, str):
        from mix import Warp

        warp = Warp(warp, seed, config.batch, config.patch)
    trace = train(
        model,
        small,
        support,
        seed,
        config.steps,
        config.batch,
        config.patch,
        kind=config.mixing if mixed else "only",
        peak=config.rate,
        augment=warp,
        crops=crops,
        **kwargs,
    )
    model.eval()
    return model, trace


@torch.inference_mode()
def predict(model, x, f=2):
    h, w = x.shape[-2:]
    if f > 1:
        x = F.pad(x, (0, (-w) % f, 0, (-h) % f), mode="reflect")
        x = F.avg_pool2d(x, f, f)
    z = infer(model, x)
    if f > 1:
        z = F.interpolate(z, scale_factor=f, mode="bilinear", align_corners=False)
    return z[:, :, :h, :w].argmax(1).byte()


def edge_codes(y):
    """Distance 1, 2 or farther to the opposite binary reference material, in the field."""
    oil = (y >= 3).view("u1")
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    near = cv2.morphologyEx(oil, cv2.MORPH_GRADIENT, cross)
    band = cv2.morphologyEx(oil, cv2.MORPH_GRADIENT, cross, iterations=2)
    return 64 * (2 - near - band) + 8 * y


@torch.inference_mode()
def evaluate(net, seq, scale, shrink, record=(), batch=2, objects=False, edge_cache=None):
    """Return scores, per-section counts and only the requested prediction masks."""
    net.eval()
    per = []
    out = {}
    instances = []
    zones = np.zeros((3, 8, 8), np.int64)
    if objects:
        from outcomes import object_counts, values
    for j in range(0, len(seq), batch):
        rows = seq[j : j + batch]
        x = torch.as_tensor(np.stack([scale(t.x) for t in rows]), device="cuda")[:, None]
        masks = predict(net, x, shrink).cpu().numpy()
        for r, p in zip(rows, masks):
            if edge_cache is not None:
                if r.digest not in edge_cache:
                    edge_cache[r.digest] = edge_codes(r.y)
                code = edge_cache[r.digest]
            else:
                code = edge_codes(r.y)
            local = np.bincount((code + p).ravel(), minlength=192).reshape(3, 8, 8)
            zones += local
            per.append(local.sum(axis=0))
            if objects:
                instances.append(object_counts(r.y, p))
            if r.key in record:
                out[r.key] = p.copy()
    if objects:
        return (
            dict(**scores_from(per), **values(per, instances)),
            np.stack(per),
            out,
            np.stack(instances),
            zones,
        )
    return scores_from(per), np.stack(per), out
