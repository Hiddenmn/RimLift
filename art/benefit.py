"""Differences in the same eight draws under changes in label budget or reader."""

from __future__ import annotations
import argparse
import csv
from pathlib import Path
import math
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from design import (Page, PRINT, INK, MUTE, GRID, PAPER, TEAL_D, RED, CORE,
                    CORES, METHOD, SHORT, MARK)
from evidence import Results
from cells import BASE, rows

CMAP = LinearSegmentedColormap.from_list(
    "graded", ["#A52E60", "#E89CBA", "#FCFBFA", "#8FD0C4", "#006C68"], N=501
)
COLS = [("labels", n, "u", str(n)) for n in (1, 2, 4, 8, 16)] + [
    ("reader", 4, v, name)
    for v, name in (
        ("native", "Native"),
        ("long", "2,000"),
        ("res", "Residual"),
        ("mobile", "LR-ASPP"),
        ("fade", "Fading"),
    )
]
ROCKS = ("P", "B", "W", "mean")
LABEL = {**CORE, "mean": "Mean"}
ARMS = ("d4", "layout")


def matrix(args):
    d = Results(args.tables, args.out, args.preview)
    x = np.full((2, len(ROCKS), len(COLS)), np.nan)
    rows = []
    n = set()
    for k, (src, count, reader, name) in enumerate(COLS):
        if not d.ready(src, count, reader):
            if args.preview:
                continue
            raise ValueError("missing a comparison")
        for i, c in enumerate(ROCKS):
            obs = d.result("graft", src, c, count, reader)
            n.add(int(obs["draws"]))
            value = float(obs["oil5"])
            for j, method in enumerate(ARMS):
                if method == "d4" and reader == "fade":
                    continue
                t = d.result(method, src, c, count, reader)
                assert t["draws"] == obs["draws"]
                ctrl = float(t["oil5"])
                x[j, i, k] = value - ctrl
                rows.append(
                    dict(
                        labels=count,
                        reader=reader,
                        unit=c,
                        method=method,
                        draws=t["draws"],
                        RimLift=value,
                        control=ctrl,
                        delta=value - ctrl,
                    )
                )
    np.testing.assert_allclose(x[:, 3], x[:, :3].mean(axis=1), rtol=1.0e-8, atol=1.0e-8)
    if not args.preview:
        assert n == {8} and np.isnan(x).sum() == 4 and len(rows) == 76
    if len(rows) == 0:
        raise ValueError("no completed sets")
    return x, rows


def contrast(bg):
    x = np.array(bg[:3])
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    lum = float(x @ np.array([0.2126, 0.7152, 0.0722]))
    if (lum + 0.05) / 0.059 > 4.6:
        return "#0A1821"
    if 1.05 / (lum + 0.05) > 4.5:
        return PAPER
    return "#000000"


def cell(p, ax, i, j, value, x, y, w, h, scale, strong=False):
    if np.isfinite(value):
        if abs(value) > scale:
            raise ValueError("scale too narrow")
        shade = CMAP(.5 + .5 * np.arcsinh(value) / np.arcsinh(scale))
        color = contrast(shade)
        label = f"{value:+.2f}".replace("-", "−") if abs(value) >= .005 else "0.00"
    else:
        label, shade, color = "—", "#F2F4F5", MUTE
    p.rect(x+j*w+.45, y+i*h+.45, w-.9, h-.9, fill=shade, z=-1)
    ax.text(j+.5, i+.5, label, ha="center", va="center", fontsize=8.45,
            color=color, weight="bold" if strong else "normal")


def budget(p, data):
    subset = {(int(r["labels"]),r["method"]):r for r in data
              if r["unit"]=="mean" and r["reader"]=="u"}
    ticks = [1,2,4,8,16]
    left, width = 60.5, 202.5
    a=p.ax(left,5,width,91)
    a.set(xlim=(-.22,4.22), ylim=(26,38.2))
    a.set_ylabel("Oil-type mIoU (%)", fontsize=8.5, labelpad=3)
    a.set_yticks([26,29,32,35,38])
    a.set_xticks(range(5), [str(x) for x in ticks])
    a.set_xlabel("Labelled sections", fontsize=8.1, labelpad=1.3)
    a.grid(axis="y", color=GRID, lw=.45)
    a.tick_params(axis="x",pad=1)
    for j,key in enumerate(("d4","layout","graft")):
        arm,metric = ("d4","RimLift") if key=="graft" else (key,"control")
        scores = [subset.get((n,arm),{}).get(metric,np.nan) for n in ticks]
        a.plot(range(5),scores,c=METHOD[key],marker=MARK[key],ms=4.2,
               lw=1.45 if key=="graft" else 1.05, mew=.85,
               mfc=METHOD[key] if key=="graft" else PAPER,ls=("--","-.","-")[j])
        y=127+j*11.2
        p.text(2, y, SHORT[key], color=METHOD[key], size=8.1, ha="left",
               weight="bold" if key=="graft" else "normal")
        sample=p.ax(41.2,y-4,10.6,8)
        sample.axis("off")
        sample.plot([0,.5,1],[.5]*3,ls=("--","-.","-")[j],marker=MARK[key],
                    markevery=[1],mew=.7,ms=3.7,c=METHOD[key],
                    mfc=METHOD[key] if key=="graft" else PAPER,lw=.9)
        for idx,s in enumerate(scores):
            p.text(left+(idx+.22)*width/4.44,y, f"{s:.2f}",size=8.05,
                   color=TEAL_D if key=="graft" else INK,
                   weight="bold" if key=="graft" else "normal")


def reuse(args, p, data, scale):
    base = {r["unit"]:r for r in data if r["labels"]==4 and r["reader"]=="u"
            and r["method"]=="layout" and r["unit"] in CORES}
    runs = rows(args.tables,"offsite")
    x,y,w,h = 329,32,54,26
    a = p.ax(x,y,w*3,h*3)
    a.set(xlim=(0,3),ylim=(3,0))
    a.axis("off")
    p.text(x+1.5*w,6,"Generator source",size=8.5, weight="bold")
    p.line([(x,14),(x+3*w,14)],MUTE,.58)
    p.text(277,23,"Target",size=8.25, ha="left",weight="bold")
    for i,c in enumerate(CORES):
        p.text(x+(i+.5)*w,23,CORE[c],size=8.4)
        p.text(277,y+(i+.5)*h,CORE[c],size=8.25,ha="left")
        for j,origin in enumerate(CORES):
            if i==j:
                effect=base[c]["delta"]
            else:
                raw=[r for r in runs if r["source"]==c and r["origin"]==origin]
                assert sorted(int(r["block"]) for r in raw)==list(range(8))
                effect=np.mean([float(r["oil5"]) for r in raw])-base[c]["control"]
            cell(p,a,i,j,effect,x,y,w,h,scale,strong=(i==j))
    p.text(384,122, "RimLift − copy (mIoU points)",size=8.3)
    scale_key(p,scale,287,137,193)


def scale_key(p,lim,x,y,w):
    a=p.ax(x,y-3.5,w,7)
    a.imshow(np.linspace(0,1,501)[None,:],cmap=CMAP,aspect="auto",interpolation="nearest")
    a.axis("off")
    for v in (-lim,-3,-1,0,1,3,lim):
        xx=x+w*(.5+.5*np.arcsinh(v)/np.arcsinh(lim))
        label=f"{v:+g}".replace("-","−") if v else "0"
        p.text(xx,y+10.9,label,size=7.4)


def draw(args):
    v,output=matrix(args)
    lim=max(9., math.ceil(np.nanmax(abs(v))*2)/2)
    step=14.2
    origin=180
    p=Page(PRINT,origin+step*5+21)
    budget(p,output)
    if not args.preview:
        reuse(args,p,output,lim)
    columns = (1.5, 277)
    p.panels("ab", columns, 10.5)
    p.panels("cd", columns, 173.1)
    p.line([(271,2),(271,154)], GRID,.65)
    p.line([(2,160),(PRINT-2,160)], INK,.63)
    x0=68
    w=(PRINT-x0-19)/10
    xx=(x0,x0+5*w+17)
    p.text(15,170,"Control",weight="bold",ha="left",size=8.4)
    axes=[]
    for g,start in enumerate(xx):
        for j in range(5):
            label=COLS[5*g+j][3]
            p.text(start+(j+.5)*w,170, ("n = " if not g else "")+label, size=8)
        a=p.ax(start,origin,w*5,step*5)
        a.axis("off")
        a.set(xlim=(0,5),ylim=(5,0))
        axes.append(a)
        for i,(arm,rock) in enumerate(((1,0),(1,1),(1,2),(1,3),(0,3))):
            if g==0 and i<4:
                p.text(19,origin+step*(i+.5),LABEL[ROCKS[rock]],ha="left",
                       weight="bold" if rock==3 else "normal",size=8)
            for j in range(5):
                cell(p,a,i,j,v[arm,rock,5*g+j],start,origin,w,step,lim,rock==3)
        a.axhline(3,color=INK,lw=.63)
        a.axhline(4,color=MUTE,lw=.55)
    p.text(7,origin+step*2,"Copy",size=8,weight="bold",rotation=90)
    p.line([(14,origin),(14,origin+step*4)],MUTE,.6)
    p.group(axes)
    p.text(2,origin+step*4.5,"Measured mean",ha="left",size=7.8,weight="bold")
    p.text(PRINT/2,origin+step*5+11.6,"RimLift − control (mIoU points)",size=8.4)
    name = "Fig6" + ("_check" if args.preview else "")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / (name + ".csv")).open("w", encoding="utf8", newline="") as stream:
        wri = csv.DictWriter(stream, fieldnames=output[0], lineterminator="\n")
        wri.writeheader()
        wri.writerows(output)
    p.save(args.out, name, args.proof or args.preview)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=BASE / "results")
    p.add_argument("--out", type=Path, default=BASE / "derived")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--proof", action="store_true")
    draw(p.parse_args())
