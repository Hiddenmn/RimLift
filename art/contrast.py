"""Display one CT correction using the saved free field and its post-correction.

The two operations start from the very same image. The oil-only row is
computed here. It is not a sample from a separately trained diffusion model.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import matplotlib as mpl
from design import (
    PRINT,
    Page,
    INK,
    TEAL_D,
    TEAL, GOLD, NAVY, tint,
    PAPER,
    RED,
    GRID,
    TONE,
    MUTE,
    bar,
    pixels,
    arrays,
)

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "analysis"))
from levels import lookup, bridge
from verify_tables import check_lock


def observation(folder, fields):
    lock = check_lock()
    _, meta = arrays(fields, "fields")
    assert meta["lock"] == lock["id"]
    assert meta["episode"]["key"] == "B004_000"
    u = folder / "runs" / meta["episode"]["key"] / "u"
    px, _ = lookup(u, "layout", lock["id"])
    pv, mv = lookup(u, "graft_free", lock["id"])
    pp, mp = lookup(u, "graft_post", lock["id"])
    assert mv["generator"]["weights"] == mp["generator"]["weights"]
    x, l = px[0]
    v, y = pv[0]
    a, z = pp[0]
    assert np.array_equal(z, y)
    oil = l >= 3
    assert np.array_equal(oil, y >= 3)
    n, idx = bridge.tube(oil, 2)
    shift = bridge.offset(x[oil].astype(float) - v[oil], oil, idx, n)
    q = v + shift[idx] * oil
    np.testing.assert_allclose(a[idx > 0], (v + shift[idx])[idx > 0], atol=1e-6)
    # Pick the nearest horizontal sequence of three oil and five non-oil
    # pixels. Neither generator output nor any contrast enters this choice.
    roi = meta["boxes"]["flow"]
    r, c, s = [roi[key] for key in ("row", "col", "side")]
    crop = l[r : r + s, c : c + s]
    tiles = np.lib.stride_tricks.sliding_window_view(crop, 8, axis=1)
    i, j = np.where(((tiles >= 3) == (np.arange(8) < 3)).all(2) & (tiles > 0).all(2))
    j += 2
    ix = np.argmin((i - s // 2) ** 2 + (j - s // 2) ** 2)
    i, j = r + int(i[ix]), c + int(j[ix])
    sl = (i, slice(j - 2, j + 6))
    k = idx[i, j]
    g = (idx == k) & oil
    fields = np.stack([m[sl] for m in (v, q, a)])
    b = np.array([m[g].astype(float).mean() for m in (v, q, a)])
    target = x[g].astype(float).mean()
    jump = np.abs(fields[:, 3] - fields[:, 2])
    np.testing.assert_allclose(b[1:], target, atol=1e-6)
    np.testing.assert_allclose(jump[[2]], jump[[0]], atol=1e-6)
    print("edge", i, j, "band", k, "offset", shift[k], "target", target, "jumps", jump)
    assert y[sl].tolist() == [4, 4, 4, 2, 2, 1, 1, 1]
    img = v[i - 12 : i + 12, j - 10 : j + 14]
    patch = y[i-12:i+12, j-10:j+14]
    return meta, img, patch, fields, b, jump


def val(x):
    return f"{x:.3f}".replace("-", "−")


def draw(args):
    meta, img, patch, fields, b, jump = observation(args.runs,args.fields)
    p = Page(PRINT, 172)
    np.testing.assert_array_equal(img[12,8:16],fields[0])
    np.testing.assert_array_equal(patch[12,8:16], [4,4,4,2,2,1,1,1])
    assert set(np.unique(patch)) <= {1,2,4,7}
    lo,hi=meta["window"]
    views=[]
    p.panels("ab", (1.5, 209), 12)
    p.panels("c", (1.5,), 115)
    for i, x in enumerate((14,111)):
        side=90
        a=p.ax(x,5,side,side)
        views.append(a)
        if not i:
            pixels(a,img,(lo,hi))
            bar(a,5)
        else:
            pixels(a,patch,colors=TONE)
        # Native pixel-axis ticks outside the sampled row; no data overlay.
        yy=5+12.5*side/24
        p.line([(x-2.6,yy),(x-.3,yy)],INK,1)
        p.line([(x+side+.3,yy),(x+side+2.6,yy)],INK,1)
        p.line([(x+side/3,99),(x+2*side/3,99)],INK,1.1)
    p.group(views)
    ax=p.ax(243,4,248,77)
    for start,end,idx in ((.5,3.5,4),(3.5,5.5,2),(5.5,8.5,1)):
        ax.axvspan(start,end,facecolor=tint(TONE[idx],.115),lw=0)
    ax.axvline(3.5,ls=(0,(2.3,2.1)),lw=.76,c=MUTE)
    ax.set(xlim=(.5,8.5),ylim=(-1.76,.24))
    ax.set_xticks(np.arange(1,9),np.arange(9,17))
    ax.set_yticks([-1.5,-1,-.5,0])
    ax.set_ylabel("Scaled CT",labelpad=1.8,fontsize=8.3)
    ax.set_xlabel("Column (px)",fontsize=8.2,labelpad=.5)
    ax.tick_params(axis="both",pad=1.1,length=2.2,labelsize=7.55)
    style = [(NAVY,"o",3.5,"-",NAVY),(GOLD,"o",6.4,(0,(3,2)),"none"),
             (TEAL,"D",3.5,"-",TEAL)]
    for i,(colour,m,size,ls,fc) in enumerate(style):
        ax.plot(np.arange(1,9),fields[i],marker=m,ms=size,mfc=fc,mec=colour,
                color=colour,lw=1.0,ls=ls,mew=.94,zorder=(3,5,4)[i])
    top=105.8
    start=83
    w=38.6
    stop=start+w*8
    for first,n,key,idx in [(0,3,"Corner oil",4),(3,2,"Water",2),(5,3,"Rock",1)]:
        cx=start+first*w
        p.rect(cx+.35,top,n*w-.7,12.5,tint(TONE[idx],.55))
        p.text(cx+n*w/2,top+6,key,weight="bold",size=8.1)
    p.text(14,top+6,"Correction",weight="bold",ha="left",size=8.1)
    for x,key in ((418,"Oil mean"),(470,"Edge jump")):
        p.text(x,top+6,key,size=8.1,weight="bold")
    for i,(name,(colour,m,size,ls,fc)) in enumerate(zip(
            ("None","Oil only","Whole band"),style)):
        y=top+21.8+17*i
        a=p.ax(3,y-4.5,17,9)
        a.axis("off")
        a.plot([0,.5,1],[.5]*3,ls=ls,c=colour,marker=m,ms=size,markevery=[1],
               mew=.94,mfc=fc,lw=1.1)
        p.text(26,y,name,ha="left",color=TEAL_D if i==2 else INK,
               size=8.4,weight="bold" if i==2 else "normal")
        for j,num in enumerate(fields[i]):
            k=np.clip((num-lo)/(hi-lo),0,1)
            p.rect(start+j*w+.35,y-8.1,w-.7,16.2,mpl.colormaps["gray"](k))
            p.text(start+(j+.5)*w,y,val(num),size=8.1,color=INK if k>.505 else PAPER)
        p.text(418,y,val(b[i]),size=8.4,weight="bold",color=TEAL_D if i else INK)
        p.text(470,y,val(jump[i]),size=8.4,weight="bold",color=RED if i==1 else INK)
    for x0,x1 in ((2,start-3),(stop+3,PRINT-2)):
        for yy in (top+12.8,169.8):
            p.line([(x0,yy),(x1,yy)],GRID,.62)
    p.save(args.out, "Fig2", args.proof)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for opt in ("runs", "fields", "out"):
        ap.add_argument("--" + opt, type=Path, required=True)
    ap.add_argument("--proof", action="store_true")
    draw(ap.parse_args())
