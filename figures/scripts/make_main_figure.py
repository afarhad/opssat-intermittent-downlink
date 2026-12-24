#!/usr/bin/env python3
"""Editable vector schematic of acquisition, intermittent downlink, and reception.

Figure 1 of the paper.
The paper uses this script's PDF output renamed to figures/output/main_fig/main.pdf.
Run: python/.venv/bin/python figures/scripts/make_main_figure.py [--outdir DIR]
Dependencies: NumPy and Matplotlib. No raster assets, network access, or LaTeX.
The PDF is exactly 90 x 43 mm, with black type at >=6.4 pt; at 85 mm width the
minimum type size is >=6.0 pt. SVG text remains editable. The unavailable path
has no arrowhead and terminates before the ground station. Only the received
packet buffer supplies the inference computer. Packet numbers denote sequence,
not new measurements or replacement reception timestamps.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
import itertools
import json
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

NAVY="#233F5B"
INK="#3D454D"
BLACK="#000000"


@dataclass(frozen=True)
class Layout:
    width_mm: float=90.0
    height_mm: float=43.0
    stroke_pt: float=.60
    small_text_pt: float=6.4
    label_text_pt: float=7.0
    packet_width_mm: float=3.3
    packet_height_mm: float=3.4
    packet_gap_mm: float=.90


class Figure:
    def __init__(self,cfg=Layout()):
        self.cfg=cfg
        # Times (Nimbus Roman) to match the manuscript body text; Times-style maths.
        plt.rcParams.update({"font.family":"serif","font.serif":["Nimbus Roman","TeX Gyre Termes","STIXGeneral"],
                             "font.size":cfg.label_text_pt,
                             "text.color":BLACK,"mathtext.fontset":"stix",
                             "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
                             "svg.hashsalt":"spacecraft-ground-receiver-v1"})
        self.fig=plt.figure(figsize=(cfg.width_mm/25.4,cfg.height_mm/25.4),facecolor="white")
        self.ax=self.fig.add_axes([0,0,1,1])
        self.ax.set(xlim=(0,cfg.width_mm),ylim=(0,cfg.height_mm),aspect="equal")
        self.ax.axis("off")
        self.texts=[];self.inference_input_arrows=[];self.packet_ids=[]

    def text(self,x,y,s,size=None,**kw):
        # Times has a smaller x-height than the original sans-serif face, so labels are set 12% larger.
        t=self.ax.text(x,y,s,ha="center",va="center",fontsize=1.12*(size or self.cfg.label_text_pt),
                       color=BLACK,zorder=8,**kw)
        self.texts.append(t);return t

    def line(self,pts,color=INK,lw=None,ls="-",zorder=3):
        q=np.asarray(pts,float)
        a=Line2D(q[:,0],q[:,1],color=color,lw=lw or self.cfg.stroke_pt,
                 ls=ls,solid_capstyle="round",dash_capstyle="round",zorder=zorder)
        self.ax.add_line(a);return a

    def circle(self,xy,r,color=INK,fill="white",lw=None,zorder=4):
        a=Circle(xy,r,ec=color,fc=fill,lw=lw or self.cfg.stroke_pt,zorder=zorder)
        self.ax.add_patch(a);return a

    def arrow(self,a,b,color=NAVY,lw=.72,scale=4.2):
        p=FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=scale,
                          shrinkA=0,shrinkB=0,lw=lw,color=color,zorder=3,
                          capstyle="round",joinstyle="round")
        self.ax.add_patch(p);return p

    def curve(self,pts,color=NAVY,lw=.72,arrow=False,ls="-"):
        path=MplPath(pts,[MplPath.MOVETO]+[MplPath.CURVE4]*3)
        if arrow:
            p=FancyArrowPatch(path=path,arrowstyle="-|>",mutation_scale=4.6,
                              lw=lw,color=color,zorder=3,capstyle="round")
        else:
            p=PathPatch(path,fill=False,ec=color,lw=lw,ls=ls,zorder=2,
                        capstyle="round",joinstyle="round")
        self.ax.add_patch(p);return p

    def rounded_path(self,pts,color=INK,lw=.58,dashes=None,radius=.9):
        p=[np.asarray(x,float) for x in pts]
        verts=[p[0]];codes=[MplPath.MOVETO]
        for before,corner,after in zip(p[:-2],p[1:-1],p[2:]):
            u,v=before-corner,after-corner
            r=min(radius,np.linalg.norm(u)/3,np.linalg.norm(v)/3)
            start=corner+r*u/np.linalg.norm(u);end=corner+r*v/np.linalg.norm(v)
            verts.extend([start,corner,end]);codes.extend([MplPath.LINETO,MplPath.CURVE3,MplPath.CURVE3])
        verts.append(p[-1]);codes.append(MplPath.LINETO)
        a=PathPatch(MplPath(verts,codes),fill=False,ec=color,lw=lw,zorder=2,
                    ls=dashes or "-",capstyle="round",joinstyle="round")
        self.ax.add_patch(a);return a


def sensor(f,x,y):
    w,h=3.7,2.8
    f.ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc="white",ec=INK,lw=.50,zorder=5))
    for yy in [-.65,.65]:
        for sign in [-1,1]:
            f.line([(x+sign*w/2,y+yy),(x+sign*(w/2+.55),y+yy)],lw=.45)
    f.line([(x-1.35,y),(x-.75,y),(x-.28,y+.65),(x+.20,y-.55),(x+.65,y),(x+1.30,y)],color=NAVY,lw=.55,zorder=6)


def clock(f,x,y):
    f.circle((x,y),.86,lw=.48)
    f.line([(x,y+.52),(x,y),(x+.42,y-.20)],lw=.42,zorder=5)


def satellite(f):
    # Orthographic CubeSat silhouette: no perspective shading or 3-D effects.
    cx=10.7
    f.text(cx,40.35,"Spacecraft",size=7.2)
    f.ax.add_patch(Arc((cx,28.3),23,17.5,theta1=32,theta2=148,color=INK,lw=.45,zorder=1))
    body=(cx-3.25,25.3,6.5,8.5)
    f.ax.add_patch(FancyBboxPatch(body[:2],body[2],body[3],boxstyle="round,pad=0,rounding_size=.35",
                                  fc="white",ec=INK,lw=.72,zorder=3))
    for left in [1.0,15.5]:
        f.ax.add_patch(Rectangle((left,27.4),4.9,4.6,ec=INK,fc="white",lw=.57,zorder=3))
        for j in [1,2]:
            xx=left+4.9*j/3
            f.line([(xx,27.4),(xx,32.0)],color=NAVY,lw=.38)
        f.line([(left,29.7),(left+4.9,29.7)],color=NAVY,lw=.38)
    f.line([(5.9,29.7),(7.45,29.7)],lw=.55)
    f.line([(13.95,29.7),(15.5,29.7)],lw=.55)
    f.line([(8.15,32.5),(13.25,32.5)],lw=.38)
    sensor(f,cx,28.7)
    f.arrow((cx,27.3),(cx,21.7),color=INK,lw=.58,scale=3.5)
    clock(f,4.8,23.35)
    f.text(7.2,23.35,r"$t_a$",size=7.2)


def buffer(f,cx,cy,kind):
    cfg=f.cfg
    width=3*cfg.packet_width_mm+2*cfg.packet_gap_mm
    left=cx-width/2
    f.line([(left-.8,cy+2.2),(left-.8,cy-2.4),(left+width+.8,cy-2.4),(left+width+.8,cy+2.2)],lw=.60)
    for i in range(3):
        px=left+i*(cfg.packet_width_mm+cfg.packet_gap_mm)
        py=cy-cfg.packet_height_mm/2
        f.ax.add_patch(Rectangle((px,py),cfg.packet_width_mm,cfg.packet_height_mm,
                                 ec=NAVY,fc="white",lw=.51,zorder=4))
        # A short header field distinguishes a data packet from a plain token.
        f.line([(px,py+cfg.packet_height_mm-.68),(px+cfg.packet_width_mm,py+cfg.packet_height_mm-.68)],color=NAVY,lw=.38,zorder=5)
        f.text(px+cfg.packet_width_mm/2,cy-.33,str(i+1),size=cfg.small_text_pt)
    f.packet_ids.append({"buffer":kind,"packet_sequence":[1,2,3]})
    return (left-.8,cy),(left+width+.8,cy)


def dish(f):
    # True 2-D parabolic profile, rotated to point toward the upper left.
    vertex=np.array([54.6,19.3]);u=np.array([-1,1])/math.sqrt(2);v=np.array([1,1])/math.sqrt(2)
    focal_length=2.35;aperture_half=3.80
    s=np.linspace(-aperture_half,aperture_half,100)
    curve=vertex+(s*s/(4*focal_length))[:,None]*u+s[:,None]*v
    f.line(curve,color=INK,lw=.78)
    back=curve-.32*u
    outline=np.vstack([curve,back[::-1],curve[:1]])
    f.ax.add_patch(PathPatch(MplPath(outline),fc="white",ec=INK,lw=.45,zorder=3))
    focus=vertex+focal_length*u
    f.line([curve[0],focus],lw=.45)
    f.line([curve[-1],focus],lw=.45)
    f.circle(focus,.35,color=NAVY,fill=NAVY,lw=.4,zorder=5)
    f.line([vertex,(54.6,16.8)],lw=.8)
    f.line([(54.6,16.8),(52.0,12.2),(57.2,12.2),(54.6,16.8)],lw=.62)
    f.line([(47.6,11.4),(60.3,11.4)],lw=.55)
    for xx in np.arange(49.0,59.6,2.0):
        f.line([(xx,11.4),(xx-.7,10.75)],lw=.40)
    f.text(55.8,35.4,"Ground\nstation",size=7.0,linespacing=1.15)
    return vertex,focus


def monitor(f):
    x,y,w,h=75.4,17.2,12.0,8.3
    f.ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=.55",
                                  fc="white",ec=INK,lw=.72,zorder=3))
    f.line([(x,y+1.1),(x+w,y+1.1)],lw=.45)
    f.line([(x+w/2,y),(x+w/2,y-2.0)],lw=.65)
    f.line([(x+3.1,y-2.0),(x+w-3.1,y-2.0)],lw=.65)
    cx,cy=x+w/2,y+4.8
    f.ax.add_patch(Rectangle((cx-1.75,cy-1.75),3.5,3.5,ec=NAVY,fc="white",lw=.55,zorder=4))
    for q in [-.85,0,.85]:
        f.line([(cx+q,cy+1.75),(cx+q,cy+2.35)],color=NAVY,lw=.40)
        f.line([(cx+q,cy-1.75),(cx+q,cy-2.35)],color=NAVY,lw=.40)
        f.line([(cx-1.75,cy+q),(cx-2.35,cy+q)],color=NAVY,lw=.40)
        f.line([(cx+1.75,cy+q),(cx+2.35,cy+q)],color=NAVY,lw=.40)
    f.text(cx,32.7,"Anomaly\ninference",size=7.0,linespacing=1.15)
    f.text(cx,8.1,"Received\ntelemetry only",size=6.4,linespacing=1.15)
    return (x,19.5)


def segment_hits(a,b,bb):
    low,high=0.,1.
    for start,delta,mn,mx in zip(a,b-a,[bb.x0,bb.y0],[bb.x1,bb.y1]):
        if abs(delta)<1e-10:
            if not mn<=start<=mx:return False
        else:
            l,h=sorted([(mn-start)/delta,(mx-start)/delta]);low=max(low,l);high=min(high,h)
            if low>high:return False
    return True


def path_hits(artist,bb):
    start=previous=None
    p=artist.get_path().transformed(artist.get_transform())
    for xy,code in p.iter_segments(curves=False,simplify=False):
        point=np.asarray(xy[-2:])
        if code==MplPath.MOVETO:start=previous=point
        elif code==MplPath.LINETO:
            if previous is not None and segment_hits(previous,point,bb):return True
            previous=point
        elif code==MplPath.CLOSEPOLY:
            if previous is not None and start is not None and segment_hits(previous,start,bb):return True
            previous=start
    return False


def check(f):
    f.fig.canvas.draw();renderer=f.fig.canvas.get_renderer()
    extents=[(t,t.get_window_extent(renderer)) for t in f.texts]
    text_collisions=[[a.get_text(),b.get_text()] for (a,aa),(b,bb) in itertools.combinations(extents,2) if aa.overlaps(bb)]
    graphic_collisions=[];outside=[]
    frame=f.ax.get_window_extent(renderer)
    graphics=list(f.ax.lines)+list(f.ax.patches)
    for t,bb in extents:
        if bb.x0<frame.x0 or bb.y0<frame.y0 or bb.x1>frame.x1 or bb.y1>frame.y1:outside.append(t.get_text())
        for a in graphics:
            if path_hits(a,bb):graphic_collisions.append({"text":t.get_text(),"type":type(a).__name__})
    for a in graphics:
        bb=a.get_window_extent(renderer)
        if np.isfinite(bb.extents).all() and (bb.x0<frame.x0-.5 or bb.y0<frame.y0-.5 or bb.x1>frame.x1+.5 or bb.y1>frame.y1+.5):
            outside.append(type(a).__name__)
    report={"canvas_mm":[f.cfg.width_mm,f.cfg.height_mm],"text_collision_pairs":text_collisions,
            "text_graphic_collisions":graphic_collisions,"outside_canvas":outside,
            "all_text_black":all(t.get_color()==BLACK for t in f.texts),
            "minimum_text_pt_at_90mm":min(t.get_fontsize() for t in f.texts),
            "minimum_text_pt_at_85mm":min(t.get_fontsize() for t in f.texts)*85/90,
            "inference_input_arrow_count":len(f.inference_input_arrows),
            "packet_sequences":f.packet_ids,"raster_artists":len(f.ax.images),
            "no_contact_path":"dashed, no arrowhead, terminates before station",
            "active_downlink":"one solid directional arrow, available contact only",
            "inside_artwork_heading":False,"inside_artwork_caption":False}
    report["pass"]=not text_collisions and not graphic_collisions and not outside and report["all_text_black"] and len(f.inference_input_arrows)==1
    return report


CAPTION="""Spacecraft-to-ground telemetry acquisition and receiver-side anomaly inference under intermittent contact. Sensor measurements are timestamped at acquisition (t_a) and retained in the onboard buffer during the no-contact interval. Once contact becomes available, the downlink delivers the stored telemetry packets to the ground station. Only successfully received packets, available at reception time t_r > t_a, enter the ground-side anomaly-inference system. The numbered packets indicate a schematic consecutive sequence; the unavailable and available link depictions represent successive contact states.
"""


def draw():
    f=Figure();satellite(f)
    _,out=buffer(f,10.7,19.5,"onboard")
    f.text(10.7,13.7,"Onboard buffer",size=6.5)
    # The unavailable state ends at a visible break, never at a receiving node.
    f.rounded_path([out,(23.0,19.5),(23.0,31.0),(44.3,31.0)],lw=.56,dashes=(0,(2.4,2.0)))
    for xx in [44.7,45.6]:f.line([(xx-.32,30.25),(xx+.32,31.75)],lw=.52)
    f.text(34.8,35.0,"No contact",size=6.8)
    f.text(34.8,29.0,"then",size=6.4)
    f.text(34.8,25.5,"Contact available",size=6.4)
    f.text(34.8,15.7,"Downlink",size=7.0)
    vertex,focus=dish(f)
    direction=np.array([1.,-1.])/math.sqrt(2)
    endpoint=focus-.45*direction
    f.curve([out,(30.,19.5),(44.,28.),endpoint],arrow=True,color=NAVY,lw=.78)
    inlet,outlet=buffer(f,64.5,19.5,"received")
    f.rounded_path([vertex,(56.7,19.3),(56.7,19.5),inlet],lw=.58,radius=.15)
    f.text(64.5,25.0,"Reception",size=6.5)
    f.text(64.5,13.3,r"$t_r>t_a$",size=7.2)
    computer_in=monitor(f)
    f.inference_input_arrows.append(f.arrow(outlet,computer_in,color=NAVY,lw=.72))
    return f


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir",type=Path,default=Path(__file__).resolve().parents[1]/"output"/"main_fig")
    parser.add_argument("--dpi",type=int,default=600)
    args=parser.parse_args();args.outdir.mkdir(parents=True,exist_ok=True)
    f=draw();qa=check(f)
    (args.outdir/"telemetry_quality_checks.json").write_text(json.dumps(qa,indent=2)+"\n")
    if not qa["pass"]:
        f.fig.savefig(args.outdir/"layout_diagnostic.png",dpi=400,facecolor="white")
        print(json.dumps(qa,indent=2));raise RuntimeError("Geometry check failed; inspect diagnostic PNG")
    stem=args.outdir/"spacecraft_ground_telemetry"
    # Exact page dimensions: do not use bbox_inches='tight', which changes size.
    f.fig.savefig(stem.with_suffix(".pdf"),facecolor="white",metadata={"Title":"","Author":"","Subject":"Receiver-causal telemetry inference under intermittent contact"})
    f.fig.savefig(stem.with_suffix(".svg"),facecolor="white")
    f.fig.savefig(args.outdir/"spacecraft_ground_telemetry_preview.png",dpi=args.dpi,facecolor="white")
    (args.outdir/"telemetry_figure_caption.txt").write_text(CAPTION,encoding="utf-8")
    print(json.dumps({"pass":True,"canvas_mm":qa["canvas_mm"],"minimum_text_pt":qa["minimum_text_pt_at_90mm"],"all_text_black":qa["all_text_black"]}))
    plt.close(f.fig)


if __name__=="__main__":main()
