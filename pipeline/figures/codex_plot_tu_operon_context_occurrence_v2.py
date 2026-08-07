#!/usr/bin/env python3
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

ROOT=Path("/data/szhao_data/03_Bacterial/results/tu_operon_context_annotation_v1/primary_gfffill_mask_occurrence_statistics_v1")
DATA=ROOT/"occurrence_vs_internal_cds.tsv"
OUT=ROOT/"occurrence_rate_ratio_forestplot_v2.png"
ORDER=["tss_proximal_0_49","leader_post_tss","first_cds_start_0_49","terminal_cds_stop_0_49","tts_trailer_proximal_0_49"]
LAB={"tss_proximal_0_49":"TSS downstream","leader_post_tss":"5prime leader","first_cds_start_0_49":"First CDS start","terminal_cds_stop_0_49":"Terminal CDS stop","tts_trailer_proximal_0_49":"TTS trailer"}
SPEC=[("ecoli","E. coli","#0072B2"),("bsubtilis","B. subtilis","#D55E00")]

mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],"font.size":8,"axes.linewidth":0.8,"axes.spines.top":False,"axes.spines.right":False})
with DATA.open(encoding="utf-8") as h:
    rows=list(csv.DictReader(h,delimiter="\t"))
fig,axs=plt.subplots(1,2,figsize=(7.2,3.5),sharey=True)
for ax,(sp,title,col) in zip(axs,SPEC):
    d={r["region"]:r for r in rows if r["species"]==sp}
    y=list(range(len(ORDER)))
    x=[float(d[r]["rate_ratio"]) for r in ORDER]
    lo=[float(d[r]["rr_ci_low"]) for r in ORDER]
    hi=[float(d[r]["rr_ci_high"]) for r in ORDER]
    ax.errorbar(x,y,xerr=[[u-l for u,l in zip(x,lo)],[u-l for u,l in zip(hi,x)]],fmt="o",ms=5.5,color=col,ecolor=col,elinewidth=1.25,capsize=2.5,zorder=3)
    ax.axvline(1,color="#5f6368",lw=1,ls=(0,(3,2)),zorder=1)
    ax.set_xscale("log");ax.set_xlim(0.70,3.20)
    ax.xaxis.set_major_locator(FixedLocator([0.75,1.0,1.5,2.0,3.0]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.75","1","1.5","2","3"]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_yticks(y,[LAB[r] for r in ORDER]);ax.invert_yaxis()
    ax.grid(axis="x",color="#D9D9D9",lw=.6,zorder=0)
    ax.set_title(title,fontsize=10,fontweight="bold",pad=8)
    ax.set_xlabel("Rate ratio vs internal CDS")
axs[0].set_ylabel("Transcript-aware region")
fig.suptitle("Transcript-boundary pause occurrence differs between species",fontsize=12,fontweight="bold",y=1.02)
fig.text(.5,-.02,"Points: occurrence rate ratios; bars: 95% 50-kb block-bootstrap CIs; dashed line: internal CDS",ha="center",va="top",fontsize=7,color="#4d4d4d")
fig.tight_layout()
fig.savefig(OUT,dpi=300,bbox_inches="tight")
