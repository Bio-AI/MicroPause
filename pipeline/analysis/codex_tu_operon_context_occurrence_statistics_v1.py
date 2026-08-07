#!/usr/bin/env python3
from pathlib import Path
from collections import Counter
import csv,gzip,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path("/data/szhao_data/03_Bacterial/results/tu_operon_context_annotation_v1")
OUT=ROOT/"primary_gfffill_mask_occurrence_statistics_v1"
MASK=ROOT/"primary_gfffill_mask_region_intervals_v1.tsv"
N={"ecoli":4641652,"bsubtilis":4215606}
CH={"ecoli":"NC_000913.3","bsubtilis":"NC_000964.3"}
LABEL={"ecoli":"E. coli","bsubtilis":"B. subtilis"}
R=["tss_proximal_0_49","leader_post_tss","first_cds_start_0_49","terminal_cds_stop_0_49","tts_trailer_proximal_0_49","internal_cds"]
K={x:i for i,x in enumerate(R)}
REF="internal_cds"; BLOCK=50000; NBOOT=1000; SEED=42
P={"ecoli":Path("/data/szhao_data/03_Bacterial/results/model_input/shared_summit_201bp_stratified_all_negative_v1/ecoli_shared_summit_positive201_all.tsv"),"bsubtilis":Path("/data/szhao_data/03_Bacterial/species/bsubtilis/results/model_input/shared_summit_201bp_stratified_matched_negative_v1/bsubtilis_shared_summit_positive201_all_annotated.tsv")}
F={"ecoli":[Path("/data/szhao_data/03_Bacterial/SRR1232430/SRR1232430.trimmed.RNAstrand.3end.paraclu_input.tsv"),Path("/data/szhao_data/03_Bacterial/SRR1603659/SRR1603659.trimmed.RNAstrand.3end.paraclu_input.tsv"),Path("/data/szhao_data/03_Bacterial/SRR24324338/SRR24324338.trimmed.RNAstrand.3end.paraclu_input.tsv"),Path("/data/szhao_data/03_Bacterial/SRR24324339/SRR24324339.trimmed.RNAstrand.3end.paraclu_input.tsv"),Path("/data/szhao_data/03_Bacterial/SRR24324340/SRR24324340.trimmed.RNAstrand.3end.paraclu_input.tsv")],"bsubtilis":[Path("/data/szhao_data/03_Bacterial/species/bsubtilis/signals/rna3end_counts_mapq10_v1/SRR1232437.rna3end.counts.tsv.gz"),Path("/data/szhao_data/03_Bacterial/species/bsubtilis/signals/rna3end_counts_mapq10_v1/SRR10987372.rna3end.counts.tsv.gz"),Path("/data/szhao_data/03_Bacterial/species/bsubtilis/signals/rna3end_counts_mapq10_v1/SRR10987373.rna3end.counts.tsv.gz"),Path("/data/szhao_data/03_Bacterial/species/bsubtilis/signals/rna3end_counts_mapq10_v1/SRR10987374.rna3end.counts.tsv.gz")]}

def write(path,rows,fields):
    with open(path,"w",newline="",encoding="utf-8") as h:
        w=csv.DictWriter(h,fieldnames=fields,delimiter="\t",extrasaction="ignore")
        w.writeheader();w.writerows(rows)

def support(sp):
    a={"+":np.zeros(N[sp]+1,dtype=np.uint8),"-":np.zeros(N[sp]+1,dtype=np.uint8)}
    q=[]
    for p in F[sp]:
        rows=reads=bad=dup=0;previous=None
        op=gzip.open if p.suffix==".gz" else open
        with op(p,"rt") as h:
            for line in h:
                if not line.strip() or line.startswith("#"):continue
                x=line.rstrip("\n").split("\t")
                if len(x)<4:bad+=1;continue
                try:pos=int(x[2]);count=int(float(x[3]))
                except ValueError:bad+=1;continue
                if x[0]!=CH[sp] or x[1] not in a or not 1<=pos<=N[sp] or count<=0:
                    bad+=1;continue
                key=(x[1],pos)
                if key==previous:dup+=1
                else:a[x[1]][pos]+=1
                previous=key;rows+=1;reads+=count
        q.append({"species":sp,"file":str(p),"rows":rows,"total_counts":reads,"invalid_rows":bad,"adjacent_duplicate_positions":dup})
    return a,q

def mask_codes(sp,rows):
    c={"+":np.full(N[sp]+1,255,dtype=np.uint8),"-":np.full(N[sp]+1,255,dtype=np.uint8)}
    for r in rows:
        if r["species"]!=sp:continue
        lo,hi=int(r["start_1based"]),int(r["end_1based"]);v=c[r["strand"]][lo:hi+1]
        if np.any(v!=255):raise RuntimeError(f"overlap in final mask: {sp} {r}")
        v[:]=K[r["region"]]
    return c

def coverage_blocks(sp,s,c):
    nb=math.ceil(N[sp]/BLOCK);out=np.zeros((nb,len(R)),dtype=np.int64)
    for st in "+-":
        pos=np.flatnonzero(s[st]>=1);pos=pos[pos>0];code=c[st][pos];keep=code<len(R)
        pos,code=pos[keep],code[keep];block=(pos-1)//BLOCK
        out+=np.bincount(block*len(R)+code,minlength=nb*len(R)).reshape(nb,len(R))
    return out

def bh(p):
    p=np.asarray(p,float);q=np.full(len(p),np.nan);ok=np.flatnonzero(np.isfinite(p))
    order=ok[np.argsort(p[ok])];m=len(order);run=1.0
    for rev,j in enumerate(order[::-1],1):
        rank=m-rev+1;run=min(run,p[j]*m/rank);q[j]=run
    return q

def boot_and_tests(sp,count,cov):
    nb=count.shape[0];rng=np.random.default_rng(SEED)
    rates=np.full((NBOOT,len(R)),np.nan);logs=np.full((NBOOT,len(R)-1),np.nan)
    refi=K[REF]
    for i in range(NBOOT):
        take=rng.integers(0,nb,size=nb);num=count[take].sum(0);den=cov[take].sum(0)
        rates[i]=np.divide(num*1000.0,den,out=np.full(len(R),np.nan),where=den>0)
        for j in range(len(R)-1):
            if rates[i,j]>0 and rates[i,refi]>0:logs[i,j]=math.log(rates[i,j]/rates[i,refi])
    obs=count.sum(0)/cov.sum(0)*1000.0
    rate_ci=np.percentile(rates,[2.5,97.5],axis=0)
    cmp=[]
    for j,r in enumerate(R):
        if r==REF:continue
        b=logs[:,j if j<refi else j-1];b=b[np.isfinite(b)]
        rr=obs[j]/obs[refi] if obs[j]>0 and obs[refi]>0 else math.nan
        lo,hi=(np.exp(np.percentile(b,[2.5,97.5])) if len(b) else (math.nan,math.nan))
        se=float(np.std(b,ddof=1)) if len(b)>1 else math.nan
        p=math.erfc(abs(math.log(rr))/se/math.sqrt(2.0)) if np.isfinite(rr) and se>0 else math.nan
        cmp.append({"species":sp,"contrast":f"{r} vs {REF}","region":r,"reference":REF,"rate_ratio":rr,"rr_ci_low":lo,"rr_ci_high":hi,"log_rate_ratio":math.log(rr) if np.isfinite(rr) else math.nan,"bootstrap_logRR_se":se,"wald_p_value":p,"n_bootstrap_valid":len(b)})
    return obs,rate_ci,cmp

def plot(comparisons,path):
    order=["tss_proximal_0_49","leader_post_tss","first_cds_start_0_49","terminal_cds_stop_0_49","tts_trailer_proximal_0_49"]
    pretty={"tss_proximal_0_49":"TSS downstream","leader_post_tss":"5prime leader","first_cds_start_0_49":"First CDS start","terminal_cds_stop_0_49":"Terminal CDS stop","tts_trailer_proximal_0_49":"TTS trailer"}
    fig,axs=plt.subplots(1,2,figsize=(10,4.8),sharey=True)
    for ax,sp,col in zip(axs,["ecoli","bsubtilis"],["#008C76","#E36A5C"]):
        d={x["region"]:x for x in comparisons if x["species"]==sp};y=np.arange(len(order))
        x=np.array([d[r]["rate_ratio"] for r in order]);lo=np.array([d[r]["rr_ci_low"] for r in order]);hi=np.array([d[r]["rr_ci_high"] for r in order])
        ax.errorbar(x,y,xerr=np.vstack([x-lo,hi-x]),fmt="o",color=col,ecolor=col,capsize=3,lw=1.5)
        ax.axvline(1,color="#666666",ls="--",lw=1);ax.set_xscale("log");ax.set_title(LABEL[sp],fontweight="bold")
        ax.set_xlabel("Occurrence rate ratio vs internal CDS")
        ax.set_yticks(y,[pretty[r] for r in order]);ax.invert_yaxis();ax.grid(axis="x",alpha=.25)
    axs[0].set_ylabel("Transcript-aware region")
    fig.suptitle("Pause occurrence across transcript-aware regions",fontweight="bold",y=1.02)
    fig.tight_layout();fig.savefig(path,dpi=300,bbox_inches="tight");plt.close(fig)

def main():
    if OUT.exists() or OUT.is_symlink():raise RuntimeError(f"Refusing to overwrite {OUT}")
    OUT.mkdir()
    with MASK.open(encoding="utf-8") as h:maskrows=list(csv.DictReader(h,delimiter="\t"))
    all_summary=[];all_cmp=[];all_block=[];all_assign=[];all_fileqc=[];all_qc=[]
    for sp in N:
        s,fileqc=support(sp);all_fileqc+=fileqc
        if any(x["invalid_rows"] or x["adjacent_duplicate_positions"] for x in fileqc):raise RuntimeError(f"count QC failure {sp}")
        codes=mask_codes(sp,maskrows);cov=coverage_blocks(sp,s,codes);nb=cov.shape[0];count=np.zeros_like(cov)
        total=evaluable=assigned=0
        with P[sp].open(encoding="utf-8") as h:
            for r in csv.DictReader(h,delimiter="\t"):
                total+=1;pos=int(r["shared_summit_1based"]);st=r["strand"]
                if r["chrom"]!=CH[sp] or st not in s or not 1<=pos<=N[sp]:raise RuntimeError(f"invalid formal pause {sp} {r.get('window_id')}")
                exact=int(s[st][pos]);code=int(codes[st][pos]);reg=R[code] if code<len(R) else "unassigned";include=exact>=1 and code<len(R)
                if exact>=1:evaluable+=1
                if include:
                    assigned+=1;count[(pos-1)//BLOCK,code]+=1
                all_assign.append({"species":sp,"window_id":r["window_id"],"event_id":r["event_id"],"strand":st,"shared_summit_1based":pos,"exact_position_sample_support":exact,"region":reg,"included_in_occurrence":int(include)})
        obs,ci,cmp=boot_and_tests(sp,count,cov);all_cmp+=cmp
        for j,r in enumerate(R):
            all_summary.append({"species":sp,"region":r,"pause_count_evaluable":int(count[:,j].sum()),"covered_positions_ge1_sample":int(cov[:,j].sum()),"occurrence_per_1000_covered":obs[j],"rate_ci_low":ci[0,j],"rate_ci_high":ci[1,j],"n_50kb_blocks":nb,"n_blocks_with_covered_positions":int((cov[:,j]>0).sum()),"bootstrap_resamples":NBOOT,"bootstrap_seed":SEED})
        for b in range(nb):
            for j,r in enumerate(R):all_block.append({"species":sp,"block_id":b,"block_start_1based":b*BLOCK+1,"block_end_1based":min(N[sp],(b+1)*BLOCK),"region":r,"covered_positions_ge1_sample":int(cov[b,j]),"pause_count_evaluable":int(count[b,j])})
        all_qc += [{"species":sp,"metric":"formal_positive_rows","value":total},{"species":sp,"metric":"formal_evaluable_pause_rows_exact_support_ge1","value":evaluable},{"species":sp,"metric":"formal_evaluable_assigned_to_six_regions","value":assigned},{"species":sp,"metric":"formal_evaluable_unassigned_or_outside_six_regions","value":evaluable-assigned}]
    q=bh([x["wald_p_value"] for x in all_cmp])
    for x,v in zip(all_cmp,q):x["bh_q_value_global_10_contrasts"]=v
    write(OUT/"occurrence_summary.tsv",all_summary,["species","region","pause_count_evaluable","covered_positions_ge1_sample","occurrence_per_1000_covered","rate_ci_low","rate_ci_high","n_50kb_blocks","n_blocks_with_covered_positions","bootstrap_resamples","bootstrap_seed"])
    write(OUT/"occurrence_vs_internal_cds.tsv",all_cmp,["species","contrast","region","reference","rate_ratio","rr_ci_low","rr_ci_high","log_rate_ratio","bootstrap_logRR_se","wald_p_value","bh_q_value_global_10_contrasts","n_bootstrap_valid"])
    write(OUT/"occurrence_block50kb.tsv",all_block,["species","block_id","block_start_1based","block_end_1based","region","covered_positions_ge1_sample","pause_count_evaluable"])
    write(OUT/"formal_pause_assignment_evaluable.tsv",all_assign,["species","window_id","event_id","strand","shared_summit_1based","exact_position_sample_support","region","included_in_occurrence"])
    write(OUT/"count_file_qc.tsv",all_fileqc,["species","file","rows","total_counts","invalid_rows","adjacent_duplicate_positions"])
    write(OUT/"analysis_qc.tsv",all_qc,["species","metric","value"])
    plot(all_cmp,OUT/"occurrence_rate_ratio_forestplot.png")
    (OUT/"README.md").write_text("# Primary transcript-aware occurrence analysis v1\n\nMask: GFF-completed primary six-region mask. Denominator: strand-specific positions with positive 3-prime count in at least one formal sample. Numerator: frozen formal shared-summit pauses whose exact summit is covered and assigned to a mask region. Inference: 1,000 chromosome 50-kb block resamples, seed 42. Each of five regions is contrasted with internal CDS. Wald p values use bootstrap SD of log rate ratio; BH is applied over the 10 contrasts across both species.\n",encoding="utf-8")
    (OUT/"ANALYSIS_COMPLETE.txt").write_text("PASS: occurrence rates, 50-kb block bootstrap CIs, Wald p values, global BH q values, tables, and forest plot completed.\n",encoding="utf-8")
if __name__=="__main__":main()
