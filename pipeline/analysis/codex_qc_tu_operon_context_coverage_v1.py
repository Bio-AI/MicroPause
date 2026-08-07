#!/usr/bin/env python3
from pathlib import Path
import csv,gzip,math
import numpy as np
O=Path("/data/szhao_data/03_Bacterial/results/tu_operon_context_annotation_v1")
M=O/"primary_gfffill_mask_region_intervals_v1.tsv"
N={"ecoli":4641652,"bsubtilis":4215606}
R=["tss_proximal_0_49","leader_post_tss","first_cds_start_0_49","terminal_cds_stop_0_49","tts_trailer_proximal_0_49","internal_cds"];K={x:i for i,x in enumerate(R)};B=50000
F={"ecoli":[Path("/data/szhao_data/03_Bacterial/SRR1232430/SRR1232430.trimmed.RNAstrand.3end.paraclu_input.tsv"),Path("/data/szhao_data/03_Bacterial/SRR1603659/SRR1603659.trimmed.RNAstrand.3end.paraclu_input.tsv"),Path("/data/szhao_data/03_Bacterial/SRR24324338/SRR24324338.trimmed.RNAstrand.3end.paraclu_input.tsv"),Path("/data/szhao_data/03_Bacterial/SRR24324339/SRR24324339.trimmed.RNAstrand.3end.paraclu_input.tsv"),Path("/data/szhao_data/03_Bacterial/SRR24324340/SRR24324340.trimmed.RNAstrand.3end.paraclu_input.tsv")],"bsubtilis":[Path("/data/szhao_data/03_Bacterial/species/bsubtilis/signals/rna3end_counts_mapq10_v1/SRR1232437.rna3end.counts.tsv.gz"),Path("/data/szhao_data/03_Bacterial/species/bsubtilis/signals/rna3end_counts_mapq10_v1/SRR10987372.rna3end.counts.tsv.gz"),Path("/data/szhao_data/03_Bacterial/species/bsubtilis/signals/rna3end_counts_mapq10_v1/SRR10987373.rna3end.counts.tsv.gz"),Path("/data/szhao_data/03_Bacterial/species/bsubtilis/signals/rna3end_counts_mapq10_v1/SRR10987374.rna3end.counts.tsv.gz")]}
CH={"ecoli":"NC_000913.3","bsubtilis":"NC_000964.3"}
def write(f,rows,cols):
 with open(f,"w",newline="",encoding="utf-8") as h:
  w=csv.DictWriter(h,fieldnames=cols,delimiter="\t",extrasaction="ignore");w.writeheader();w.writerows(rows)
def read_support(sp):
 s={"+":np.zeros(N[sp]+1,dtype=np.uint8),"-":np.zeros(N[sp]+1,dtype=np.uint8)};q=[]
 for p in F[sp]:
  rows=reads=bad=dup=0;prev=None
  op=gzip.open if p.suffix==".gz" else open
  with op(p,"rt") as h:
   for x in h:
    if not x.strip() or x.startswith("#"):continue
    z=x.rstrip("\n").split("\t")
    if len(z)<4:bad+=1;continue
    try:pos=int(z[2]);cnt=int(float(z[3]))
    except ValueError:bad+=1;continue
    if z[0]!=CH[sp] or z[1] not in s or not 1<=pos<=N[sp] or cnt<=0:bad+=1;continue
    key=(z[1],pos)
    if key==prev:dup+=1
    else:s[z[1]][pos]+=1
    prev=key;rows+=1;reads+=cnt
  q.append({"species":sp,"file":str(p),"rows":rows,"total_counts":reads,"invalid_rows":bad,"adjacent_duplicate_positions":dup})
 return s,q
def codes(sp,intervals):
 c={"+":np.full(N[sp]+1,255,dtype=np.uint8),"-":np.full(N[sp]+1,255,dtype=np.uint8)}
 for r in intervals:
  if r["species"]!=sp:continue
  a,b=int(r["start_1based"]),int(r["end_1based"]);v=c[r["strand"]][a:b+1]
  if np.any(v!=255):raise RuntimeError(f"overlapping final-mask intervals {sp} {r}")
  v[:]=K[r["region"]]
 return c
def block_covered(sp,s,c):
 nb=math.ceil(N[sp]/B);out=np.zeros((nb,len(R)),dtype=np.int64)
 for st in "+-":
  pos=np.flatnonzero(s[st]>=1);pos=pos[pos>0];co=c[st][pos];keep=co<len(R);pos,co=pos[keep],co[keep];bl=(pos-1)//B
  out+=np.bincount(bl*len(R)+co,minlength=nb*len(R)).reshape(nb,len(R))
 return out
def main():
 with M.open(encoding="utf-8") as h:ints=list(csv.DictReader(h,delimiter="\t"))
 q=[];summ=[];blocks=[]
 for sp in N:
  s,fq=read_support(sp);q+=fq
  if any(r["invalid_rows"] or r["adjacent_duplicate_positions"] for r in fq):raise RuntimeError(f"count file QC failure {sp}")
  x=block_covered(sp,s,codes(sp,ints));nb=x.shape[0]
  for bi in range(nb):
   for ci,r in enumerate(R):blocks.append({"species":sp,"block_id":bi,"block_start_1based":bi*B+1,"block_end_1based":min(N[sp],(bi+1)*B),"region":r,"covered_positions_ge1_sample":int(x[bi,ci])})
  for ci,r in enumerate(R):
   v=x[:,ci];pos=v[v>0]
   summ.append({"species":sp,"region":r,"covered_positions_ge1_sample":int(v.sum()),"n_50kb_blocks_total":nb,"n_50kb_blocks_with_coverage":int((v>0).sum()),"median_covered_positions_among_positive_blocks":float(np.median(pos)) if len(pos) else 0,"min_covered_positions_among_positive_blocks":int(pos.min()) if len(pos) else 0,"status":"QC_ONLY_no_rate_or_test"})
 write(O/"primary_gfffill_coverage_count_file_qc_v1.tsv",q,["species","file","rows","total_counts","invalid_rows","adjacent_duplicate_positions"])
 write(O/"primary_gfffill_coverage_block50kb_v1.tsv",blocks,["species","block_id","block_start_1based","block_end_1based","region","covered_positions_ge1_sample"])
 write(O/"primary_gfffill_coverage_summary_v1.tsv",summ,["species","region","covered_positions_ge1_sample","n_50kb_blocks_total","n_50kb_blocks_with_coverage","median_covered_positions_among_positive_blocks","min_covered_positions_among_positive_blocks","status"])
 (O/"primary_gfffill_coverage_qc_rules_v1.md").write_text("# Covered-position QC v1\n\nA strand-specific genomic position is covered when at least one formal RNA 3-prime count file has positive count there. Counts are summarized for each mutually exclusive GFF-completed primary-mask category in chromosome 50-kb blocks. This QC deliberately reports denominators only: no pause rate, bootstrap, confidence interval, or test is calculated.\n",encoding="utf-8")
 (O/"primary_gfffill_coverage_qc_complete.txt").write_text("PASS: covered-position denominators and 50-kb block QC built; no pause rates, bootstrap, CI, or tests were run.\n")
if __name__=="__main__":main()
