#!/usr/bin/env python3
from pathlib import Path
from collections import Counter
import csv
O=Path("/data/szhao_data/03_Bacterial/results/tu_operon_context_annotation_v1")
C=O/"candidate_region_intervals_unresolved_overlap_v1.tsv"
G={"ecoli":Path("/data/szhao_data/03_Bacterial/ref/ecoli_MG1655_NC_000913.3.gff"),"bsubtilis":Path("/data/szhao_data/03_Bacterial/species/bsubtilis/ref/bsubtilis_168_NC_000964.3.gff3")}
P={"ecoli":Path("/data/szhao_data/03_Bacterial/results/model_input/shared_summit_201bp_stratified_all_negative_v1/ecoli_shared_summit_positive201_all.tsv"),"bsubtilis":Path("/data/szhao_data/03_Bacterial/species/bsubtilis/results/model_input/shared_summit_201bp_stratified_matched_negative_v1/bsubtilis_shared_summit_positive201_all_annotated.tsv")}
N={"ecoli":4641652,"bsubtilis":4215606}
R=["tss_proximal_0_49","leader_post_tss","first_cds_start_0_49","terminal_cds_stop_0_49","tts_trailer_proximal_0_49","internal_cds"];K={x:i+1 for i,x in enumerate(R)}
def write(f,rows,cols):
 with open(f,"w",newline="",encoding="utf-8") as h:
  w=csv.DictWriter(h,fieldnames=cols,delimiter="\t",extrasaction="ignore");w.writeheader();w.writerows(rows)
def gff_internal(sp):
 z=[];short=0
 with G[sp].open(encoding="utf-8") as h:
  for x in h:
   if x.startswith("#"):continue
   v=x.rstrip("\n").split("\t")
   if len(v)!=9 or v[2]!="CDS" or v[6] not in "+-":continue
   lo,hi=int(v[3]),int(v[4])
   if hi-lo+1<=100:short+=1;continue
   z.append({"species":sp,"source":"reference_GFF_CDS","model_id":"GFF_CDS","strand":v[6],"region":"internal_cds","start_1based":lo+50,"end_1based":hi-50,"length_bp":hi-lo-99,"evidence":"all_protein_coding_CDS_interior","note":"GFF_CDS_excluding_50nt_at_each_gene_end"})
 return z,short
def paint(m,r):
 c=K[r["region"]];a=m[r["species"]][r["strand"]];lo=int(r["start_1based"]);hi=int(r["end_1based"])
 if lo<1 or hi>len(a)-1 or lo>hi:raise ValueError(r)
 for i in range(lo,hi+1):
  if a[i]==0 or c<a[i]:a[i]=c
def masks(rows):
 m={sp:{"+":bytearray(N[sp]+1),"-":bytearray(N[sp]+1)} for sp in N}
 for r in rows:paint(m,r)
 return m
def runs(sp,st,a):
 z=[];i=1
 while i<=N[sp]:
  c=a[i]
  if not c:i+=1;continue
  j=i
  while j<N[sp] and a[j+1]==c:j+=1
  z.append({"species":sp,"strand":st,"region":R[c-1],"start_1based":i,"end_1based":j,"length_bp":j-i+1});i=j+1
 return z
def main():
 with C.open(encoding="utf-8") as h:rows=list(csv.DictReader(h,delimiter="\t"))
 q=[]
 for sp in N:
  x,short=gff_internal(sp);rows+=x
  q += [{"species":sp,"metric":"TU_transcript_candidate_rows","value":sum(r["species"]==sp for r in rows)-len(x)},{"species":sp,"metric":"reference_GFF_CDS_interior_rows_added","value":len(x)},{"species":sp,"metric":"CDS_not_eligible_length_le_100","value":short}]
 m=masks(rows);ints=[];bases=[]
 for sp in N:
  for st in "+-":
   a=m[sp][st];ints+=runs(sp,st,a)
   for r,c in K.items():bases.append({"species":sp,"strand":st,"region":r,"mask_bases":a.count(c)})
 write(O/"primary_gfffill_mask_region_intervals_v1.tsv",ints,["species","strand","region","start_1based","end_1based","length_bp"])
 write(O/"primary_gfffill_mask_base_summary_v1.tsv",bases,["species","strand","region","mask_bases"])
 ass=[];sm=[]
 for sp in N:
  ct=Counter();tot=0
  with P[sp].open(encoding="utf-8") as h:
   for r in csv.DictReader(h,delimiter="\t"):
    tot+=1;pos=int(r["shared_summit_1based"]);st=r["strand"];c=m[sp][st][pos] if 1<=pos<=N[sp] else 0;reg=R[c-1] if c else "unassigned";ct[reg]+=1
    ass.append({"species":sp,"window_id":r["window_id"],"event_id":r["event_id"],"strand":st,"shared_summit_1based":pos,"region":reg})
  q += [{"species":sp,"metric":"formal_pause_input_rows","value":tot},{"species":sp,"metric":"formal_pause_assigned_rows","value":tot-ct["unassigned"]},{"species":sp,"metric":"formal_pause_unassigned_rows","value":ct["unassigned"]}]
  for r in R+["unassigned"]:sm.append({"species":sp,"region":r,"formal_pause_rows":ct[r],"total_formal_pause_rows":tot,"status":"COUNTS_ONLY_no_rate_or_test"})
 write(O/"primary_gfffill_mask_pause_assignment_v1.tsv",ass,["species","window_id","event_id","strand","shared_summit_1based","region"])
 write(O/"primary_gfffill_mask_pause_assignment_summary_v1.tsv",sm,["species","region","formal_pause_rows","total_formal_pause_rows","status"])
 write(O/"primary_gfffill_mask_construction_qc_v1.tsv",q,["species","metric","value"])
 (O/"primary_gfffill_mask_rules_v1.md").write_text("# GFF-completed primary six-region mask v1\n\nFive TU/transcript-aware categories come from all previously built source-tagged candidate intervals. The lowest-priority internal CDS background is completed with every reference-GFF protein-coding CDS interior after excluding 50 nt from each gene end. This conservative exclusion avoids placing unknown gene-start or gene-stop neighborhoods into the reference category.\n\nMasks are strand-specific and mutually exclusive. Priority is TSS, leader, first-CDS start, terminal-CDS stop, TTS trailer, internal CDS. Formal pause summaries contain counts only; no coverage denominator, rate, confidence interval, bootstrap, or statistical test was calculated.\n",encoding="utf-8")
 (O/"primary_gfffill_mask_construction_complete.txt").write_text("PASS: GFF-completed primary mutually exclusive strand-specific masks and formal-pause assignments built; no rates, bootstrap, CI, or tests were run.\n")
if __name__=="__main__":main()
