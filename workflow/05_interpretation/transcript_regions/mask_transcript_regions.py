#!/usr/bin/env python3
import os
from pathlib import Path
from collections import Counter
import csv
PROJECT_ROOT=Path(os.environ.get("PAUSING_PROJECT_ROOT","/data/szhao_data/03_xijun"))
O=PROJECT_ROOT/"05_results/03_interpretation/transcript_regions"
C=PROJECT_ROOT/"04_data/frozen_inputs/transcript_regions/candidate_region_intervals_unresolved_overlap_v1.tsv"
P={"ecoli":PROJECT_ROOT/"04_data/frozen_inputs/ecoli/ecoli_shared_summit_positive201_all.tsv","bsubtilis":PROJECT_ROOT/"04_data/frozen_inputs/bsubtilis/bsubtilis_shared_summit_positive201_all_annotated.tsv"}
N={"ecoli":4641652,"bsubtilis":4215606}
R=["tss_proximal_0_49","leader_post_tss","first_cds_start_0_49","terminal_cds_stop_0_49","tts_trailer_proximal_0_49","internal_cds"]
K={x:i+1 for i,x in enumerate(R)}
def write(f,rows,cols):
 with open(f,"w",newline="",encoding="utf-8") as h:
  w=csv.DictWriter(h,fieldnames=cols,delimiter="\t",extrasaction="ignore");w.writeheader();w.writerows(rows)
def paint(mask,row):
 c=K[row["region"]];a=mask[row["species"]][row["strand"]];lo=int(row["start_1based"]);hi=int(row["end_1based"])
 if lo<1 or hi>len(a)-1 or lo>hi:raise ValueError(row)
 for i in range(lo,hi+1):
  if a[i]==0 or c<a[i]:a[i]=c
def make_masks(rows):
 m={sp:{"+":bytearray(N[sp]+1),"-":bytearray(N[sp]+1)} for sp in N}
 for r in rows:paint(m,r)
 return m
def runs(sp,st,a):
 z=[];i=1
 while i<=N[sp]:
  c=a[i]
  if c==0:i+=1;continue
  j=i
  while j<N[sp] and a[j+1]==c:j+=1
  z.append({"species":sp,"strand":st,"region":R[c-1],"start_1based":i,"end_1based":j,"length_bp":j-i+1});i=j+1
 return z
def main():
 O.mkdir(parents=True,exist_ok=True)
 with C.open(encoding="utf-8") as h:rows=list(csv.DictReader(h,delimiter="\t"))
 m=make_masks(rows)
 q=[]
 for sp in N:
  x=[r for r in rows if r["species"]==sp]
  q.append({"species":sp,"metric":"candidate_interval_rows_input", "value":len(x)})
 intervals=[];bases=[]
 for sp in N:
  for st in "+-":
   a=m[sp][st];intervals+=runs(sp,st,a)
   for r,c in K.items():bases.append({"species":sp,"strand":st,"region":r,"mask_bases":a.count(c)})
 write(O/"primary_mask_region_intervals_v1.tsv",intervals,["species","strand","region","start_1based","end_1based","length_bp"])
 write(O/"primary_mask_base_summary_v1.tsv",bases,["species","strand","region","mask_bases"])
 assign=[];summ=[]
 for sp in N:
  ct=Counter();total=0
  with P[sp].open(encoding="utf-8") as h:
   for r in csv.DictReader(h,delimiter="\t"):
    total+=1;pos=int(r["shared_summit_1based"]);st=r["strand"];c=m[sp][st][pos] if 1<=pos<=N[sp] else 0;reg=R[c-1] if c else "unassigned"
    assign.append({"species":sp,"window_id":r["window_id"],"event_id":r["event_id"],"strand":st,"shared_summit_1based":pos,"region":reg});ct[reg]+=1
  q.append({"species":sp,"metric":"formal_pause_input_rows","value":total})
  q.append({"species":sp,"metric":"formal_pause_assigned_rows","value":total-ct["unassigned"]})
  q.append({"species":sp,"metric":"formal_pause_unassigned_rows","value":ct["unassigned"]})
  for r in R+["unassigned"]:summ.append({"species":sp,"region":r,"formal_pause_rows":ct[r],"total_formal_pause_rows":total,"status":"COUNTS_ONLY_no_rate_or_test"})
 write(O/"primary_mask_pause_assignment_v1.tsv",assign,["species","window_id","event_id","strand","shared_summit_1based","region"])
 write(O/"primary_mask_pause_assignment_summary_v1.tsv",summ,["species","region","formal_pause_rows","total_formal_pause_rows","status"])
 write(O/"primary_mask_construction_qc_v1.tsv",q,["species","metric","value"])
 (O/"primary_mask_construction_rules_v1.md").write_text("# Primary six-region mask v1\n\nInputs are all previously constructed, source-tagged candidate intervals: E. coli all GSE117273 TU models that link to reference CDS and B. subtilis all BSGatlas transcript models that link to CDS. It therefore avoids selecting only the small E. coli subset with paired TSS/TTS calls.\n\nThe masks are strand-specific and mutually exclusive. Priority is TSS, leader, first-CDS start, terminal-CDS stop, TTS trailer, internal CDS. Formal pause summits are assigned by strand and coordinate. Outputs are mask-base and pause counts only; coverage denominators, rates, confidence intervals, and tests are intentionally absent.\n",encoding="utf-8")
 (O/"primary_mask_construction_complete.txt").write_text("PASS: primary all-annotation mutually exclusive strand-specific masks and formal-pause assignments built; no rates, bootstrap, CI, or tests were run.\n")
if __name__=="__main__":main()
