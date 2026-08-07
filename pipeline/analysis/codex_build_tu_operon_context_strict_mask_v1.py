#!/usr/bin/env python3
from pathlib import Path
from collections import defaultdict,Counter
import csv,json
O=Path("/data/szhao_data/03_Bacterial/results/tu_operon_context_annotation_v1");S=O/"source"
E=Path("/data/szhao_data/03_Bacterial/ref/ecoli_MG1655_NC_000913.3.gff");B=S/"BSGatlas_v1.1.gff"
P={"ecoli":Path("/data/szhao_data/03_Bacterial/results/model_input/shared_summit_201bp_stratified_all_negative_v1/ecoli_shared_summit_positive201_all.tsv"),"bsubtilis":Path("/data/szhao_data/03_Bacterial/species/bsubtilis/results/model_input/shared_summit_201bp_stratified_matched_negative_v1/bsubtilis_shared_summit_positive201_all_annotated.tsv")}
N={"ecoli":4641652,"bsubtilis":4215606};R=["tss_proximal_0_49","leader_post_tss","first_cds_start_0_49","terminal_cds_stop_0_49","tts_trailer_proximal_0_49","internal_cds"];CODE={x:i+1 for i,x in enumerate(R)}
def A(s):
 d={}
 for v in s.strip().split(";"):
  if "=" in v:k,x=v.split("=",1);d[k]=x.strip('"')
 return d
def W(f,x,c):
 with open(f,"w",newline="",encoding="utf-8") as h:
  w=csv.DictWriter(h,fieldnames=c,delimiter="\t",extrasaction="ignore");w.writeheader();w.writerows(x)
def J(f):return json.loads((S/f).read_text(encoding="utf-8-sig"))["rows"]
def EC():
 d={}
 for x in E.open(encoding="utf-8"):
  if x.startswith("#"):continue
  z=x.rstrip().split("\t")
  if len(z)==9 and z[2]=="CDS":
   a=A(z[8]);k=a.get("locus_tag")
   if k:d[k]=(int(z[3]),int(z[4]),z[6],k)
 return d
def BS():
 d={};t={}
 for x in B.open(encoding="utf-8"):
  if x.startswith("#"):continue
  z=x.rstrip().split("\t")
  if len(z)!=9:continue
  a=A(z[8]);i=a.get("ID","")
  if z[2]=="CDS":
   q=a.get("derives_from","") or a.get("Parent","").split(",")[0]
   if q:d[q]=(int(z[3]),int(z[4]),z[6],i)
  if z[2]=="transcript":t[i]=(int(z[3]),int(z[4]),z[6],tuple(q for q in a.get("Parent","").split(",") if q))
 return d,t
def C(a,b,key):
 z={"+":[],"-":[]}
 for st in "+-":
  x=sorted(int(v[key]) for v in a if v["strand"]==st);y=sorted(int(v[key]) for v in b if v["strand"]==st);u=set()
  for p in x:
   h=[(abs(p-q),i,q) for i,q in enumerate(y) if i not in u and abs(p-q)<=5]
   if h:_,i,q=min(h);u.add(i);z[st].append((p+q)//2)
 return z
def near(x,v):
 h=[(abs(x-q),q) for q in v if abs(x-q)<=5];return min(h)[1] if h else None
def I(sp,src,mid,st,lo,hi,g,ev):
 if not g:return []
 g=sorted(g,key=lambda x:(x[0],x[1]),reverse=st=="-");f,l=g[0],g[-1];o=[]
 def add(r,a,b,note):
  a=max(1,min(a,b));b=min(N[sp],max(a,b))
  if a<=b:o.append(dict(species=sp,source=src,model_id=mid,strand=st,region=r,start_1based=a,end_1based=b,length_bp=b-a+1,evidence=ev,note=note))
 if st=="+":
  add(R[0],lo,min(hi,lo+49),"first_50_nt_from_consensus_TSS"); 
  if lo+50<=f[0]-1:add(R[1],lo+50,f[0]-1,"post_TSS_noncoding_leader")
  add(R[2],f[0],min(f[1],f[0]+49),"first_CDS_5prime_50_nt");add(R[3],max(l[0],l[1]-49),l[1],"terminal_CDS_3prime_50_nt")
  if l[1]+1<=hi:add(R[4],max(l[1]+1,hi-49),hi,"noncoding_trailer_TTS_50_nt")
 else:
  add(R[0],max(lo,hi-49),hi,"first_50_nt_from_consensus_TSS")
  if f[1]+1<=hi-50:add(R[1],f[1]+1,hi-50,"post_TSS_noncoding_leader")
  add(R[2],max(f[0],f[1]-49),f[1],"first_CDS_5prime_50_nt");add(R[3],l[0],min(l[1],l[0]+49),"terminal_CDS_3prime_50_nt")
  if lo<=l[0]-1:add(R[4],lo,min(l[0]-1,lo+49),"noncoding_trailer_TTS_50_nt")
 for x in g:
  a,b=x[0],x[1]
  if x[3]==f[3]:
   if st=="+":a=min(b+1,a+50)
   else:b=max(a-1,b-50)
  if x[3]==l[3]:
   if st=="+":b=max(a-1,b-50)
   else:a=min(b+1,a+50)
  if a<=b:add(R[5],a,b,"CDS_excluding_first_start_and_terminal_stop")
 return o
def mask(sp,rows):
 a={"+":bytearray(N[sp]+1),"-":bytearray(N[sp]+1)}
 for r in rows:
  c=CODE[r["region"]];v=a[r["strand"]]
  for i in range(int(r["start_1based"]), int(r["end_1based"]) + 1):
   if v[i]==0 or c<v[i]:v[i]=c
 return a
def runs(sp,a):
 z=[]
 for st,v in a.items():
  i=1
  while i<=N[sp]:
   c=v[i]
   if not c:i+=1;continue
   j=i
   while j<N[sp] and v[j+1]==c:j+=1
   z.append(dict(species=sp,strand=st,region=R[c-1],start_1based=i,end_1based=j,length_bp=j-i+1));i=j+1
 return z
def main():
 ec=EC();tss=C(J("regulondb_gse117273_tss_ds0007.json"),J("regulondb_gse117273_tss_ds0008.json"),"pos_1");tts=C(J("regulondb_gse117273_tts_tr0004.json"),J("regulondb_gse117273_tts_tr0005.json"),"leftEndPosition")
 raw=J("regulondb_gse117273_tu_tu0004.json")+J("regulondb_gse117273_tu_tu0005.json");e=[];seen=set();nq=0
 for r in raw:
  st=r["strand"];five=int(r["leftEndPosition"]) if st=="+" else int(r["rightEndPosition"]);three=int(r["rightEndPosition"]) if st=="+" else int(r["leftEndPosition"]);x,y=near(five,tss[st]),near(three,tts[st])
  if x is None or y is None:continue
  g=[ec[v.get("bnumber","")] for v in r.get("genes",[]) if v.get("bnumber","") in ec]
  if not g:continue
  k=(st,x,y,tuple(v[3] for v in g))
  if k in seen:continue
  seen.add(k);nq+=1;e+=I("ecoli","GSE117273_consensus_anchors",f"TUcons_{nq}",st,min(x,y),max(x,y),g,"TSS_and_TTS_each_supported_by_two_replicates_within_5bp")
 bd,bt=BS();bs=[];nb=0
 for i,(lo,hi,st,ps) in bt.items():
  g=[bd[q] for q in ps if q in bd]
  if g:nb+=1;bs+=I("bsubtilis","BSGatlas_v1.1",i,st,lo,hi,g,"BSGatlas_transcript_parent_CDS")
 allrows=e+bs
 W(O/"strict_mask_candidate_intervals_v1.tsv",allrows,["species","source","model_id","strand","region","start_1based","end_1based","length_bp","evidence","note"])
 qc=[dict(species="ecoli",metric="raw_TU_rows",value=len(raw)),dict(species="ecoli",metric="strict_TU_rows_before_dedup",value=sum(1 for r in raw if near((int(r["leftEndPosition"]) if r["strand"]=="+" else int(r["rightEndPosition"])),tss[r["strand"]]) is not None and near((int(r["rightEndPosition"]) if r["strand"]=="+" else int(r["leftEndPosition"])),tts[r["strand"]]) is not None)),dict(species="ecoli",metric="strict_TU_models_after_dedup",value=nq),dict(species="bsubtilis",metric="linked_transcript_models",value=nb)]
 masks={};intervals=[];base=[]
 for sp,rs in [("ecoli",e),("bsubtilis",bs)]:
  m=mask(sp,rs);masks[sp]=m;intervals+=runs(sp,m)
  for st,v in m.items():
   ct=Counter(v[1:])
   for r,c in CODE.items():base.append(dict(species=sp,strand=st,region=r,mask_bases=ct[c]))
 W(O/"strict_mask_region_intervals_v1.tsv",intervals,["species","strand","region","start_1based","end_1based","length_bp"])
 W(O/"strict_mask_base_summary_v1.tsv",base,["species","strand","region","mask_bases"])
 W(O/"strict_mask_construction_qc_v1.tsv",qc,["species","metric","value"])
 ass=[];summ=[]
 for sp in N:
  ct=Counter();total=0
  with P[sp].open(encoding="utf-8") as h:
   for r in csv.DictReader(h,delimiter="\t"):
    total+=1;pos=int(r["shared_summit_1based"]);st=r["strand"];c=masks[sp][st][pos] if 1<=pos<=N[sp] else 0;reg=R[c-1] if c else "unassigned"
    ass.append(dict(species=sp,window_id=r["window_id"],event_id=r["event_id"],strand=st,shared_summit_1based=pos,region=reg));ct[reg]+=1
  for r in R+["unassigned"]:summ.append(dict(species=sp,region=r,formal_pause_rows=ct[r],total_formal_pause_rows=total,status="COUNTS_ONLY_no_rate_or_test"))
 W(O/"strict_mask_pause_assignment_v1.tsv",ass,["species","window_id","event_id","strand","shared_summit_1based","region"])
 W(O/"strict_mask_pause_assignment_summary_v1.tsv",summ,["species","region","formal_pause_rows","total_formal_pause_rows","status"])
 (O/"strict_mask_construction_rules_v1.md").write_text("# Strict high-confidence six-region mask v1\n\nE. coli: a raw GSE117273 TU is retained only when its transcript 5-prime boundary is within 5 bp of a two-replicate TSS consensus and its 3-prime boundary is within 5 bp of a two-replicate TTS consensus. Duplicate snapped-boundary and ordered-CDS models are collapsed. B. subtilis: BSGatlas transcript models with Parent-linked CDS are retained.\n\nMasks are strand-specific and mutually exclusive. Fixed priority is TSS, leader, first-CDS start, terminal-CDS stop, TTS trailer, internal CDS. Formal pause summits are assigned by strand and summit coordinate only. The assignment summary contains counts, not occurrence rates; no coverage denominator, bootstrap, CI, or test was calculated.\n",encoding="utf-8")
 (O/"strict_mask_construction_complete.txt").write_text("PASS: strict mutually exclusive strand-specific masks and formal-pause assignments built; no rates, bootstrap, CI, or tests were run.\n")
if __name__=="__main__":main()
