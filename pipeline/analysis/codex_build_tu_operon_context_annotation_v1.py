#!/usr/bin/env python3
from pathlib import Path
from collections import defaultdict
import csv,json
O=Path("/data/szhao_data/03_Bacterial/results/tu_operon_context_annotation_v1");S=O/"source"
E=Path("/data/szhao_data/03_Bacterial/ref/ecoli_MG1655_NC_000913.3.gff");B=S/"BSGatlas_v1.1.gff"
N={"ecoli":4641652,"bsubtilis":4215606}
R=["tss_proximal_0_49","leader_post_tss","first_cds_start_0_49","terminal_cds_stop_0_49","tts_trailer_proximal_0_49","internal_cds"]
def A(s):
 d={}
 for v in s.strip().split(";"):
  if "=" in v:
   k,x=v.split("=",1);d[k]=x.strip('"')
 return d
def W(f,x,cols):
 with open(f,"w",newline="",encoding="utf-8") as h:
  q=csv.DictWriter(h,fieldnames=cols,delimiter="\t",extrasaction="ignore");q.writeheader();q.writerows(x)
def J(f): return json.loads((S/f).read_text(encoding="utf-8-sig"))["rows"]
def C():
 d={}
 for x in E.open(encoding="utf-8"):
  if x.startswith("#"):continue
  z=x.rstrip().split("\t")
  if len(z)==9 and z[2]=="CDS":
   a=A(z[8]);k=a.get("locus_tag")
   if k:d[k]=(int(z[3]),int(z[4]),z[6],k)
 return d
def M():
 d={};t={}
 for x in B.open(encoding="utf-8"):
  if x.startswith("#"):continue
  z=x.rstrip().split("\t")
  if len(z)!=9:continue
  a=A(z[8]);i=a.get("ID","")
  if z[2]=="CDS":
   p=a.get("derives_from","") or a.get("Parent","").split(",")[0]
   if p:d[p]=(int(z[3]),int(z[4]),z[6],i)
  elif z[2]=="transcript":t[i]=(int(z[3]),int(z[4]),z[6],tuple(p for p in a.get("Parent","").split(",") if p))
 return d,t
def I(sp,src,mid,st,lo,hi,g,ev):
 if not g:return []
 g=sorted(g,key=lambda x:(x[0],x[1]),reverse=st=="-");f,l=g[0],g[-1];o=[]
 def add(r,a,b,note):
  a=max(1,min(a,b));b=min(N[sp],max(a,b))
  if a<=b:o.append(dict(species=sp,source=src,model_id=mid,strand=st,region=r,start_1based=a,end_1based=b,length_bp=b-a+1,evidence=ev,note=note))
 if st=="+":
  add(R[0],lo,min(hi,lo+49),"first_50_nt_from_TU_5prime")
  if lo+50<=f[0]-1:add(R[1],lo+50,f[0]-1,"post_TSS_noncoding_leader")
  add(R[2],f[0],min(f[1],f[0]+49),"first_CDS_5prime_50_nt")
  add(R[3],max(l[0],l[1]-49),l[1],"terminal_CDS_3prime_50_nt")
  if l[1]+1<=hi:add(R[4],max(l[1]+1,hi-49),hi,"noncoding_trailer_TTS_50_nt")
 else:
  add(R[0],max(lo,hi-49),hi,"first_50_nt_from_TU_5prime")
  if f[1]+1<=hi-50:add(R[1],f[1]+1,hi-50,"post_TSS_noncoding_leader")
  add(R[2],max(f[0],f[1]-49),f[1],"first_CDS_5prime_50_nt")
  add(R[3],l[0],min(l[1],l[0]+49),"terminal_CDS_3prime_50_nt")
  if lo<=l[0]-1:add(R[4],lo,min(l[0]-1,lo+49),"noncoding_trailer_TTS_50_nt")
 for x in g:
  a,b=x[0],x[1]
  if x[3]==f[3]:
   if st=="+":a=min(b+1,a+50)
   else:b=max(a-1,b-50)
  if x[3]==l[3]:
   if st=="+":b=max(a-1,b-50)
   else:a=min(b+1,a+50)
  if a<=b:add(R[5],a,b,"CDS_after_first_start_and_terminal_stop_exclusion")
 return o
def Q(a,b,key,lab):
 x=defaultdict(list);y=defaultdict(list)
 for r in a:x[r["strand"]].append(int(r[key]))
 for r in b:y[r["strand"]].append(int(r[key]))
 n1=n2=0;ds=[]
 for st in "+-":
  u=set()
  for p in sorted(x[st]):
   h=[(abs(p-v),j,v) for j,v in enumerate(sorted(y[st])) if j not in u and abs(p-v)<=5]
   if h:
    _,j,v=min(h);u.add(j);n2+=1;ds.append(v-p)
   else:n1+=1
  n1+=len(y[st])-len(u)
 return dict(species="ecoli",comparison=lab,tolerance_bp=5,support_2_clusters=n2,support_1_clusters=n1,support_2_fraction=f"{n2/(n1+n2):.6f}",median_delta_bp=sorted(ds)[len(ds)//2] if ds else "NA")
def main():
 z=[];bad=[];q=[];c=C();tu=[]
 for fn in ["regulondb_gse117273_tu_tu0004.json","regulondb_gse117273_tu_tu0005.json"]:
  p=json.loads((S/fn).read_text(encoding="utf-8-sig"));tu.append((p["dataset_id"],p["rows"]))
  for r in p["rows"]:
   g=[c[v.get("bnumber","")] for v in r.get("genes",[]) if v.get("bnumber","") in c]
   if g:z+=I("ecoli",p["dataset_id"],r["_id"],r["strand"],int(r["leftEndPosition"]),int(r["rightEndPosition"]),g,"RegulonDB_GSE117273_raw_TU_not_consensus_filtered")
   else:bad.append(dict(species="ecoli",source=p["dataset_id"],model_id=r["_id"],reason="no_TU_gene_matched_to_reference_CDS",gene_count=len(r.get("genes",[]))))
 s1={(r["strand"],tuple(v.get("bnumber","") for v in r.get("genes",[]))) for r in tu[0][1]};s2={(r["strand"],tuple(v.get("bnumber","") for v in r.get("genes",[]))) for r in tu[1][1]}
 q.append(dict(species="ecoli",comparison="TU_ordered_gene_list_exact",tolerance_bp="NA",support_2_clusters=len(s1&s2),support_1_clusters=len(s1^s2),support_2_fraction=f"{len(s1&s2)/len(s1|s2):.6f}",median_delta_bp="NA"))
 q+=[Q(J("regulondb_gse117273_tss_ds0007.json"),J("regulondb_gse117273_tss_ds0008.json"),"pos_1","TSS_DS0007_vs_DS0008"),Q(J("regulondb_gse117273_tts_tr0004.json"),J("regulondb_gse117273_tts_tr0005.json"),"leftEndPosition","TTS_TR0004_vs_TR0005")]
 d,t=M();ok=0
 for i,(lo,hi,st,ps) in t.items():
  g=[d[p] for p in ps if p in d]
  if g:ok+=1;z+=I("bsubtilis","BSGatlas_v1.1",i,st,lo,hi,g,"BSGatlas_transcript_parent_CDS")
  else:bad.append(dict(species="bsubtilis",source="BSGatlas_v1.1",model_id=i,reason="no_transcript_parent_CDS",gene_count=len(ps)))
 q.append(dict(species="bsubtilis",comparison="transcript_to_parent_CDS_linkage",tolerance_bp="NA",support_2_clusters=ok,support_1_clusters=len(t)-ok,support_2_fraction=f"{ok/len(t):.6f}",median_delta_bp="NA"))
 cols=["species","source","model_id","strand","region","start_1based","end_1based","length_bp","evidence","note"]
 W(O/"candidate_region_intervals_unresolved_overlap_v1.tsv",z,cols)
 W(O/"excluded_nonprotein_transcript_models_v1.tsv",bad,["species","source","model_id","reason","gene_count"])
 W(O/"replicate_and_linkage_qc_v1.tsv",q,["species","comparison","tolerance_bp","support_2_clusters","support_1_clusters","support_2_fraction","median_delta_bp"])
 sm=[]
 for sp in N:
  for r in R:
   a=[v for v in z if v["species"]==sp and v["region"]==r]
   sm.append(dict(species=sp,region=r,candidate_interval_rows=len(a),sum_candidate_bp_before_overlap_resolution=sum(v["length_bp"] for v in a),status="DRAFT_ONLY_no_pause_calls_or_statistics"))
 W(O/"candidate_region_construction_summary_v1.tsv",sm,["species","region","candidate_interval_rows","sum_candidate_bp_before_overlap_resolution","status"])
 (O/"region_definition_v1.md").write_text("# Transcript-aware region construction v1 (pre-statistics)\n\nThis stage creates annotation-derived candidate intervals only. It does not read pause calls or coverage, calculate rates, bootstrap intervals, or test hypotheses.\n\nSix categories use transcription orientation: TSS first 50 nt; remaining noncoding leader; first-CDS first 50 nt; internal CDS after first-start and terminal-stop exclusions; terminal-CDS last 50 nt; and last up-to-50 nt noncoding trailer nearest the transcript 3-prime boundary.\n\nE. coli raw GSE117273 TUs remain tagged candidates. Five-base TSS/TTS agreement and exact ordered-gene-list TU overlap are QC only, not an implicit consensus filter. B. subtilis uses BSGatlas transcript models only when a Parent-linked CDS exists.\n\nBefore statistics, build one mutually exclusive mask with fixed priority: TSS, leader, first-CDS start, terminal-CDS stop, TTS trailer, internal CDS; then review mappable coverage and pause assignment QC.\n",encoding="utf-8")
 (O/"REGION_CONSTRUCTION_COMPLETE.txt").write_text("PASS: candidate six-category transcript-aware intervals and linkage QC built; no pause calls, rates, bootstrap, or tests were run.\n")
if __name__=="__main__":main()
