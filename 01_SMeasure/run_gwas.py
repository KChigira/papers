# =============================================================================
# run_gwas.py
# prep_geno.py の出力、gwas_lmm.pyが必要
# Table 3, S3
# =============================================================================
import numpy as np, pandas as pd, time
from gwas_lmm import gwas, kinship
from scipy import stats

# 遺伝子型を読み込み、転置する
G=np.load('gwas/geno_all.npy').T
# 遺伝子型の品種IDの並びを読み込む
samples=pd.read_csv('gwas/geno_samples.csv').iloc[:,0].tolist()
# マーカーの物理位置を読み込む
mk=pd.read_csv('gwas/markers.csv',index_col=0)
# 品種情報を読み込む
info=pd.read_csv('data/CultivarData146_ja.csv',index_col=0,encoding='cp932')
# 形質値を読み込む
sn=pd.read_csv('data/Traits146_2019_TUAT.csv',index_col=0)
hn=pd.read_csv('data/Traits146_HN2019_TUAT.csv',index_col=0)

# 遺伝子型行列から135品種の行を、品種情報と同じ順番で取り出す
panel=info.index[info.in_GWAS135]
idx=[samples.index(p) for p in panel]
Gp=G[idx]
# MAFを135品種で計算し直し、0.025 以上のマーカーだけを残す
maf=np.minimum((Gp.mean(0)+1)/2,1-(Gp.mean(0)+1)/2)
keep=maf>=0.025
Gp=Gp[:,keep]
mk=mk[keep]
print('markers used',keep.sum(),'of',len(keep))

# 146品種平均の表 d から、135品種の形質 t を取り出す関数を定義する
def ph(d,t): return d.loc[panel,t]
    
# GWAS に使う形質のみ取り出す
P={'SM3_SN':ph(sn,'SectionModulus3rd'),'SM3_HN':ph(hn,'SectionModulus3rd'),
   'SMb_SN':ph(sn,'SectionModulus'),'SMb_HN':ph(hn,'SectionModulus'),
   'BM_SN':ph(sn,'BreakingMoment'),'BM_HN':ph(hn,'BreakingMoment'),
   'BS_SN':ph(sn,'BendingStress'),'BS_HN':ph(hn,'BendingStress'),
   'CL_SN':ph(sn,'CulmLength'),'CL_HN':ph(hn,'CulmLength')}
# 窒素応答の形質 dlnX = ln(HN / SN) を追加する（計15形質）
for a in ['SM3','BM','BS','SMb','CL']: P['dln'+a]=np.log(P[a+'_HN']/P[a+'_SN'])
P=pd.DataFrame(P)
P.to_csv('gwas/phenotypes_135.csv')

# 結果を入れる表の型を作成する
res=mk[['chrom','pos']].copy()
summ=[]
# 血縁行列を作成する
Kall=kinship(Gp)

# GWASの実行
for t in P.columns:
    # 欠測のある品種を除く
    ok=P[t].notna().values
    y=P[t].values[ok]
    K=Kall[np.ix_(ok,ok)]
    t0=time.time()
    
    # gwas_lmm.pyを実行する
    b,p,vc=gwas(y,Gp[ok],K) #b=効果、p=P値、vc=分散成分
    res[t]=-np.log10(p)
    
    # インフレーション係数 λGCを計算する
    lam=np.median(stats.chi2.isf(p,1))/stats.chi2.ppf(0.5,1)
    # 形質ごとの要約（品種数、SNP遺伝率、λGC、最大 −log10P、−log10P が5以上・4以上のマーカー数、計算時間）を作成する
    summ.append(dict(trait=t,n=int(ok.sum()),h2_SNP=vc['h2'],lambdaGC=lam,max_logP=res[t].max(),
                     n_ge5=int((res[t]>=5).sum()),n_ge4=int((res[t]>=4).sum()),sec=time.time()-t0))
    print(summ[-1],flush=True)
# 全結果を pickle 形式で保存する
res.to_pickle('gwas/gwas_logP.pkl')
pd.DataFrame(summ).to_csv('tables/TableS3_gwas_summary.csv',index=False)


# Table 3
# GWAS の結果から、−log10(P) >= 5 のマーカーを集め、近くにあるもの同士を1つの領域にまとめる
R=pd.read_pickle('gwas/gwas_logP.pkl')
traits=[c for c in R.columns if c not in('chrom','pos')]
TH=5.0         # suggestive の閾値（−log10P ≥ 5）
GAP=1_000_000  # 隣り合うsuggestiveマーカーの間隔がこれ以下なら同じ領域にまとめる
out=[]
for t in traits:
    # 閾値以上のマーカーを、染色体・位置の順に並べる
    s=R[R[t]>=TH][['chrom','pos',t]].sort_values(['chrom','pos'])
    if s.empty: continue
    reg=[]
    cur=None
    for _,row in s.iterrows():
        if cur and row.chrom==cur['chrom'] and row.pos-cur['end']<=GAP:
            # 前のマーカーと同じ染色体で、1 Mb 以内 → 現在の領域を延長する
            cur['end']=row.pos; cur['n']+=1
            # より強いマーカーがあれば、それを領域のピーク（lead）として記録する
            if row[t]>cur['lead_logP']: cur.update(lead_pos=row.pos,lead_logP=row[t])
        else:
            # 離れている → それまでの領域を確定し、新しい領域を始める
            if cur: reg.append(cur)
            cur=dict(trait=t,chrom=int(row.chrom),start=row.pos,end=row.pos,n=1,lead_pos=row.pos,lead_logP=row[t])
    reg.append(cur)
    out+=reg
# 位置を bp から Mb に換算し保存する
O=pd.DataFrame(out)
O['start_Mb']=(O.start/1e6).round(2)
O['end_Mb']=(O.end/1e6).round(2)
O['lead_Mb']=(O.lead_pos/1e6).round(3)
O['lead_logP']=O.lead_logP.round(2)
O=O[['trait','chrom','start_Mb','end_Mb','lead_Mb','lead_logP','n']]
O.to_csv('tables/gwas_regions_logP5.csv',index=False)
pd.set_option('display.width',200)
print(O.to_string())

# suggestive marker
rows=[]
# 表に載せる形質と、表に表示する名前
lab={'SM3_HN':'SM (3rd internode), HN','SMb_HN':'SM (basal), HN',
     'BS_HN':'BS, HN','BM_HN':'BM, HN',
     'dlnSM3':'ln(HN/SN) SM (3rd)','dlnSMb':'ln(HN/SN) SM (basal)',
     'dlnBS':'ln(HN/SN) BS','dlnBM':'ln(HN/SN) BM'}
# 既報（Chigira et al. 2020）で SN 条件下に報告された領域
prev={('SM3_HN',5,(27,30.5)):'3rd internode diameter',
      ('BS_HN',5,(3,6)):'BS',
      ('BS_HN',6,(7,13)):'BS'}
for _,r in O[O.trait.isin(lab)].iterrows():
    # 載せる領域の条件：示唆的マーカーが2つ以上、またはピークが 7 以上
    keep = r.n>=2 or r.lead_logP>=7
    if not keep: continue
    base=r.trait.split('_')[0] if not r.trait.startswith('dln') else None
    snflag=''
    if base:
        # 領域の両端を 0.5 Mb 広げた範囲で、同じ形質の SN の最大 −log10P が 5 以上なら 'Yes'。
        w=R[(R.chrom==r.chrom)&(R.pos>=(r.start_Mb-0.5)*1e6)&(R.pos<=(r.end_Mb+0.5)*1e6)]
        snflag='Yes' if w[base+'_SN'].max()>=5 else 'No'
    # 既報の領域と重なるかを判定する。
    pv='—'
    for (t,c,(a,b)),v in prev.items():
        if t==r.trait and c==r.chrom and r.end_Mb>=a and r.start_Mb<=b: pv=v
    # 領域の幅が 0.05 Mb 未満（ほぼ1点）のときは、範囲ではなくピークの位置だけを書く
    rows.append(dict(Trait=lab[r.trait],Chr=r.chrom,
                     Region=f'{r.start_Mb:.1f}–{r.end_Mb:.1f}' if r.end_Mb-r.start_Mb>=0.05 else f'{r.lead_Mb:.2f}',
                     Peak=r.lead_logP,n=r.n,SN_this=snflag or '—',Prev=pv))
T=pd.DataFrame(rows)
T.to_csv('tables/Table3_HN_and_response.csv',index=False,encoding='utf-8-sig')
print(T.to_string())
