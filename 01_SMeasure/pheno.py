# =============================================================================
# pheno.py
# Table 1, 2, S2
# =============================================================================
import pandas as pd, numpy as np
from scipy import stats
info=pd.read_csv('data/CultivarData146_ja.csv',index_col=0,encoding='cp932')
sn=pd.read_csv('data/Traits146_2019_TUAT.csv',index_col=0)
hn=pd.read_csv('data/Traits146_HN2019_TUAT.csv',index_col=0)

# 品種群を3グループに分ける
grp=np.where(~info.in_GWAS135,'HY',np.where(info.roots=='Landrace','Landrace','Modern'))
grp=pd.Series(grp,index=info.index)
print(grp.value_counts().to_dict())

for d in (sn,hn):
    # 稈壁の厚さ =（外径 − 内径）/ 2、　WallS=短軸、WallL=長軸
    d['WallS']=(d.ShortOuterDiameter-d.ShortInnerDiameter)/2
    d['WallL']=(d.LongOuterDiameter-d.LongInnerDiameter)/2
    # 第3節間の稈壁の厚さ
    d['WallS3']=(d.SOD3rd-d.SID3rd)/2
    d['WallL3']=(d.LOD3rd-d.LID3rd)/2
    # BSr = 各品種平均の BM ÷ 各品種平均の SM　　　×10 は単位換算（gf cm → gf mm）
    # 表の BendingStress 列は稈1本ごとの BM/SM の平均で、両者はわずかに異なる
    d['BSr']=d.BreakingMoment*10/d.SectionModulus
    

# Table 1
def table(ids,label):
    rows=[]
    T=[('Days to heading','DaysToHeading',1),('Culm length (cm)','CulmLength',1),('Tillers per plant','StemNumber',1),('Spikelets per plant','SpikeletNumberPlant',0),
       ('Basal internode position (from top)','BasalInternode',2),
       ('3rd internode: outer minor diameter a1 (mm)','SOD3rd',2),('3rd internode: outer major diameter b1 (mm)','LOD3rd',2),
       ('3rd internode: inner minor diameter a2 (mm)','SID3rd',2),('3rd internode: inner major diameter b2 (mm)','LID3rd',2),
       ('3rd internode: wall thickness, minor axis (mm)','WallS3',3),('3rd internode: wall thickness, major axis (mm)','WallL3',3),('3rd internode: SM (mm3)','SectionModulus3rd',2),
       ('Basal internode: outer minor diameter a1 (mm)','ShortOuterDiameter',2),('Basal internode: outer major diameter b1 (mm)','LongOuterDiameter',2),
       ('Basal internode: inner minor diameter a2 (mm)','ShortInnerDiameter',2),('Basal internode: inner major diameter b2 (mm)','LongInnerDiameter',2),
       ('Basal internode: wall thickness, minor axis (mm)','WallS',3),('Basal internode: wall thickness, major axis (mm)','WallL',3),
       ('Basal internode: SM (mm3)','SectionModulus',2),('Basal internode: BS (gf mm-2)','BendingStress',0),
       ('Basal internode: BM (gf cm)','BreakingMoment',0),('Culm tissue density (g cm-3)','CulmDensity',3)]
    for lab,t,dg in T:
        # SN と HN の両方に値がある品種だけ選択
        a,b=sn.loc[ids,t],hn.loc[ids,t]
        ok=a.notna()&b.notna(); a,b=a[ok],b[ok]
        # 対応のある t 検定（同じ品種の SN と HN の差の平均が 0 かを検定）
        p=stats.ttest_rel(b,a).pvalue
        # SN と HN の値の Pearson 相関（品種の順位が条件間で保たれるか）。
        r=stats.pearsonr(a,b)[0]
        # n=品種数, SN/HN=平均 ± 標準偏差, change=平均の変化率(%), n_dec=HN で値が下がった品種数
        rows.append(dict(trait=lab,n=int(ok.sum()),SN=f'{a.mean():.{dg}f} ± {a.std():.{dg}f}',HN=f'{b.mean():.{dg}f} ± {b.std():.{dg}f}',change=f'{(b.mean()/a.mean()-1)*100:+.1f}',
                         P='< 0.001' if p<0.001 else f'{p:.3f}',r=f'{r:.2f}',n_dec=int((b<a).sum())))
    D=pd.DataFrame(rows)
    D.to_csv(f'tables/Table1_paired_{label}.csv', index=False, encoding="utf-8-sig")
    return D
pd.set_option('display.width',250)
print(table(info.index,'146').to_string())



# Table 2: decomposition (cultivar means, ratio-of-means BS) on cultivars with BM in both
ok=sn.BreakingMoment.notna()&hn.BreakingMoment.notna()
def decomp(ids,lab):
    # ln(BM) = ln(SM) + ln(BS) + a
    # ΔlnBM = ΔlnSM + ΔlnBS
    dBM=np.log(hn.BreakingMoment/sn.BreakingMoment)[ids]
    dSM=np.log(hn.SectionModulus/sn.SectionModulus)[ids]
    dBS=dBM-dSM
    v=dBM.var()
    out=dict(set=lab,
        n=len(ids),
        mean_dBM=dBM.mean(),
        mean_dSM=dSM.mean(),
        mean_dBS=dBS.mean(),
        # BM の平均的な変化のうち SM と BS が占める割合
        meanshare_SM=dSM.mean()/dBM.mean(),
        meanshare_BS=dBS.mean()/dBM.mean(),
        # Var(ΔlnBM) = Cov(ΔlnBM,ΔlnSM) + Cov(ΔlnBM,ΔlnBS) 
        var_dBM=v,
        var_dSM=dSM.var(),
        var_dBS=dBS.var(),
        cov_dBM_dSM=np.cov(dBM,dSM)[0,1],
        cov_dBM_dBS=np.cov(dBM,dBS)[0,1],
        varshare_SM=np.cov(dBM,dSM)[0,1]/v,
        varshare_BS=np.cov(dBM,dBS)[0,1]/v,
        # 相関係数
        r_dBM_dSM=stats.pearsonr(dBM,dSM)[0],
        r_dBM_dBS=stats.pearsonr(dBM,dBS)[0])
    for nm,d in (('SN',sn),('HN',hn)):
        # 各条件の中で、品種間の lnBM のばらつきを SM と BS の寄与に分ける
        lb=np.log(d.BreakingMoment[ids])
        ls=np.log(d.SectionModulus[ids])
        lBS=lb-ls
        out['var_BM_within_'+nm]=lb.var()
        out['var_SM_within_'+nm]=ls.var()
        out['var_BS_within_'+nm]=lBS.var()
        out['cov_SM_within_'+nm]=np.cov(lb,ls)[0,1]
        out['cov_BS_within_'+nm]=np.cov(lb,lBS)[0,1]
        out['varshare_SM_within_'+nm]=np.cov(lb,ls)[0,1]/lb.var()
        out['varshare_BS_within_'+nm]=np.cov(lb,lBS)[0,1]/lb.var()
    return out    
ids146=info.index[ok]
Dc=pd.DataFrame([decomp(ids146,'146 (BM available)')]).set_index('set').T
Dc.to_csv('tables/Table2_decomposition.csv')


# Table S2 group comparisons
# ---- 群間比較 ----
# 各形質について、landrace, Modern, HY の平均、Mann–Whitney の U 検定（順位に基づく2群比較）の P 値をCSV に出力
def gcomp(x,trait,cond):
    L=x[grp=='Landrace'].dropna()
    M=x[grp=='Modern'].dropna()
    H=x[grp=='HY'].dropna()
    row=dict(trait=trait,condition=cond)
    for g,v in (('Landrace',L),('Modern',M),('HY',H)):
        row['n_'+g]=len(v)
        row['mean_'+g]=v.mean()
        row['sd_'+g]=v.std()
    row['P_Landrace_vs_Modern']=stats.mannwhitneyu(L,M).pvalue
    row['P_HY_vs_Modern']=stats.mannwhitneyu(H,M).pvalue
    return row

G=[]
for t in ['SectionModulus3rd','SectionModulus','BSr','BreakingMoment','CulmLength']:
    for nm,d in (('SN',sn),('HN',hn)):
        G.append(gcomp(d[t],t,nm))
# 窒素応答 ΔlnX = ln(HN / SN)
for t in ['SectionModulus3rd','SectionModulus','BSr','BreakingMoment','CulmLength']:
    G.append(gcomp(np.log(hn[t]/sn[t]),t,'dln(HN/SN)'))
G=pd.DataFrame(G)
print(G.round(3).to_string())
G.to_csv('tables/TableS2_group_comparison.csv',index=False,encoding='utf-8-sig')
