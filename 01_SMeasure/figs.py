# =============================================================================
# figs.py
# Fig.3, 4, 5, 6, S1
# run_gwas.py の出力（gwas/gwas_logP.pkl）が必要
# =============================================================================
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg') # ファイルへ描画する設定
import matplotlib.pyplot as plt
from scipy import stats

# 品種情報と品種平均を読み込む
info=pd.read_csv('data/CultivarData146_ja.csv',index_col=0,encoding='cp932')
grp=pd.read_csv('data/CultivarData146_ja.csv',index_col=0,encoding='cp932').group
sn=pd.read_csv('data/Traits146_2019_TUAT.csv',index_col=0)
hn=pd.read_csv('data/Traits146_HN2019_TUAT.csv',index_col=0)

# pheno.py の BSr 参照
for d in (sn,hn): d['BSr']=d.BreakingMoment*10/d.SectionModulus
    
# 図の色
BLUE,ORANGE,AQUA,VIOLET,GRAY='#2a78d6','#eb6834','#1baf7a','#6250d6','#8a8985'
# 品種群ごとの（群名, 凡例の文字, 色, マーカーの形, 大きさ）
GS=[('Modern','Modern cultivars (115)',AQUA,'o',16),('Landrace','Landraces (20)',ORANGE,'D',22),('HY','HY cultivars (11)',VIOLET,'s',20)]
# 図全体の書式
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e'})
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif'] 
plt.rcParams['mathtext.fontset'] = 'stix'

# fig3：SN（横軸）と HN（縦軸）の散布図 ----
fig,ax=plt.subplots(1,4,figsize=(12.8,3.3))
spec=[('BreakingMoment','(A) BM, basal internode (gf cm)'),('BSr','(B) BS, basal internode (gf mm$^{-2}$)'),
      ('SectionModulus3rd','(C) SM, 3rd internode (mm$^3$)'),('SectionModulus','(D) SM, basal internode (mm$^3$)')]
for i,(t,lab) in enumerate(spec):
    # 両条件に値がある品種だけを使い、縦軸と横軸の範囲を揃える
    a,b=sn[t],hn[t]
    ok=a.notna()&b.notna()
    lo=min(a[ok].min(),b[ok].min())*0.9
    hi=max(a[ok].max(),b[ok].max())*1.05
    ax[i].plot([lo,hi],[lo,hi],color=GRAY,lw=1,ls='--',zorder=0) 
    for g,lb,c,mk,s in GS:
        k=ok&(grp==g)
        ax[i].scatter(a[k],b[k],s=s,marker=mk,color=c,edgecolor='white',lw=0.5,label=lb)
    # 相関係数 r は135品種（HY を除く）と全品種の2通りで計算
    k135=ok&(grp!='HY')
    r135=stats.pearsonr(a[k135],b[k135])[0]
    r=stats.pearsonr(a[ok],b[ok])[0]
    ch=(b[ok].mean()/a[ok].mean()-1)*100
    ax[i].text(0.04,0.96,f'r = {r:.2f}\nr (135 panel) = {r135:.2f}',transform=ax[i].transAxes,va='top',fontsize=10)
    ax[i].set_xlim(lo,hi); ax[i].set_ylim(lo,hi)
    ax[i].set_xlabel('Standard N (50 kg N ha$^{-1}$)'); ax[i].set_ylabel('High N (250 kg N ha$^{-1}$)')
    ax[i].set_title(lab,fontsize=12,loc='left')
# 凡例
fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,fontsize=11,loc='lower center',ncol=3)
fig.tight_layout(rect=(0,0.07,1,1))
fig.savefig('fig/Fig3_SN_vs_HN.png',dpi=300)
plt.close()


# Fig. 4
# sh：最下位伸長節間の位置のずれ（HN − SN）、db：最下位伸長節間 SM の対数比、d3：第3節間 SM の対数比
sh=(hn.BasalInternode-sn.BasalInternode)
db=np.log(hn.SectionModulus/sn.SectionModulus)
d3=np.log(hn.SectionModulus3rd/sn.SectionModulus3rd)
fig,ax=plt.subplots(1,1,figsize=(3.3,3.3))
# 点が重ならないよう、横方向にずらして描く（乱数シードを固定）。
cats=[-1,0,1,2]
rng=np.random.default_rng(1)
# (A) ずれの大きさごとに、最下位伸長節間 SM の応答を点で描き、平均を横線で示す。
for j,c in enumerate(cats):
    y=db[sh==c]; x=j+rng.uniform(-0.18,0.18,len(y))
    ax.scatter(x,y,s=14,color=GRAY,edgecolor='white',lw=0.4)
    ax.plot([j-0.28,j+0.28],[y.mean()]*2,color='#0b0b0b',lw=1.5)
    # 各グループの品種数を図の下部に書く
    ax.text(j, -0.95, f'n={len(y)}', ha='center', fontsize=7, color='#0b0b0b') 
ax.axhline(0,color=GRAY,lw=0.6)
ax.set_xticks(range(4))
ax.set_xticklabels(['−1','0','+1','+2'])
ax.set_xlabel('Shift of basal internode under HN\n(positions downward from top)')
ax.set_ylabel('ΔlnSM, basal internode')
ax.set_ylim(-1.0,1.0)
fig.tight_layout()
fig.savefig('fig/Fig4_internode_shift_groups.png',dpi=300)
plt.close()


#030 
# 第3節間 SM の応答
cats=[-1,0,1,2]
rng=np.random.default_rng(1)
fig,ax=plt.subplots(1,1,figsize=(3.3,3.3))
for j,(gg,lb,c,mk,sz) in enumerate(GS):
    y=d3[grp==gg]
    x=j+rng.uniform(-0.18,0.18,len(y))
    ax.scatter(x,y,s=sz,marker=mk,color=c,edgecolor='white',lw=0.4)
    ax.plot([j-0.28,j+0.28],[y.mean()]*2,color='#0b0b0b',lw=1.5)
ax.axhline(0,color=GRAY,lw=0.6)
ax.set_xticks(range(3))
ax.set_xticklabels(['Modern\n(115)','Landrace\n(20)','HY\n(11)'])
# 在来品種と近代品種の差の Mann–Whitney の U 検定の P 値を図中に書く。
p=stats.mannwhitneyu(d3[grp=='Landrace'],d3[grp=='Modern']).pvalue
ax.set_ylim(-0.85,0.65)
ax.text(0.5,0.99,f'Landrace vs Modern: P = {p:.3f}',transform=ax.transAxes,ha='center',va='top',fontsize=8)
ax.set_ylabel('ΔlnSM, 3rd internode')
fig.tight_layout()
fig.savefig('fig/Fig5_internode_shift_groups.png',dpi=300)
plt.close()



# Fig 6, S1 マンハッタンプロット ----
R=pd.read_pickle('gwas/gwas_logP.pkl')
# 12本の染色体を左から順に1本の横軸に並べるため、各染色体の開始位置を計算する
# 染色体の間に 3 Mb のすき間を空ける
chroms=sorted(R.chrom.unique())
off={}; cum=0; ticks=[]
for c in chroms:
    mx=R.pos[R.chrom==c].max()
    off[c]=cum
    ticks.append(cum+mx/2)
    cum+=mx+3e6
X=R.pos+R.chrom.map(off)


# HN
rows=[('SM3_HN','(A) SM, 3rd internode, HN'),('SMb_HN','(B) SM, basal internode, HN'),
      ('BS_HN','(C) BS, basal internode, HN'),('BM_HN','(D) BM, basal internode, HN'),
      ('dlnSM3','(E) ln(HN/SN) of SM, 3rd internode'),('dlnSMb','(F) ln(HN/SN) of SM, basal internode'),
      ('dlnBS','(G) ln(HN/SN) of BS'),('dlnBM','(H) ln(HN/SN) of BM')]
fig,ax=plt.subplots(len(rows),1,figsize=(6.4,13.7),sharex=True)
bonf=-np.log10(0.05/len(R)) # Bonferroni 閾値
for i,(t,lab) in enumerate(rows):
    # 点の数を減らすため、−log10P ≤ 1 のマーカーは10個に1個だけ描く
    y=R[t].values
    sel=(y>1)|(np.arange(len(y))%10==0)
    # 奇数番と偶数番の染色体で色を変える。
    cols=np.where(R.chrom.values%2==1,BLUE,'#153c6b')
    ax[i].scatter(X.values[sel]/1e6,y[sel],s=2,c=cols[sel],rasterized=True,lw=0)
    # Suggestive（−log10P = 5）, Bonferroni
    ax[i].axhline(5,color=ORANGE,lw=0.8,ls='--')
    ax[i].axhline(bonf,color='#d03b3b',lw=0.8,ls=':')
    ax[i].set_ylabel('−log$_{10}$P',fontsize=15)
    ax[i].set_title(lab,fontsize=15,loc='left')
    ax[i].set_ylim(0,10)
    ax[i].tick_params(axis="both", labelsize=13)
ax[-1].set_xticks(np.array(ticks)/1e6)
ax[-1].set_xticklabels([str(c) for c in chroms],fontsize=13)
ax[-1].set_xlabel('Chromosome',fontsize=15)
fig.tight_layout()
fig.savefig('fig/Fig6_manhattan.png',dpi=250); plt.close()


# SN
rows=[('SM3_SN','(A) SM, 3rd internode, SN'),('SMb_SN','(B) SM, basal internode, SN'),
      ('BS_SN','(C) BS, basal internode, SN'),('BM_SN','(D) BM, basal internode, SN')]
fig,ax=plt.subplots(len(rows),1,figsize=(6.4,7.3),sharex=True)
for i,(t,lab) in enumerate(rows):
    y=R[t].values
    sel=(y>1)|(np.arange(len(y))%10==0)
    cols=np.where(R.chrom.values%2==1,BLUE,'#153c6b')
    ax[i].scatter(X.values[sel]/1e6,y[sel],s=2,c=cols[sel],rasterized=True,lw=0)
    ax[i].axhline(5,color=ORANGE,lw=0.8,ls='--')
    ax[i].axhline(bonf,color='#d03b3b',lw=0.8,ls=':')
    ax[i].set_ylabel('−log$_{10}$P',fontsize=15)
    ax[i].set_title(lab,fontsize=15,loc='left')
    ax[i].set_ylim(0,10)
    ax[i].tick_params(axis="both", labelsize=13)
ax[-1].set_xticks(np.array(ticks)/1e6)
ax[-1].set_xticklabels([str(c) for c in chroms],fontsize=13)
ax[-1].set_xlabel('Chromosome',fontsize=15)
fig.tight_layout()
fig.savefig('fig/FigS1_manhattan_SN.png',dpi=250); plt.close()
