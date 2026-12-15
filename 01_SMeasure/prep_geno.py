# =============================================================================
# prep_geno.py
# GWAS 用の遺伝子型データをrun_gwas.py の入力形式に変換する
# 【入力】../data/Oryza_141_..._imputed_score.csv  … 遺伝子型（-1 / 1 の2値）
#         ../data/Oryza_141_..._imputed_marker.csv … マーカー情報（染色体、位置など）
# =============================================================================
import pandas as pd, numpy as np, time
import os

t=time.time()
# 列名を読みこむ
hdr=pd.read_csv('data/Oryza_141_Uni_180403.remHet.MS0.9_bi_MQ20_DP3-1000_maf0.025.imputed_score.csv',nrows=0).columns.tolist()
# 1列目以外を int8で読むよう指定(メモリ節約)
dt={c:np.int8 for c in hdr[1:]}
dt[hdr[0]]=str
# 遺伝子型（行＝マーカー、列＝系統）
S=pd.read_csv('data/Oryza_141_Uni_180403.remHet.MS0.9_bi_MQ20_DP3-1000_maf0.025.imputed_score.csv',dtype=dt,index_col=0,engine='c')
# マーカー情報を読み込む
M=pd.read_csv('data/Oryza_141_Uni_180403.remHet.MS0.9_bi_MQ20_DP3-1000_maf0.025.imputed_marker.csv',index_col=0)

# 確認
print(S.shape, M.shape, time.time()-t, 'values', np.unique(S.values[:1000]))
(S.index==M.index).all()

# 変換結果を保存
np.save('gwas/geno_all.npy',S.values)
pd.Series(S.columns).to_csv('gwas/geno_samples.csv',index=False)
M.to_csv('gwas/markers.csv')
