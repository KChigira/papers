# =============================================================================
# gwas_lmm.py
#  R の rrBLUP パッケージ GWAS 関数と同じ機能をPythonに実装
#  y = μ + β×(マーカー) + g + e
#   y : 形質値（各品種平均）
#   μ : 全体平均（切片）
#   β : 検定するマーカーの効果
#   g : 血縁行列 Kの遺伝的効果（分散： σg²×K）
#   e : 残差（分散： σe²×I）
# 主成分を考慮しないモデル
# =============================================================================
import numpy as np, pandas as pd
from scipy import stats, optimize

def kinship(G):  # G: n x m, -1/1
    # 血縁行列（VanRaden 2008, rrBLUP の A.mat）
    # G : 品種数 n × マーカー数 m の行列、値は -1 か 1
    p=(G.mean(0)+1)/2 # 各マーカーで「1」の対立遺伝子を持つ品種の割合
    W=G-(2*p-1) # 各マーカーの値から平均（2p−1）を引いて中心化
    # K = W W' / (2 Σ p(1−p))
    return W@W.T/(2*np.sum(p*(1-p)))

def reml(y,X,K):
    # 制限付き最尤法（REML）で分散成分を推定する
    # y : 形質値（長さ n）
    # X : 固定効果の行列
    # K : 血縁行列
    n=len(y)
    s,U=np.linalg.eigh(K) # K を固有値分解しておくと、δ を変えるたびに逆行列を計算しなくて済み高速になる（EMMA 法）
    s=np.clip(s,0,None)   # 数値誤差による負の固有値は 0 にする
    # データを固有ベクトルの座標系に回転
    yt=U.T@y; Xt=U.T@X
    def nll(logd):
        # 与えた log(δ) に対する REML 尤度の「−1倍」を返す
        d=np.exp(logd)
        w=1/(s+d)
        XtWX=Xt.T@(Xt*w[:,None])
        b=np.linalg.solve(XtWX,Xt.T@(yt*w))   # 切片を推定
        r=yt-Xt@b
        q=X.shape[1]
        sg=(r*r*w).sum()/(n-q) # σg² の推定値
        return 0.5*((n-q)*np.log(sg)+np.log(s+d).sum()+np.linalg.slogdet(XtWX)[1])
    # Brent 法: log(δ) を −10〜10 の範囲で101点調べて最小の点を探し、その両隣の区間で最適化する
    grid=np.linspace(-10,10,101)
    v=[nll(g) for g in grid]
    i=int(np.argmin(v))
    lo,hi=grid[max(i-1,0)],grid[min(i+1,100)]
    res=optimize.minimize_scalar(nll,bounds=(lo,hi),method='bounded')
    d=np.exp(res.x)
    # 最適な δ のもとで、切片と σg² を計算し直す。
    w=1/(s+d)
    XtWX=Xt.T@(Xt*w[:,None])
    b=np.linalg.solve(XtWX,Xt.T@(yt*w))
    r=yt-Xt@b
    sg=(r*r*w).sum()/(n-X.shape[1])
    # 戻り値：δ、σg²、σe²（= σg²×δ）、SNP遺伝率 h² = σg²/(σg²+σe²) = 1/(1+δ)、固有値 s 、固有ベクトル U
    return dict(delta=d,sg2=sg,se2=sg*d,h2=1/(1+d),s=s,U=U)

def gwas(y,G,K,chunk=50000):
    # y : 形質値、G : 遺伝子型（n × m）、K : 血縁行列
    # chunk : メモリ節約のため、マーカーを5万個ずつに分けて計算する
    n=len(y)
    X=np.ones((n,1)) # 固定効果は切片のみとする（主成分は考慮しない）
    vc=reml(y,X,K) # 分散成分を推定
    # T = diag(1/√(s+δ)) U'
    T=(vc['U']*(1/np.sqrt(vc['s']+vc['delta']))).T
    ys=T@y
    Xs=T@X
    # 切片の効果を取り除く
    Px=Xs@np.linalg.pinv(Xs)
    yr=ys-Px@ys
    m=G.shape[1]
    beta=np.empty(m)
    pv=np.empty(m)
    for a in range(0,m,chunk):
        Ms=T@G[:,a:a+chunk].astype(float)
        Mr=Ms-Px@Ms
        mm=(Mr*Mr).sum(0)
        my=Mr.T@yr
        b=my/mm                 # マーカー効果 β の推定値
        rss=yr@yr-b*my          # 残差平方和
        df=n-2                  # 自由度 = 品種数 − 2
        t=b/np.sqrt(rss/df/mm)  # t 値 = β / 標準誤差
        # 両側 t 検定の P 値
        beta[a:a+chunk]=b;
        pv[a:a+chunk]=2*stats.t.sf(np.abs(t),df)
    # 戻り値：各マーカーの効果、P 値、分散成分の推定結果
    return beta,pv,vc
