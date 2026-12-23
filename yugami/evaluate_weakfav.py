"""yugami/CRITERIA_WEAKFAV.md の測定。python -m yugami.evaluate_weakfav history.db keiba.db"""
import json

import numpy as np
import pandas as pd

from src.features import yugami as Y
from yugami import evaluate_balanced as B

print('\n==== 弱い1番人気 ====')
f = B.e[B.e.popularity == 1].reset_index(drop=True)
band = pd.cut(f.n, [7, 10, 13, 16, 18], labels=False)
f['t'] = (f.place <= 3) * 1.
cap = f.pay.clip(upper=Y.PAY_CAP)
RES = {'W1': (f.t - f.groupby(band).t.transform('mean')).to_numpy() * 100,
       'W2': (cap - cap.groupby(band).transform('mean')).to_numpy()}
sig = [i for _, i in Y.signal_masks(f) if len(i) >= 150]
A = np.zeros((len(f), len(sig)), np.float32)
for j, i in enumerate(sig):
    A[i, j] = 1
m = f.m.to_numpy()
flag = {k: np.full(len(f), np.nan) for k in RES}
for t in range(B.START, B.nm_):
    w, now = (m < t) & (m >= t - 24), m == t
    if not now.any():
        continue
    n = A[w].sum(0)
    use = n >= 150
    for k, u in RES.items():
        d = np.where(use, (A[w].T @ (u[w] - u[w].mean())) / (n + 300), 0.)
        sc = (A @ d) / np.maximum(A @ use.astype(np.float32), 1)
        flag[k][now] = sc[now] <= np.quantile(sc[w], .2)
R = B.p[B.F['R']]
res = {}
for k in RES:
    fl = dict(zip(f.race_id, flag[k]))
    for lab, lo, hi in (('探索', B.START, B.SPLIT),):
        g = f[(m >= lo) & (m < hi)]
        z = flag[k][(m >= lo) & (m < hi)] == 1
        q = R[(R.m >= lo) & (R.m < hi)]
        y = (q.race_id.map(fl) == 1).to_numpy()
        res[k] = q.pay_b[y].mean() - q.pay_b[~y].mean()
        print(lab, k, '該当', round(z.mean() * 100, 1), '% 1番人気3着内', round(100 * g.t[z].mean(), 1), 'vs', round(100 * g.t[~z].mean(), 1),
              '複勝回収', round(g.pay[z].mean(), 1), 'vs', round(g.pay[~z].mean(), 1), '| 拮抗馬 N', y.sum(), '回収', round(q.pay_b[y].mean(), 1), 'vs', round(q.pay_b[~y].mean(), 1), '3着内', round(q.top_b[y].mean(), 1), 'vs', round(q.top_b[~y].mean(), 1))
best = max(res, key=res.get)
fl = dict(zip(f.race_id, flag[best]))
g, z = f[m >= B.SPLIT], flag[best][m >= B.SPLIT] == 1
q = R[(R.m >= B.SPLIT) & R.race_id.isin(fl)].reset_index(drop=True)
y = (q.race_id.map(fl) == 1).to_numpy()
v = q.pay_b.to_numpy()
obs = v[y].mean() - v[~y].mean()
dfav = 100 * (g.t[z].mean() - g.t[~z].mean())
rr = q.drop_duplicates('race_id')[['race_id', 'date']].reset_index(drop=True)
ri = q.race_id.map({r: i for i, r in enumerate(rr.race_id)}).to_numpy()
ry = rr.race_id.map(fl).to_numpy() == 1
day = rr.date.astype('category').cat.codes.to_numpy()
o = np.argsort(day, kind='stable')
rng = np.random.default_rng(20261224)
null = []
for _ in range(4000):
    s = np.empty(len(rr), bool)
    s[o] = ry[np.lexsort((rng.random(len(rr)), day))]
    yy = s[ri]
    null.append(v[yy].mean() - v[~yy].mean())
null = np.array(null)
P = (1 + (null >= obs).sum()) / 4001
t = pd.DataFrame({'d': q.date, 'a': v * y, 'na': y, 'b': v * ~y, 'nb': ~y}).groupby('d').sum().to_numpy(float)
bs = []
for _ in range(4000):
    s = t[rng.integers(0, len(t), len(t))].sum(0)
    bs.append(s[0] / s[1] - s[2] / s[3])
ci = np.quantile(bs, [.025, .975])
print('\n選んだ腕', best)
print('確認 1番人気3着内 弱い', round(100 * g.t[z].mean(), 1), '他', round(100 * g.t[~z].mean(), 1), '差', round(dfav, 2), '複勝回収', round(g.pay[z].mean(), 1), 'vs', round(g.pay[~z].mean(), 1), 'N', z.sum())
print('確認 拮抗馬 N', y.sum(), '回収', round(v[y].mean(), 2), 'vs', round(v[~y].mean(), 2), '差', round(obs, 2), 'CI', ci.round(2), 'P', round(P, 4), '帰無', null.mean().round(2), null.std().round(2), '3着内', round(q.top_b[y].mean(), 1), 'vs', round(q.top_b[~y].mean(), 1))
# 報告だけ: 本番の◎軸の買い目
con = B.k
db = pd.read_sql("select race_id,bet_type,amount,payout from displayed_bets where snapshot in('article_steady','article_aggr') and is_hit!=-1", con)
db['w'] = db.race_id.map(fl)
db = db[db.w.notna()]
print(db.groupby(['w', 'bet_type']).apply(lambda a: pd.Series({'レース': a.race_id.nunique(), '回収%': round(100 * a.payout.sum() / a.amount.sum(), 1)}), include_groups=False).unstack(0).to_string())
z_ = db.groupby('w')[['payout', 'amount']].sum()
print('全券種', (100 * z_.payout / z_.amount).round(1).to_dict())
ok = (bool(obs > 0 and P < .10), bool(dfav <= -5))
print('判定', ok, '合格' if all(ok) else '不合格')
json.dump({'arm': best, 'explore': res, 'n': int(y.sum()), 'weak': v[y].mean(), 'other': v[~y].mean(), 'diff': obs, 'ci': list(ci), 'p': P, 'fav_top3_diff': dfav, 'pass': all(ok)}, open('yugami/result_weakfav.json', 'w'), ensure_ascii=False, indent=1, default=float)
