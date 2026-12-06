# -*- coding: utf-8 -*-
"""venue/CRITERIA_VENUE.md の測定。

問1: `fuku_prob` の「予測 − 実測」の乖離は会場ごとに有意に違うか（診断）
問2: 会場ごとの較正で埋められるか（学習期で当て、検証期で判定）

🔴 会場ごとの単調変換はレース内の順位を1つも変えない（同じレースの全馬が同じ会場）。
   したがって AUC は不変であるべきで、動いたら配線が壊れている（中止条件1）。
🔴 本番の data/ には1バイトも書かない。読むのは keiba.db の race_predictions だけ。

使い方: python3 venue/eval_venue.py
"""
import sqlite3
from collections import Counter, defaultdict

import numpy as np

KEIBA = 'data/keiba.db'
SPLIT = '2026-09-12'
NBIN = 10
SHUFFLE = 200
INJECT = 0.50
BOOT = 10_000
SEED = 20261206
MIN_VENUE_N = 30
EPS = 1e-12


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def load():
    con = sqlite3.connect(KEIBA)
    con.row_factory = sqlite3.Row
    q = """SELECT date, race_id, racecourse, rl_rank, fuku_prob, actual_place
           FROM race_predictions
           WHERE fuku_prob IS NOT NULL AND actual_place IS NOT NULL
             AND racecourse IS NOT NULL AND racecourse <> ''"""
    rows = [dict(r) for r in con.execute(q)]
    con.close()
    for r in rows:
        r['y'] = 1 if int(r['actual_place']) <= 3 else 0
        r['p'] = float(r['fuku_prob'])
        r['x'] = float(logit(np.array([r['p']]))[0])
        r['axis'] = (r['rl_rank'] == 1)
    return rows


def pack(rows):
    return (np.array([r['x'] for r in rows]), np.array([r['y'] for r in rows], float),
            np.array([r['p'] for r in rows]))


def fit_platt(x, y, groups=None, ngroup=1, per_slope=False, iters=200):
    """sigmoid(a[g]*x + b[g]) を IRLS で当てる。groups=None なら単一。"""
    if groups is None:
        groups = np.zeros(len(x), int)
        ngroup = 1
    na = ngroup if per_slope else 1
    # パラメータ: [a_0..a_{na-1}, b_0..b_{ngroup-1}]
    th = np.zeros(na + ngroup)
    th[:na] = 1.0
    for _ in range(iters):
        a = th[groups] if per_slope else np.full(len(x), th[0])
        b = th[na + groups]
        z = a * x + b
        p = sig(z)
        w = np.maximum(p * (1 - p), 1e-9)
        r = y - p
        # 設計行列（疎だが小さいので密で組む）
        cols = []
        for g in range(na):
            m = (groups == g) if per_slope else np.ones(len(x), bool)
            cols.append(np.where(m, x, 0.0))
        for g in range(ngroup):
            cols.append((groups == g).astype(float))
        X = np.column_stack(cols)
        g_ = X.T @ r
        H = X.T @ (X * w[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g_)
        th = th + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return th, na


def apply_fit(th, na, x, groups):
    a = th[groups] if na > 1 else np.full(len(x), th[0])
    return sig(a * x + th[na + groups])


def ece(p, y, nbin=NBIN):
    edges = np.linspace(0, 1, nbin + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, nbin - 1)
    tot = 0.0
    for b in range(nbin):
        m = idx == b
        if not m.any():
            continue
        tot += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return tot


def logloss(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(p, y):
    return float(((p - y) ** 2).mean())


def auc(p, y):
    o = np.argsort(p, kind='mergesort')
    ys = y[o]
    ps = p[o]
    ranks = np.empty(len(ps))
    i = 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1
        i = j + 1
    n1 = ys.sum()
    n0 = len(ys) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((ranks[ys == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    rng = np.random.default_rng(SEED)
    rows = load()
    tr = [r for r in rows if r['date'] <= SPLIT]
    va = [r for r in rows if r['date'] > SPLIT]
    venues = sorted({r['racecourse'] for r in rows})
    vid = {v: i for i, v in enumerate(venues)}
    print(f'全馬の行 {len(rows)}  学習期 {len(tr)} / 検証期 {len(va)}（分割 {SPLIT}）')
    tr_ax = [r for r in tr if r['axis']]
    va_ax = [r for r in va if r['axis']]
    print(f'軸の行    学習期 {len(tr_ax)} / 検証期 {len(va_ax)}')
    print(f'会場 {len(venues)}: {venues}')

    xtr, ytr, ptr = pack(tr)
    xva, yva, pva = pack(va)
    gtr = np.array([vid[r['racecourse']] for r in tr])
    gva = np.array([vid[r['racecourse']] for r in va])
    axva = np.array([r['axis'] for r in va])

    # ---------- 中止条件2: 腕0 の全馬 ECE が 0.0515 の桁か ----------
    e0_all = ece(np.concatenate([ptr, pva]), np.concatenate([ytr, yva]))
    print(f'\n### 中止条件2  腕0 の全馬 ECE = {e0_all:.4f}'
          f'（calib/RESULTS.md 0.0515・許容 ±0.015 → '
          f'{"OK" if abs(e0_all - 0.0515) <= 0.015 else "🔴 発火"}）')

    # ---------- 問1: 会場ごとの乖離（診断・検証期の軸の行） ----------
    print('\n### 問1  会場ごとの「予測平均 − 実測率」（検証期・軸の行）')
    print(f'{"会場":<6}{"N":>5}{"予測平均":>9}{"実測率":>8}{"乖離":>9}{"SE":>7}')
    gaps, usable = {}, []
    for v in venues:
        sub = [r for r in va_ax if r['racecourse'] == v]
        n = len(sub)
        if n == 0:
            continue
        pm = np.mean([r['p'] for r in sub])
        am = np.mean([r['y'] for r in sub])
        se = (am * (1 - am) / n) ** 0.5
        flag = '' if n >= MIN_VENUE_N else '  🔴判定不能(N<30)'
        print(f'{v:<6}{n:>5}{pm * 100:>8.1f}%{am * 100:>7.1f}%'
              f'{(pm - am) * 100:>+8.1f}pt{se * 100:>6.1f}pt{flag}')
        if n >= MIN_VENUE_N:
            gaps[v] = pm - am
            usable.append(v)
    allp = np.array([r['p'] for r in va_ax])
    ally = np.array([r['y'] for r in va_ax], float)
    print(f'{"全体":<6}{len(va_ax):>5}{allp.mean() * 100:>8.1f}%{ally.mean() * 100:>7.1f}%'
          f'{(allp.mean() - ally.mean()) * 100:>+8.1f}pt')
    stat = float(np.std(list(gaps.values())))
    print(f'\n統計量＝会場間の乖離の標準偏差 = {stat * 100:.2f}pt（判定可能な {len(usable)} 会場）')

    # 対照群A: 会場ラベルをレース単位で並べ替え
    labels = [r['racecourse'] for r in va_ax]
    nulls = []
    for _ in range(SHUFFLE):
        sh = rng.permutation(labels)
        g2 = defaultdict(list)
        for r, lab in zip(va_ax, sh):
            g2[lab].append(r)
        vals = [np.mean([x['p'] for x in s]) - np.mean([x['y'] for x in s])
                for v, s in g2.items() if len(s) >= MIN_VENUE_N]
        if len(vals) >= 2:
            nulls.append(float(np.std(vals)))
    nulls = np.array(nulls)
    p95 = float(np.percentile(nulls, 95))
    print(f'対照群A  帰無の平均 {nulls.mean() * 100:.2f}pt / std {nulls.std() * 100:.2f}pt / '
          f'95%点 {p95 * 100:.2f}pt / 2*std/√{len(nulls)} = {2 * nulls.std() / len(nulls) ** .5 * 100:.2f}pt')
    print(f'         実測 {stat * 100:.2f}pt が帰無の95%点 {p95 * 100:.2f}pt を '
          f'{"**超える**" if stat > p95 else "超えない"}')

    # ---------- 問2: 腕1〜3 ----------
    print('\n### 問2  較正の腕（学習期で当て、検証期の軸の行で評価）')
    arms = {}
    th1, na1 = fit_platt(xtr, ytr)
    arms['腕1 全体較正'] = apply_fit(th1, na1, xva, np.zeros(len(xva), int))
    th2, na2 = fit_platt(xtr, ytr, gtr, len(venues), per_slope=False)
    arms['腕2 会場ごと切片'] = apply_fit(th2, na2, xva, gva)
    th3, na3 = fit_platt(xtr, ytr, gtr, len(venues), per_slope=True)
    arms['腕3 会場ごと傾き+切片'] = apply_fit(th3, na3, xva, gva)

    e0 = ece(pva[axva], yva[axva])
    l0 = logloss(pva[axva], yva[axva])
    b0 = brier(pva[axva], yva[axva])
    a0 = auc(pva, yva)
    print(f'{"腕":<22}{"ECE":>8}{"LogLoss":>10}{"Brier":>9}{"AUC(全馬)":>11}')
    print(f'{"腕0 現状":<22}{e0:>8.4f}{l0:>10.4f}{b0:>9.4f}{a0:>11.4f}')
    res = {}
    for nm, pv in arms.items():
        e = ece(pv[axva], yva[axva])
        l = logloss(pv[axva], yva[axva])
        b = brier(pv[axva], yva[axva])
        a = auc(pv, yva)
        res[nm] = (e, l, b, a)
        print(f'{nm:<22}{e:>8.4f}{l:>10.4f}{b:>9.4f}{a:>11.4f}')

    print('\n### 合格基準（腕2 が本線）')
    e2, l2, b2, a2 = res['腕2 会場ごと切片']
    c1 = e2 < e0 * 0.8
    c2 = (l2 <= l0 + 0.001) and (b2 <= b0 + 0.001)
    c3 = abs(a2 - a0) <= 0.0005
    print(f'1. ECE が2割以上改善      {e2:.4f} < {e0 * 0.8:.4f} … {"✅" if c1 else "❌"}')
    print(f'2. LogLoss/Brier 悪化なし  {l2:.4f}<={l0 + 0.001:.4f} / '
          f'{b2:.4f}<={b0 + 0.001:.4f} … {"✅" if c2 else "❌"}')
    print(f'3. |ΔAUC| <= 0.0005       {abs(a2 - a0):.6f} … '
          f'{"✅" if c3 else "🔴 中止条件1 発火"}')
    print(f'→ 腕2 は {"合格" if (c1 and c2 and c3) else "**不合格**"}')
    print(f'   腕3 が腕2 を上回るか: ECE {res["腕3 会場ごと傾き+切片"][0]:.4f} vs {e2:.4f} → '
          f'{"腕3" if res["腕3 会場ごと傾き+切片"][0] < e2 else "腕2（パラメータの少ない側を採る）"}')

    # ---------- 腕2 の会場ごと切片 ----------
    print('\n### 腕2 の推定（学習期）  共通傾き a = %.4f' % th2[0])
    base = th2[1:]
    for v in venues:
        print(f'  {v:<6} b = {base[vid[v]]:+.4f}  （全会場平均との差 {base[vid[v]] - base.mean():+.4f}）')

    # ---------- 対照群B: 東京の logit に +0.50 を注入して切片が戻るか ----------
    print('\n### 対照群B  注入の復元（東京の logit に +%.2f）' % INJECT)
    for inj, tag in ((0.0, '本物が無いとき'), (INJECT, f'注入 +{INJECT:.2f}')):
        x2 = xtr.copy()
        x2[gtr == vid['東京']] += inj
        thB, naB = fit_platt(x2, ytr, gtr, len(venues), per_slope=False)
        shift = thB[1 + vid['東京']] - th2[1 + vid['東京']]
        exp = -inj * thB[0]
        print(f'  {tag:<16} b_東京 の変化 {shift:+.4f}  / 期待値 −{inj:.2f}×a = {exp:+.4f}'
              f'  / 差 {abs(shift - exp):.4f} … '
              f'{"✅ 復元" if abs(shift - exp) <= 0.02 else "🔴 中止条件3 発火"}')

    # ---------- 副指標: conf の本数がどう動くか ----------
    print('\n### 副指標（報告のみ・合否に使わない）  検証期の軸 %d 本の conf 帯' % len(va_ax))
    p2 = arms['腕2 会場ごと切片'][axva]
    p1 = arms['腕1 全体較正'][axva]
    for nm, pv in (('腕0 現状', pva[axva]), ('腕1 全体較正', p1), ('腕2 会場ごと切片', p2)):
        c = np.clip(np.round(pv * 100), 0, 99)
        print(f'  {nm:<16} conf>=66 {int((c >= 66).sum()):>4} 本 / '
              f'55-65 {int(((c >= 55) & (c < 66)).sum()):>4} 本 / '
              f'<55 {int((c < 55).sum()):>4} 本 / 平均 {c.mean():.1f}')


if __name__ == '__main__':
    main()
