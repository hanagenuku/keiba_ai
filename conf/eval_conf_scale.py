# -*- coding: utf-8 -*-
"""conf/CRITERIA_CONF_SCALE.md の測定。

問1: conf と実測3着内率の乖離は帯ごとに符号が違うか（診断）
問2: 全体較正（単調変換）で ECE を縮められるか（学習期で当て、検証期で判定）

🔴 不変性の線は「レース内の並び」と「レース間の conf 順序」に引く
   （プール AUC ではない。venue/ でそれを間違えた）。
🔴 参照値は同じ経路・同じ窓で自分が数えた値だけを使う。
🔴 本番の data/ には1バイトも書かない。

使い方: python3 conf/eval_conf_scale.py
"""
import sqlite3
from collections import Counter, defaultdict

import numpy as np
from sklearn.isotonic import IsotonicRegression

KEIBA = 'data/keiba.db'
SPLIT = '2026-09-12'
NBIN = 10
BOOT = 10_000
SIM = 200
INJECT = 0.40
SEED = 20261207

# 中止条件2 の参照（RESULTS_BET_02 §3 ＝ 〜2026-11-23 の 1,432レース・同じ fuku_prob 経路）
REF8 = {'<=39': 96, '40-44': 33, '45-49': 42, '50-54': 219,
        '55-59': 411, '60-64': 284, '65-69': 167, '>=70': 180}
# 中止条件3 の参照（conf/EXPLORE_CLASS.md §2 ＝ 全期間 1,509行の乖離）
REF_GAP_ALL = -2.1
REF_GAP_TOL = 0.5


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def conf_from_fuku(p):
    return min(99, max(0, int(round(float(p) * 100))))


def b8(v):
    return ('<=39' if v <= 39 else '40-44' if v < 45 else '45-49' if v < 50
            else '50-54' if v < 55 else '55-59' if v < 60 else '60-64' if v < 65
            else '65-69' if v < 70 else '>=70')


def band(v):
    return ('<50' if v < 50 else '50-54' if v < 55 else '55-59' if v < 60
            else '60-65' if v < 66 else '66-69' if v < 70 else '>=70')


def fit_platt(x, y, fix_slope=False, iters=200):
    """sigmoid(a*x + b) を IRLS。fix_slope なら a=1 固定で b だけ。"""
    th = np.array([0.0]) if fix_slope else np.array([1.0, 0.0])
    for _ in range(iters):
        if fix_slope:
            z = x + th[0]
            X = np.ones((len(x), 1))
        else:
            z = th[0] * x + th[1]
            X = np.column_stack([x, np.ones(len(x))])
        p = sig(z)
        w = np.maximum(p * (1 - p), 1e-9)
        g = X.T @ (y - p)
        H = X.T @ (X * w[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        th = th + step
        if np.max(np.abs(step)) < 1e-11:
            break
    return th


def apply_platt(th, p):
    x = logit(p)
    return sig(x + th[0]) if len(th) == 1 else sig(th[0] * x + th[1])


def ece(p, y, nbin=NBIN):
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    edges = np.linspace(0, 1, nbin + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, nbin - 1)
    tot = 0.0
    for b in range(nbin):
        m = idx == b
        if m.any():
            tot += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return float(tot)


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    y = np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(p, y):
    return float(((np.asarray(p, float) - np.asarray(y, float)) ** 2).mean())


def inversions(a, b):
    """a の順序に対して b で入れ替わったペア数（同値は数えない）。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = len(a)
    cnt = 0
    for i in range(n - 1):
        da = a[i + 1:] - a[i]
        db = b[i + 1:] - b[i]
        cnt += int(np.sum((da > 0) & (db < 0)) + np.sum((da < 0) & (db > 0)))
    return cnt


def main():
    rng = np.random.default_rng(SEED)
    con = sqlite3.connect(KEIBA)
    con.row_factory = sqlite3.Row

    allrows = [dict(r) for r in con.execute(
        """SELECT date, race_id, horse_num, rl_rank, fuku_prob, actual_place
           FROM race_predictions WHERE fuku_prob IS NOT NULL""")]
    for r in allrows:
        r['conf'] = conf_from_fuku(r['fuku_prob'])
        r['y'] = None if r['actual_place'] is None else (
            1 if int(r['actual_place']) <= 3 else 0)

    ax_all = [r for r in allrows if r['rl_rank'] == 1]
    ax = [r for r in ax_all if r['y'] is not None]
    hr = [r for r in allrows if r['y'] is not None]
    tr = [r for r in ax if r['date'] <= SPLIT]
    va = [r for r in ax if r['date'] > SPLIT]
    hr_tr = [r for r in hr if r['date'] <= SPLIT]
    print(f'軸の行 全{len(ax_all)} / 結果あり {len(ax)} / 学習期 {len(tr)} / 検証期 {len(va)}')
    print(f'全馬の行 結果あり {len(hr)} / 学習期 {len(hr_tr)}')

    # ---------- 中止条件2 ----------
    c8 = Counter(b8(r['conf']) for r in ax_all if r['date'] <= '2026-11-23')
    ok2 = all(c8[k] == v for k, v in REF8.items()) and sum(c8.values()) == 1432
    print(f'\n### 中止条件2  参照窓（〜11-23・1,432レース）の8ビン … '
          f'{"✅ 全ビン一致" if ok2 else "🔴 発火"}')
    if not ok2:
        print('  今回:', dict(sorted(c8.items())), '\n  参照:', REF8)
        return

    # ---------- 中止条件3 ----------
    p_all = np.array([r['fuku_prob'] for r in ax])
    y_all = np.array([r['y'] for r in ax], float)
    gap_all = (p_all.mean() - y_all.mean()) * 100
    ok3 = abs(gap_all - REF_GAP_ALL) <= REF_GAP_TOL
    print(f'### 中止条件3  全期間 {len(ax)}行の乖離 = {gap_all:+.1f}pt'
          f'（参照 {REF_GAP_ALL:+.1f}pt ±{REF_GAP_TOL}） … '
          f'{"✅" if ok3 else "🔴 発火"}')
    if not ok3:
        return

    # ---------- 問1: 帯ごとの乖離（診断） ----------
    print('\n### 問1  帯ごとの「conf」と「実測3着内率」（検証期 / 全期間）')
    print(f'{"帯":<8}{"N(検)":>7}{"conf":>7}{"実測":>7}{"乖離":>8}{"SE":>6}'
          f'{"N(全)":>7}{"conf":>7}{"実測":>7}{"乖離":>8}')
    for bn in ('<50', '50-54', '55-59', '60-65', '66-69', '>=70'):
        sv = [r for r in va if band(r['conf']) == bn]
        sa = [r for r in ax if band(r['conf']) == bn]
        if not sa:
            continue
        def stat(s):
            if not s:
                return None
            pm = np.mean([r['fuku_prob'] for r in s])
            am = np.mean([r['y'] for r in s])
            return pm, am, (pm - am) * 100, (am * (1 - am) / len(s)) ** 0.5 * 100
        v = stat(sv); a = stat(sa)
        vs = (f'{len(sv):>7}{v[0]*100:>6.1f}%{v[1]*100:>6.1f}%{v[2]:>+7.1f}pt{v[3]:>5.1f}'
              if v else f'{0:>7}{"—":>7}{"—":>7}{"—":>8}{"—":>6}')
        flag = '  🔴N<30' if len(sv) < 30 else ''
        print(f'{bn:<8}{vs}{len(sa):>7}{a[0]*100:>6.1f}%{a[1]*100:>6.1f}%{a[2]:>+7.1f}pt{flag}')

    # ---------- 腕 ----------
    xtr = logit([r['fuku_prob'] for r in tr])
    ytr = np.array([r['y'] for r in tr], float)
    xhtr = logit([r['fuku_prob'] for r in hr_tr])
    yhtr = np.array([r['y'] for r in hr_tr], float)
    pva = np.array([r['fuku_prob'] for r in va])
    yva = np.array([r['y'] for r in va], float)

    th1 = fit_platt(xhtr, yhtr)                       # 腕1 全馬
    th2 = fit_platt(xtr, ytr)                         # 腕2 軸（本線）
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
    iso.fit([r['fuku_prob'] for r in tr], ytr)        # 腕3 軸 Isotonic

    arms = {
        '腕0 現状': pva,
        '腕1 全馬で当てる': apply_platt(th1, pva),
        '腕2 軸で当てる(本線)': apply_platt(th2, pva),
        '腕3 軸 Isotonic': np.asarray(iso.predict(pva), float),
    }
    print('\n### 問2  検証期の軸 %d 行での成績' % len(va))
    print(f'{"腕":<22}{"ECE":>8}{"LogLoss":>10}{"Brier":>9}{"予測平均":>9}{"乖離":>9}')
    met = {}
    for nm, p in arms.items():
        met[nm] = (ece(p, yva), logloss(p, yva), brier(p, yva))
        print(f'{nm:<22}{met[nm][0]:>8.4f}{met[nm][1]:>10.4f}{met[nm][2]:>9.4f}'
              f'{p.mean()*100:>8.1f}%{(p.mean()-yva.mean())*100:>+8.1f}pt')
    print(f'  学習した変換: 腕1 a={th1[0]:.4f} b={th1[1]:+.4f} / '
          f'腕2 a={th2[0]:.4f} b={th2[1]:+.4f}')

    # ---------- 基準1: ΔECE のブートストラップ ----------
    e0 = met['腕0 現状'][0]
    e2 = met['腕2 軸で当てる(本線)'][0]
    p2 = arms['腕2 軸で当てる(本線)']
    n = len(va)
    d = np.empty(BOOT)
    for i in range(BOOT):
        s = rng.integers(0, n, n)
        d[i] = ece(pva[s], yva[s]) - ece(p2[s], yva[s])   # 正 = 改善
    d.sort()
    lo, hi = d[int(BOOT * 0.025)], d[int(BOOT * 0.975)]
    c1 = (e2 < e0) and not (lo <= 0.0 <= hi)
    print(f'\n### 基準1  ΔECE = {e0 - e2:+.4f}（正＝改善）  95%CI [{lo:+.4f}, {hi:+.4f}]'
          f' … {"✅" if c1 else "❌"}')

    # ---------- 基準2 ----------
    l0, b0 = met['腕0 現状'][1], met['腕0 現状'][2]
    l2, b2 = met['腕2 軸で当てる(本線)'][1], met['腕2 軸で当てる(本線)'][2]
    c2 = (l2 <= l0 + 0.001) and (b2 <= b0 + 0.001)
    print(f'### 基準2  LogLoss {l2:.4f}<={l0+0.001:.4f} / Brier {b2:.4f}<={b0+0.001:.4f}'
          f' … {"✅" if c2 else "❌"}')

    # ---------- 基準3 / 中止条件4: 不変性 ----------
    per = defaultdict(list)
    for r in allrows:
        per[r['race_id']].append(r)
    bad_in = 0
    for rid, s in per.items():
        if len(s) < 2:
            continue
        p0 = [x['fuku_prob'] for x in s]
        pt = apply_platt(th2, np.array(p0))
        if inversions(p0, pt) > 0:
            bad_in += 1
    conf0 = np.array([r['fuku_prob'] for r in va])
    conf2 = apply_platt(th2, conf0)
    bad_cross = inversions(conf0, conf2)
    c3 = (bad_in == 0) and (bad_cross == 0)
    print(f'### 基準3  レース内の並びが変わったレース {bad_in} / '
          f'レース間 conf 順序の入れ替わり {bad_cross} ペア … '
          f'{"✅ 不変" if c3 else "🔴 中止条件4 発火"}')

    print(f'\n→ 腕2（本線）は {"**合格**" if (c1 and c2 and c3) else "**不合格**"}')
    print(f'   腕3 が腕2 を上回るか: ECE {met["腕3 軸 Isotonic"][0]:.4f} vs {e2:.4f} → '
          f'{"腕3" if met["腕3 軸 Isotonic"][0] < e2 else "腕2（自由度の少ない側を採る）"}')

    # ---------- 対照群A ----------
    ptr = np.array([r['fuku_prob'] for r in tr])
    nulls = []
    for _ in range(SIM):
        ys = (rng.random(len(ptr)) < ptr).astype(float)
        yv = (rng.random(len(pva)) < pva).astype(float)
        thS = fit_platt(logit(ptr), ys)
        nulls.append(ece(pva, yv) - ece(apply_platt(thS, pva), yv))
    nulls = np.array(nulls)
    lim = 2 * nulls.std() / SIM ** 0.5
    print(f'\n### 対照群A（すでに完璧に較正された世界を {SIM} 回）')
    print(f'  帰無の ΔECE 平均 {nulls.mean():+.5f} / std {nulls.std():.5f} / '
          f'合格線 2*std/√{SIM} = {lim:.5f} … '
          f'{"✅ 0中心" if abs(nulls.mean()) < lim else "🔴 0中心にならず"}')

    # ---------- 対照群B ----------
    print(f'\n### 対照群B  注入の復元（logit に δ=+{INJECT:.2f}）')
    bb = fit_platt(logit(ptr), ytr, fix_slope=True)[0]
    for inj, tag in ((0.0, '本物が無いとき'), (INJECT, f'注入 +{INJECT:.2f}')):
        pin = sig(logit(ptr) + inj)
        bi = fit_platt(logit(pin), ytr, fix_slope=True)[0]
        shift = bi - bb
        print(f'  {tag:<16} 切片の変化 {shift:+.4f} / 期待値 {-inj:+.4f} / '
              f'差 {abs(shift + inj):.4f} … '
              f'{"✅ 復元" if abs(shift + inj) <= 0.02 else "🔴 中止条件5 発火"}')

    # ---------- 副指標 ----------
    print('\n### 副指標（報告のみ・合否に使わない）')
    print(f'  検証期 {len(va)} 本の conf 帯の本数')
    for nm, p in arms.items():
        c = np.clip(np.round(p * 100), 0, 99)
        print(f'    {nm:<22} >=66 {int((c>=66).sum()):>4} / '
              f'55-65 {int(((c>=55)&(c<66)).sum()):>4} / <55 {int((c<55).sum()):>4}'
              f' / 平均 {c.mean():.1f}')


if __name__ == '__main__':
    main()
