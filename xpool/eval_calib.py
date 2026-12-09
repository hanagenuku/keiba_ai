"""Step 2 — 割引 Harville の β・λ2・λ3 を較正する。

事前登録: xpool/CRITERIA_CALIB.md
🔴 測定は1回。格子・期間・arm の切り方・目的関数は事前に確定したものから動かさない。
🔴 本番を1バイトも変えない（読むのは data/keiba.db だけ。data/ に書かない）。
"""
import math
import sqlite3
import sys

import numpy as np

sys.path.insert(0, '.')
from src.betting import fair_price as fp                               # noqa: E402

DB = 'data/keiba.db'
BETAS = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
LAM2 = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
LAM3 = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
ARMS = {
    'A chokuzen (発走15分前)': ('chokuzen', ('2026-06', '2026-07'),
                                ('2026-08', '2026-09', '2026-10',
                                 '2026-11', '2026-12')),
    'B auto (発走1.1分前)': ('auto', ('2026-09', '2026-10'),
                             ('2026-11', '2026-12')),
}
BOOT, SHUFFLE, MIN_CONFIRM = 10_000, 200, 150
BOOK_LO, BOOK_HI = 1.10, 1.45
INJECT_TRUTHS = [(1.0, 1.0, 1.0), (1.2, 0.7, 0.5)]
INJECT_DRAWS = 20
SEED = 20261209

rng = np.random.default_rng(SEED)


# ── 読み込み ────────────────────────────────────────────────────────────

def load():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    boards = {}
    for r in c.execute("""
            with last as (select race_id, max(captured_at) ca
                            from odds_snapshots group by 1)
            select o.race_id, o.source, o.horse_num, o.tansho,
                   substr(o.captured_at, 1, 7) ym
              from odds_snapshots o
              join last l on l.race_id = o.race_id and l.ca = o.captured_at
             where o.tansho is not null and o.tansho > 0"""):
        b = boards.setdefault(r['race_id'],
                              {'src': r['source'], 'ym': r['ym'], 'odds': {}})
        b['odds'][int(r['horse_num'])] = float(r['tansho'])

    fin = {}
    for r in c.execute("""
            select race_id, horse_num, actual_place from race_predictions
             where actual_place in (1, 2, 3)"""):
        fin.setdefault(r['race_id'], {})[int(r['actual_place'])] = int(r['horse_num'])
    c.close()

    rows, drop = [], {'着順なし': 0, '着順が盤に無い': 0, '3頭未満': 0, '盤が異常': 0}
    for rid, b in sorted(boards.items()):
        f = fin.get(rid)
        if not f or set(f) != {1, 2, 3}:
            drop['着順なし'] += 1
            continue
        odds = b['odds']
        if len(odds) < 3:
            drop['3頭未満'] += 1
            continue
        if any(o < 1.0 or o >= 999.0 for o in odds.values()) or len(set(odds.values())) == 1:
            drop['盤が異常'] += 1
            continue
        if not all(f[p] in odds for p in (1, 2, 3)) or len({f[1], f[2], f[3]}) != 3:
            drop['着順が盤に無い'] += 1
            continue
        rows.append({'id': rid, 'src': b['src'], 'ym': b['ym'], 'odds': odds,
                     'finish': (f[1], f[2], f[3]),
                     'book': sum(1.0 / o for o in odds.values())})
    return rows, drop


# ── 行列化（格子探索を numpy で回すため） ────────────────────────────────

def pack(rows):
    """Q[r, :] = そのレースの素の市場勝率（0 埋め）。idx = 着順3頭の列位置。"""
    nmax = max(len(r['odds']) for r in rows)
    Q = np.zeros((len(rows), nmax))
    I = np.zeros((len(rows), 3), dtype=int)
    for r_i, r in enumerate(rows):
        nums = sorted(r['odds'])
        inv = np.array([1.0 / r['odds'][n] for n in nums])
        Q[r_i, :len(nums)] = inv / inv.sum()
        pos = {n: i for i, n in enumerate(nums)}
        I[r_i] = [pos[x] for x in r['finish']]
    return Q, I


def ll_per_race(Q, I, beta, lam2, lam3):
    """各レースの実際の1-2-3着の対数尤度（割引 Harville）。"""
    P = Q ** beta if beta != 1.0 else Q
    P = P / P.sum(axis=1, keepdims=True)
    A2 = np.where(P > 0, P, 0.0) ** lam2
    A3 = np.where(P > 0, P, 0.0) ** lam3
    S2 = A2.sum(axis=1)
    S3 = A3.sum(axis=1)
    rr = np.arange(P.shape[0])
    i, j, k = I[:, 0], I[:, 1], I[:, 2]
    d2 = S2 - A2[rr, i]
    d3 = S3 - A3[rr, i] - A3[rr, j]
    with np.errstate(divide='ignore', invalid='ignore'):
        out = (np.log(P[rr, i]) + np.log(A2[rr, j]) - np.log(d2)
               + np.log(A3[rr, k]) - np.log(d3))
    return out


def grid_best(Q, I):
    best, arg = -np.inf, None
    for b in BETAS:
        for l2 in LAM2:
            for l3 in LAM3:
                v = ll_per_race(Q, I, b, l2, l3)
                if not np.all(np.isfinite(v)):
                    continue
                m = float(v.mean())
                if m > best + 1e-12:
                    best, arg = m, (b, l2, l3)
    return arg, best


def boot_ci(d):
    out = np.empty(BOOT)
    n = len(d)
    for i in range(BOOT):
        out[i] = d[rng.integers(0, n, n)].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def draw_finishes(Q, beta, lam2, lam3, n_draw, gen):
    """真のパラメータから合成の着順を引く（対照群B）。"""
    P = Q ** beta
    P = P / P.sum(axis=1, keepdims=True)
    R, N = P.shape
    Qo = np.repeat(Q, n_draw, axis=0)
    Po = np.repeat(P, n_draw, axis=0)
    idx = np.zeros((R * n_draw, 3), dtype=int)
    live = Po.copy()
    for stage, lam in enumerate((1.0, lam2, lam3)):
        w = np.where(live > 0, live, 0.0) ** lam
        s = w.sum(axis=1, keepdims=True)
        w = np.divide(w, s, out=np.zeros_like(w), where=s > 0)
        u = gen.random((R * n_draw, 1))
        pick = (w.cumsum(axis=1) < u).sum(axis=1).clip(0, N - 1)
        idx[:, stage] = pick
        live[np.arange(R * n_draw), pick] = 0.0
    return Qo, idx


def main():
    rows, drop = load()
    print('=' * 78)
    print('Step 2 — 割引 Harville の β・λ2・λ3 を較正する')
    print('=' * 78)
    print(f'盤×着順がそろうレース: {len(rows)}')
    print(f'除外: {drop}')

    bad_book = sum(1 for r in rows if not (BOOK_LO <= r['book'] <= BOOK_HI))
    print('\n--- 中止条件 ---')
    stop = []
    pr = 100.0 * bad_book / max(1, len(rows))
    ok = pr < 1.0
    print(f'2. Σ(1/o) が {BOOK_LO}-{BOOK_HI} の外 < 1%  : {bad_book}件 {pr:.2f}% {"OK" if ok else "STOP"}')
    if not ok:
        stop.append(2)
    tot = len(rows) + drop['着順が盤に無い']
    pr3 = 100.0 * len(rows) / max(1, tot)
    ok = pr3 >= 95.0
    print(f'3. 着順3頭が盤に載っている >= 95%    : {pr3:.2f}% {"OK" if ok else "STOP"}')
    if not ok:
        stop.append(3)
    print(f'6. 🟢 センチネル: 盤が異常なレース {drop["盤が異常"]} 件を除外した')

    arms = {}
    for name, (src, ex_ym, cf_ym) in ARMS.items():
        ex = [r for r in rows if r['src'] == src and r['ym'] in ex_ym]
        cf = [r for r in rows if r['src'] == src and r['ym'] in cf_ym]
        arms[name] = (ex, cf)
        ok = len(cf) >= MIN_CONFIRM
        print(f'1. {name}: 探索 {len(ex)} / 確認 {len(cf)} (>= {MIN_CONFIRM}) {"OK" if ok else "STOP"}')
        if not ok:
            stop.append(1)

    # 対照群B（注入の復元）— 中止条件5
    print('\n--- 対照群B（注入の復元）---')
    gen = np.random.default_rng(SEED + 1)
    allQ, _ = pack(rows)
    b_ok = True
    for truth in INJECT_TRUTHS:
        Qo, Io = draw_finishes(allQ, *truth, INJECT_DRAWS, gen)
        got, _ = grid_best(Qo, Io)
        hit = got == truth
        b_ok &= hit
        print(f'  真値 {truth} → 推定 {got}  N={len(Io)}  {"復元 OK" if hit else "復元できない NG"}')
    if not b_ok:
        stop.append(5)
        print('  🔴 対照群B が通らない → 結果は「測定不能」')

    v = ll_per_race(*pack(rows), 1.0, 1.0, 1.0)
    ok = bool(np.all(np.isfinite(v)))
    print(f'\n4. 素の Harville の対数尤度が有限 : {"OK" if ok else "STOP"}')
    if not ok:
        stop.append(4)

    if stop:
        print(f'\n*** 中止条件 {sorted(set(stop))} が発火した。測定しない。 ***')
        return

    print('\n' + '=' * 78)
    print('判定（arm ごとに探索期で選び確認期で1回測る）')
    print('=' * 78)
    verdicts = []
    for name, (ex, cf) in arms.items():
        Qe, Ie = pack(ex)
        Qc, Ic = pack(cf)
        params, ll_ex = grid_best(Qe, Ie)
        base_ex = float(ll_per_race(Qe, Ie, 1.0, 1.0, 1.0).mean())
        d_cf = ll_per_race(Qc, Ic, *params) - ll_per_race(Qc, Ic, 1.0, 1.0, 1.0)
        dll = float(d_cf.mean())
        lo, hi = boot_ci(d_cf)

        # 対照群A: 着順を盤から無作為に引き直し、探索期で選び直して確認期で測る
        nulls = np.empty(SHUFFLE)
        g = np.random.default_rng(SEED + 2)
        for s in range(SHUFFLE):
            Is_e = np.array([g.choice(int((Qe[r] > 0).sum()), 3, replace=False)
                             for r in range(Qe.shape[0])])
            Is_c = np.array([g.choice(int((Qc[r] > 0).sum()), 3, replace=False)
                             for r in range(Qc.shape[0])])
            p2, _ = grid_best(Qe, Is_e)
            nulls[s] = float((ll_per_race(Qc, Is_c, *p2)
                              - ll_per_race(Qc, Is_c, 1.0, 1.0, 1.0)).mean())
        am, asd = float(nulls.mean()), float(nulls.std(ddof=1))
        a95 = float(np.percentile(nulls, 95))
        lim = 2 * asd / math.sqrt(SHUFFLE)

        c1, c2 = dll > 0, not (lo <= 0 <= hi)
        print(f'\n■ {name}')
        print(f'   探索期で選んだ (β, λ2, λ3) = {params}')
        print(f'   探索期 LL/レース: 素 {base_ex:+.5f} → 割引 {ll_ex:+.5f} '
              f'(Δ {ll_ex - base_ex:+.5f})')
        print(f'   確認期 ΔLL/レース: {dll:+.5f}   95%CI [{lo:+.5f}, {hi:+.5f}]')
        print(f'   基準1 ΔLL > 0        : {"PASS" if c1 else "FAIL"}')
        print(f'   基準2 CIが0を含まない : {"PASS" if c2 else "FAIL"}')
        print(f'   対照群A 帰無 mean {am:+.5f} (線 {lim:.5f}) '
              f'{"0中心 OK" if abs(am) < lim else "0中心でない NG"} / '
              f'95%点 {a95:+.5f} → 実測は{"超えた" if dll > a95 else "超えない"}')
        print(f'   判定: {"合格" if (c1 and c2) else "不合格"}')
        verdicts.append((name, params, dll, lo, hi, c1 and c2, am, lim, a95))

    print('\n' + '=' * 78)
    print('まとめ')
    print('=' * 78)
    for n, p, d, lo, hi, ok, am, lim, a95 in verdicts:
        print(f'  {n:26s} {str(p):18s} ΔLL {d:+.5f} CI[{lo:+.5f},{hi:+.5f}] '
              f'{"合格" if ok else "不合格"}')
    n_ok = sum(1 for v in verdicts if v[5])
    print(f'\n合格した arm: {n_ok} / {len(verdicts)}')
    print('→ ' + ('🟢 両 arm 合格。割引を採用する' if n_ok == len(verdicts)
                  else '🔴 不採用。素の Harville で Step 4 へ進む'))


if __name__ == '__main__':
    sys.exit(main())
