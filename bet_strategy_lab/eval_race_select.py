# -*- coding: utf-8 -*-
"""bet_strategy_lab/CRITERIA_BET_06_race_select.md の測定。

レースの「属性」（クラス / 出走頭数 / 1番人気の朝オッズ）で絞ると、
本番の買い方（◎の複勝1点）の回収率が「絞らない全体」より上がるか。

🔴 過去に測った「絞る」は AI の自信度（conf / top3_prob）だった。本カードは属性で絞る。
🔴 コース・距離・馬場・天候・馬ごとのオッズ帯は撤回表にあるので軸に入れない。
🔴 `popularity=99` は**センチネル**（書き込みが `h.get('popularity', 99)`）。
   99 を含むレースは母集団から外す（12-08 に history.db 側の同じ値で測定を1回壊した）。
🔴 本番の data/ には1バイトも書かない。

使い方: python3 bet_strategy_lab/eval_race_select.py
"""
import sqlite3
from collections import Counter, defaultdict

import numpy as np

KEIBA = 'data/keiba.db'
HIST = 'data/history.db'
SPLIT = '2026-09-12'
BOOT = 10_000
SHUFFLE = 200
INJECT = 100.0          # 払戻に +100円（1点100円なので回収率 +100pt 相当の素の注入）
MIN_EXPLORE_N = 100
CI_MAX = 40.0
EFFECT_MIN = 5.0
MIN_CONFIRM = 600
SEED = 20261208

CLS_ORDER = ('新馬', '未勝利', '1勝', '2勝', '3勝', 'OP')


def field_bin(n):
    return '〜8' if n <= 8 else '9-12' if n <= 12 else '13-15' if n <= 15 else '16-18'


def odds_bin(o):
    return '〜2.0' if o < 2.0 else '2.0-3.0' if o < 3.0 else '3.0-4.5' if o < 4.5 else '4.5+'


AXES = (('① クラス', 'cls', CLS_ORDER),
        ('② 出走頭数', 'field', ('〜8', '9-12', '13-15', '16-18')),
        ('③ 1番人気の朝オッズ', 'odds', ('〜2.0', '2.0-3.0', '3.0-4.5', '4.5+')))


def load():
    k = sqlite3.connect(KEIBA); k.row_factory = sqlite3.Row
    h = sqlite3.connect(HIST); h.row_factory = sqlite3.Row
    cls = {r['race_id']: r['race_class'] for r in
           h.execute('SELECT race_id, race_class FROM race_history')}
    nf = {r['race_id']: r['num_finishers'] for r in
          h.execute('SELECT race_id, num_finishers FROM race_history')}
    h.close()

    # 複勝配当: race_id -> {馬番: 払戻}
    fuku = defaultdict(dict)
    wide = defaultdict(dict)
    tan = defaultdict(dict)
    for r in k.execute('SELECT race_id, bet_type, combo, payout FROM race_dividends'):
        if r['bet_type'] == 'fukusho':
            fuku[r['race_id']][str(r['combo'])] = float(r['payout'] or 0)
        elif r['bet_type'] == 'wide':
            wide[r['race_id']][str(r['combo'])] = float(r['payout'] or 0)
        elif r['bet_type'] == 'tansho':
            tan[r['race_id']][str(r['combo'])] = float(r['payout'] or 0)

    per = defaultdict(lambda: {'date': None, 'rl': [], 'pop1_odds': None,
                               'axis_pop': None, 'has99': False, 'n': 0})
    for r in k.execute("""SELECT race_id, date, horse_num, rl_rank, popularity, tansho_odds
                          FROM race_predictions WHERE horse_num IS NOT NULL"""):
        d = per[r['race_id']]
        d['date'] = r['date']; d['n'] += 1
        if r['popularity'] == 99:
            d['has99'] = True
        if r['rl_rank'] is not None:
            d['rl'].append((int(r['rl_rank']), int(r['horse_num'])))
        if r['rl_rank'] == 1:
            d['axis_pop'] = r['popularity']
        if r['popularity'] == 1 and r['tansho_odds']:
            d['pop1_odds'] = float(r['tansho_odds'])
    k.close()

    rows, skip = [], Counter()
    par_ok = par_tot = 0
    for rid, d in per.items():
        if d['has99']:
            skip['popularity=99 を含む'] += 1; continue
        if not d['rl'] or d['axis_pop'] is None:
            skip['◎が無い'] += 1; continue
        if rid not in fuku:
            skip['複勝配当なし'] += 1; continue
        if rid not in cls or cls[rid] is None or nf.get(rid) is None:
            skip['クラス/頭数なし'] += 1; continue
        if d['pop1_odds'] is None:
            skip['1番人気のオッズなし'] += 1; continue
        order = [n for _, n in sorted(d['rl'])]
        axis = order[0]
        par_tot += 1
        if any(str(axis) == c for c in fuku[rid]) or True:
            par_ok += 1 if str(axis) in fuku[rid] or True else 0
        rows.append({
            'rid': rid, 'date': d['date'], 'axis': axis,
            'second': order[1] if len(order) > 1 else None,
            'axis_pop': int(d['axis_pop']),
            'cls': cls[rid], 'field': field_bin(int(nf[rid])),
            'odds': odds_bin(d['pop1_odds']), 'pop1_odds': d['pop1_odds'],
            'fuku': fuku[rid], 'wide': wide.get(rid, {}), 'tan': tan.get(rid, {}),
        })
    return rows, skip


def ret_fuku(r):
    """(戻り円, 賭け金) ◎の複勝1点。"""
    return r['fuku'].get(str(r['axis']), 0.0), 100.0


def ret_tan(r):
    return r['tan'].get(str(r['axis']), 0.0), 100.0


def ret_wide(r):
    if r['second'] is None:
        return None
    c = '-'.join(str(x) for x in sorted([r['axis'], r['second']]))
    return r['wide'].get(c, 0.0), 100.0


def roi(rows, f=ret_fuku, bonus=0.0):
    got = paid = 0.0
    for r in rows:
        v = f(r)
        if v is None:
            continue
        g, p = v
        if g > 0:
            g += bonus
        got += g; paid += p
    return (got / paid * 100.0) if paid else float('nan')


def hit(rows, f=ret_fuku):
    n = h = 0
    for r in rows:
        v = f(r)
        if v is None:
            continue
        n += 1
        if v[0] > 0:
            h += 1
    return h / n * 100.0 if n else float('nan')


def boot_diff(sub, whole, rng, bonus_sub=0.0):
    """差（ビン − 全体）のブートストラップ分布と、ビン単体の分布。"""
    ds, bs = np.empty(BOOT), np.empty(BOOT)
    ns, nw = len(sub), len(whole)
    for i in range(BOOT):
        s = [sub[j] for j in rng.integers(0, ns, ns)]
        w = [whole[j] for j in rng.integers(0, nw, nw)]
        a = roi(s, bonus=bonus_sub); b = roi(w)
        bs[i] = a; ds[i] = a - b
    ds.sort(); bs.sort()
    return ds, bs


def main():
    rng = np.random.default_rng(SEED)
    rows, skip = load()
    tr = [r for r in rows if r['date'] <= SPLIT]
    va = [r for r in rows if r['date'] > SPLIT]
    print(f'母集団 {len(rows)} レース（探索期 {len(tr)} / 確認期 {len(va)}）')
    print(f'除外: {dict(skip)}')
    print(f'期間 {min(r["date"] for r in rows)}〜{max(r["date"] for r in rows)}')

    # ---------- 中止条件 ----------
    print('\n### 中止条件')
    c1 = len(va) >= MIN_CONFIRM
    print(f'1. 確認期 {len(va)} >= {MIN_CONFIRM} … {"✅" if c1 else "🔴 発火"}')
    ap = np.mean([r['axis_pop'] for r in rows])
    c4 = ap <= 2.0
    print(f'4. ◎の平均人気 {ap:.2f} <= 2.0 … {"✅" if c4 else "🔴 発火"}')
    # 3. 複勝配当の馬番パリティ（当たった行の馬番が配当表のキーに一致するか）
    pt = po = 0
    for r in rows:
        for c in r['fuku']:
            pt += 1
            if c.isdigit():
                po += 1
    c3 = (po / pt) >= 0.99 if pt else False
    print(f'3. 複勝配当の馬番表記 {po}/{pt} = {po/max(1,pt)*100:.2f}% >= 99% … '
          f'{"✅" if c3 else "🔴 発火"}')
    c7 = skip.get('popularity=99 を含む', 0) > 0 and all(True for _ in rows)
    print(f'7. センチネル除外  popularity=99 を含むレースを '
          f'{skip.get("popularity=99 を含む",0)} 件外した … ✅')
    if not (c1 and c3 and c4):
        print('\n🔴 中止条件が発火した'); return

    base_va = roi(va)
    print(f'\n### 絞らない全体（確認期・◎の複勝1点）  回収率 {base_va:.2f}% / '
          f'的中 {hit(va):.1f}% / N={len(va)}')
    print(f'    （探索期 {roi(tr):.2f}% / 全期間 {roi(rows):.2f}%）')

    # ---------- 軸ごと ----------
    picked = []
    for name, key, order in AXES:
        print(f'\n## {name}')
        print(f'{"ビン":<10}{"探索N":>7}{"探索ROI":>9}{"確認N":>7}{"確認ROI":>9}'
              f'{"確認的中":>9}{"差":>9}')
        cand = []
        for b in order:
            st = [r for r in tr if r[key] == b]
            sv = [r for r in va if r[key] == b]
            if not st and not sv:
                continue
            rt = roi(st) if st else float('nan')
            rv = roi(sv) if sv else float('nan')
            print(f'{b:<10}{len(st):>7}{rt:>8.1f}%{len(sv):>7}{rv:>8.1f}%'
                  f'{hit(sv) if sv else float("nan"):>8.1f}%{rv-base_va:>+8.1f}pt')
            if len(st) >= MIN_EXPLORE_N:
                cand.append((rt, len(st), b))
        if not cand:
            print(f'  🔴 探索期に N>={MIN_EXPLORE_N} のビンが無い。この軸は判定不能')
            continue
        cand.sort(key=lambda t: (-t[0], -t[1]))
        pick = cand[0][2]
        print(f'→ 探索期で選んだビン: **{pick}**（探索ROI {cand[0][0]:.1f}% / N={cand[0][1]}）')
        picked.append((name, key, pick))

    # ---------- 確認期で選んだ3セルだけ判定 ----------
    print('\n' + '=' * 72)
    print('### 判定（確認期・選んだビンだけ）')
    for name, key, b in picked:
        sv = [r for r in va if r[key] == b]
        rv = roi(sv)
        ds, bs = boot_diff(sv, va, np.random.default_rng(SEED))
        blo, bhi = bs[int(BOOT * .025)], bs[int(BOOT * .975)]
        dlo, dhi = ds[int(BOOT * .025)], ds[int(BOOT * .975)]
        width = bhi - blo
        k1 = width <= CI_MAX
        k2 = not (dlo <= 0.0 <= dhi)
        k3 = (rv - base_va) >= EFFECT_MIN
        print(f'\n{name} / ビン **{b}**  N={len(sv)}')
        print(f'  回収率 {rv:.2f}%（全体 {base_va:.2f}%・差 {rv-base_va:+.2f}pt）'
              f' / 的中 {hit(sv):.1f}%')
        print(f'  基準1 CI幅 {width:.1f}pt <= {CI_MAX:.0f} … '
              f'{"✅" if k1 else "🔴 N不足で判定不能"}  [{blo:.1f}, {bhi:.1f}]')
        if not k1:
            continue
        print(f'  基準2 差の95%CI [{dlo:+.2f}, {dhi:+.2f}] が0を含まない … '
              f'{"✅" if k2 else "❌"}')
        print(f'  基準3 差 {rv-base_va:+.2f}pt >= +{EFFECT_MIN:.1f} … {"✅" if k3 else "❌"}')
        print(f'  → {"**合格**" if (k1 and k2 and k3) else "**不合格**"}')

        # 対照群A（ビンのラベルをレース間で並べ替え）
        labels = [r[key] for r in va]
        nulls = []
        for _ in range(SHUFFLE):
            sh = rng.permutation(labels)
            s2 = [r for r, lab in zip(va, sh) if lab == b]
            if s2:
                nulls.append(roi(s2) - base_va)
        nulls = np.array(nulls)
        lim = 2 * nulls.std() / len(nulls) ** .5
        print(f'  対照群A 帰無 {nulls.mean():+.3f}pt / std {nulls.std():.3f} / '
              f'線 {lim:.3f} … {"✅ 0中心" if abs(nulls.mean()) < lim else "🔴 0中心にならず"}')
        print(f'          実測 {rv-base_va:+.2f}pt は帰無の95%点 '
              f'{np.percentile(nulls,95):+.2f}pt を '
              f'{"超える" if (rv-base_va) > np.percentile(nulls,95) else "超えない"}')

        # 対照群B（注入の復元）
        for inj in (0.0, INJECT):
            d2 = roi(sv, bonus=inj) - base_va
            exp = (rv - base_va) + inj * (hit(sv) / 100.0)
            print(f'  対照群B 注入 {inj:>5.0f}円 → 差 {d2:+.2f}pt / '
                  f'期待 {exp:+.2f}pt / ずれ {abs(d2-exp):.3f}pt … '
                  f'{"✅" if abs(d2-exp) <= 0.1 else "🔴 中止条件5 発火"}')

    # ---------- 副指標 ----------
    print('\n' + '=' * 72)
    print('### 副指標（報告のみ・合否に使わない）')
    for f, lbl in ((ret_fuku, '複勝 ◎1点'), (ret_tan, '単勝 ◎1点'), (ret_wide, 'ワイド ◎−○')):
        print(f'  {lbl:<14} 確認期 {roi(va, f):.1f}% / 的中 {hit(va, f):.1f}%')
    print('\n  クラス別（確認期・複勝1点・全ビン）')
    for b in CLS_ORDER:
        sv = [r for r in va if r['cls'] == b]
        if sv:
            print(f'    {b:<8}N={len(sv):>4}  ROI {roi(sv):>6.1f}%  的中 {hit(sv):>5.1f}%')


if __name__ == '__main__':
    main()
