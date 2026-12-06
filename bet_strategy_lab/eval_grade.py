# -*- coding: utf-8 -*-
"""CRITERIA_BET_03_grade.md 腕1 の測定（OPクラス代理・conf<55）。

🔴 カード §3 のとおり、これは**重賞ではない**。OP特別・リステッドを含む
   上位条件戦の集合で、真の重賞はその部分集合。結果を「重賞は〜」と読み替えない。
🔴🔴 **2026-12-06 訂正: 下の conf 再現（win_prob → Harville）は誤り。**
   conf は `race_predictions.fuku_prob`（`rl_rank=1` の行）に保存されている
   （`scripts/generate_stats.py::_axis_conf_map`。latest.json と 34/34 一致）。
   この誤りで中止条件4が発火し、測定は不能に終わった（RESULTS_BET_03_grade.md §3）。
   **このファイルは eval_grade.log と対応させるため当時のまま残している。**
   新しい測定で流用しないこと。正しい経路は eval_axis_partners.py を見る。
🔴 本番の data/ には1バイトも書かない。読むのは keiba.db と history.db だけ。

使い方: python3 bet_strategy_lab/eval_grade.py
"""
import math
import random
import sqlite3
import sys
from collections import Counter

KEIBA = 'data/keiba.db'
HIST = 'data/history.db'

WIN_END = '2026-11-22'      # 判定窓の末日（トリガーになった 11-23 以降を除く）
CONF_LIGHT = 55             # tickets.CONF_LIGHT
OP_CLASSES = ('OP', 'オープン')
BOOT = 10_000
SHUFFLE = 200
INJECT = 5.00               # 対照群B の注入量（pt）
SEED = 20261206

# カード §10 中止条件4 の参照値（RESULTS_BET_02 §3 の分布）
REF_BINS = {'<=39': 96, '40-44': 33, '45-49': 42, '50-54': 219}


def conf_of(cur, race_id):
    """本番と同じ conf（軸の top3 確率 × 100）を win_prob から Harville で再現する。"""
    rows = [(n, r, w) for n, r, w in cur.execute(
        'SELECT horse_num, rl_rank, win_prob FROM race_predictions WHERE race_id=?',
        (race_id,)) if w is not None and n is not None]
    if not rows:
        return None, None
    axis = [n for n, r, _ in rows if r == 1]
    if len(axis) != 1:
        return None, None
    a = axis[0]
    p = {n: w for n, _, w in rows}
    s = sum(p.values())
    if s <= 0:
        return None, None
    p = {n: w / s for n, w in p.items()}
    tot = p[a]                                            # 1着
    for i in p:
        if i == a:
            continue
        d1 = 1 - p[i]
        if d1 <= 0:
            continue
        tot += p[i] * p[a] / d1                           # 2着
        for j in p:
            if j in (a, i):
                continue
            d2 = 1 - p[i] - p[j]
            if d2 <= 0:
                continue
            tot += p[i] * (p[j] / d1) * (p[a] / d2)       # 3着
    return tot * 100.0, a


def band(v):
    if v <= 39:
        return '<=39'
    if v < 45:
        return '40-44'
    if v < 50:
        return '45-49'
    if v < 55:
        return '50-54'
    if v < 60:
        return '55-59'
    if v < 65:
        return '60-64'
    if v < 70:
        return '65-69'
    return '>=70'


def load():
    """判定窓の全レースについて (race_id, date, OPか, conf, 軸馬番, 複勝払戻, 着順, 人気)。"""
    con = sqlite3.connect(KEIBA)
    con.execute(f"ATTACH DATABASE '{HIST}' AS h")
    cur = con.cursor()
    races = cur.execute("""
        SELECT DISTINCT p.race_id, p.date, hh.race_class
        FROM race_predictions p
        JOIN h.race_history hh ON hh.race_id = p.race_id
        WHERE p.date <= ?
    """, (WIN_END,)).fetchall()
    out, bins, skipped = [], Counter(), Counter()
    for rid, dt, cls in races:
        v, a = conf_of(cur, rid)
        if v is None:
            skipped['conf再現できず'] += 1
            continue
        bins[band(v)] += 1
        row = cur.execute("""
            SELECT place, fukusho_payout, popularity FROM h.horse_history
            WHERE race_id=? AND horse_num=?
        """, (rid, a)).fetchone()
        if row is None:
            skipped['軸の着順が無い'] += 1
            continue
        place, fuku, pop = row
        out.append({'race_id': rid, 'date': dt,
                    'op': cls in OP_CLASSES, 'conf': v, 'axis': a,
                    'place': place, 'fuku': fuku, 'pop': pop})
    return out, bins, skipped


def roi(rows, bonus=0.0):
    """複勝回収率（%）。1点100円。払戻が無い＝不的中として0円で数える。
    bonus は対照群B の注入（的中行の払戻に bonus% 相当を足す）。"""
    if not rows:
        return None
    paid = 100.0 * len(rows)
    got = 0.0
    for r in rows:
        if r['place'] is not None and r['place'] <= 3 and r['fuku']:
            got += float(r['fuku'])
    base = got / paid * 100.0
    return base + bonus


def payout_vec(rows):
    """ブートストラップ用: 1レース1点あたりの戻り（円）。"""
    v = []
    for r in rows:
        if r['place'] is not None and r['place'] <= 3 and r['fuku']:
            v.append(float(r['fuku']))
        else:
            v.append(0.0)
    return v


def boot_ci(vec, rng, n=BOOT):
    if not vec:
        return None, None
    m = len(vec)
    s = []
    for _ in range(n):
        tot = 0.0
        for _ in range(m):
            tot += vec[rng.randrange(m)]
        s.append(tot / (m * 100.0) * 100.0)
    s.sort()
    return s[int(0.025 * n)], s[int(0.975 * n)]


def hit3(rows):
    if not rows:
        return None
    return sum(1 for r in rows
               if r['place'] is not None and r['place'] <= 3) / len(rows) * 100.0


def thirds(rows):
    """時系列3分割（日付順）。"""
    rs = sorted(rows, key=lambda r: r['date'])
    n = len(rs)
    e = [0, n // 3, 2 * n // 3, n]
    return [rs[e[k]:e[k + 1]] for k in range(3)]


def main():
    rng = random.Random(SEED)
    rows, bins, skipped = load()
    print(f'判定窓: 2026-06-27〜{WIN_END}')
    print(f'読めたレース: {len(rows)}  / 落ちた: {dict(skipped)}')
    print(f'conf のビン: {dict(bins)}')

    # 中止条件4: 本番と別の量を計算していないか
    print('\n--- 中止条件4（conf 分布が RESULTS_BET_02 と一致するか） ---')
    stop4 = False
    for k, ref in REF_BINS.items():
        got = bins.get(k, 0)
        ok = abs(got - ref) <= 5
        print(f'  {k:>6}: 今回 {got:>4} / 参照 {ref:>4} … {"OK" if ok else "🔴 ±5本超のずれ"}')
        stop4 = stop4 or not ok
    if stop4:
        print('🔴 中止条件4が発火。本番と別の量を計算している可能性があるので回収率を読まない。')
        sys.exit(0)

    low = [r for r in rows if r['conf'] < CONF_LIGHT]
    op = [r for r in low if r['op']]
    flat = [r for r in low if not r['op']]
    print(f'\nconf<{CONF_LIGHT}: 全 {len(low)} / OPクラス {len(op)} / 平場 {len(flat)}')

    # 中止条件2
    if len(op) < 40:
        print(f'🔴 中止条件2が発火（OPクラス {len(op)} < 40本）。回収率を読まない。')
        sys.exit(0)
    # 中止条件5
    pops = [r['pop'] for r in op if r['pop']]
    mean_pop = sum(pops) / len(pops) if pops else None
    print(f'◎の平均人気（OPクラス）: {mean_pop:.2f}' if mean_pop else '◎の平均人気: 不明')
    if mean_pop and mean_pop > 2.0:
        print('🔴 中止条件5が発火（平均人気 > 2.0）。rl_rank=1 の取り違えを疑う。')
        sys.exit(0)

    # 対照群B（注入の復元）— 回収率を読む前に配線を確かめる
    print('\n--- 対照群B（注入の復元） ---')
    before = roi(op)
    after = roi(op, bonus=INJECT)
    diff = after - before
    print(f'  注入前 {before:.4f}pt / 注入後 {after:.4f}pt / 増分 {diff:.4f}pt'
          f' / 注入量 {INJECT:.2f}pt / 本物が無いときこの式が返す値 0.00pt')
    if abs(diff - INJECT) > 0.01:
        print('🔴 中止条件3が発火（+5.00pt を ±0.01 で復元しない）。回収率を読まない。')
        sys.exit(0)
    print('  ✅ 復元した')

    # 中止条件1 → CI 幅
    vec_op = payout_vec(op)
    lo, hi = boot_ci(vec_op, rng)
    width = hi - lo
    print(f'\n--- 中止条件1（CI幅） ---')
    print(f'  OPクラス 複勝回収率の95%CI [{lo:.2f}, {hi:.2f}] 幅 {width:.1f}pt')
    if width > 60.0:
        print('🔴 中止条件1が発火（CI幅 > 60pt）。'
              '**点推定を読まずに「N不足で判定不能」**とする（カード §5-1）。')
        sys.exit(0)

    # ここから先は中止条件を通ったときだけ
    print('\n=== 回収率 ===')
    r_op, r_flat = roi(op), roi(flat)
    print(f'  OPクラス(N={len(op)}): 複勝回収 {r_op:.2f}%  3着内 {hit3(op):.2f}%')
    print(f'  平場    (N={len(flat)}): 複勝回収 {r_flat:.2f}%  3着内 {hit3(flat):.2f}%')
    print(f'  差: {r_op - r_flat:+.2f}pt')

    print('\n--- 基準2（CI下限>100%） ---')
    print(f'  下限 {lo:.2f}% … {"✅" if lo > 100 else "❌"}')
    print('--- 基準3（平場比 +10pt 以上） ---')
    print(f'  {r_op - r_flat:+.2f}pt … {"✅" if r_op - r_flat >= 10 else "❌"}')

    print('--- 基準4（3窓すべてで平場を上回る） ---')
    signs = []
    for i, (a, b) in enumerate(zip(thirds(op), thirds(flat)), 1):
        ra, rb = roi(a), roi(b)
        d = (ra - rb) if (ra is not None and rb is not None) else None
        signs.append(d)
        print(f'  W{i}: OP {ra:.2f}% (N={len(a)}) / 平場 {rb:.2f}% (N={len(b)}) → {d:+.2f}pt')
    ok4 = all(d is not None and d > 0 for d in signs)
    print(f'  符号が揃った: {"✅" if ok4 else "❌"}')

    # 対照群A（並べ替え分布）
    print('\n--- 対照群A（conf<55 全体から N=|OP| を無作為抽出・200回） ---')
    ds = []
    for _ in range(SHUFFLE):
        pick = rng.sample(low, len(op))
        rest = [r for r in low if r not in pick]
        a, b = roi(pick), roi(rest)
        if a is not None and b is not None:
            ds.append(a - b)
    mean = sum(ds) / len(ds)
    sd = math.sqrt(sum((x - mean) ** 2 for x in ds) / (len(ds) - 1))
    lim = 2 * sd / math.sqrt(len(ds))
    print(f'  帰無の平均 {mean:+.4f}pt / 2*std/sqrt(200) = {lim:.4f}pt'
          f' … {"✅ 0中心" if abs(mean) < lim else "🔴 0中心でない"}')
    print(f'  帰無の std {sd:.2f}pt に対し実測の差 {r_op - r_flat:+.2f}pt')

    # 標準ゲート
    print('\n--- 標準ゲート（三者比較） ---')
    print('  AI単独(solo_rank=1): race_predictions に solo_rank が無いため**出せない**')
    print(f'  AI×市場(◎)        : {r_op:.2f}%')
    print('  市場単独(実際の1番人気): 下に出す')
    con = sqlite3.connect(KEIBA)
    con.execute(f"ATTACH DATABASE '{HIST}' AS h")
    paid = got = 0
    for r in op:
        row = con.execute("""SELECT place, fukusho_payout FROM h.horse_history
                             WHERE race_id=? AND popularity=1""", (r['race_id'],)).fetchone()
        if row is None:
            continue
        paid += 100
        if row[0] is not None and row[0] <= 3 and row[1]:
            got += float(row[1])
    if paid:
        print(f'  市場単独            : {got / paid * 100:.2f}%  （◎との差 {r_op - got / paid * 100:+.2f}pt）')

    print('\n=== 判定 ===')
    ok = (width <= 60) and (lo > 100) and (r_op - r_flat >= 10) and ok4
    print('  合格（検討に進む）' if ok else '  不合格（不採用）')


if __name__ == '__main__':
    main()
