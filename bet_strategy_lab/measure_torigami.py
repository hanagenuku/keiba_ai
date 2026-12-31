#!/usr/bin/env python3
"""BET_08: 記事の勝負コースで「当たったのに元本割れ」が何回起きているかを数える。

事前登録: bet_strategy_lab/CRITERIA_BET_08_torigami.md（測定前にコミット済み）

🔴 これは回収率の最適化ではない。CLAUDE.md が配分の変更を許す唯一の例外
   「算数の欠陥（当たっても元本割れする配分など）」が実在するかの調査。
   点数を減らせば投資は減るが的中率も下がるので回収率は上がらない（控除率25%は不変）。

🔴 `scope.STATS_EPOCH`（累計の起点）はかけない。これは商品の成績の集計ではなく
   設計の欠陥の調査で、起点以降の3日分では何も測れない（North Star #7）。

使い方: python3 bet_strategy_lab/measure_torigami.py <keiba.db のパス>
"""
import math
import os
import sqlite3
import sys
from collections import defaultdict

# 記事の2コース。勝負＝article_aggr / 堅実＝article_steady。
# 取りガミの主役は勝負コースだが、堅実側も同じ測定で並べる（CRITERIA §4）。
COURSES = {'article_aggr': '勝負', 'article_steady': '堅実'}

# 券種の日本語名。judgement は三連複と分けて書く（CRITERIA §4）。
JP = {'tansho': '単勝', 'fukusho': '複勝', 'umaren': '馬連',
      'wide': 'ワイド', 'sanrenpuku': '三連複', 'sanrentan': '三連単'}


def wilson(k, n, z=1.96):
    """Wilson 95% 信頼区間。小さい N でも端が 0/1 を突き抜けない。"""
    if not n:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h) * 100, 1), round(min(1.0, c + h) * 100, 1))


def load(db_path):
    """race_id × snapshot × 券種 ごとに 投資・払戻・点数・決済状況を畳む。"""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT date, race_id, snapshot, bet_type, amount, is_hit, payout "
        "FROM displayed_bets WHERE snapshot IN ('article_aggr','article_steady')"
    ).fetchall()
    conn.close()

    agg = defaultdict(lambda: {'invest': 0.0, 'payout': 0.0, 'points': 0,
                               'hits': 0, 'unsettled': 0, 'date': None})
    for r in rows:
        a = agg[(r['race_id'], r['snapshot'], r['bet_type'])]
        a['date'] = r['date']
        a['points'] += 1
        a['invest'] += float(r['amount'] or 0)
        if r['is_hit'] == -1 or r['is_hit'] is None:
            a['unsettled'] += 1          # 決済未了。このレースは丸ごと除く
        elif r['is_hit'] == 1:
            a['hits'] += 1
            a['payout'] += float(r['payout'] or 0)
    return agg


def analyse(agg, snapshot, bet_type):
    """CRITERIA §2 の量だけを返す。後から別の量を足さない。"""
    out = {'N': 0, 'H': 0, 'T': 0, 'lost_torigami': 0.0, 'lost_miss': 0.0,
           'won': 0.0, 'invest': 0.0, 'payout': 0.0,
           'by_points': defaultdict(lambda: {'N': 0, 'H': 0, 'T': 0}),
           'worst': [], 'period': [None, None]}
    for (rid, snap, bt), a in agg.items():
        if snap != snapshot or bt != bet_type or a['unsettled']:
            continue
        out['N'] += 1
        out['invest'] += a['invest']
        out['payout'] += a['payout']
        d = a['date']
        if d:
            lo, hi = out['period']
            out['period'] = [d if lo is None or d < lo else lo,
                             d if hi is None or d > hi else hi]
        bp = out['by_points'][a['points']]
        bp['N'] += 1
        if a['hits']:
            out['H'] += 1
            bp['H'] += 1
            diff = a['payout'] - a['invest']
            if a['payout'] < a['invest']:       # 🔴 ちょうど同額は取りガミに数えない
                out['T'] += 1
                bp['T'] += 1
                out['lost_torigami'] += a['invest'] - a['payout']
                out['worst'].append((rid, d, a['points'], int(a['invest']),
                                     int(a['payout']), int(diff)))
            else:
                out['won'] += diff
        else:
            out['lost_miss'] += a['invest']
    out['worst'].sort(key=lambda x: x[5])
    return out


def _pct(k, n):
    return f'{k / n * 100:.1f}%' if n else '—'


def report(agg, fh):
    w = fh.write
    w('# RESULTS_BET_08 — 勝負コース 三連複の「取りガミ」（当たっても元本割れ）\n\n')
    w('**測定日: 2026-12-31。測定は1回。**'
      ' 事前登録 `CRITERIA_BET_08_torigami.md`\n\n')
    w('🔴 **これは回収率の改善策ではない。** 点数を減らせば1レースの投資は減るが\n')
    w('的中率も同時に下がる。控除率25%は変わらないので**回収率は上がらない**。\n')
    w('測ったのは「当たったのに損をする」という算数の欠陥が実在するかだけ。\n\n')

    main = analyse(agg, 'article_aggr', 'sanrenpuku')
    w('## 1. 勝負コース 三連複（本題）\n\n')
    if not main['N']:
        w('決済済みの行が無い。\n\n')
    else:
        lo, hi = wilson(main['T'], main['H'])
        w(f"- 期間: {main['period'][0]} 〜 {main['period'][1]}\n")
        w(f"- **N = {main['N']}レース**（決済済み・三連複を出したもの）\n")
        w(f"- **H = {main['H']}レース的中**（的中率 {_pct(main['H'], main['N'])}）\n")
        w(f"- 🔴 **T = {main['T']}レースが取りガミ**"
          f"（的中したうちの **{_pct(main['T'], main['H'])}**"
          f"・95%CI [{lo}, {hi}]）\n")
        w(f"- 全体では 投資 ¥{int(main['invest']):,} → 払戻 ¥{int(main['payout']):,}"
          f"＝ {main['payout'] / main['invest'] * 100:.1f}%\n\n")
        w('### 損失の内訳\n\n')
        tot = main['lost_torigami'] + main['lost_miss']
        w('| 失い方 | 金額 | 全損失に占める割合 |\n|---|---|---|\n')
        w(f"| 不的中 | ¥{int(main['lost_miss']):,} | {_pct(main['lost_miss'], tot)} |\n")
        w(f"| **取りガミ（当たったのに損）** | ¥{int(main['lost_torigami']):,} "
          f"| {_pct(main['lost_torigami'], tot)} |\n")
        w(f"| （参考）当たって得た分 | ¥{int(main['won']):,} | — |\n\n")
        w('🔑 **取りガミを完全に無くしても、消えるのは上の表の取りガミの行だけ**。\n')
        w('不的中の損はそのまま残る。\n\n')
        w('### 点数別（🔴 一番多い帯だけを取り出して語らない）\n\n')
        w('| 点数 | 損益分岐払戻 | N | 的中 | 的中率 | 取りガミ | 取りガミ率(的中中) |\n')
        w('|---|---|---|---|---|---|---|\n')
        for p in sorted(main['by_points']):
            b = main['by_points'][p]
            w(f"| {p}点 | ¥{p * 100:,} | {b['N']} | {b['H']} "
              f"| {_pct(b['H'], b['N'])} | {b['T']} | {_pct(b['T'], b['H'])} |\n")
        w('\n### 取りガミの大きい順（上位10件）\n\n')
        w('| レース | 日付 | 点数 | 投資 | 払戻 | 差 |\n|---|---|---|---|---|---|\n')
        for rid, d, p, inv, pay, diff in main['worst'][:10]:
            w(f"| {rid} | {d} | {p}点 | ¥{inv:,} | ¥{pay:,} | **{diff:+,}** |\n")
        w('\n')

    w('## 2. 他の券種（判断は三連複と分けて書く・CRITERIA §4）\n\n')
    w('| コース | 券種 | N | 的中 | 的中率 | 取りガミ | 取りガミ率(的中中) | 回収率 |\n')
    w('|---|---|---|---|---|---|---|---|\n')
    for snap, label in COURSES.items():
        for bt in ('tansho', 'fukusho', 'wide', 'umaren', 'sanrenpuku', 'sanrentan'):
            a = analyse(agg, snap, bt)
            if not a['N']:
                continue
            roi = (f"{a['payout'] / a['invest'] * 100:.1f}%" if a['invest'] else '—')
            w(f"| {label} | {JP[bt]} | {a['N']} | {a['H']} | {_pct(a['H'], a['N'])} "
              f"| {a['T']} | {_pct(a['T'], a['H'])} | {roi} |\n")
    w('\n⚠ 馬連・ワイドは2頭なので点数が構造的に少ない。三連複と同じ尺度で比べない。\n')
    w('⚠ 単勝・複勝は1点なので取りガミは「払戻が100円未満」でしか起きない'
      '（＝ほぼ起きない）。\n\n')
    w('## 3. 対案\n\n')
    w('🔴 **ここには書かない。** 事前登録 §3-4 のとおり、対案は別カードを立てる\n')
    w('（結果を見てから閾値・期間・指標を動かさないため）。\n')


def main():
    db = sys.argv[1] if len(sys.argv) > 1 else 'data/keiba.db'
    if not os.path.exists(db) or os.path.getsize(db) < 10000:
        sys.exit(f'keiba.db の実体がない: {db}（LFS ポインタではないか確かめる）')
    agg = load(db)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'RESULTS_BET_08_torigami.md')
    with open(out, 'w', encoding='utf-8') as fh:
        report(agg, fh)
    print('書いた:', out)


if __name__ == '__main__':
    main()
