# -*- coding: utf-8 -*-
"""診断（記述統計）— クラス別に conf はどう出て、実測とどれだけ合っているか。

ユーザー質問（2026-12-07）: 「新馬戦が推奨レースになっていることが多いが、
情報の少ない（特にAIは何も情報がないのでは？）新馬戦をなぜ推奨できるのか？」

🔴 事前登録なし・合否判定なし。**本番は1バイトも変えない。**
conf は `race_predictions.fuku_prob`（`rl_rank=1` の行）から復元する。
クラスは `history.db` の `race_history.race_class`（`race_id` で直接結合）。
"""
import sqlite3
from collections import defaultdict

CONF_STRONG = 66
CONF_LIGHT = 55


def conf_from_fuku(p):
    return min(99, max(0, int(round(float(p) * 100))))


def main():
    k = sqlite3.connect('data/keiba.db'); k.row_factory = sqlite3.Row
    h = sqlite3.connect('data/history.db'); h.row_factory = sqlite3.Row

    cls = {r['race_id']: (r['race_class'] or '(不明)') for r in
           h.execute('SELECT race_id, race_class FROM race_history')}
    name = {r['race_id']: (r['race_name'] or '') for r in
            h.execute('SELECT race_id, race_name FROM race_history')}

    # 軸の行（conf の母集団）
    ax = list(k.execute("""SELECT race_id, date, racecourse, race_num, horse_num,
                                  fuku_prob, popularity, actual_place
                           FROM race_predictions
                           WHERE rl_rank=1 AND fuku_prob IS NOT NULL"""))
    # 各レースの市場1番人気の馬番
    pop1 = {}
    for r in k.execute("""SELECT race_id, horse_num FROM race_predictions
                          WHERE popularity=1"""):
        pop1.setdefault(r['race_id'], int(r['horse_num']))

    rows = []
    for r in ax:
        rid = r['race_id']
        c = cls.get(rid)
        if c is None:
            nm = name.get(rid, '')
            c = '新馬' if '新馬' in nm else '(結合できず)'
        rows.append({'rid': rid, 'cls': c, 'conf': conf_from_fuku(r['fuku_prob']),
                     'num': int(r['horse_num']), 'pop': r['popularity'],
                     'place': r['actual_place'], 'pop1': pop1.get(rid)})

    order = ['新馬', '未勝利', '1勝', '2勝', '3勝', 'OP', '(結合できず)', '(不明)']
    by = defaultdict(list)
    for x in rows:
        by[x['cls']].append(x)

    print(f'軸の行 {len(rows)}（2026-06-27〜12-06）\n')
    print('### 1. クラス別の conf の出方')
    print(f'{"クラス":<12}{"レース":>7}{"conf平均":>9}{">=66":>7}{"割合":>8}'
          f'{"55-65":>7}{"<55":>6}')
    for c in order + sorted(set(by) - set(order)):
        s = by.get(c)
        if not s:
            continue
        hi = sum(1 for x in s if x['conf'] >= CONF_STRONG)
        mid = sum(1 for x in s if CONF_LIGHT <= x['conf'] < CONF_STRONG)
        lo = sum(1 for x in s if x['conf'] < CONF_LIGHT)
        avg = sum(x['conf'] for x in s) / len(s)
        print(f'{c:<12}{len(s):>7}{avg:>9.1f}{hi:>7}{hi / len(s) * 100:>7.1f}%'
              f'{mid:>7}{lo:>6}')

    print('\n### 2. クラス別 ◎の「予測（conf）」と「実測3着内率」の乖離')
    print(f'{"クラス":<12}{"結果あり":>9}{"conf平均":>9}{"実測3着内":>10}{"乖離":>9}{"SE":>7}')
    for c in order + sorted(set(by) - set(order)):
        s = [x for x in by.get(c, []) if x['place'] is not None]
        if len(s) < 10:
            continue
        pm = sum(x['conf'] for x in s) / len(s) / 100
        am = sum(1 for x in s if int(x['place']) <= 3) / len(s)
        se = (am * (1 - am) / len(s)) ** 0.5
        print(f'{c:<12}{len(s):>9}{pm * 100:>8.1f}%{am * 100:>9.1f}%'
              f'{(pm - am) * 100:>+8.1f}pt{se * 100:>6.1f}pt')
    allr = [x for x in rows if x['place'] is not None]
    pm = sum(x['conf'] for x in allr) / len(allr) / 100
    am = sum(1 for x in allr if int(x['place']) <= 3) / len(allr)
    print(f'{"全体":<12}{len(allr):>9}{pm * 100:>8.1f}%{am * 100:>9.1f}%'
          f'{(pm - am) * 100:>+8.1f}pt')

    print('\n### 3. ◎は市場1番人気と同じ馬か（クラス別）')
    print(f'{"クラス":<12}{"レース":>7}{"◎=人気1":>10}{"一致率":>8}{"◎の平均人気":>12}')
    for c in order + sorted(set(by) - set(order)):
        s = [x for x in by.get(c, []) if x['pop1'] is not None and x['pop'] is not None]
        if len(s) < 10:
            continue
        same = sum(1 for x in s if x['num'] == x['pop1'])
        mp = sum(int(x['pop']) for x in s) / len(s)
        print(f'{c:<12}{len(s):>7}{same:>10}{same / len(s) * 100:>7.1f}%{mp:>12.2f}')

    print('\n### 4. 推奨（conf>=66）の中身')
    rec = [x for x in rows if x['conf'] >= CONF_STRONG]
    print(f'推奨 {len(rec)} 本の内訳:')
    cnt = defaultdict(int)
    for x in rec:
        cnt[x['cls']] += 1
    for c, n in sorted(cnt.items(), key=lambda t: -t[1]):
        print(f'  {c:<12}{n:>5} 本 ({n / len(rec) * 100:>5.1f}%)')
    sb = [x for x in rec if x['cls'] == '新馬' and x['place'] is not None]
    if sb:
        am = sum(1 for x in sb if int(x['place']) <= 3) / len(sb)
        pm = sum(x['conf'] for x in sb) / len(sb) / 100
        print(f'\n  🔑 推奨かつ新馬 {len(sb)} 本: conf平均 {pm * 100:.1f}% / '
              f'実測3着内 {am * 100:.1f}% / 乖離 {(pm - am) * 100:+.1f}pt')


if __name__ == '__main__':
    main()
