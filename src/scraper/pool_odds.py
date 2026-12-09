"""他券種（馬連・ワイド・馬単・3連複・3連単）のオッズ盤。

🔴 **この盤は発走前しか存在しない。** 取らなかったものは永久に手に入らない
   （`collect-odds.yml` の冒頭と同じ理由）。

## 入口は単複ページのナビゲーションリンク（2026-09-12 に確定）

CNAME の `Z` が券種の指定子だという仮説は 2026-09-06 に**否定された**
（A〜Y は全部パラメータエラー・`Z` だけが単複を返す）。実際の入口は
**単複ページの `<a>`** で、券種ごとに CNAME が別物である:

```
単勝・複勝  pw151ouS306202604030120260912Z/EE
枠連       pw153…Z/F6      馬連  pw154…Z/7A
ワイド      pw155…Z/FE      馬単  pw156…Z/82
3連複      pw157…Z99/68    3連単 pw158…Z/8A
```

🔴 **suffix は券種ごとに違う**（EE / F6 / 7A / FE / 82 / 68 / 8A）ので、
   単複の CNAME から文字列置換では作れない。**必ずリンクから取る。**
   3連複だけ `…Z99/68` と余分な `99` が付く。
   経緯は `dprime/RESULTS.md` Step 0。

## 盤の構造

馬連・ワイド・馬単は「**軸馬ごとに1テーブル**」で、各行は
`[相手の馬番, オッズ]` しか持たない（軸馬の番号は行に書かれていない）。
軸馬は `<caption>` の数字から引く（実機 2026-09-13: `<caption>1</caption>`）。

🔴 **馬単は順序つき。** 軸→相手と相手→軸は別の組なので、キーを昇順に
   並べ替えてはいけない。馬連・ワイドは順不同。

⚠ **3連複・3連単の盤構造はまだ記録が無い。** 組数が C(12,3)=220 になることだけ
   確認されている（`dprime/RESULTS.md`）。盤は発売中（金夜〜日）しか存在しないので、
   構造を見ないまま推測で実装しない。`scripts/probe_pool_boards.py` が
   次の開催日に生 HTML を保存し、それを見てから書く。
"""

import re
import unicodedata

from bs4 import BeautifulSoup

from src.betting.wide_book import expand_table, parse_odds_cell

# CNAME の先頭5文字が券種を決める（`dprime/RESULTS.md` Step 0）
POOL_PREFIXES = {
    'pw151': 'tansho_fukusho',
    'pw153': 'wakuren',
    'pw154': 'umaren',
    'pw155': 'wide',
    'pw156': 'umatan',
    'pw157': 'sanrenpuku',
    'pw158': 'sanrentan',
}

# いま取り込む券種（3連複・3連単は盤構造を見てから）
SUPPORTED = ('umaren', 'wide', 'umatan')

# 順序つきの券種（キーを並べ替えてはいけない）
ORDERED = frozenset({'umatan', 'sanrentan'})

# 盤の健全性: Σ(1/オッズ) の理論値 = 的中する組の本数 / 払戻率
#   馬連 1/0.775 = 1.290 / ワイド 3/0.775 = 3.871 / 馬単 1/0.75 = 1.333
BOOK_EXPECTED = {'umaren': 1.0 / 0.775, 'wide': 3.0 / 0.775,
                 'umatan': 1.0 / 0.75, 'sanrenpuku': 1.0 / 0.75,
                 'sanrentan': 1.0 / 0.725, 'wakuren': 1.0 / 0.775}
BOOK_TOLERANCE = 0.15      # `wide_book.BOOK_TOLERANCE` と同じ幅

_CNAME_RE = re.compile(r"['\"]([0-9A-Za-z]{8,}(?:/[0-9A-Za-z]+)?)['\"]")
_ENDPOINT_RE = re.compile(r"(access[0-9A-Za-z]+\.html)")
_NUM = re.compile(r'^\d{1,2}$')


def _norm(s):
    return unicodedata.normalize('NFKC', (s or '')).strip()


def extract_pool_links(html):
    """単複ページの `<a>` から券種ごとの (endpoint, cname) を取る。

    JRADB は href ではなく onclick の `doAction('/JRADB/accessX.html','CNAME')`
    に本体を埋めることが多いので、**href と onclick の両方**を見る
    （`scripts/probe_wide_odds.extract_links` と同じ作法）。

    券種は**リンクの文字列ではなく CNAME の先頭5文字**で決める。
    文字列は NFKC 正規化や表記ゆれ（3連複／三連複）で揺れるため。

    Returns: (found, stats)
      found : {bet_type: (endpoint, cname)}   最初に見つかったものを採る
      stats : {'links': 全リンク数, 'with_cname': CNAME が取れた数,
               'unknown_prefix': 券種が分からなかった CNAME の先頭5文字の集合}

    🔴 「探した結果ゼロ」と「探せていない」を混同しないため、
       CNAME が取れなかったリンクも必ず数えて返す（2026-08-16 の教訓）。
    """
    soup = BeautifulSoup(html, 'lxml')
    found = {}
    stats = {'links': 0, 'with_cname': 0, 'unknown_prefix': set()}
    for a in soup.find_all('a'):
        stats['links'] += 1
        blob = ' '.join(filter(None, [a.get('href', ''), a.get('onclick', '')]))
        cn = _CNAME_RE.search(blob)
        if not cn:
            continue
        stats['with_cname'] += 1
        cname = cn.group(1)
        bet = POOL_PREFIXES.get(cname[:5])
        if bet is None:
            stats['unknown_prefix'].add(cname[:5])
            continue
        if bet in found:
            continue
        ep = _ENDPOINT_RE.search(blob)
        found[bet] = (ep.group(1) if ep else 'accessO.html', cname)
    return found, stats


def parse_pair_book(html, ordered=False):
    """軸馬ごとに1テーブルの「2頭の組」の盤を読む（馬連・ワイド・馬単）。

    `wide_book.parse_wide_book` を順序つきにも使えるように一般化したもの。
    🔴 軸馬は `<caption>` の数字だけから読む。行の `<th>` は**相手**の馬番で、
       そこを軸馬と読むと全部ずれる（2026-09-13 の実測）。
    🔴 `expand_table` を通す。単複ページは枠に rowspan が付いていて、
       素の列位置を使うと2頭目が丸ごと落ちる（どのレースでも「8頭」になる事故）。

    Returns: (combos, axis_source)
      combos      : {(a, b): (min, max)}
                    `ordered=False` なら a < b の順不同、
                    `ordered=True` なら **(軸, 相手) の順序つき**
      axis_source : {'header': n, 'inferred': n}
    """
    soup = BeautifulSoup(html, 'lxml')
    combos = {}
    src = {'header': 0, 'inferred': 0}
    for table in soup.find_all('table'):
        rows = []
        for cells in expand_table(table):
            if len(cells) < 2:
                continue
            for i in range(len(cells) - 1):
                if _NUM.match(cells[i]):
                    o = parse_odds_cell(cells[i + 1])
                    if o:
                        rows.append((int(cells[i]), o))
                        break
        if not rows:
            continue

        cap = table.find('caption')
        m = re.fullmatch(r'\s*(\d{1,2})\s*番?\s*',
                         _norm(cap.get_text(' ')) if cap else '')
        if m:
            axis = int(m.group(1))
            src['header'] += 1
        else:
            # caption が無い形に変わったときの保険。並び順ではなく
            # 「その表の最小の相手番号 − 1」で補い、推測したことを必ず残す。
            axis = min(n for n, _ in rows) - 1
            src['inferred'] += 1
        if axis <= 0:
            continue
        for partner, o in rows:
            if partner == axis:
                continue
            key = (axis, partner) if ordered else (min(axis, partner),
                                                   max(axis, partner))
            combos[key] = o
    return combos, src


def parse_pool_board(html, bet_type):
    """券種に応じて盤を読む。

    🔴 `sanrenpuku` / `sanrentan` / `wakuren` は**まだ実装しない**
       （盤構造の記録が無い。推測で書くと黙って間違った値が入る）。
       `NotImplementedError` を投げる。
    """
    if bet_type not in SUPPORTED:
        raise NotImplementedError(
            f'{bet_type} の盤構造はまだ記録が無い。'
            'scripts/probe_pool_boards.py で生 HTML を保存してから実装する')
    return parse_pair_book(html, ordered=bet_type in ORDERED)


def book_sum(combos, how='min'):
    """Σ(1/オッズ)。`how` は 'min' / 'max' / 'mid'。

    🔴 既定を 'min' にしてある。R = 実オッズ / 公正オッズ を出すとき、
       範囲表記の **min 側が保守的**（指示書 §7-1）。
    """
    idx = {'min': 0, 'max': 1}.get(how)
    total = 0.0
    for lo, hi in combos.values():
        v = (lo + hi) / 2.0 if idx is None else (lo, hi)[idx]
        if v > 0:
            total += 1.0 / v
    return total


def check_book(combos, bet_type, n_horses=None, how='min'):
    """盤そのものが読めているかを、モデルも控除率の推定も使わずに確かめる。

    的中する組の本数と払戻率は分かっているので、Σ(1/オッズ) の理論値が出る。
    🔴 落ちた盤も**保存はする**（印を付けるだけ・指示書 §6-2）。

    Returns: {'ok', 'book', 'expected', 'n_combos', 'n_expected_combos', ...}
    """
    exp = BOOK_EXPECTED.get(bet_type)
    book = book_sum(combos, how)
    n_exp = None
    if n_horses and n_horses >= 2:
        if bet_type in ('umaren', 'wide'):
            n_exp = n_horses * (n_horses - 1) // 2
        elif bet_type == 'umatan':
            n_exp = n_horses * (n_horses - 1)
    # 🔴 範囲外の馬番は黙って通さない。盤の体裁が崩れても行は読めてしまうので
    #    （2026-12-09 にテストで露出した）、頭数が分かるときは必ず数える。
    out_of_range = 0
    if n_horses:
        out_of_range = sum(1 for key in combos
                           if any(not (1 <= int(x) <= n_horses) for x in key))
    ok = bool(combos) and exp is not None and abs(book - exp) <= BOOK_TOLERANCE * exp
    if n_exp is not None and len(combos) != n_exp:
        ok = False
    if out_of_range:
        ok = False
    return {'ok': ok, 'book': book, 'expected': exp, 'n_combos': len(combos),
            'n_expected_combos': n_exp, 'out_of_range': out_of_range,
            'how': how, 'bet_type': bet_type}


def combo_key(key):
    """(4, 6) → '4-6'。`race_dividends.combo` と同じ表記に揃える。"""
    return '-'.join(str(int(x)) for x in key)


def describe_structure(html, n_tables=3, n_rows=4):
    """盤の**構造だけ**を短い文字列にする（まだ読めない券種のため）。

    🔴 生 HTML を公開リポジトリに置かずに構造を持ち帰るための関数。
       盤は発売中（金夜〜日）しか存在しないので、取れるときに構造を
       ワークフローのログへ出しておく。値そのものは出さない（先頭数行だけ）。

    出す内容: table の数 / 各 table の caption / 行数 / 列数の分布 /
              先頭数行のセル（rowspan・colspan 展開後）
    """
    soup = BeautifulSoup(html, 'lxml')
    tables = soup.find_all('table')
    lines = [f'tables={len(tables)}']
    for ti, table in enumerate(tables[:n_tables]):
        cap = table.find('caption')
        rows = [r for r in expand_table(table) if r]
        widths = sorted({len(r) for r in rows})
        lines.append(
            f'  [{ti}] caption={_norm(cap.get_text(" ")) if cap else None!r} '
            f'rows={len(rows)} widths={widths}')
        for r in rows[:n_rows]:
            lines.append(f'      {r[:6]}')
    return '\n'.join(lines)
