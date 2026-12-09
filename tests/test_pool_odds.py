"""`src/scraper/pool_odds.py` の検証。

🔴 North Star #6: fixture は**実機の HTML 構造**を模す。
   実機で確定しているのは次の3点（`dprime/RESULTS.md` Step 0・Step 1・2026-09-13）:
     ① 入口は単複ページの `<a>` で、CNAME は onclick の
        `doAction('/JRADB/accessO.html','pw155…Z/FE')` に入っている
     ② 券種ごとに CNAME の先頭5文字が違い（pw153〜pw158）、
        **suffix も違う**（EE / F6 / 7A / FE / 82 / 68 / 8A）。3連複だけ `Z99/`
     ③ 盤は「軸馬ごとに1テーブル」で `<caption>1</caption>` に軸馬番だけが入り、
        各行は `[相手の馬番, オッズ範囲]`
   ⚠ 生 HTML の保存はまだ無い（盤は発売中＝金夜〜日しか存在しない）。
     `scripts/probe_pool_boards.py` が次の開催日に実物を保存する。
"""

import pytest

from src.scraper import pool_odds as po

# 実機の単複 CNAME（`dprime/RESULTS.md` Step 0 に記録されている実物）
CN_TANSHO = 'pw151ouS306202604030120260912Z/EE'
CN_REAL = {
    'wakuren':    'pw153ouS306202604030120260912Z/F6',
    'umaren':     'pw154ouS306202604030120260912Z/7A',
    'wide':       'pw155ouS306202604030120260912Z/FE',
    'umatan':     'pw156ouS306202604030120260912Z/82',
    'sanrenpuku': 'pw157ouS306202604030120260912Z99/68',
    'sanrentan':  'pw158ouS306202604030120260912Z/8A',
}


def nav_page(cnames=None, extra_links=0):
    """単複ページ。券種リンクは onclick の doAction に CNAME を埋める（実機の形）。"""
    cn = CN_REAL if cnames is None else cnames
    labels = {'wakuren': '枠連', 'umaren': '馬連', 'wide': 'ワイド',
              'umatan': '馬単', 'sanrenpuku': '3連複', 'sanrentan': '3連単'}
    parts = [f"""<a href="#" onclick="doAction('/JRADB/accessO.html','{CN_TANSHO}');
                 return false;">単勝・複勝</a>"""]
    for bet, c in cn.items():
        parts.append(f"""<a href="javascript:void(0)"
            onclick="doAction('/JRADB/accessO.html','{c}'); return false;"
            >{labels.get(bet, bet)}</a>""")
    for i in range(extra_links):
        parts.append(f'<a href="/help/{i}.html">ヘルプ{i}</a>')
    return '<html><body><ul>' + ''.join(parts) + '</ul></body></html>'


def pair_board(n_horses, ordered=False, odds=None, drop_caption=False):
    """軸馬ごとに1テーブルの盤（実機の構造）。

    `odds(axis, partner)` が無ければ `axis*10 + partner` 倍を範囲表記で入れる。
    """
    def val(a, b):
        if odds:
            return odds(a, b)
        base = (a * 10 + b) / 2.0
        return (round(base, 1), round(base * 1.1, 1))

    tables = []
    for axis in range(1, n_horses + 1):
        rows = []
        partners = range(1, n_horses + 1) if ordered else range(axis + 1, n_horses + 1)
        for p in partners:
            if p == axis:
                continue
            lo, hi = val(axis, p)
            cell = f'{lo}' if lo == hi else f'{lo} - {hi}'
            rows.append(f'<tr><th>{p}</th><td>{cell}</td></tr>')
        if not rows:
            continue
        cap = '' if drop_caption else f'<caption>{axis}</caption>'
        tables.append(f'<table>{cap}<tbody>{"".join(rows)}</tbody></table>')
    return '<html><body>' + ''.join(tables) + '</body></html>'


def tansho_board_with_rowspan(n_horses):
    """単複ページの表。🔴 枠に rowspan が付いていて1枠に2頭入る（実機）。

    `expand_table` を通さないと2頭目が落ちて「どのレースでも8頭」になる。
    """
    rows = ['<tr><th>枠</th><th>馬番</th><th>単勝</th><th>複勝</th></tr>']
    num = 1
    waku = 1
    while num <= n_horses:
        k = 2 if num + 1 <= n_horses else 1
        rows.append(f'<tr><td rowspan="{k}">{waku}</td><td>{num}</td>'
                    f'<td>{num + 1.5}</td><td>1.1 - 1.4</td></tr>')
        if k == 2:
            rows.append(f'<tr><td>{num + 1}</td><td>{num + 2.5}</td>'
                        f'<td>1.2 - 1.5</td></tr>')
        num += k
        waku += 1
    return f'<html><body><table><tbody>{"".join(rows)}</tbody></table></body></html>'


# ── 1. 入口（ナビゲーションリンク） ─────────────────────────────────────

def test_extract_pool_links_finds_every_bet_type():
    found, stats = po.extract_pool_links(nav_page())
    assert set(found) == set(CN_REAL) | {'tansho_fukusho'}
    for bet, cname in CN_REAL.items():
        ep, got = found[bet]
        assert got == cname, bet
        assert ep == 'accessO.html'


def test_the_suffix_is_different_per_bet_type():
    """🔴 suffix が券種ごとに違うので、文字列置換では作れない。"""
    suffixes = {b: c.rsplit('/', 1)[1] for b, c in CN_REAL.items()}
    assert len(set(suffixes.values())) == len(suffixes), suffixes
    assert suffixes == {'wakuren': 'F6', 'umaren': '7A', 'wide': 'FE',
                        'umatan': '82', 'sanrenpuku': '68', 'sanrentan': '8A'}


def test_sanrenpuku_cname_has_the_extra_99():
    """🔴 3連複だけ `…Z99/68` と余分な 99 が付く（実機）。"""
    assert 'Z99/' in CN_REAL['sanrenpuku']
    assert all('Z99/' not in c for b, c in CN_REAL.items() if b != 'sanrenpuku')
    found, _ = po.extract_pool_links(nav_page())
    assert found['sanrenpuku'][1].endswith('Z99/68')


def test_bet_type_comes_from_the_cname_prefix_not_the_link_text():
    """リンク文字列は表記ゆれ（3連複／三連複）や NFKC で揺れるので使わない。"""
    html = nav_page().replace('>3連複<', '>三連複<').replace('>ワイド<', '>ＷＩＤＥ<')
    found, _ = po.extract_pool_links(html)
    assert found['sanrenpuku'][1] == CN_REAL['sanrenpuku']
    assert found['wide'][1] == CN_REAL['wide']


def test_stats_separate_nothing_found_from_nothing_searched():
    """🔴 「探した結果ゼロ」と「探せていない」を混同しない（2026-08-16 の教訓）。"""
    found, stats = po.extract_pool_links(nav_page(extra_links=5))
    assert stats['links'] == 7 + 5
    assert stats['with_cname'] == 7
    assert stats['unknown_prefix'] == set()

    found, stats = po.extract_pool_links('<html><body>リンクなし</body></html>')
    assert found == {} and stats == {'links': 0, 'with_cname': 0,
                                     'unknown_prefix': set()}


def test_unknown_prefix_is_reported_not_silently_dropped():
    found, stats = po.extract_pool_links(
        nav_page({'umaren': 'pw999ouS306202604030120260912Z/7A'}))
    assert 'umaren' not in found
    assert stats['unknown_prefix'] == {'pw999'}
    assert stats['with_cname'] == 2        # 単複 + 未知の1件


# ── 2. 盤の読み取り ─────────────────────────────────────────────────────

@pytest.mark.parametrize('n', [5, 8, 12, 16, 18])
def test_umaren_and_wide_are_unordered_and_complete(n):
    for bet in ('umaren', 'wide'):
        combos, src = po.parse_pool_board(pair_board(n), bet)
        assert len(combos) == n * (n - 1) // 2, (bet, n)
        assert all(a < b for a, b in combos), bet
        assert src == {'header': n - 1, 'inferred': 0}, (bet, n)


@pytest.mark.parametrize('n', [5, 8, 12, 16, 18])
def test_umatan_is_ordered(n):
    """🔴 馬単は順序つき。キーを昇順に並べ替えると半分に潰れる。"""
    combos, src = po.parse_pool_board(pair_board(n, ordered=True), 'umatan')
    assert len(combos) == n * (n - 1), n
    assert (1, 2) in combos and (2, 1) in combos
    assert combos[(1, 2)] != combos[(2, 1)]
    assert src == {'header': n, 'inferred': 0}


def test_range_and_single_cells_both_parse():
    html = pair_board(4, odds=lambda a, b: (2.5, 2.5) if a == 1 else (3.0, 4.2))
    combos, _ = po.parse_pool_board(html, 'umaren')
    assert combos[(1, 2)] == (2.5, 2.5)
    assert combos[(2, 3)] == (3.0, 4.2)


def test_axis_is_read_from_the_caption_only():
    """🔴 行の `<th>` は相手の馬番。そこを軸馬と読むと全部ずれる。"""
    combos, src = po.parse_pool_board(pair_board(6), 'wide')
    assert src['header'] == 5 and src['inferred'] == 0
    # 軸=1 の表の最初の行は相手=2 なので (1,2) が在る。(2,3) も別の表から在る。
    assert (1, 2) in combos and (2, 3) in combos


def test_inferred_axis_is_recorded_when_the_caption_is_gone():
    """caption が無い形に変わっても落ちないが、推測したことを必ず残す。"""
    combos, src = po.parse_pool_board(pair_board(6, drop_caption=True), 'wide')
    assert src['inferred'] == 5 and src['header'] == 0
    assert len(combos) == 6 * 5 // 2


def test_rowspan_is_expanded_so_the_second_horse_is_not_lost():
    """🔴 2026-09-13 の事故。rowspan を展開しないと必ず「8頭」になる。"""
    from src.betting.wide_book import expand_table
    from bs4 import BeautifulSoup
    for n in (10, 16, 18):
        soup = BeautifulSoup(tansho_board_with_rowspan(n), 'lxml')
        rows = expand_table(soup.find('table'))
        widths = {len(r) for r in rows if r}
        assert widths == {4}, (n, widths)
        assert len(rows) == n + 1, (n, len(rows))


# ── 3. 盤の健全性（モデルも控除率の推定も使わない） ───────────────────────

@pytest.mark.parametrize('bet,n_win', [('umaren', 1.0), ('wide', 3.0),
                                       ('umatan', 1.0)])
def test_a_fair_book_passes_the_check(bet, n_win):
    """Σ(1/オッズ) = 的中本数 / 払戻率 になる盤を作ると通る。"""
    n = 12
    n_combo = n * (n - 1) // 2 if bet != 'umatan' else n * (n - 1)
    take = po.BOOK_EXPECTED[bet]
    o = round(n_combo / take, 1)       # 全組を同じオッズにすると Σ = n_combo/o
    html = pair_board(n, ordered=(bet == 'umatan'), odds=lambda a, b: (o, o))
    combos, _ = po.parse_pool_board(html, bet)
    r = po.check_book(combos, bet, n_horses=n)
    assert r['n_combos'] == n_combo
    assert r['expected'] == pytest.approx(take)
    assert r['book'] == pytest.approx(take, rel=0.01)
    assert r['ok'] is True


def test_a_broken_book_is_flagged_not_dropped():
    """🔴 落ちた盤も保存する。印を付けるだけ（指示書 §6-2）。"""
    html = pair_board(12, odds=lambda a, b: (1.1, 1.1))   # 全組 1.1倍＝あり得ない
    combos, _ = po.parse_pool_board(html, 'wide')
    r = po.check_book(combos, 'wide', n_horses=12)
    assert r['ok'] is False
    assert r['book'] > r['expected'] * 2
    assert r['n_combos'] == 66          # 読めてはいる


def test_a_missing_combo_fails_the_count_check():
    """組が1つ欠けた盤は、Σ が許容内でも組数で落ちる。"""
    html = pair_board(12)
    i = html.index('<tr><th>2</th>')
    j = html.index('</tr>', i) + len('</tr>')
    combos, _ = po.parse_pool_board(html[:i] + html[j:], 'umaren')
    r = po.check_book(combos, 'umaren', n_horses=12)
    assert r['n_combos'] == 65 and r['n_expected_combos'] == 66
    assert r['ok'] is False


def test_an_out_of_range_horse_number_is_flagged():
    """🔴 盤の体裁が崩れても行は読めてしまう。頭数が分かるなら必ず数える
    （2026-12-09 にテストを書いていて露出した穴）。"""
    html = pair_board(12).replace('<tr><th>2</th>', '<tr><th>99</th>', 1)
    combos, _ = po.parse_pool_board(html, 'umaren')
    assert (1, 99) in combos                     # 読めてはいる
    r = po.check_book(combos, 'umaren', n_horses=12)
    assert r['out_of_range'] == 1
    assert r['ok'] is False
    # 頭数が分からないときは数えられないので 0 のまま（嘘をつかない）
    assert po.check_book(combos, 'umaren')['out_of_range'] == 0


def test_book_sum_min_is_the_conservative_side():
    html = pair_board(8)
    combos, _ = po.parse_pool_board(html, 'wide')
    lo = po.book_sum(combos, 'min')
    mid = po.book_sum(combos, 'mid')
    hi = po.book_sum(combos, 'max')
    assert lo > mid > hi          # オッズが小さいほど 1/o は大きい
    assert po.book_sum(combos) == lo      # 既定は min


# ── 4. まだ実装していない券種で黙って間違えないこと ──────────────────────

@pytest.mark.parametrize('bet', ['sanrenpuku', 'sanrentan', 'wakuren'])
def test_unrecorded_board_structures_raise_instead_of_guessing(bet):
    """🔴 盤構造の記録が無い券種を推測で読まない。"""
    with pytest.raises(NotImplementedError, match='記録が無い'):
        po.parse_pool_board(pair_board(8), bet)
    assert bet not in po.SUPPORTED


def test_supported_set_is_exactly_the_pair_bets():
    assert po.SUPPORTED == ('umaren', 'wide', 'umatan')
    assert po.ORDERED == {'umatan', 'sanrentan'}


# ── 5. 表記（`race_dividends.combo` と揃える） ──────────────────────────

@pytest.mark.parametrize('key,want', [((4, 6), '4-6'), ((6, 4), '6-4'),
                                      ((3, 4, 6), '3-4-6'), ((1, 11), '1-11')])
def test_combo_key_matches_race_dividends_notation(key, want):
    assert po.combo_key(key) == want


def test_combo_key_round_trips_against_real_dividend_rows():
    """実際の払戻の組表記（20260704_02_12）と同じ形になる。"""
    real = {'umaren': '4-6', 'umatan': '6-4', 'wide': '3-4'}
    assert po.combo_key((4, 6)) == real['umaren']
    assert po.combo_key((6, 4)) == real['umatan']
    assert po.combo_key((3, 4)) == real['wide']


# ── 6. 🔴 モデルを混ぜていないこと ──────────────────────────────────────

def test_module_does_not_import_any_model():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(po))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split('.')[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    assert mods == {'re', 'unicodedata', 'bs4', 'src.betting.wide_book'}, mods


# ── 7. 構造ダンプ（まだ読めない券種を次のセッションに持ち帰る手段）──────

def test_describe_structure_shows_the_real_shape():
    """🔴 生 HTML を公開リポジトリに置かずに構造だけ持ち帰る。

    実機（2026-09-13）の形 `[0] caption='1'` と行 `['2', '33.0 - 35.7']` が
    そのまま出ること。
    """
    out = po.describe_structure(pair_board(4), n_tables=2, n_rows=3)
    assert 'tables=3' in out
    assert "[0] caption='1'" in out
    assert "['2', '6.0 - 6.6']" in out
    assert "[1] caption='2'" in out


def test_describe_structure_expands_rowspan():
    """単複ページは枠に rowspan。展開済みなので全行が同じ列数で出る。"""
    out = po.describe_structure(tansho_board_with_rowspan(10), n_tables=1)
    assert 'rows=11' in out and 'widths=[4]' in out
    assert "['1', '2', '3.5', '1.2 - 1.5']" in out      # 同枠の2頭目が落ちない


def test_describe_structure_does_not_dump_the_whole_board():
    """値を全部ログに出さない（先頭数行だけ）。"""
    out = po.describe_structure(pair_board(18), n_tables=3, n_rows=4)
    assert out.count('\n') < 30
    assert '18' in out.split('\n')[0] or 'tables=' in out


def test_describe_structure_survives_garbage():
    for bad in ('', '<html>', '<table></table>', 'not html at all'):
        assert isinstance(po.describe_structure(bad), str)


# ── 8. 取得側が単複の収集を壊さないこと ─────────────────────────────────

def test_fetchers_never_raise_so_the_tansho_loop_is_never_broken():
    """🔴 単複の最終オッズは取り返しがつかない。他券種の失敗で止めない。"""
    from src.scraper.jra_scraper import (discover_pool_links,
                                         fetch_pool_board)

    class Boom:
        def post(self, *a, **k):
            raise RuntimeError('ネットワーク断')

    found, stats = discover_pool_links(Boom(), 'pw151ouS30620260403', 1,
                                       '20260912', 'EE')
    assert found == {} and stats['fetch_failed'] is True

    rows, info = fetch_pool_board(Boom(), 'accessO.html', 'pw155x', 'wide')
    assert rows == [] and info['fetched'] is False and info['ok'] is False


def test_unsupported_bet_type_returns_structure_instead_of_values():
    """3連複は値を返さず、構造だけ返す（推測で値を入れない）。"""
    from src.scraper.jra_scraper import fetch_pool_board

    class Fake:
        def post(self, *a, **k):
            class R:
                encoding = 'shift_jis'
                text = pair_board(6)
            return R()

    rows, info = fetch_pool_board(Fake(), 'accessO.html',
                                  CN_REAL['sanrenpuku'], 'sanrenpuku')
    assert rows == []
    assert info['fetched'] is True and info['parsed'] is False
    assert 'structure' in info and "caption='1'" in info['structure']

    rows, info = fetch_pool_board(Fake(), 'accessO.html',
                                  CN_REAL['wide'], 'wide', n_horses=6)
    assert len(rows) == 15
    assert info['parsed'] is True
    assert rows[0] == {'bet_type': 'wide', 'combo': '1-2',
                       'odds_min': 6.0, 'odds_max': 6.6}
