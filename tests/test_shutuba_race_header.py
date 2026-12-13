"""出馬表の見出しを `.race_header` から取ることを固定する。

🔴 2026-12-12 の事故。JRA が出馬表のページ構成を変え、レース見出しが
   テーブルの外（`div.race_header`）に移った。本番は `tables[0]`（＝馬の表）を
   `parse_header` に渡し続けたため:

     ⚠ surface判定失敗 → surface='不明' → `_parse_shutuba` が None
     さらに診断ログが**各馬の前走の日付**を拾って
     「R01: 日付不一致 expected=2026-12-12 got=2026-11-30」と誤報告した

   その日の朝は 34/34 レースが取得失敗し、`latest.json` が更新されず、
   アプリは前週（12-06）の予想を表示したままになった。

🔴 North Star #6: fixture は実機の HTML 構造を模す。下の文字列は
   2026-12-12 中山1R の実ページから取った**実物の見出し**である。
"""

import pytest
from bs4 import BeautifulSoup

from src.scraper.jra_scraper import _race_header_text, parse_header

# 実機（2026-12-12 中山1R・accessD.html）の `.race_header` の全文
REAL_HEADER = (
    '2026年12月12日（土曜） 5回中山3日 発走時刻： 9時55分 2歳未勝利 2歳 未勝利 '
    '牝［指定］ 馬齢 コース： 1,200 メートル （ダート・右） 本賞金 （万円） '
    '1着 590 2着 240 3着 150 4着 89 5着 59 ライブ中継 （無料） レース結果 '
    'オッズ 印刷用ページ 馬柱の見方'
)
# 同じページの `tables[0]`（＝馬の表）。列見出しのあとに各馬の行が続き、
# 行の中に**前走・前々走の日付と競馬場**が入っている。
REAL_TABLE_HEAD = (
    '出馬表 枠 馬番 馬名 / 単勝オッズ(人気) 馬体重 馬主名 / 生産者名 / 調教師名 / '
    '血統 性齢/毛色 負担重量 騎手名 前走 前々走 3走前 4走前'
)
PREV_RUN_NOISE = '2026年11月30日 札幌 1着 2026年9月6日 中京 3着'


def _page(header_html, table_text):
    return BeautifulSoup(
        f'<html><body>{header_html}'
        f'<table><tr><th>{table_text}</th></tr></table>'
        f'</body></html>', 'lxml')


# ── 1. 新レイアウト（見出しがテーブルの外） ─────────────────────────────

def test_header_is_taken_from_race_header_div():
    soup = _page(f'<div class="race_header">{REAL_HEADER}</div>',
                 REAL_TABLE_HEAD + ' ' + PREV_RUN_NOISE)
    got = _race_header_text(soup, soup.find_all('table'))
    assert got == REAL_HEADER


def test_the_real_header_parses_into_every_field_we_need():
    """🔴 `parse_header` は直す必要が無かった。入力が違っただけ。"""
    info = parse_header(REAL_HEADER)
    assert info['date'] == '2026-12-12'
    assert info['racecourse'] == '中山'
    assert info['surface'] == 'ダート'
    assert info['distance'] == 1200
    assert info['direction'] == '右'
    assert info['start_time'] == '09:55'


def test_the_table_alone_does_not_parse_and_yields_a_previous_race_date():
    """事故の再現。表だけを渡すと surface が落ち、前走の日付を拾う。"""
    info = parse_header(REAL_TABLE_HEAD + ' ' + PREV_RUN_NOISE)
    assert info['surface'] == '不明'          # ← ここで _parse_shutuba が None
    assert info.get('date') == '2026-11-30'   # ← 前走の日付（今日ではない）
    assert info['date'] != '2026-12-12'


# ── 2. 旧レイアウトでも落ちない ─────────────────────────────────────────

def test_falls_back_to_the_first_table_when_there_is_no_race_header():
    soup = _page('', REAL_HEADER)
    assert _race_header_text(soup, soup.find_all('table')) == REAL_HEADER


def test_empty_race_header_falls_back_to_the_table():
    soup = _page('<div class="race_header">   </div>', REAL_HEADER)
    assert _race_header_text(soup, soup.find_all('table')) == REAL_HEADER


def test_no_table_and_no_header_returns_empty_string():
    soup = BeautifulSoup('<html><body><p>なにもない</p></body></html>', 'lxml')
    assert _race_header_text(soup, soup.find_all('table')) == ''


# ── 3. 他の会場・券種の見出しでも同じ経路で読める ───────────────────────

@pytest.mark.parametrize('header,surface,dist,venue', [
    (REAL_HEADER, 'ダート', 1200, '中山'),
    ('2026年12月12日（土曜） 5回中山3日 発走時刻： 10時55分 2歳未勝利 '
     'コース： 1,600 メートル （芝・右 外）', '芝', 1600, '中山'),
    ('2026年12月12日（土曜） 4回中京3日 発走時刻： 15時45分 第62回中日新聞杯（ＧⅢ） '
     'コース： 2,000 メートル （芝・左）', '芝', 2000, '中京'),
    ('2026年12月12日（土曜） 5回阪神3日 発走時刻： 15時15分 リゲルステークス '
     'コース： 1,600 メートル （芝・右 外）', '芝', 1600, '阪神'),
])
def test_real_shaped_headers_parse(header, surface, dist, venue):
    """🔑 距離は「1,200 メートル」とカンマ＋漢字の単位で書かれている。"""
    soup = _page(f'<div class="race_header">{header}</div>', REAL_TABLE_HEAD)
    info = parse_header(_race_header_text(soup, soup.find_all('table')))
    assert info['surface'] == surface
    assert info['distance'] == dist
    assert info['racecourse'] == venue
    assert info['date'] == '2026-12-12'


# ── 4. 診断ログも同じ経路を使う（誤った「日付不一致」を出さない）─────────

def test_the_failure_log_uses_the_same_header_source():
    """🔴 診断ログだけ `tables[0]` を見ていたため誤報告していた。"""
    import inspect
    from src.scraper import jra_scraper
    src = inspect.getsource(jra_scraper)
    i = src.index('日付不一致 expected=')
    window = src[max(0, i - 1200):i]
    assert '_race_header_text(soup, tables)' in window, (
        '診断ログが _parse_shutuba と違う経路で見出しを取っている')


# ── 5. 結果ページも同じ欠陥だった（2026-12-12 夜）─────────────────────

# 実機（2026-12-12 中山1R・結果ページ）の `.race_header`。
# 出馬表の見出しに **天候と馬場状態**（曇 / ダート 重）が足されている。
REAL_RESULT_HEADER = (
    '2026年12月12日（土曜） 5回中山3日 発走時刻： 9時55分 天候 曇 ダート 重 '
    '2歳未勝利 2歳 未勝利 牝［指定］ 馬齢 コース： 1,200 メートル （ダート・右） '
    '本賞金 （万円） 1着 590 2着 240 3着 150 4着 89 5着 59 更新 出馬表 オッズ '
    '印刷用ページ レース結果の見方'
)
# 同じページの `tables[0]`（＝着順表）。見出しではない。
REAL_RESULT_TABLE = (
    'レース結果 1レース 着順 枠 馬 番 馬名 性齢 負担 重量 騎手名 タイム 着差 '
    'コーナー 通過順位 推定上り 馬体重 （増減） 調教師名 単勝 人気'
)


def test_result_header_is_taken_from_race_header_div():
    soup = _page(f'<div class="race_header">{REAL_RESULT_HEADER}</div>',
                 REAL_RESULT_TABLE)
    assert _race_header_text(soup, soup.find_all('table')) == REAL_RESULT_HEADER


def test_the_real_result_header_gives_surface_and_track_condition():
    """🔴 `parse_result_soup` は surface が取れないと None を返す。"""
    info = parse_header(REAL_RESULT_HEADER)
    assert info['surface'] == 'ダート'
    assert info['distance'] == 1200
    assert info['date'] == '2026-12-12'
    assert info['racecourse'] == '中山'
    import re
    assert re.search(r'(良|稍重|重|不良)', REAL_RESULT_HEADER).group(1) == '重'
    assert '天候 曇' in REAL_RESULT_HEADER


def test_the_result_table_alone_has_no_surface():
    """事故の再現。着順表だけでは surface が決まらず全36レースが落ちた。"""
    info = parse_header(REAL_RESULT_TABLE)
    assert info['surface'] == '不明'


def test_parse_result_soup_uses_the_shared_header_source():
    """🔴 結果側も `_race_header_text` を通ること（2026-12-12 夜に直した）。"""
    import inspect
    from src.scraper import jra_scraper
    src = inspect.getsource(jra_scraper.parse_result_soup)
    assert '_race_header_text(soup, tables)' in src
    assert "tables[0].get_text(' ', strip=True)" not in src


# ── 6. 障害レースの判定も同じ欠陥が残っていた（2026-12-13 夜）─────────
#
# 🔴 #426/#427 で出馬表側・結果側の見出しは `.race_header` に直したが、
#    「parse に失敗したのは障害レースだからか、それとも取りこぼしか」を
#    切り分ける分岐だけ `tbls[0]`（＝着順表）を読んだままだった。
#    12-13 の中山R04（障害3歳以上未勝利）が毎回
#      「R04: 結果parse失敗 (着順なし or 例外) suffix=21」
#    と記録され、既知の suffix 走査欠陥（実在するレースが落ちる）と
#    見分けがつかなくなっていた。データ自体は正しく 35/35 取れていた。

# 実機（2026-12-13 中山4R・結果ページ）の `.race_header`。
REAL_JUMP_HEADER = (
    '2026年12月13日（日曜） 5回中山4日 発走時刻： 11時20分 天候 曇 芝 良 ダート 稍重 '
    '障害3歳以上未勝利 3歳以上 未勝利 ［指定］ 別定 コース： 2,880 メートル '
    '（障害・芝→ダート） 本賞金 （万円） 1着 780 2着 310 3着 200 4着 117 5着 78 '
    '更新 出馬表 オッズ 印刷用ページ レース結果の見方'
)
# 同じページの `tables[0]`（＝着順表）。「障害」の字がどこにも無い。
REAL_JUMP_TABLE = (
    'レース結果 4レース 着順 枠 馬 番 馬名 性齢 負担 重量 騎手名 タイム 着差 '
    'コーナー 通過順位 推定上り 馬体重 （増減） 調教師名 単勝 人気'
)


def test_the_jump_race_header_says_jump():
    soup = _page(f'<div class="race_header">{REAL_JUMP_HEADER}</div>',
                 REAL_JUMP_TABLE)
    head = _race_header_text(soup, soup.find_all('table'))
    assert '障害' in head
    assert parse_header(head)['surface'] == '障害'


def test_the_result_table_alone_never_says_jump():
    """事故の再現。着順表には「障害」が無いので全部「結果parse失敗」になった。"""
    assert '障害' not in REAL_JUMP_TABLE


def test_the_jump_skip_branch_uses_the_shared_header_source():
    """🔴 障害判定も `_race_header_text` を通ること。"""
    import inspect
    from src.scraper import jra_scraper
    src = inspect.getsource(jra_scraper)
    # 「障害レース → スキップ」は出馬表側（_parse_shutuba の診断ログ）にもある。
    # ここで固定したいのは**結果側**の分岐なので最後の出現を見る。
    i = src.rindex('障害レース → スキップ')
    window = src[max(0, i - 900):i]
    assert '_race_header_text(soup, tbls)' in window, (
        '障害判定が他の経路と違う見出しの取り方をしている'
    )
    assert "tbls[0].get_text(' ', strip=True)" not in window, (
        '着順表から障害を判定しようとしている（12-13 の中山R04 で誤記録した形）'
    )
