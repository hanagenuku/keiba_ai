"""R01 suffix のキャッシュ（2026-12-19）。

■ なぜ入れたか（実害）
  `find_r01_shutuba` / `find_r01_result` は suffix を 0x00〜0xFF まで毎回
  総当たりする。2026-12-19 の `collect-odds.yml` 2本目は**出馬表の取得だけで
  82分**を使い（中山 14:58 → 阪神 15:02 → 中京 16:20）、オッズ座標が取れたのは
  23/35 レースだけだった。その結果 中山10R は発走14.4分前、中山11R
  （ターコイズS）は54.4分前が最後のスナップショットになり、中山12R は
  1行も取れなかった。同時間帯の中京11R（1.2分前）・阪神11R（0.8分前）は
  取れているので、時間切れではなく探索の遅さが原因。

■ 同じ日なら suffix は変わらない（実測）
    weekend refresh 08:51   中山 48 / 阪神 26 / 中京 61
    collect-odds    09:20   中山 48 / 阪神 26 / 中京 61
    collect-odds    13:34   中山 48 / 阪神 26 / 中京 61
  結果ページは別系統（同日 中山 E3 / 阪神 C1 / 中京 FC）。
  日をまたぐと変わる（12-13 は 中山 67 / 阪神 45 / 中京 80）。

🔴 **キャッシュは当たりを保証しない。** 使う前に必ず1リクエストで検証し、
   外れたら総当たりに落ちる。取りこぼすより遅いほうがまし（2026-08-09 新潟全滅）。

🔴 North Star #6: 検証の fixture は実機の `.race_header` の形にする。
"""
import json
import os
import sys

import pytest
from bs4 import BeautifulSoup

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.scraper import suffix_cache as sc            # noqa: E402
from src.scraper import jra_scraper as J              # noqa: E402

BASE_D = 'pw01dde0106202605'
BASE_S = 'pw01sde0106202605'
DATE = '20261219'

# 実機（2026-12-19 中山1R・出馬表）の `.race_header` に相当する見出し
HEADER_OK = (
    '2026年12月19日（土曜） 5回中山5日 発走時刻： 10時05分 2歳未勝利 2歳 未勝利 '
    'コース： 1,200 メートル （ダート・右） 本賞金 （万円） 1着 590 2着 240'
)
# 同じ形で**別の開催日**（キャッシュが古くなったときに返ってくるページ）
HEADER_OTHER_DAY = HEADER_OK.replace('2026年12月19日（土曜）', '2026年12月13日（日曜）')
TABLE_TEXT = '出馬表 枠 馬番 馬名 騎手名 馬体重 調教師 前走'


def _page(header_html, table_text=TABLE_TEXT):
    return (f'<html><body>{header_html}'
            f'<table><tr><th>{table_text}</th></tr></table></body></html>')


# ── 1. 入れ物としての正しさ ─────────────────────────────────────────
def test_empty_cache_knows_nothing():
    c = sc.empty()
    assert sc.get(c, sc.KIND_SHUTUBA, BASE_D, DATE) is None


def test_roundtrip():
    c = sc.empty()
    sc.put(c, sc.KIND_SHUTUBA, BASE_D, DATE, 0x48)
    assert sc.get(c, sc.KIND_SHUTUBA, BASE_D, DATE) == 0x48


def test_kinds_are_separate():
    """出馬表と結果でページが違い suffix も違う（同日 48 と E3）。"""
    c = sc.empty()
    sc.put(c, sc.KIND_SHUTUBA, BASE_D, DATE, 0x48)
    sc.put(c, sc.KIND_RESULT, BASE_S, DATE, 0xE3)
    assert sc.get(c, sc.KIND_SHUTUBA, BASE_D, DATE) == 0x48
    assert sc.get(c, sc.KIND_RESULT, BASE_S, DATE) == 0xE3


def test_dates_are_separate():
    """日をまたぐと変わるので、前の開催日の値を使い回さない。"""
    c = sc.empty()
    sc.put(c, sc.KIND_SHUTUBA, BASE_D, '20261213', 0x67)
    assert sc.get(c, sc.KIND_SHUTUBA, BASE_D, '20261219') is None


@pytest.mark.parametrize('bad', [-1, 256, 1000, None, 'FF', 3.5, True])
def test_out_of_range_is_not_remembered(bad):
    """壊れた値を覚えると、次回それを検証しにいって1リクエスト無駄になる。"""
    c = sc.empty()
    sc.put(c, sc.KIND_SHUTUBA, BASE_D, DATE, bad)
    assert sc.get(c, sc.KIND_SHUTUBA, BASE_D, DATE) is None


def test_prune_keeps_only_the_newest_days():
    c = sc.empty()
    for i in range(1, 21):
        sc.put(c, sc.KIND_SHUTUBA, BASE_D, f'202612{i:02d}', i)
    sc.prune(c, keep_days=3)
    assert sc.dates(c) == ['20261218', '20261219', '20261220']


def test_save_and_load(tmp_path):
    c = sc.empty()
    sc.put(c, sc.KIND_SHUTUBA, BASE_D, DATE, 0x48)
    assert sc.save(c, base_dir=str(tmp_path)) is True
    assert sc.get(sc.load(base_dir=str(tmp_path)), sc.KIND_SHUTUBA, BASE_D, DATE) == 0x48


def test_a_broken_file_reads_as_empty(tmp_path):
    """🔴 キャッシュのために本番を止めない。"""
    p = tmp_path / sc.REL_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('{ this is not json', encoding='utf-8')
    assert sc.load(base_dir=str(tmp_path)) == sc.empty()


def test_a_file_from_another_version_reads_as_empty(tmp_path):
    p = tmp_path / sc.REL_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({'version': 999, 'entries': {'x': 1}}), encoding='utf-8')
    assert sc.load(base_dir=str(tmp_path)) == sc.empty()


def test_a_missing_file_reads_as_empty(tmp_path):
    assert sc.load(base_dir=str(tmp_path / 'nope')) == sc.empty()


# ── 2. 使う前の検証 ─────────────────────────────────────────────────
class _Resp:
    def __init__(self, text):
        self.text = text
        self.encoding = None


class _Sess:
    """呼ばれた回数を数えるだけのセッション。"""
    def __init__(self, text=None, raise_exc=False):
        self.text = text
        self.raise_exc = raise_exc
        self.calls = 0

    def post(self, url, **kw):
        self.calls += 1
        if self.raise_exc:
            raise OSError('boom')
        return _Resp(self.text)


def test_verify_accepts_the_right_day(monkeypatch):
    sess = _Sess(_page(f'<div class="race_header">{HEADER_OK}</div>'))
    assert J._verify_suffix(sc.KIND_SHUTUBA, BASE_D, DATE, 0x48, sess) is True
    assert sess.calls == 1, '検証は1リクエストで済ませる'


def test_verify_rejects_another_day():
    """🔴 ここが肝。テーブルはあるが別の開催日、という形を弾く。"""
    sess = _Sess(_page(f'<div class="race_header">{HEADER_OTHER_DAY}</div>'))
    assert J._verify_suffix(sc.KIND_SHUTUBA, BASE_D, DATE, 0x48, sess) is False


def test_verify_rejects_a_page_without_tables():
    sess = _Sess(f'<html><body><div class="race_header">{HEADER_OK}</div></body></html>')
    assert J._verify_suffix(sc.KIND_SHUTUBA, BASE_D, DATE, 0x48, sess) is False


def test_verify_rejects_when_the_header_cannot_be_read():
    """見出しが読めないときは「確かめられなかった」＝使わない。"""
    sess = _Sess(_page(''))     # race_header が無く、tables[0] は馬の表
    assert J._verify_suffix(sc.KIND_SHUTUBA, BASE_D, DATE, 0x48, sess) is False


def test_verify_rejects_a_parameter_error_on_the_result_page():
    sess = _Sess('<html>パラメータエラー</html>')
    assert J._verify_suffix(sc.KIND_RESULT, BASE_S, DATE, 0xE3, sess) is False


def test_verify_survives_a_network_error():
    sess = _Sess(raise_exc=True)
    assert J._verify_suffix(sc.KIND_SHUTUBA, BASE_D, DATE, 0x48, sess) is False


# ── 3. 探索と組み合わせたときの振る舞い ──────────────────────────────
@pytest.fixture(autouse=True)
def _isolate_cache():
    J.reset_suffix_cache(sc.empty())
    yield
    J.reset_suffix_cache(None)


def test_a_valid_cached_suffix_skips_the_scan(monkeypatch):
    """🔴 これが目的。256回の総当たりが1回の検証で済む。"""
    J.reset_suffix_cache(sc.put(sc.empty(), sc.KIND_SHUTUBA, BASE_D, DATE, 0x48))
    scanned = []
    monkeypatch.setattr(J, '_scan_r01_shutuba',
                        lambda *a, **k: (scanned.append(1), (0x11, {}))[1])
    sess = _Sess(_page(f'<div class="race_header">{HEADER_OK}</div>'))
    assert J.find_r01_shutuba(BASE_D, DATE, sess) == 0x48
    assert scanned == [], '検証が通ったのに総当たりしている'
    assert sess.calls == 1


def test_a_stale_cached_suffix_falls_back_to_the_scan(monkeypatch):
    """外れたら黙って総当たりに戻る。間違ったページを使わない。"""
    J.reset_suffix_cache(sc.put(sc.empty(), sc.KIND_SHUTUBA, BASE_D, DATE, 0x48))
    monkeypatch.setattr(J, '_scan_r01_shutuba', lambda *a, **k: (0x61, {}))
    monkeypatch.setattr(J, '_remember_suffix', lambda *a, **k: None)
    sess = _Sess(_page(f'<div class="race_header">{HEADER_OTHER_DAY}</div>'))
    assert J.find_r01_shutuba(BASE_D, DATE, sess) == 0x61


def test_a_successful_scan_is_remembered(monkeypatch):
    saved = {}
    monkeypatch.setattr(J, '_scan_r01_shutuba', lambda *a, **k: (0x61, {}))
    monkeypatch.setattr(J, '_remember_suffix',
                        lambda kind, base, date, s: saved.update(
                            {'kind': kind, 'base': base, 'date': date, 's': s}))
    assert J.find_r01_shutuba(BASE_D, DATE, _Sess('')) == 0x61
    assert saved == {'kind': sc.KIND_SHUTUBA, 'base': BASE_D, 'date': DATE, 's': 0x61}


def test_the_result_finder_uses_its_own_kind(monkeypatch):
    saved = {}
    monkeypatch.setattr(J, '_scan_r01_result', lambda *a, **k: (0xE3, {}))
    monkeypatch.setattr(J, '_remember_suffix',
                        lambda kind, base, date, s: saved.update({'kind': kind, 's': s}))
    assert J.find_r01_result(BASE_S, DATE, _Sess('')) == 0xE3
    assert saved == {'kind': sc.KIND_RESULT, 's': 0xE3}


def test_nothing_found_is_not_remembered(monkeypatch):
    """見つからなかった回を覚えると、次回ずっと外れを検証し続ける。"""
    saved = []
    monkeypatch.setattr(J, '_scan_r01_shutuba',
                        lambda *a, **k: (None, {'exc': 0, 'no_table': 0,
                                                'no_content': 0, 'param_error': 256,
                                                'last_exc': None}))
    monkeypatch.setattr(J, '_remember_suffix', lambda *a, **k: saved.append(a))
    assert J.find_r01_shutuba(BASE_D, DATE, _Sess('')) is None
    assert saved == []


# ── 4. キャッシュが main に残ること ──────────────────────────────────
# ファイルが commit されないと、次の実行は毎回また総当たりになる。
def test_the_cache_file_lives_under_data():
    """`git add data/` で拾われる場所に置く。"""
    assert sc.REL_PATH.startswith('data' + os.sep)


@pytest.mark.parametrize('wf', ['weekend.yml', 'sunday-results.yml'])
def test_the_workflows_that_commit_data_pick_it_up(wf):
    """この2つは `git add data/` なので新しいファイルも自動で入る。

    ⚠ `collect-odds.yml` は **読むだけ**（`data/odds_ts/` しか add せず、
       その前に `git reset --hard origin/main` するため、走行中に書いた
       キャッシュは捨てられる）。朝の refresh が commit したものを使う、
       という前提でよい。わざわざ書き込ませると push 衝突の機会が増える。
    """
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     '.github', 'workflows', wf)
    with open(p, encoding='utf-8') as f:
        src = f.read()
    assert 'git add data/\n' in src, f'{wf} が data/ をまとめて add しなくなった'
    assert 'git status --porcelain -- data/' in src, (
        f'{wf} が reset の前に data/ を退避しなくなった'
        '（退避しないと走行中に書いたファイルが消える）'
    )


# ── 5. 本番の data/ を汚さない ──────────────────────────────────────
def test_the_cache_dir_can_be_pointed_elsewhere(tmp_path, monkeypatch):
    """🔴 2026-12-19 の事故。テストが本番の data/ に偽 suffix を書き、
       次のテストがそれを検証しにいって1リクエスト増えて落ちた。
       `tests/conftest.py` が全テストを一時ディレクトリに向けている。
    """
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    repo_file = os.path.join(repo, sc.REL_PATH)
    # ⚠ 空のキャッシュはリポジトリに commit してある（初回から存在させるため）。
    #   「無いこと」ではなく「**変わらないこと**」を見る。
    before = open(repo_file, encoding='utf-8').read() if os.path.exists(repo_file) else None

    J.set_suffix_cache_dir(str(tmp_path))
    J.reset_suffix_cache(None)
    monkeypatch.setattr(J, '_scan_r01_shutuba', lambda *a, **k: (0x61, {}))
    assert J.find_r01_shutuba(BASE_D, DATE, _Sess('')) == 0x61
    assert (tmp_path / sc.REL_PATH).exists(), '指定した置き場に書かれていない'
    assert sc.get(sc.load(base_dir=str(tmp_path)),
                  sc.KIND_SHUTUBA, BASE_D, DATE) == 0x61

    after = open(repo_file, encoding='utf-8').read() if os.path.exists(repo_file) else None
    assert after == before, 'リポジトリの data/ を書き換えてしまっている'


def test_conftest_points_the_cache_away_from_the_repo():
    """autouse の fixture が効いていること（これが外れると静かに本番を汚す）。"""
    assert J._SUFFIX_CACHE_DIR is not None
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(J._SUFFIX_CACHE_DIR) != os.path.abspath(repo)
