# -*- coding: utf-8 -*-
"""記事に新馬戦の注記が出ること（2026-12-07 ユーザー決定）。

🔴 背景（`conf/EXPLORE_CLASS.md`）: 新馬戦は全クラスで最も推奨になりやすい
   （`conf>=66` が 27.8%・推奨326本の18.1%）。出走馬全頭に過去走が無く、
   レース内の並びは実質**市場＋騎手/厩舎**で決まる。アプリには注記があったが
   **記事には無かった**ので足した。

🔴 もう1つの落とし穴を固定する: `is_maiden_race` は 2026-12-07 まで
   `race_class` / `race_name` しか見ておらず、**`latest.json` の `name` を見ていなかった**。
   記事はその形で呼ぶので、そのまま使うと**常に False** になる
   （CLAUDE.md §3「学習と本番の推論でキーが違う」）。

North Star #6 に従い、実ファイル `data/latest.json` の形で検証する。
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.betting.ev_filter import is_maiden_race  # noqa: E402
from src.product import article  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LATEST = os.path.join(BASE, 'data', 'latest.json')


def _real_races():
    with open(LATEST, encoding='utf-8') as f:
        d = json.load(f)
    out = []
    for venue, rs in d['races'].items():
        for r in rs:
            r = dict(r)
            r['_venue'] = venue
            out.append(r)
    return out


@pytest.mark.parametrize('race_dict,expected', [
    ({'name': '2歳新馬'}, True),            # latest.json の形（記事はこれ）
    ({'race_class': '新馬'}, True),         # スクレイパーの形
    ({'race_name': '2歳新馬'}, True),       # スクレイパーの形（別キー）
    ({'class': '新馬'}, True),
    ({'name': '2歳未勝利'}, False),
    ({'name': '3歳以上2勝クラス'}, False),
    ({'name': '南総ステークス'}, False),
    ({'name': None}, False),
    ({}, False),
])
def test_is_maiden_race_reads_every_shape(race_dict, expected):
    """🔴 4つのキーすべてで判定できること（1つでも欠けると静かに False になる）。"""
    assert is_maiden_race(race_dict) is expected


def test_note_appears_for_a_real_maiden_race():
    """実データの新馬戦で注記が本文に入ること。"""
    races = [r for r in _real_races() if is_maiden_race(r)]
    if not races:
        pytest.skip('いまの latest.json に新馬戦が無い（開催によって変わる）')
    for race in races:
        sec = article.build_race_section(race, race['horses'], {}, paid=True)['markdown']
        assert article.MAIDEN_NOTE in sec, (
            f"{race.get('_venue')}{race.get('r')}R（{race.get('name')}）に注記が無い")


def test_note_absent_for_non_maiden_races():
    """新馬戦以外には出さないこと。"""
    races = [r for r in _real_races() if not is_maiden_race(r)]
    assert races, 'latest.json に新馬戦以外が無い'
    for race in races:
        sec = article.build_race_section(race, race['horses'], {}, paid=True)['markdown']
        assert article.MAIDEN_NOTE not in sec, (
            f"{race.get('_venue')}{race.get('r')}R（{race.get('name')}）に余分な注記")


def test_note_appears_even_when_name_is_the_only_clue():
    """`name` だけが手がかりの形（＝記事が受け取る形）で必ず出ること。

    実レースを複製して `name` を差し替える。`race_class` / `race_name` は付けない。
    """
    base = next(r for r in _real_races() if not is_maiden_race(r))
    race = dict(base)
    race['name'] = '2歳新馬'
    for key in ('race_class', 'race_name', 'class'):
        race.pop(key, None)
    sec = article.build_race_section(race, race['horses'], {}, paid=True)['markdown']
    assert article.MAIDEN_NOTE in sec


def test_note_is_before_the_marks_section():
    """印より前に読ませること（印を見る前に断る）。"""
    base = next(r for r in _real_races() if not is_maiden_race(r))
    race = dict(base)
    race['name'] = '2歳新馬'
    sec = article.build_race_section(race, race['horses'], {}, paid=True)['markdown']
    assert sec.index(article.MAIDEN_NOTE) < sec.index('### 印')


def test_note_claims_nothing_about_accuracy():
    """🔴 的中率・回収率・精度を名乗らないこと（CLAUDE.md §1・North Star #7）。"""
    for word in ('的中', '回収', '精度', '高い確率', '儲', '勝て', '%'):
        assert word not in article.MAIDEN_NOTE, f'MAIDEN_NOTE に「{word}」が入っている'


def test_note_does_not_touch_forbidden_topics():
    """🔴 調教・パドック・陣営コメントに触れないこと（取得経路が無い）。"""
    for word in ('調教', '追い切り', 'パドック', '陣営', 'コメント', '気配'):
        assert word not in article.MAIDEN_NOTE, f'MAIDEN_NOTE に「{word}」が入っている'


# --- conf の読み方の文面（2026-12-07 に断定を外した）------------------------

def test_no_module_asserts_a_fixed_direction_for_conf_bias():
    """🔴 `conf` のずれの向きを断定する文面が復活しないこと。

    `conf/RESULTS_CONF_SCALE.md` §2: ずれの符号は期間で逆転する
    （`conf>=70` は学習期 +23.3pt の過信 / 検証期 −7.6pt の過小・差 30.9pt ≒ 4.5σ）。
    2026-08-20 の「予測0.758 対 実測0.566」は**夏の窓の数字**なので、
    ユーザーに出る文字列の中では使わない。

    ⚠ コメント・docstring では経緯として引用してよい（測定の出所なので）。
    ここが見るのは **ユーザーに出る定数と出力**だけ。
    """
    from src.product import article as _a
    from src.product import commentary as _c
    from src.product import tickets as _t

    shown = [
        ('commentary.AXIS_BASIS_CONF', _c.AXIS_BASIS_CONF),
        ('article.MAIDEN_NOTE', _a.MAIDEN_NOTE),
        ('article.SKIP_NOTE', _a.SKIP_NOTE),
        ('tickets.COURSE_NOTE_SHORT', getattr(_t, 'COURSE_NOTE_SHORT', '')),
    ]
    for name, text in shown:
        for banned in ('0.758', '0.566'):
            assert banned not in (text or ''), (
                f'{name} に「{banned}」がある。夏の窓の数字で向きを断定している')


def test_grade_index_text_does_not_assert_a_direction():
    """有料記事の先頭の S/A 一覧の注記も、向きを断定しないこと。"""
    from src.product import article as _a

    secs = [{'grade': 'S', 'conf': 74, 'heading': '中山11R　テスト'},
            {'grade': 'A', 'conf': 68, 'heading': '阪神11R　テスト'}]
    out = '\n'.join(_a.grade_index(secs))
    assert 'ずれ' in out
    assert '時期によって変わります' in out
    assert 'S だから回収率が100%を超えるという根拠はありません' in out
    for banned in ('0.758', '0.566', '過信'):
        assert banned not in out, f'「{banned}」が S/A の注記に残っている'


# ── conf を「確率」と呼ばない（2026-12-19 ユーザー決定・案②）──────────
#
# 🔴 12-07 の測定（`conf/RESULTS_CONF_SCALE.md`）:
#    水準は実測とずれ、**向きが時期で逆転する**（学習期 +3.0pt の過信 /
#    検証期 −7.2pt の過小）。固定的な較正では直せない。
#    一方 順位（AUC）は正しく、単調変換では ◎・印・買い目・推奨の並びは
#    **厳密に0件**しか変わらない。動くのは CONF_STRONG=66 に掛かる本数だけ。
#
# → 数字を動かす理由は無い。誤解の原因は「70 = 70%」と読めてしまう名乗り方。
#   ユーザー決定: **数字はそのまま、呼び方だけ「指標」に改める。**
import re as _re2


def _conf_texts():
    """読者の目に入る conf の説明文を集める。"""
    from src.product import commentary, article
    out = [commentary.AXIS_BASIS_CONF]
    import inspect
    out.append(inspect.getsource(article))
    return out


def test_conf_is_not_called_a_probability():
    """🔴 「◎が3着以内に来る確率」という言い方を戻さない。"""
    for t in _conf_texts():
        assert '3着以内に来る確率' not in t, 'conf を確率と呼んでいる'
        assert '3着内に来る確率' not in t


def test_conf_is_described_as_an_index():
    from src.product import commentary
    t = commentary.AXIS_BASIS_CONF
    assert '指標' in t, 'conf が何なのかを言っていない'
    assert '確率ではありません' in t
    assert '0〜99' in t, '値の範囲を言っていない'


def test_conf_still_says_the_direction_of_the_error_changes():
    """⚠ 12-07 の決定（向きを断定しない）を消さない。"""
    from src.product import commentary
    t = commentary.AXIS_BASIS_CONF
    assert '向きが変わります' in t or '向きは時期によって変わります' in t


def test_conf_keeps_the_one_thing_that_was_measured():
    """順位（当てやすいレースの見分け）は実測で上回っている。ここは残す。"""
    from src.product import commentary
    t = commentary.AXIS_BASIS_CONF
    assert '0.6041' in t and '0.5708' in t


def test_the_article_explains_that_70_is_not_70_percent():
    """読者がいちばん誤読する点を名指しで否定する。"""
    import inspect
    from src.product import article
    src = inspect.getsource(article)
    assert '70%当たる' in src, '「70 でも 70%当たるではない」を書いていない'
