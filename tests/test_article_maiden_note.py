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
