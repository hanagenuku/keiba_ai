"""Routine（予約タスク）からだけ起動するワークフローに cron を戻さない。

🔴 2026-12-16 に `collect-odds.yml` から schedule（cron）を外した理由。

   よくある誤解は「cron は遅れるから外した」だが、それだけではない。
   **定刻に発火されると困る**ワークフローがある。

   `collect-odds.yml` は concurrency group を共有し `cancel-in-progress: false`
   なので、重なった回は取り消されず**待ち行列**に入る。1回が
   `max_minutes`（既定330分）を使い切るため、cron が 08:00 JST に定刻発火すると:

     cron 08:00    08:00 → 13:30
     Routine 09:20 13:30 → 19:00   ← 本来 09:20 から走るはずだった回
     Routine 13:30 19:00 → 24:30   ← 最終レース（16:25頃）に間に合わない

   実測の遅延も大きい（2026-12-12 は 21:04 JST 発火で0レース、
   12-13 は2本目が 18:52 JST 発火で0行。ログが自ら
   「🔴 1行も保存できていない」と警告を出した）。

   つまり cron は「遅れて無駄に走る」だけでなく「正しい回を押しのける」。
   オッズページは発走前にしか存在せず**取り返しがつかない**ので、
   押しのけられた分は永久に失われる。

⚠ Routine は土日固定なので、3日間開催（月曜祝日・順延）は拾えない。
   そのときは `run_once_at` の一回限りの Routine を足す（CLAUDE.md §3）。
   cron を戻して解決しないこと。
"""
import os

import pytest
import yaml

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WF_DIR = os.path.join(BASE, '.github', 'workflows')

#: Routine からの workflow_dispatch だけで起動するワークフロー。
#: 値は「なぜ cron を置けないか」。
ROUTINE_ONLY = {
    'sunday-results.yml':
        'JRADB が 20:30 JST 頃に閉鎖する。cron の遅延（実測 +2.5〜3.7時間）で'
        '閉鎖後に発火すると全会場0件になる',
    'collect-odds.yml':
        'concurrency で待ち行列に入るため、定刻の cron が Routine の回を'
        '押しのけて最終レースに間に合わなくなる',
}


def _load(name):
    with open(os.path.join(WF_DIR, name), encoding='utf-8') as f:
        return yaml.safe_load(f)


def _triggers(doc):
    # PyYAML は裸の `on:` を True と読む
    return doc.get('on') if 'on' in doc else doc.get(True)


@pytest.mark.parametrize('name', sorted(ROUTINE_ONLY))
def test_the_workflow_exists(name):
    assert os.path.exists(os.path.join(WF_DIR, name))


@pytest.mark.parametrize('name', sorted(ROUTINE_ONLY))
def test_no_cron(name):
    on = _triggers(_load(name))
    assert 'schedule' not in on, (
        f'{name} に cron が戻っている。{ROUTINE_ONLY[name]}'
    )


@pytest.mark.parametrize('name', sorted(ROUTINE_ONLY))
def test_can_still_be_dispatched(name):
    """Routine から撃てなくなったら起動手段が1つも無くなる。"""
    on = _triggers(_load(name))
    assert 'workflow_dispatch' in on, f'{name} を Routine から起動できない'


def test_collect_odds_serializes_runs_without_cancelling():
    """この直列化が cron を置けない理由そのもの。設定が変わったら読み直す。"""
    doc = _load('collect-odds.yml')
    conc = doc.get('concurrency') or {}
    assert conc.get('group') == 'keiba-odds-collect'
    assert conc.get('cancel-in-progress') is False, (
        'cancel-in-progress を true にすると、あとから来た回が走っている回を'
        '殺す。収集は発走前にしかできず取り返しがつかないので false を保つ'
    )
