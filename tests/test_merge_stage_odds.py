"""collect-odds の STAGE → data/odds_ts/ は上書きではなく追記マージ（2026-12-14）。

1日に午前・午後の2回起動すると、cp だと午後の回が午前の回の行を消す。
"""
import json
import os
import subprocess

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      'scripts', 'merge_stage_odds.sh')


def _row(**kw):
    return json.dumps(kw, ensure_ascii=False)


def test_afternoon_run_keeps_morning_rows(tmp_path):
    stage, dest = tmp_path / 'stage', tmp_path / 'odds_ts'
    stage.mkdir(); dest.mkdir()
    sched = _row(kind='schedule', race_id='20261213_06_01')
    morning = _row(kind='odds', race_id='20261213_06_01', horse_num=1, tansho=3.1)
    afternoon = _row(kind='odds', race_id='20261213_06_11', horse_num=1, tansho=5.2)
    (dest / '20261213.jsonl').write_text(sched + '\n' + morning + '\n', encoding='utf-8')
    (stage / '20261213.jsonl').write_text(sched + '\n' + afternoon + '\n', encoding='utf-8')
    subprocess.run(['bash', SCRIPT, str(stage), str(dest)], check=True)
    lines = (dest / '20261213.jsonl').read_text(encoding='utf-8').splitlines()
    assert lines == [sched, morning, afternoon]


def test_idempotent_and_new_file(tmp_path):
    stage, dest = tmp_path / 'stage', tmp_path / 'odds_ts'
    stage.mkdir()
    row = _row(kind='pool', race_id='20261213_06_01', bet_type='wide', combo='1-2')
    (stage / '20261213.jsonl').write_text(row + '\n', encoding='utf-8')
    for _ in range(2):
        subprocess.run(['bash', SCRIPT, str(stage), str(dest)], check=True)
    assert (dest / '20261213.jsonl').read_text(encoding='utf-8').splitlines() == [row]
