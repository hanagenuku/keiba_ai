#!/usr/bin/env python3
"""土曜夜/日曜夜：結果取得・history.db保存・bet照合（土曜夜は翌日予想も生成）"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts._session import create_session
from src.features.engine import init_engine
from src.utils.db import (init_db, get_db_path, get_history_db_path,
                           backup_db, checkpoint_db,
                           save_race_db, save_bets_db,
                           save_history_db, save_results_db, save_dividends_db,
                           check_and_update_bets,
                           save_race_predictions, update_prediction_results,
                           settle_bet_simulation, backfill_bet_simulation)
from src.utils.fmt import format_odds
from src.betting.make_bets import init_betting, make_bets, log_bet_simulation
from src.betting.ev_filter import select_quality_races, build_market_odds_from_races
from src.features.engine import calc_all
from src.betting.app_json import to_app_json
from src.betting.shadow import record_all_shadow_bets
from src.features.error_tags import process_weekly_error_tags
from src.scraper.jra_scraper import (
    fetch_races_on_date, fetch_results, fetch_odds_map, apply_odds_to_races,
)
from src.tools.bias import analyze_bias, build_avg_bias
from src.tools.shap_diagnosis import generate_shap_report

JST = timezone(timedelta(hours=9))

BANKROLL = 100_000
TOP_N_RACES = 6
FUKU_AMT = 500
TAN_AMT = 300
WIDE_AMT = 300
REN_AMT = 300
TAN2_AMT = 300
SAN_AMT = 300

BIAS_PATH = os.path.join(ROOT, 'data', 'track_bias_latest.json')
APP_PATH = os.path.join(ROOT, 'data', 'latest.json')


def fetch_and_save_results(sess, hist_path, target_date):
    print(f'📅 本日結果取得: {target_date}')

    result_failures = []
    all_results = fetch_results(sess, target_date, hist_db_path=hist_path,
                                failures=result_failures)
    print(f'📋 取得完了: {len(all_results)}レース')

    if all_results:
        surf_counts = {}
        for r in all_results:
            s = r.get('surface', '?')
            surf_counts[s] = surf_counts.get(s, 0) + 1
        print(f'   コース内訳: {surf_counts}')

        save_history_db(all_results, ROOT)
        save_results_db(all_results, ROOT)
        # 全券種の実配当を保存。ワイド・馬連・馬単・三連複の配当は
        # これまでパース後に捨てられており、単勝・複勝以外は回収率を
        # 検証できなかった（2026-07-31修正）。失敗しても結果取得は止めない。
        try:
            _dv = save_dividends_db(all_results, ROOT)
            print(f'   配当保存: {_dv["rows"]}行 / {_dv["races"]}レース')
        except Exception as _e:
            print(f'⚠ 配当保存に失敗（結果取得には影響なし）: {_e}')
        updated = update_prediction_results(all_results, ROOT)
        print(f'   race_predictions 更新: {updated}件')

        import sqlite3
        conn = sqlite3.connect(hist_path)
        dt_max = conn.execute('SELECT MAX(date) FROM race_history').fetchone()[0]
        rc = conn.execute('SELECT COUNT(*) FROM race_history').fetchone()[0]
        hc = conn.execute('SELECT COUNT(*) FROM horse_history').fetchone()[0]
        conn.close()
        print(f'   📊 history.db: {rc:,}レース / {hc:,}出走 / 最新: {dt_max}')

    chk = check_and_update_bets(all_results, ROOT)
    print(f'【照合結果】 {chk["hit"]}/{chk["total"]}的中  '
          f'投資¥{chk["invested"]:,} / 回収¥{chk["recovered"]:,}  '
          f'ROI {chk["roi"]:.1f}%')
    for d in chk['details']:
        print(d)

    # bet_simulation（全券種を買った想定の記録）の決済。
    # 実際に買ったbetsより遥かに多いサンプルが得られ、券種別の
    # 有効性評価に使う。失敗しても結果取得自体は止めない。
    try:
        sim = settle_bet_simulation(all_results, ROOT)
        if sim['settled']:
            print(f'【シミュ決済】 {sim["hit"]}/{sim["settled"]}的中')
            for bt, st in sorted(sim['by_type'].items(),
                                 key=lambda x: -x[1]['n']):
                roi = st['payout'] / (st['n'] * 100) * 100 if st['n'] else 0
                print(f'  {bt:<6} {st["n"]:>4}点 的中{st["hit"]:>3} ROI{roi:>7.1f}%')
    except Exception as e:
        print(f'⚠ bet_simulation決済失敗（結果取得には影響なし）: {e}')

    # displayed_bets（画面に出した買い目そのもの）の決済。
    # race_dividends の実配当と history.db の着順で決済する。
    # is_hit=-1 の行だけが対象なので何度呼んでも二重計上しない。
    try:
        from src.utils.db import settle_displayed_bets
        dsp = settle_displayed_bets(ROOT, hist_db_path=hist_path)
        if dsp['settled']:
            roi = (dsp['recovered'] / dsp['invested'] * 100) if dsp['invested'] else 0
            print(f'【表示買い目 決済】 {dsp["hit"]}/{dsp["settled"]}的中  '
                  f'¥{dsp["invested"]:,.0f} → ¥{dsp["recovered"]:,.0f} = {roi:.1f}%'
                  + (f'  ⚠配当引けず{dsp["no_payout"]}件' if dsp['no_payout'] else ''))
    except Exception as e:
        print(f'⚠ displayed_bets決済失敗（結果取得には影響なし）: {e}')

    # 上の settle は「今回スクレイプしたレース」しか決済しないため、
    # 過去に溜まった未決済行はDB内の既存結果を使って別途決済する。
    # is_hit=-1 の行だけが対象なので二重計上はしない。
    try:
        bf = backfill_bet_simulation(ROOT)
        if bf['settled']:
            print(f'【シミュ決済(過去分)】 {bf["hit"]}/{bf["settled"]}的中  '
                  f'レース {bf["races_covered"]}/{bf["races_total"]}')
    except Exception as e:
        print(f'⚠ bet_simulation過去分決済失敗（結果取得には影響なし）: {e}')

    # 🔴 結果が取れなかったレースを明示する。
    #    ここを黙って通していたため、2026-10-20 の監査で見つかるまで
    #    22レース（displayed_bets 620点）が決済不能のまま放置されていた。
    #    JRAの結果一覧は直近しか載らないので、**その日のうちに**
    #    TARGET_DATE を指定して再実行すれば拾える可能性がある。
    if result_failures:
        print(f'\n🔴 結果を取得できなかったレース {len(result_failures)}件:')
        for f in result_failures:
            print(f"   {f['racecourse']}R{f['race_num']:02d}  {f['reason']}")
        print('   → TARGET_DATE を指定して sunday-results.yml を再実行すると'
              '拾える場合があります')
    try:
        from src.utils.db import unsettled_displayed_bets
        pend = unsettled_displayed_bets(ROOT, hist_db_path=hist_path)
        if pend:
            print(f'\n⚠ 結果が無くて決済できない表示買い目: '
                  f'{sum(p["bets"] for p in pend)}点 / {len(pend)}レース')
            for p in pend[:10]:
                print(f"   {p['date']} {p['race_id']}  {p['bets']}点")
            if len(pend) > 10:
                print(f'   ほか {len(pend) - 10}レース')
    except Exception as e:
        print(f'⚠ 未決済の点検に失敗（結果取得には影響なし）: {e}')

    return all_results


_DAY_TYPES = ('monday', 'tuesday', 'wednesday', 'thursday',
              'friday', 'saturday', 'sunday')


def _already_generated(app_path, mode_type, today_str):
    """latest.json が今日の same type で既に生成済みかどうかを確認する。"""
    if not os.path.exists(app_path):
        return False
    try:
        with open(app_path, encoding='utf-8') as f:
            data = json.load(f)
        gen_at = data.get('generated_at', '')
        gen_type = data.get('type', '')
        gen_date = gen_at[:10]  # 'YYYY-MM-DD'
        return gen_date == today_str and gen_type == mode_type
    except Exception:
        return False


def predict_next_day(sess, hist_path, avg_bias, jst_now, force=False):
    next_date = (jst_now + timedelta(days=1)).strftime('%Y%m%d')
    today_str = jst_now.strftime('%Y-%m-%d')

    if not force and _already_generated(APP_PATH, 'sunday', today_str):
        print(f'⏭ 日曜予想は本日({today_str})生成済みのためスキップ。'
              f'再生成するには --force オプションを使用してください。')
        return

    print(f'📅 取得日: {next_date}（翌日）')

    races, parse_failures = fetch_races_on_date(sess, next_date, hist_path)
    print(f'📋 取得レース: {len(races)}R')

    if not races:
        print(f'⚠️ {next_date} のレースが0件のため予想生成をスキップ（latest.json は上書きしません）')
        return

    # 専用オッズページ(accessO.html)から単勝オッズを取得し各馬に反映する。
    # 出馬表ページにはオッズが載らないため、これを行わないと win_odds=0 のまま
    # 予想が走り popularity 導出・バリュー表示・EV買い目が空になる。
    print('💴 オッズ取得中（専用オッズページ）...')
    market_odds_map = fetch_odds_map(sess, races)
    n_odds = apply_odds_to_races(races, market_odds_map)
    print(f'   オッズ反映: {n_odds}頭 / {len(races)}R')

    surf_counts = {}
    for r in races:
        s = r.get('surface', '?')
        surf_counts[s] = surf_counts.get(s, 0) + 1
    print(f'   コース内訳: {surf_counts}')

    # 全レース・全馬のRL予測を先にまとめて保存（結果との比較用）
    print(f'💾 全レース予測を race_predictions に保存中...')
    for race in races:
        scored_all = calc_all(race, avg_bias)
        if scored_all:
            save_race_predictions(race, scored_all, ROOT)
    print(f'   {len(races)}レース完了')

    selected = select_quality_races(races, avg_bias)
    print(f'⭐ 厳選: {len(selected)}レース'
          + ('（推奨レースなし）' if not selected else ''))

    total_inv = 0
    for i, c in enumerate(selected, 1):
        race = c['race']
        top1 = c['top1']
        scored = c.get('scored', [])
        scored_by_num = {h.get('num', h.get('horse_num')): h for h in scored}
        bets = make_bets(c)
        invest = sum(b['amount'] for b in bets)
        total_inv += invest

        print(f'【{i}】{race["racecourse"]} R{race["race_num"]:02d} {race.get("race_name", "")}'
              f'  {race["distance"]}m{race["surface"]}  {race.get("num_horses", 0)}頭')
        print(f'  ◎ #{top1["num"]} {top1["name"]}  {format_odds(top1.get("win_odds"))}'
              f'  スコア:{top1["total"]:.2f}')
        for b in bets:
            print(f'  {b["type"]} #{b["nums"][0]} ¥{b["amount"]:,}  EV:{b["ev"]:.2f}')
        print(f'  投資: ¥{invest:,}')

        save_race_db(race, ROOT)
        save_bets_db(race['date'], race['id'], bets, ROOT,
                     race=race, scored_by_num=scored_by_num)
        log_bet_simulation(race['date'], c, ROOT)
        save_race_predictions(race, scored, ROOT)

    print(f'💰 投資合計: ¥{total_inv:,}')

    jst_now = datetime.now(JST)
    # 専用オッズページで取れなかったレースは出馬表オッズ（win_odds）で補完する。
    _fallback = build_market_odds_from_races(races)
    for _rid, _om in _fallback.items():
        if not market_odds_map.get(_rid):
            market_odds_map[_rid] = _om
    app_data = to_app_json(selected, races, avg_bias, jst_now,
                           day_type='sunday', market_odds_map=market_odds_map, base_dir=ROOT,
                           odds_updated_count=n_odds, parse_failures=parse_failures)
    os.makedirs(os.path.dirname(APP_PATH), exist_ok=True)
    with open(APP_PATH, 'w', encoding='utf-8') as f:
        json.dump(app_data, f, ensure_ascii=False, indent=2)
    print(f'✅ アプリJSON保存: {APP_PATH}')

    # 画面に出した買い目そのものをDBへ残す（bets は旧ロジック・推奨レースのみで
    # 画面と別物だったため、2026-08-31 に追加）。失敗しても予想生成は止めない。
    try:
        from src.betting.displayed_bets import rows_from_app_json
        from src.utils.db import save_displayed_bets
        _n = save_displayed_bets(
            rows_from_app_json(app_data, snapshot='initial'), ROOT)
        print(f'✅ 表示買い目を記録: {_n}点 (snapshot=initial)')
    except Exception as e:
        print(f'⚠ 表示買い目の記録に失敗（予想には影響なし）: {e}')


def refresh_today(sess, hist_path, avg_bias, jst_now):
    """当日のレースを、その時点の（前夜より成熟した）オッズで予想を再生成する。

    前日夜の生成時点ではオッズがまだ薄く、popularity（残差学習モデルの
    base_marginの土台）も未成熟な情報になっている
    （2026-07-24⑤で記録した既知の構造的課題）。発走前・当日のうちに
    このモードを実行すると、より情報量の多いオッズを土台にした予想へ
    latest.jsonを更新できる。

    書き込むのは**再実行しても増えないテーブルだけ**にする:
      race_predictions / prediction_snapshots … UNIQUE制約で安全に上書き
      displayed_bets                          … UNIQUE制約（snapshot別）
      bet_simulation                          … 2026-10-20 に冪等化したので可
      latest.json                             … 表示専用

    🔴 `bets` だけは**書かない**。save_bets_db は「新しい買い目が前回と違う
       馬番なら古い行を残したまま追加」するため、1日3回走る当日refreshから
       呼ぶと実績記録が膨らむ。
    """
    # 曜日で day_type を決める。latest.json の 'type' に入るだけで、表示日付は
    # same_day=True のため jst_now そのもの（曜日に依存しない）。
    # 🔴 2026-09-21: 従来は土日以外を即 return していたが、月曜開催（台風順延等）
    #    で「当日のオッズを一度も取り込めない日」が発生した。開催が無ければ
    #    fetch_races_on_date が0件を返して下で安全に抜けるので、曜日で弾かない。
    day_type = _DAY_TYPES[jst_now.weekday()]

    target_date = jst_now.strftime('%Y%m%d')
    print(f'📅 再取得日: {target_date}（当日・直前オッズによる予想更新）')

    races, parse_failures = fetch_races_on_date(sess, target_date, hist_path)
    print(f'📋 取得レース: {len(races)}R')

    if not races:
        print(f'⚠️ {target_date} のレースが0件のため予想更新をスキップ（latest.json は上書きしません）')
        return

    print('💴 オッズ取得中（専用オッズページ）...')
    market_odds_map = fetch_odds_map(sess, races)
    n_odds = apply_odds_to_races(races, market_odds_map)
    print(f'   オッズ反映: {n_odds}頭 / {len(races)}R')

    # 🔴 発走済みのレースには絶対に触らない。
    # 発走後のオッズページは「確定オッズ」を返すため、そのまま保存すると
    # race_predictions に結果確定後の市場情報が混入する（＝リーク）。
    # 2026-07-06 の shadow_bets と同じ事故を繰り返さないためのガード。
    # 発走時刻が読めなかったレースは安全側に倒して更新しない。
    upcoming, started, unknown = [], [], []
    for race in races:
        st = race.get('start_time')
        if not st:
            unknown.append(race)
        elif st > jst_now.strftime('%H:%M'):
            upcoming.append(race)
        else:
            started.append(race)
    if started or unknown:
        print(f'⏭ 発走済み {len(started)}R / 発走時刻不明 {len(unknown)}R は'
              f'予想を更新しません（確定オッズの混入を防ぐため）')

    # 🔴 2026-09-21: 更新できるレースが1つも無いなら latest.json を触らない。
    #   GitHub Actions の cron は数時間遅れて発火することがある（実測: 日曜14:00
    #   予定の refresh が 18:42 JST に発火）。全レース発走済みの状態で走ると、
    #   その間に生成された「翌日の予想」を当日の内容で上書きしてしまう
    #   （2026-09-20 に実際に発生し、月曜予想が日曜に巻き戻った）。
    if not upcoming:
        print('⏭ 発走前のレースが0件のため latest.json は更新しません'
              '（翌日予想の上書きを防ぐため）')
        return

    # ── 当日の馬場状態を、先に終わったレースの結果から拾って反映する ──────
    # f_track_cond は学習時だけ本物の馬場が入り、推論時はつねに 0.0（良）
    # だった（2026-08-26 記録の既知のパリティ違反）。良でないレースは 27.2%。
    # 🔑 リークではない: 予測対象より前に終わったレースの公開情報だけを使う。
    # ⚠ 8時台のrunではまだ1レースも終わっていないので実行しない
    #   （256件のsuffix探索を空振りさせるだけで時間を溶かす）。
    # ⚠ COLLECT_GOING=0 で無効化できる。失敗しても予想は止めない。
    if os.environ.get('COLLECT_GOING', '1') != '0' and jst_now.hour >= 10:
        try:
            from src.scraper.going import collect_today_going, apply_going_to_races
            going = collect_today_going(sess, target_date)
            n_going = apply_going_to_races(upcoming, going)
            print(f'   馬場状態を反映: {n_going}R / 発走前 {len(upcoming)}R')
        except Exception as e:
            print(f'⚠ 馬場状態の取得に失敗（既定の「良」のまま続行）: {e}')

    # ── web由来の情報を当日ぶん取り、発走前レースに貼る ────────────────
    # 🔑 これは上流の特徴量（going.py と同じ形）。予想の出力を後から書き換える
    #    後付け補正ではない。後付け層は5件すべて撤回されている。
    # ⚠ 台帳（data/source_registry.json）で採用済みの情報源が無ければ
    #    サイトを叩かず何もしない。既定は採用0件。
    # ⚠ COLLECT_WEB_SIGNALS=0 で無効化できる。失敗しても予想は止めない。
    if os.environ.get('COLLECT_WEB_SIGNALS', '1') != '0':
        try:
            from scripts.collect_web_signals import collect_for_date
            from src.features.web_signals import attach_for_adopted
            r = collect_for_date(ROOT, target_date)
            if r.get('skipped_reason') is None:
                print(f'   web由来の情報: {r["fetched"]}本 / {r["rows"]}頭'
                      + (f'  失敗 {r["failed"]}' if r['failed'] else ''))
            n_ws = 0
            for race in upcoming:
                attach_for_adopted(race, ROOT)
                if race.get('web_signals'):
                    n_ws += 1
            if n_ws:
                print(f'   web由来の指数を反映: {n_ws}R / 発走前 {len(upcoming)}R')
        except Exception as e:
            print(f'⚠ web由来の情報の取得に失敗（無しのまま続行）: {e}')

    print('💾 発走前レースの予測を race_predictions に更新保存中...')
    # snapshot: 08時台の従来runは 'refresh'（既存の比較コードとの互換）。
    # それ以降の追加runは 'refresh_HH' で別枠に残し、どの時点が一番当たるかを
    # 後から compare_prediction_snapshots で測れるようにする。
    hour = jst_now.hour
    snap = 'refresh' if hour < 10 else f'refresh_{hour:02d}'
    for race in upcoming:
        scored_all = calc_all(race, avg_bias)
        if scored_all:
            save_race_predictions(race, scored_all, ROOT, snapshot=snap)
    print(f'   {len(upcoming)}レース完了（snapshot={snap}）')

    selected = select_quality_races(races, avg_bias)
    print(f'⭐ 厳選: {len(selected)}レース'
          + ('（推奨レースなし）' if not selected else ''))

    # 全券種シミュレーションの記録。
    # 🔴 2026-10-07 にボタン運用をやめて predict_next_day が走らなくなった結果、
    #    呼び出し元が消えて **2026-10-04 を最後に記録が止まっていた**
    #    （2026-10-20 の監査で発覚）。refresh からも記録する。
    #    log_bet_simulation は INSERT OR IGNORE ＋ 一意制約で冪等なので、
    #    1日3回走っても二重計上しない（この冪等化も同日に入れた）。
    _nsim = 0
    for c in selected:
        try:
            log_bet_simulation(c['race']['date'], c, ROOT)
            _nsim += 1
        except Exception as e:
            print(f'⚠ bet_simulation 記録失敗（予想には影響なし）: {e}')
    if _nsim:
        print(f'✅ bet_simulation: {_nsim}レース記録')

    _fallback = build_market_odds_from_races(races)
    for _rid, _om in _fallback.items():
        if not market_odds_map.get(_rid):
            market_odds_map[_rid] = _om

    app_data = to_app_json(selected, races, avg_bias, jst_now,
                           day_type=day_type, market_odds_map=market_odds_map, base_dir=ROOT,
                           odds_updated_count=n_odds, parse_failures=parse_failures,
                           same_day=True)

    # ゆがみレーダー（2026-12-24・表示と記録だけ。印と買い目は変えない）。失敗しても予想は止めない。
    try:
        from src.features.yugami import attach_to_app
        _done = {r['id'] for r in started} | {r['id'] for r in unknown}
        print(f'📡 ゆがみレーダー: 該当 {attach_to_app(app_data, races, ROOT, hist_path, skip_ids=_done)}頭')
    except Exception as e:
        print(f'⚠ ゆがみレーダーの付与に失敗（予想には影響なし）: {e}')

    # 発走済みレースは「その時に何を推奨したか」の記録なので、当日の後続runで
    # 書き換えない（latest.json のgit履歴が実際の推奨と食い違うのを防ぐ）。
    started_ids = {r['id'] for r in started} | {r['id'] for r in unknown}
    if started_ids:
        app_data = _keep_started_races(app_data, APP_PATH, started_ids)

    os.makedirs(os.path.dirname(APP_PATH), exist_ok=True)
    with open(APP_PATH, 'w', encoding='utf-8') as f:
        json.dump(app_data, f, ensure_ascii=False, indent=2)
    print(f'✅ アプリJSON更新: {APP_PATH}')

    # 当日refresh時点の表示買い目。initial と別スナップショットで持つので、
    # 集計時はどちらか一方を選ぶこと（両方足すと二重計上になる）。
    try:
        from src.betting.displayed_bets import rows_from_app_json
        from src.utils.db import save_displayed_bets
        _n = save_displayed_bets(
            rows_from_app_json(app_data, snapshot='refresh'), ROOT)
        print(f'✅ 表示買い目を記録: {_n}点 (snapshot=refresh)')
    except Exception as e:
        print(f'⚠ 表示買い目の記録に失敗（予想には影響なし）: {e}')

    # 2026-11-24: 「朝に出した版」を固定で残す（成績ページの「実際に出した買い目」の元）。
    #   'morning'          … アプリの軸1頭ベース買い目。その日最初の refresh の版だけ（keep_first）
    #   'article_steady' / 'article_aggr' … 記事の堅実・勝負コース。同じく最初の版だけ
    #   🔴 'refresh' はレースごとに組番が足されていく（その日に出した全版の和）ので集計に使わない。
    try:
        from src.betting.displayed_bets import article_rows_from_app_json, rows_from_app_json
        from src.utils.db import save_displayed_bets
        _n1 = save_displayed_bets(rows_from_app_json(app_data, snapshot='morning'), ROOT, keep_first=True)
        _n2 = save_displayed_bets(article_rows_from_app_json(app_data), ROOT, keep_first=True)
        from src.utils.db import save_race_grades
        save_race_grades(app_data, ROOT)
        print(f'✅ 朝の版を記録: アプリ {_n1}点・記事 {_n2}点（既に記録済みのレースは触らない）')
    except Exception as e:
        print(f'⚠ 朝の版の記録に失敗（予想には影響なし）: {e}')


def _keep_started_races(app_data, path, started_ids):
    """発走済みレースの表示内容を、既存 latest.json のものに差し戻す。

    当日の追加refreshは「まだ走っていないレース」だけを新しくする。
    終わったレースの買い目を後から書き換えると、latest.json のgit履歴が
    「実際に発走前に出していた推奨」と食い違ってしまう。
    既存ファイルが読めない場合は何もしない（新しい方をそのまま使う）。
    """
    try:
        with open(path, encoding='utf-8') as f:
            old = json.load(f)
    except Exception as e:
        print(f'⚠ 既存 latest.json を読めず発走済みレースを維持できません: {e}')
        return app_data

    old_by_id = {r.get('race_id'): r
                 for v in (old.get('races') or {}).values() for r in v}
    kept = 0
    for venue, lst in (app_data.get('races') or {}).items():
        for i, r in enumerate(lst):
            rid = r.get('race_id')
            if rid in started_ids and rid in old_by_id:
                lst[i] = old_by_id[rid]
                kept += 1
    if kept:
        print(f'   発走済み {kept}R は前回の表示内容を維持しました')
    return app_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['saturday', 'sunday', 'refresh'], required=True)
    parser.add_argument('--force', action='store_true',
                        help='当日予想済みでも強制的に再生成する')
    args = parser.parse_args()

    db_path = get_db_path(ROOT)
    hist_path = get_history_db_path(ROOT)
    backup_db(db_path)
    backup_db(hist_path)

    init_db(ROOT)
    init_engine(ROOT)
    init_betting(ROOT, bankroll=BANKROLL,
                  fuku_amt=FUKU_AMT, tan_amt=TAN_AMT, wide_amt=WIDE_AMT,
                  ren_amt=REN_AMT, tan2_amt=TAN2_AMT, san_amt=SAN_AMT)

    jst_now = datetime.now(JST)
    sess = create_session()

    if args.mode == 'refresh':
        # 当日・発走前にオッズを再取得して予想を更新する（結果取得は行わない）
        avg_bias = None
        if os.path.exists(BIAS_PATH):
            with open(BIAS_PATH, encoding='utf-8') as f:
                avg_bias = json.load(f)
        refresh_today(sess, hist_path, avg_bias, jst_now)
        checkpoint_db(db_path)
        checkpoint_db(hist_path)
        return

    target_date = jst_now.strftime('%Y%m%d')
    all_results = fetch_and_save_results(sess, hist_path, target_date)

    if args.mode == 'saturday':
        # バイアス分析
        bias_by_course = analyze_bias(all_results)
        print('【トラックバイアス分析】')
        for rc, b in bias_by_course.items():
            print(f'  {rc}: {b["summary"]}  '
                  f'内外:{b["inner_outer"]:+.2f} ペース:{b["pace_bias"]:+.2f} '
                  f'時計:{b["track_speed"]:+.2f}  ({b["race_count"]}R)')

        prev_bias = None
        if os.path.exists(BIAS_PATH):
            with open(BIAS_PATH, encoding='utf-8') as f:
                prev_bias = json.load(f)

        avg_bias = build_avg_bias(bias_by_course, prev_bias)
        print(f'【全体バイアス】{avg_bias["summary"]}')
        print(f'  内外:{avg_bias["inner_outer"]:+.2f}  ペース:{avg_bias["pace_bias"]:+.2f}  '
              f'時計:{avg_bias["track_speed"]:+.2f}')

        with open(BIAS_PATH, 'w', encoding='utf-8') as f:
            json.dump(avg_bias, f, ensure_ascii=False, indent=2)
        print(f'✅ バイアス保存: {BIAS_PATH}')

        # 土曜分の shadow_bets 記録
        if all_results:
            import sqlite3 as _sq
            _conn = _sq.connect(get_db_path(ROOT))
            _rec_ids = {r[0] for r in _conn.execute(
                'SELECT DISTINCT race_id FROM bets WHERE date=?',
        # bets.date は 'YYYY-MM-DD'、target_date は 'YYYYMMDD'。
        # 揃えずに比較していたため was_recommended が全683行0だった
        # （2026-08-31 の棚卸しで判明）
        (f'{target_date[:4]}-{target_date[4:6]}-{target_date[6:]}',)).fetchall()}
            _conn.close()
            record_all_shadow_bets(all_results, ROOT,
                                   bias_data=avg_bias,
                                   recommended_race_ids=_rec_ids)

        # 土曜分のエラータグ分類・蓄積（sunday_results.py は日曜分しか処理しないため、
        # ここで呼ばないと土曜レースが週次補正学習から永久に漏れる）
        jst_date = jst_now.strftime('%Y-%m-%d')
        try:
            process_weekly_error_tags(ROOT, db_path, target_date=jst_date)
        except Exception as e:
            print(f'⚠ エラータグ処理失敗（予想には影響なし）: {e}')

        # 土曜分のSHAP診断レポート生成
        generate_shap_report(ROOT, db_path, target_date=jst_date)

        # 翌日（日曜）予想
        predict_next_day(sess, hist_path, avg_bias, jst_now, force=args.force)

    checkpoint_db(db_path)
    checkpoint_db(hist_path)


if __name__ == '__main__':
    main()
