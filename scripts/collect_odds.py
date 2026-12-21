"""オッズ時系列の収集（設計書 Phase 0 → B「リアルタイム収集」の実体）。

■ なぜ長時間ジョブ + 内部ループなのか
GitHub Actions の cron は5分粒度で、しかも実際には5〜20分遅延する。
「発走30分前」のような時点を揃えたいのに、cron のジッタがそのまま
サンプリング誤差になる。1本のジョブを数時間走らせ、内部で時刻を見て
poll する方が正確で、公開リポジトリなので Actions 分数は無料。

■ 設計書に無かったが必須の6点（2026-08-27に洗い出し）
  ① 発走時刻   … 「発走何分前か」が無いとレース間で揃えられない。
                  parse_header は取っていたがDBに保存されていなかった
  ② 複勝の範囲 … (min+max)/2 に潰すと市場の不確実性が消える
  ③ 取消・除外 … 1頭消えると全馬のオッズが動く。記録しないと
                  「情報を持った資金流入」と誤読する
  ④ 完全性     … 一部の馬しか取れなかった回で市場シェアを正規化すると
                  静かに誤った値になる
  ⑤ 粒度       … 粗く集めたものは後で細かくできない。取れる限り細かく集める
  ⑥ 最終オッズ … 結果ページからオッズ列は消滅済み（2026-08-03③）。
                  発走直前のスナップショットが唯一の最終オッズになる

■ リーク対策
captured_at と minutes_to_post を必ず記録する。学習時は
「T分前モデルなら minutes_to_post >= T の行だけ」で切れば時点が固定される。
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts._session import create_session                    # noqa: E402
from src.scraper.jra_scraper import (                          # noqa: E402
    get_kaisai_on_date, fetch_odds_for_race, fetch_races_on_date,
    _to_odds_base, calc_suffix, discover_pool_links, fetch_pool_board,
)
# 🔴 馬番のキーは経路で違う（出馬表は 'num'/'post_position'、学習は 'horse_num'）。
#    片方だけ読むと黙って None になるので、必ずこのヘルパを通す。
from src.features.web_signals import horse_number               # noqa: E402
JST = timezone(timedelta(hours=9))

# 🔴 収集は keiba.db に直接書かない。
#   このジョブは 09:20〜14:50 JST の5.5時間走るが、その間に weekend.yml の
#   refresh が 11:30 と 14:00 に走り、同じ data/keiba.db を push する。
#   ジョブ開始時に checkout した keiba.db を最後に上書き push すると、
#   **その間の race_predictions / prediction_snapshots が黙って消える**。
#   バイナリなので git はマージできない。
#   → 収集側は自分だけが書く追記専用の JSONL に落とし、
#     keiba.db への取り込みは sunday-results.yml（keiba.db の持ち主）で行う。
#   副次的に「5.5時間ぶんを最後に1回だけ push する」危うさも消える
#   （テキストなので途中で何度でも push できる）。
TS_DIR = 'odds_ts'

# North Star #4: 新しいリクエスト元には必ず件数上限を設ける。
MAX_REQUESTS_DEFAULT = 4000

# ── 他券種の盤（馬連・ワイド・馬単・3連複）────────────────────────────
# 🔴 North Star #4: 新しい取得元には必ず件数上限を付ける。
#
# 単複は「発走前しか存在しない最終オッズ」なので細かく取る（1レース約29回）。
# 他券種は Step 4 の測定に「締切前の1つの盤」があれば足りるので、
# **1レースにつき3回だけ**にする。負荷を5倍にしない。
#
#   3回 × 4券種 × 36レース ＋ 入口36 ≒ 468 リクエスト/日（上限 POOL_MAX_REQUESTS 未満）
#
# 🔴 7分前は 2026-12-14 に博士の決定で追加した。割安な組のアラートを
#    「発走7分前」に出す（締切は発走2分前なので買う時間が約5分残る）ため、
#    判定も**実際に使う時点の盤で**行う（North Star #10）。xpool/CRITERIA_XPOOL.md §0-2。
#
# 取る時点は mtp がこの値を**初めて下回った**とき（周回は120秒なので
# 実際の mtp はこれより少し小さい値になる）。
POOL_TARGETS_MIN = (15.0, 7.0, 3.0)
POOL_BET_TYPES = ('umaren', 'wide', 'umatan', 'sanrenpuku')
POOL_MAX_REQUESTS = 600
# 発走の何分前から poll を始めるか / 何分前で打ち切るか（締切は発走1〜2分前）
WINDOW_START_MIN = 75.0
WINDOW_END_MIN = 0.0
# 1周の最小間隔（秒）。⑤より、取れる限り細かく。
INTERVAL_SEC_DEFAULT = 120


def _post_dt(date_str, post_time):
    """'20260830' + '15:00' → JSTのdatetime。取れなければ None。"""
    if not post_time or ':' not in str(post_time):
        return None
    try:
        hh, mm = str(post_time).split(':')[:2]
        d = datetime.strptime(date_str, '%Y%m%d')
        return datetime(d.year, d.month, d.day, int(hh), int(mm), tzinfo=JST)
    except Exception:
        return None


def _ts_path(base_dir, date_str, out_dir=None):
    """収集先。CI では **作業ツリーの外** を指すこと。

    🔴 git の作業ツリー内に書くと、並行する push 処理の `git reset --hard` が
       収集中のファイルを巻き戻し、直前に書いた行が消える（'a' で開き直す
       たびに短くなったファイルの末尾に追記してしまう）。
       外に置けば git が何をしても収集は壊れない。
    """
    d = out_dir or os.path.join(base_dir, 'data', TS_DIR)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'{date_str}.jsonl')


def _append(path, kind, rows):
    """1行1レコードで追記し、毎回 flush する。

    途中でジョブが落ちても、それまでに書いた分は必ず残る。
    """
    if not rows:
        return 0
    with open(path, 'a', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps({'kind': kind, **r}, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    return len(rows)


def build_schedule(sess, date_str, base_dir, out_dir=None):
    """出馬表から発走時刻と頭数を取り、race_schedule に保存して返す。

    ⚠ これを最初にやらないと「発走何分前か」が永久に復元できない。
    """
    races, failures = fetch_races_on_date(sess, date_str,
                                          os.path.join(base_dir, 'data', 'history.db'))
    rows = []
    for r in races:
        rows.append({
            'race_id': r.get('id'),
            'date': r.get('date') or date_str,
            'racecourse': r.get('racecourse', ''),
            'race_num': r.get('race_num'),
            'post_time': r.get('start_time'),
            'n_horses': len(r.get('horses') or []),
        })
    # 🔴 オッズページの座標は自前で引き直さない。
    #    fetch_races_on_date が各レースに `_odds_cn`（base / date_str / race_num /
    #    odds_r01）を付けており、既存の fetch_odds_map もそれを使っている。
    #    2026-08-30 は自前で会場名→base を引こうとして全滅した:
    #      ・get_kaisai_on_date の戻り値は {base: **日付**} で会場名ではない
    #      ・find_r01_odds の引数順は (odds_base, date_str, sess)
    #      ・base はそのままでは使えず _to_odds_base() で変換が要る
    #    5.5時間回して0行。同じ探索を二重に持つのをやめる。
    cn_map = {r.get('id'): r.get('_odds_cn') for r in races}
    # 🔴 出走する馬番の集合（2026-12-20）。オッズページには**取消馬の行が残る**。
    #    2026-12-20 中山12R は出馬表15頭に対しオッズページが16頭を返し、
    #    取消の馬番2が「単勝55.0倍・複勝なし」で記録された。従来の
    #    `is_scratched = 盤から消えたか` では消えないので一度も立たず、
    #    その日の17,515行すべてが is_scratched=False だった。
    #    出馬表はこのシステムの他の場所すべてで「誰が走るか」の典拠なので、
    #    ここでも出馬表に居ない馬番を取消として扱う。
    #    ⚠ ファイルに書く schedule 行の形は変えない（merge_stage_odds.sh が
    #      **行のテキスト一致**で重複を潰すので、形を変えると午前/午後の回で
    #      別の行として両方残る）。メモリ上の meta にだけ付ける。
    entered_map = {r.get('id'): {n for n in
                                 (horse_number(h) for h in (r.get('horses') or []))
                                 if n} for r in races}
    saved = _append(_ts_path(base_dir, date_str, out_dir), 'schedule', rows)
    n_with_time = sum(1 for x in rows if x['post_time'])
    print(f'📅 出馬表 {len(rows)}レース（発走時刻あり {n_with_time}）'
          f' / 新規保存 {saved} / parse失敗 {len(failures)}')
    if rows and n_with_time == 0:
        print('🔴 発走時刻が1件も取れていない。このまま集めても'
              '「発走何分前か」が出せず、時点別の分析ができない。')
    n_cn = sum(1 for v in cn_map.values() if v and v.get('odds_r01') is not None)
    print(f'   オッズ座標(_odds_cn)が取れたレース {n_cn}/{len(rows)}')
    if rows and n_cn == 0:
        print('🔴 オッズページの座標が1件も取れていない。オッズ未発売の可能性。')
    for x in rows:
        x['_cn'] = cn_map.get(x['race_id'])
        x['_entered'] = entered_map.get(x['race_id']) or set()
    return rows


def collect(base_dir, date_str=None, max_minutes=330,
            interval_sec=INTERVAL_SEC_DEFAULT,
            max_requests=MAX_REQUESTS_DEFAULT, dry_run=False, out_dir=None,
            pools=True, pool_max_requests=POOL_MAX_REQUESTS, raw_dir=None):
    sess = create_session()
    now = datetime.now(JST)
    date_str = date_str or now.strftime('%Y%m%d')

    kaisai = get_kaisai_on_date(date_str, sess)
    if not kaisai:
        print(f'❌ {date_str} の開催情報が見つかりません（開催日ではない可能性）')
        return {'races': 0, 'snapshots': 0, 'requests': 0}
    print(f'開催: {kaisai}')

    sched = {r['race_id']: r for r in build_schedule(sess, date_str, base_dir, out_dir)}
    if not sched:
        print('❌ 出馬表が取れないので収集しない')
        return {'races': 0, 'snapshots': 0, 'requests': 0}

    deadline = now + timedelta(minutes=max_minutes)
    req = 0
    total_saved = 0
    rounds = 0
    seen_horses = {}          # race_id -> これまでに一度でも見た馬番の集合
    unmapped = set()          # 収集できなかったレース（1回だけ警告する）
    pool_links = {}           # race_id -> {bet_type: (endpoint, cname)}（1回だけ引く）
    pool_done = {}            # race_id -> 取り終えた POOL_TARGETS_MIN の集合
    pool_req = 0
    pool_saved = 0
    pool_bad = 0
    pool_structured = set()   # 構造をログに出し終えた券種（1券種1回だけ）
    scratched_logged = set()  # 取消を報告し終えたレース（1レース1回だけ）

    while datetime.now(JST) < deadline and req < max_requests:
        rounds += 1
        tick = datetime.now(JST)
        due = []
        for rid, meta in sched.items():
            pdt = _post_dt(date_str, meta.get('post_time'))
            if pdt is None:
                continue
            mtp = (pdt - tick).total_seconds() / 60.0
            if WINDOW_END_MIN <= mtp <= WINDOW_START_MIN:
                due.append((rid, meta, mtp))
        if not due:
            # まだ早い / 全部終わった
            nxt = [(_post_dt(date_str, m.get('post_time')), r)
                   for r, m in sched.items() if _post_dt(date_str, m.get('post_time'))]
            future = [p for p, _ in nxt if p and (p - tick).total_seconds() / 60.0 > WINDOW_START_MIN]
            if not future:
                print('■ 収集対象のレースが無くなったので終了')
                break
            time.sleep(min(interval_sec, 60))
            continue

        for rid, meta, mtp in due:
            if req >= max_requests:
                print(f'⚠ リクエスト上限 {max_requests} に到達'); break
            cn = meta.get('_cn')
            if not cn or cn.get('odds_r01') is None:
                # 🔴 黙って飛ばすと「1件も集まらなかった」ことに気づけない。
                #    空振りと該当なしは別物（2026-08-16の教訓）。
                if rid not in unmapped:
                    unmapped.add(rid)
                    why = ('出馬表にオッズ座標(_odds_cn)が無い' if not cn
                           else 'オッズページのR01が見つからなかった')
                    print(f'  ⚠ {rid} ({meta.get("racecourse")}) を収集できない: {why}')
                continue
            try:
                rn = int(cn['race_num'])
                omap = fetch_odds_for_race(sess, _to_odds_base(cn['base']), rn,
                                           cn['date_str'],
                                           calc_suffix(cn['odds_r01'], rn))
                req += 1
            except Exception as e:                       # noqa: BLE001
                print(f'  ⚠ {rid} 取得失敗: {e}')
                req += 1
                continue
            if not omap:
                continue
            expected = meta.get('n_horses') or 0
            entered = meta.get('_entered') or set()
            prev = seen_horses.setdefault(rid, set())
            prev |= set(omap.keys())
            captured_at = tick.strftime('%Y-%m-%d %H:%M:%S')
            # 取消を見つけたら1レース1回だけ出す。黙って落とさない
            extra = sorted(prev - entered) if entered else []
            if extra and rid not in scratched_logged:
                scratched_logged.add(rid)
                print(f'  ℹ {rid} 出馬表{len(entered)}頭 / オッズ盤{len(prev)}頭'
                      f' → 取消とみなす馬番 {extra}')
            rows = []
            for num in sorted(prev):
                o = omap.get(num)
                rows.append({
                    'race_id': rid, 'horse_num': num,
                    'tansho': (o or {}).get('tansho'),
                    'fukusho': (o or {}).get('fukusho'),
                    'fukusho_min': (o or {}).get('fukusho_min'),
                    'fukusho_max': (o or {}).get('fukusho_max'),
                    'captured_at': captured_at,
                    'minutes_to_post': round(mtp, 2),
                    'n_captured': len(omap),
                    'n_expected': expected,
                    # 取消の手がかりは2つ。どちらかに当たれば取消とする:
                    #   ① 一度見えた馬が今回の盤から消えた（従来）
                    #   ② 出馬表に居ない（盤には残るが走らない・2026-12-20）
                    'is_scratched': (o is None) or (bool(entered)
                                                    and num not in entered),
                    'source': 'auto',
                })
            if dry_run:
                total_saved += len(rows)
            else:
                total_saved += _append(_ts_path(base_dir, date_str, out_dir), 'odds', rows)

            # ── 他券種の盤（1レース3回だけ・予算つき）────────────────
            if pools and not dry_run and pool_req < pool_max_requests:
                hit = next((t for t in POOL_TARGETS_MIN
                            if mtp <= t and t not in pool_done.get(rid, ())), None)
                if hit is not None:
                    pool_done.setdefault(rid, set()).add(hit)
                    if rid not in pool_links:
                        links, lstat = discover_pool_links(
                            sess, _to_odds_base(cn['base']), rn,
                            cn['date_str'], calc_suffix(cn['odds_r01'], rn))
                        pool_req += 1
                        pool_links[rid] = links
                        if not links:
                            # 🔴 「券種リンクが無い」と「CNAME を拾えていない」は
                            #    別物。件数を必ず出す（2026-08-16 の教訓）。
                            print(f'  ⚠ {rid} 券種リンクなし '
                                  f'(リンク{lstat.get("links", 0)}件 / '
                                  f'CNAME{lstat.get("with_cname", 0)}件 / '
                                  f'未知の接頭辞 {sorted(lstat.get("unknown_prefix", ()))})')
                    for bt in POOL_BET_TYPES:
                        if pool_req >= pool_max_requests:
                            print(f'  ⚠ 他券種のリクエスト上限 {pool_max_requests} に到達')
                            break
                        link = pool_links.get(rid, {}).get(bt)
                        if not link:
                            continue
                        prows, pinfo = fetch_pool_board(
                            sess, link[0], link[1], bt,
                            n_horses=(expected or None),
                            raw_dir=raw_dir)
                        pool_req += 1
                        if not prows:
                            # 🔴 まだ読めない券種は、構造だけをログに出す
                            #    （盤は発売中しか存在しないので取れるときに残す）。
                            st = pinfo.get('structure')
                            if st and bt not in pool_structured:
                                pool_structured.add(bt)
                                print(f'  ■ {bt} の盤の構造（{rid}・まだ読んでいない）\n'
                                      + '\n'.join('    ' + x for x in st.splitlines()))
                            continue
                        for pr_ in prows:
                            pr_.update({
                                'race_id': rid, 'captured_at': captured_at,
                                'minutes_to_post': round(mtp, 2),
                                'source': 'auto', 'n_horses': expected,
                                'n_combos': pinfo.get('n_combos'),
                                'book_sum': pinfo.get('book'),
                                'book_ok': pinfo.get('ok'),
                                'axis_header': pinfo.get('axis_header'),
                                'axis_inferred': pinfo.get('axis_inferred'),
                            })
                        pool_saved += _append(
                            _ts_path(base_dir, date_str, out_dir), 'pool', prows)
                        if not pinfo.get('ok'):
                            pool_bad += 1
                            print(f'  ⚠ {rid} {bt} の盤が健全性チェックに落ちた '
                                  f'(Σ {pinfo.get("book")} / 理論 {pinfo.get("expected")} / '
                                  f'組 {pinfo.get("n_combos")}/{pinfo.get("n_expected_combos")} / '
                                  f'範囲外 {pinfo.get("out_of_range")}) '
                                  f'→ book_ok=0 で保存した')

        print(f'  [{tick.strftime("%H:%M:%S")}] 周回{rounds} '
              f'対象{len(due)}R 保存累計{total_saved} リクエスト{req}')
        time.sleep(interval_sec)

    print(f'\n■ 収集終了  周回{rounds} / スナップショット{total_saved}行 / '
          f'リクエスト{req}件')
    if pools:
        print(f'■ 他券種の盤  {pool_saved}行 / リクエスト{pool_req}件 '
              f'/ 健全性に落ちた盤 {pool_bad}件 / 対象レース {len(pool_done)}')
    if unmapped:
        print(f'⚠ 収集できなかったレース {len(unmapped)}件: {sorted(unmapped)[:5]}')
    if total_saved == 0:
        print('🔴 1行も保存できていない。オッズ未発売か、会場名の対応が取れていない。'
              'このまま放置すると何週間も空振りし続けるので原因を確認すること。')
    return {'races': len(sched), 'snapshots': total_saved, 'requests': req}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-dir', default='.')
    ap.add_argument('--date', default=None, help='YYYYMMDD（省略時は当日）')
    ap.add_argument('--max-minutes', type=int, default=330)
    ap.add_argument('--interval-sec', type=int, default=INTERVAL_SEC_DEFAULT)
    ap.add_argument('--max-requests', type=int, default=MAX_REQUESTS_DEFAULT)
    ap.add_argument('--no-pools', action='store_true',
                    help='他券種（馬連・ワイド・馬単・3連複）の盤を取らない')
    ap.add_argument('--pool-max-requests', type=int, default=POOL_MAX_REQUESTS)
    ap.add_argument('--raw-dir', default=None,
                    help='盤の生HTMLを保存する先（構造がまだ分からない券種のため）')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out-dir', default=None,
                    help='JSONLの出力先。CIでは作業ツリーの外を指すこと')
    a = ap.parse_args()
    collect(a.base_dir, a.date, a.max_minutes, a.interval_sec,
            a.max_requests, a.dry_run, a.out_dir,
            pools=not a.no_pools, pool_max_requests=a.pool_max_requests,
            raw_dir=a.raw_dir)


if __name__ == '__main__':
    main()
