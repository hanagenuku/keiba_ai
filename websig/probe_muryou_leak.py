# -*- coding: utf-8 -*-
"""リーク確認 — muryou-keiba-ai の過去記事は、結果が出たあとに印が書き換わっていないか。

🔴 なぜ必要か（North Star #8「値の作り方にリークが潜む」）:
   `predict-sitemap2.xml` の **286件すべて**（sitemap1 は 75.6%）が
   `lastmod` が URL の公開日より **3日以上後**。記事には
   「🎯 AI競馬予想の的中馬券」の節もある＝**レース後に更新されている**。
   → いま取れる印が、朝の時点の印と同じとは限らない。

確認の形: 台帳 `data/web_findings_log.json` には**朝に記録した印**が
242レース分ある（`kind='pick'`・`sources[0]` が記事URL）。
同じURLを**いま**取って印を突き合わせる（別時点の突合）。

🔴 budget 必須（North Star #4）。既定 40レースまで。1秒待つ。
🔴 取得した HTML はスクラッチパッドにだけ置く（`data_scope: private`。
   netkeiba と同じ扱いで**公開リポジトリに書かない**）。出すのは集計だけ。

使い方: python3 websig/probe_muryou_leak.py [budget]
"""
import html
import json
import os
import random
import re
import subprocess
import sys
import time

BUDGET_DEFAULT = 40
SLEEP = 1.0
TIMEOUT = 30
UA = 'keiba_ai-research/1.0'
SEED = 20261207
OUT = os.environ.get('MKAI_CACHE', '/tmp/claude-0/mkai_probe')
LEDGER = 'data/web_findings_log.json'
MARKS = ('◎', '○', '▲', '△', '☆', '消')


def ledger_marks():
    with open(LEDGER, encoding='utf-8') as f:
        d = json.load(f)
    rows = [v for k, v in d.items() if isinstance(v, list)][0]
    out = {}
    for r in rows:
        if r.get('kind') != 'pick':
            continue
        srcs = [s for s in (r.get('sources') or []) if 'muryou-keiba-ai' in str(s)]
        if not srcs:
            continue
        rid = r['race_id']
        e = out.setdefault(rid, {'url': srcs[0], 'date': r['date'],
                                 'venue': r.get('venue'), 'r': r.get('race_num'),
                                 'marks': {}})
        e['marks'][str(r['num'])] = (r.get('said') or {}).get('mark')
    return out


def fetch(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return True
    p = subprocess.run(['curl', '-sS', '--max-time', str(TIMEOUT),
                        '-A', UA, url, '-o', path],
                       capture_output=True, text=True)
    return p.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 1000


def parse_marks(path):
    """記事の最初の「馬名・騎手名」表から {馬番: 印} を作る。印が無い馬は入れない。"""
    t = open(path, encoding='utf-8', errors='replace').read()
    for tb in re.findall(r'<table.*?</table>', t, re.S):
        if '馬名' not in tb or '騎手' not in tb:
            continue
        got = {}
        for tr in re.findall(r'<tr.*?</tr>', tb, re.S):
            cells = [re.sub(r'\s+', ' ',
                            html.unescape(re.sub(r'<[^>]+>', ' ', c))).strip()
                     for c in re.findall(r'<t[hd].*?</t[hd]>', tr, re.S)]
            if len(cells) < 4 or not cells[0].isdigit():
                continue
            mk = next((m for m in MARKS if m in cells[-1]), None)
            if mk:
                got[cells[0]] = mk
        return got
    return None


def main():
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else BUDGET_DEFAULT
    os.makedirs(OUT, exist_ok=True)
    led = ledger_marks()
    rids = sorted(led)
    random.Random(SEED).shuffle(rids)
    pick = rids[:budget]
    print(f'台帳の muryou レース {len(led)} / 今回取るのは {len(pick)}（budget={budget}）')
    print(f'HTML の置き場: {OUT}（リポジトリには書かない）\n')

    same = diff = failed = 0
    details = []
    for i, rid in enumerate(pick, 1):
        e = led[rid]
        path = os.path.join(OUT, rid + '.html')
        if not fetch(e['url'], path):
            failed += 1
            print(f'[{i}/{len(pick)}] {rid} 取得できず')
            time.sleep(SLEEP)
            continue
        now = parse_marks(path)
        if now is None:
            failed += 1
            print(f'[{i}/{len(pick)}] {rid} 表が見つからない')
            time.sleep(SLEEP)
            continue
        was = {k: v for k, v in e['marks'].items() if v}
        if now == was:
            same += 1
        else:
            diff += 1
            only_was = {k: v for k, v in was.items() if now.get(k) != v}
            only_now = {k: v for k, v in now.items() if was.get(k) != v}
            details.append((rid, e['date'], e['venue'], e['r'], only_was, only_now))
        time.sleep(SLEEP)

    n = same + diff
    print(f'\n### 結果  突合できた {n} レース（取得失敗 {failed}）')
    if n:
        print(f'  朝の印と完全一致 : {same} ({same/n*100:.1f}%)')
        print(f'  🔴 ずれた        : {diff} ({diff/n*100:.1f}%)')
    for rid, dt_, v, r, ow, on in details[:15]:
        print(f'  - {dt_} {v}{r}R {rid}')
        print(f'      朝 {ow}')
        print(f'      今 {on}')


if __name__ == '__main__':
    main()
