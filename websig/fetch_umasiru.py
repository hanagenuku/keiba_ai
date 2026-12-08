# -*- coding: utf-8 -*-
"""websig/CRITERIA_UMASIRU.md の取得段。

umasiru の「追い切り評価／全頭診断」記事から **馬名 → 評価（Ｓ/Ａ/Ｂ/Ｃ）** を取る。

🔴 budget 必須（North Star #4）。既定 300記事・1秒待ち・UA は偽装しない。
🔴 取得した HTML と抽出結果は**スクラッチパッドだけ**に置く
   （`data_scope: private`。netkeiba と同じ扱いでリポジトリに書かない）。
🔴 判定窓は 2026-01〜2026-09（台帳 2026-10-10〜 の完全に手前）。

使い方: python3 websig/fetch_umasiru.py [budget]
出力  : $UMASIRU_CACHE/parsed.json（既定 /tmp/claude-0/umasiru_cache/parsed.json）
"""
import html
import json
import os
import re
import subprocess
import sys
import time

#: 既定は V1 の窓（2026-01〜09）。環境変数 UMASIRU_MONTHS で差し替える
#: （V2 は 2024-01〜11。V1 のログと対応を崩さないため既定は変えない）。
MONTHS = tuple(os.environ.get('UMASIRU_MONTHS', '').split(',')) if os.environ.get(
    'UMASIRU_MONTHS') else ('202601', '202602', '202603', '202604',
                            '202605', '202606', '202607', '202608', '202609')
BUDGET_DEFAULT = 300
SLEEP = 1.0
TIMEOUT = 40
UA = 'keiba_ai-research/1.0'
CACHE = os.environ.get('UMASIRU_CACHE', '/tmp/claude-0/umasiru_cache')
SM_BASE = 'https://umasiru.com/sitemap-posttype-post.%s.xml'
TITLE_KEYS = ('追い切り評価', '全頭診断')
GRADES = 'ＳＡＢＣＤ'
#: 1頭1表の先頭セル「アサカラキング 4月29日(水) 評価Ｂ」
ROW_RE = re.compile(
    r'^(\S+?)\s+(\d{1,2})月(\d{1,2})日\s*\([日月火水木金土]\)\s*評価\s*([' + GRADES + r'])')


def get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 2000:
        return True
    p = subprocess.run(['curl', '-sS', '--max-time', str(TIMEOUT),
                        '-A', UA, url, '-o', path], capture_output=True, text=True)
    return p.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 2000


def strip(x):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', x))).strip()


def sitemap_urls():
    """{url: lastmod} を月別 sitemap から作る。"""
    out = {}
    smdir = os.path.join(CACHE, 'sitemaps')
    os.makedirs(smdir, exist_ok=True)
    for m in MONTHS:
        p = os.path.join(smdir, m + '.xml')
        if not get(SM_BASE % m, p):
            print(f'  ⚠ sitemap {m} が取れない')
            continue
        t = open(p, encoding='utf-8', errors='replace').read()
        for u in re.findall(r'<url>(.*?)</url>', t, re.S):
            loc = re.search(r'<loc>([^<]+)</loc>', u)
            lm = re.search(r'<lastmod>([^<]+)</lastmod>', u)
            if loc and lm:
                out[loc.group(1).rstrip('/')] = lm.group(1)[:10]
        time.sleep(SLEEP)
    return out


def parse(path):
    """(title, [{name, grade, oikiri_md}]) を返す。追い切り記事でなければ (title, None)。"""
    t = open(path, encoding='utf-8', errors='replace').read()
    m = re.search(r'<title>(.*?)</title>', t, re.S)
    title = html.unescape(m.group(1)).strip() if m else ''
    if not any(k in title for k in TITLE_KEYS):
        return title, None
    horses, seen = [], set()
    for tb in re.findall(r'<table.*?</table>', t, re.S):
        cells = re.findall(r'<t[hd].*?</t[hd]>', tb, re.S)
        if not cells:
            continue
        mm = ROW_RE.match(strip(cells[0]))
        if not mm:
            continue
        name = mm.group(1)
        if name in seen:
            continue
        seen.add(name)
        horses.append({'name': name, 'grade': mm.group(4),
                       'oikiri_md': f'{int(mm.group(2)):02d}-{int(mm.group(3)):02d}'})
    return title, horses


def main():
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else BUDGET_DEFAULT
    os.makedirs(os.path.join(CACHE, 'html'), exist_ok=True)
    print(f'置き場 {CACHE}（リポジトリには書かない）／budget {budget} 記事')
    urls = sitemap_urls()
    print(f'sitemap から {len(urls)} 記事（2026-01〜09）\n')

    todo = sorted(urls)[:budget]
    out, stats = [], {'fetched': 0, 'failed': 0, 'not_oikiri': 0,
                      'oikiri': 0, 'oikiri_empty': 0, 'mentions': 0}
    for i, u in enumerate(todo, 1):
        path = os.path.join(CACHE, 'html', re.sub(r'\W+', '_', u) + '.html')
        fresh = not (os.path.exists(path) and os.path.getsize(path) > 2000)
        if not get(u, path):
            stats['failed'] += 1
            if fresh:
                time.sleep(SLEEP)
            continue
        stats['fetched'] += 1
        title, horses = parse(path)
        if horses is None:
            stats['not_oikiri'] += 1
        else:
            stats['oikiri'] += 1
            if not horses:
                stats['oikiri_empty'] += 1
            stats['mentions'] += len(horses)
            out.append({'url': u, 'lastmod': urls[u], 'title': title, 'horses': horses})
        if i % 40 == 0:
            print(f'  [{i}/{len(todo)}] 追い切り記事 {stats["oikiri"]} / '
                  f'言及 {stats["mentions"]}')
        if fresh:
            time.sleep(SLEEP)

    with open(os.path.join(CACHE, 'parsed.json'), 'w', encoding='utf-8') as f:
        json.dump({'stats': stats, 'articles': out}, f, ensure_ascii=False)
    print(f'\n### 取得のまとめ')
    for k, v in stats.items():
        print(f'  {k:<14} {v}')
    print(f'  → {os.path.join(CACHE, "parsed.json")}')


if __name__ == '__main__':
    main()
