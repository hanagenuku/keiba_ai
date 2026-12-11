#!/usr/bin/env python3
"""香港国際競走（JRA 独立プール × 現地 HKJC）のオッズの取り方を調べるプローブ。

なぜ必要か
----------
海外競馬の JRA 発売は「独立プール」（日本国内の票だけでオッズが決まる）。
現地 HKJC の大きな市場を正解の確率とみなし、JRA で割安な馬を探す（xpool ①）。
ユーザー（博士）が手で両方のオッズを入力していた作業を自動化する前に、
**どこから取れるか**を実機で確かめる。ここでは何も保存しない（ログに出すだけ）。

調べること
----------
1. robots.txt（www.jra.go.jp / bet.hkjc.com / info.cld.hkjc.com）
2. JRA: 海外競馬ページとオッズ一覧ページに、香港のレースへの入口（CNAME）があるか
3. HKJC: GraphQL（bet.hkjc.com のページが使う公開エンドポイント）で
   出走馬と単勝オッズが取れるか

⚠ North Star #4: 要求は合計 MAX_REQUESTS 回まで。
"""
import json
import re
import sys
import time

import requests

MAX_REQUESTS = 30
_n = 0
UA = ('keiba_ai-research/1.0 (personal use; '
      'contact via github.com/hanagenuku/keiba_ai)')
JRA_HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
HK_GQL = 'https://info.cld.hkjc.com/graphql/base/'


def _req(method, url, **kw):
    global _n
    if _n >= MAX_REQUESTS:
        print(f'!! budget {MAX_REQUESTS} 到達・以降スキップ: {url}')
        return None
    _n += 1
    try:
        r = requests.request(method, url, timeout=20, **kw)
        print(f'-- {method} {url} -> {r.status_code} {len(r.content)}B')
        return r
    except Exception as e:
        print(f'-- {method} {url} -> ERROR {e!r}')
        return None
    finally:
        time.sleep(1.0)


def robots():
    print('\n===== robots.txt =====')
    for host in ('https://www.jra.go.jp', 'https://bet.hkjc.com',
                 'https://info.cld.hkjc.com'):
        r = _req('GET', host + '/robots.txt', headers={'User-Agent': UA})
        if r is not None and r.status_code == 200:
            print(r.text[:1500])


def jra():
    print('\n===== JRA =====')
    pages = ['https://www.jra.go.jp/keiba/overseas/',
             'https://www.jra.go.jp/news/202611/113002.html']
    for u in pages:
        r = _req('GET', u, headers=JRA_HEADERS)
        if r is None:
            continue
        r.encoding = r.apparent_encoding
        links = re.findall(r'href="([^"]+)"[^>]*>([^<]{0,40})', r.text)
        for href, txt in links:
            if re.search(r'hongkong|hk|2026|odds|syutsuba|accessO|オッズ|出馬表|香港', href + txt, re.I):
                print(f'   link {href}  {txt.strip()}')
        for cn in sorted(set(re.findall(r"pw\w{6,40}/\w{2}", r.text))):
            print(f'   CNAME {cn}')
    # オッズ一覧（当日発売中のレースの入口）と出馬表一覧
    for ep, cn in (('accessO.html', 'pw15oli00/6D'), ('accessD.html', 'pw01dli00/F3')):
        r = _req('POST', f'https://www.jra.go.jp/JRADB/{ep}',
                 data={'cname': cn, 'CNAME': cn}, headers=JRA_HEADERS)
        if r is None:
            continue
        r.encoding = 'shift_jis'
        t = r.text
        print(f'   [{ep} {cn}] 香港 含む: {"香港" in t} / シャティン: {"シャティン" in t} / 海外: {"海外" in t}')
        for m in re.finditer(r"(pw\w{6,40}/\w{2})", t):
            ctx = re.sub(r'<[^>]+>|\s+', ' ', t[max(0, m.start() - 300):m.end() + 100])
            if re.search(r'香港|シャティン|海外', ctx):
                print(f'   CNAME {m.group(1)}  …{ctx[-160:]}')


def dump_pages():
    """JRA の海外競馬ページ（出馬表＝JRA単勝オッズ／海外参考オッズ＝現地オッズ）を丸ごと保存する。"""
    import os
    os.makedirs('probe_out', exist_ok=True)
    base = 'https://www.jra.go.jp/keiba/overseas/race/'
    for slug in ('2025arc', '2026hkir/sprint', '2026hkir/mile', '2026hkir/cup'):
        for page in ('syutsuba.html', 'morning.html'):
            r = _req('GET', base + slug + '/' + page, headers=JRA_HEADERS)
            if r is None or r.status_code != 200:
                continue
            fn = 'probe_out/' + slug.replace('/', '_') + '_' + page
            open(fn, 'wb').write(r.content)
            print(f'   saved {fn}')


# 2026-12-12: HKJC GraphQL は WHITELIST_ERROR。公開ページ用の非公開クエリを真似て通すことはしない。
def hkjc(date='2026-12-13', venue='ST'):
    print('\n===== HKJC GraphQL =====')
    h = {'User-Agent': UA, 'Content-Type': 'application/json',
         'Origin': 'https://bet.hkjc.com', 'Referer': 'https://bet.hkjc.com/'}
    q_meet = {
        'query': '''query racing($date: String, $venueCode: String) {
  raceMeetings(date: $date, venueCode: $venueCode) {
    id venueCode date status
    races { no raceName_en raceName_ch postTime
      runners { no name_en name_ch status } }
  } }''',
        'variables': {'date': date, 'venueCode': venue}}
    r = _req('POST', HK_GQL, json=q_meet, headers=h)
    if r is not None:
        print(r.text[:4000])
    q_odds = {
        'query': '''query racing($date: String, $venueCode: String, $oddsTypes: [OddsType], $raceNo: Int) {
  raceMeetings(date: $date, venueCode: $venueCode) {
    pmPools(oddsTypes: $oddsTypes, raceNo: $raceNo) {
      id status sellStatus oddsType lastUpdateTime
      leg { number races }
      oddsNodes { combString oddsValue }
    } } }''',
        'variables': {'date': date, 'venueCode': venue,
                      'oddsTypes': ['WIN', 'PLA'], 'raceNo': 5}}
    r = _req('POST', HK_GQL, json=q_odds, headers=h)
    if r is not None:
        print(r.text[:4000])


if __name__ == '__main__':
    date = sys.argv[1] if len(sys.argv) > 1 else '2026-12-13'
    robots()
    dump_pages()
    print(f'\nrequests used: {_n}/{MAX_REQUESTS}')
