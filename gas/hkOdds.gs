/**
 * 海外競馬（JRA独立プール）のオッズ取得エンドポイント — 香港国際競走など
 *
 * スマホの「海外馬」アプリ（hk.html）の「オッズ取得」ボタンが呼ぶ。
 * JRA の公開ページだけを読む:
 *   - 出馬表 syutsuba.html   … JRA 独立プールの単勝オッズ（人気つき）
 *   - 海外参考オッズ morning.html … 現地主催者から提供された単勝オッズ（時点つき）
 * ⚠ 現地主催者（HKJC 等）のサイトには一切アクセスしない。
 *
 * 【導入方法】（貼り付けるだけ）
 *  1. このファイルの全文を GAS プロジェクトに新しいファイル「hkOdds.gs」として貼り付ける
 *  2. doGet() の分岐に次の1行を足す（getOdds の行の下でよい）
 *       if (action === 'getHkOdds') return getHkOddsHandler(e);
 *  3. 「デプロイ」→「デプロイを管理」→ 鉛筆 →「新バージョン」→「デプロイ」
 *     （URL は変わらない）
 *
 * パラメータ: slug（例 2026hkir/sprint）
 */

var HK_BASE = 'https://www.jra.go.jp/keiba/overseas/race/';

function getHkOddsHandler(e) {
  try {
    var slug = (e.parameter.slug || '').toString();
    if (!/^[0-9]{4}[a-z]+(\/[a-z]+)?$/.test(slug)) {
      return jsonResponse({ status: 'error', message: 'slug が不正です: ' + slug });
    }
    var out = { status: 'ok', slug: slug,
                fetched_at: Utilities.formatDate(new Date(), 'Asia/Tokyo', 'HH:mm') };
    var syu = hkFetch_(HK_BASE + slug + '/syutsuba.html');
    out.jra_http = syu.code;
    out.jra = syu.code === 200 ? hkParseSyutsuba_(syu.text) : [];
    var mor = hkFetch_(HK_BASE + slug + '/morning.html');
    out.ref_http = mor.code;
    if (mor.code === 200) {
      var ref = hkParseMorning_(mor.text);
      out.ref = ref.rows;
      out.ref_note = ref.note;
    } else {
      out.ref = [];
      out.ref_note = '';
    }
    return jsonResponse(out);
  } catch (err) {
    return jsonResponse({ status: 'error', message: err.toString() });
  }
}

function hkFetch_(url) {
  var res = UrlFetchApp.fetch(url, {
    muteHttpExceptions: true, followRedirects: true,
    headers: { 'User-Agent': UA }
  });
  return { code: res.getResponseCode(), text: res.getContentText('UTF-8') };
}

/** HTML → 行ごとのセル文字列の配列 */
function hkRows_(html) {
  var rows = [];
  var trs = html.match(/<tr[\s\S]*?<\/tr>/gi) || [];
  for (var i = 0; i < trs.length; i++) {
    var cells = trs[i].match(/<t[hd][\s\S]*?<\/t[hd]>/gi) || [];
    var vals = [];
    for (var j = 0; j < cells.length; j++) {
      vals.push(cells[j].replace(/<br\s*\/?>/gi, ' ').replace(/<[^>]+>/g, ' ')
        .replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&').replace(/\s+/g, ' ').trim());
    }
    rows.push(vals);
  }
  return rows;
}

/** 馬名らしいセル（カタカナを含む・数字だけでない）を返す */
function hkName_(cells) {
  for (var k = 1; k < cells.length; k++) {
    var c = cells[k];
    if (/[ァ-ヶー]{2,}/.test(c)) return c.replace(/\s*[\d.]+\s*[（(]\s*\d+\s*番人気\s*[)）].*$/, '').trim();
  }
  return '';
}

/** 出馬表: 「56.1 (13番人気)」の形の単勝オッズを馬番ごとに取り出す */
function hkParseSyutsuba_(html) {
  var out = [], seen = {};
  var rows = hkRows_(html);
  for (var i = 0; i < rows.length; i++) {
    var cells = rows[i];
    if (!cells.length) continue;
    var num = parseInt(cells[0], 10);
    if (!(num >= 1 && num <= 30) || !/^\d{1,2}$/.test(cells[0])) continue;
    var joined = cells.join(' ');
    var m = joined.match(/(\d+(?:\.\d)?)\s*[（(]\s*(\d+)\s*番人気\s*[)）]/);
    if (seen[num]) continue;
    seen[num] = true;
    out.push({ n: num, name: hkName_(cells),
               odds: m ? parseFloat(m[1]) : null, pop: m ? parseInt(m[2], 10) : null });
  }
  return out;
}

/** 海外参考オッズ: [馬番, 馬名, オッズ] の表と「○時○分時点」の注記 */
function hkParseMorning_(html) {
  var text = html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ');
  var nm = text.match(/(日本時間[^。]{0,40}?時点)/);
  var src = text.match(/(下記は[^。]{0,60}?提供されたオッズです)/);
  var note = (nm ? nm[1] : '') + (src ? ' / ' + src[1] : '');
  var out = [], seen = {};
  var rows = hkRows_(html);
  for (var i = 0; i < rows.length; i++) {
    var c = rows[i];
    if (c.length < 3 || !/^\d{1,2}$/.test(c[0])) continue;
    var last = c[c.length - 1].replace(/,/g, '');
    if (!/^\d+(\.\d+)?$/.test(last)) continue;
    var num = parseInt(c[0], 10);
    if (seen[num]) continue;
    seen[num] = true;
    out.push({ n: num, name: c[1], odds: parseFloat(last) });
  }
  return { rows: out, note: note };
}
