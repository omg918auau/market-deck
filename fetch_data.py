# -*- coding: utf-8 -*-
"""地合いデッキ用のデータ取得。docs/data.json を作る。

取得元:
  yfinance ... 株価指数・VIX・金利・ドル円・ETF・商品・騰落（構成銘柄の株価）
  FRED     ... 米2年10年スプレッド・米M2・FRB資産（キー不要のCSV）
  日銀API  ... 日本のM2（マネーストック）
  data/external/*.csv ... 別システムで計算した値（任意。date,value の2列）
一部の取得に失敗しても、取れた分だけで data.json を作る。
失敗した項目は前回の値を引き継ぎ、status に記録する。
"""
import base64
import io
import json
import os
import re
import sys
import time
import datetime as dt

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "docs", "data.json")
ENC = os.path.join(ROOT, "docs", "data.enc.json")
PASSWORD = os.environ.get("DECK_PASSWORD", "")  # 設定されていれば、データを暗号化して公開する
PBKDF2_ITER = 600_000
UA = {"User-Agent": "Mozilla/5.0 (market-deck)"}
DAILY_YEARS = 5
MONTHLY_YEARS = 15


def log(*a):
    print(*a, flush=True)


def retry(fn, tries=3, wait=5):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            log(f"  再試行 {i + 1}/{tries}: {e}")
            time.sleep(wait * (i + 1))
    raise last


def clean(s):
    s = pd.Series(s).replace([np.inf, -np.inf], np.nan).dropna()
    idx = pd.to_datetime(s.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    s.index = idx
    return s.sort_index()


def pack(s, years, nd=3):
    s = clean(s)
    if s.empty:
        raise ValueError("空のデータ")
    s = s[s.index >= s.index.max() - pd.DateOffset(years=years)]
    return {
        "d": [d.strftime("%Y-%m-%d") for d in s.index],
        "v": [round(float(x), nd) for x in s.values],
    }


def dev200(s):
    s = clean(s)
    return (s / s.rolling(200).mean() - 1) * 100


def drop_spikes(s, lo=0.5, hi=2.0):
    """1日だけ桁がずれる異常値（ETFの分割の反映ずれなど）を除く。
    周囲5日の中央値の 0.5〜2倍 から外れた日を捨てる（株価指数・ETFでは実際には起きない動き）"""
    s = clean(s)
    ratio = s / s.rolling(5, center=True, min_periods=3).median()
    bad = (ratio < lo) | (ratio > hi)
    if bad.any():
        log("  異常値を除外:", [d.strftime("%Y-%m-%d") for d in s.index[bad]])
    return s[~bad]


# 日付つきの出来事（VIXのMACDのGC/DCなど）。data.json の events に入る
EVENTS = {}


def macd_lines(s, fast=12, slow=26, signal=9):
    s = clean(s)
    line = s.ewm(span=fast, adjust=False).mean() - s.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig


def cross_events(line, sig, years=DAILY_YEARS):
    """MACDがシグナルを上抜け=GC、下抜け=DC の日付を返す"""
    d = clean(line - sig)
    prev = d.shift(1)
    cut = d.index.max() - pd.DateOffset(years=years)
    ev = []
    for t, p, x in zip(d.index, prev.values, d.values):
        if t < cut or np.isnan(p):
            continue
        if p <= 0 < x:
            ev.append({"d": t.strftime("%Y-%m-%d"), "t": "GC"})
        elif p >= 0 > x:
            ev.append({"d": t.strftime("%Y-%m-%d"), "t": "DC"})
    return ev


# ---------------------------------------------------------------- yfinance
def yf_close(tickers, period, threads=True):
    def go():
        df = yf.download(tickers, period=period, interval="1d",
                         auto_adjust=True, progress=False, threads=threads)
        if df is None or df.empty:
            raise ValueError("yfinance: データなし")
        close = df["Close"]
        if isinstance(close, pd.Series):
            close = close.to_frame(tickers[0])
        close.index = pd.to_datetime(close.index).tz_localize(None)
        return close
    return retry(go)


MARKET = {
    "n225": "^N225", "t1306": "1306.T", "spx": "^GSPC", "vix": "^VIX",
    "tnx": "^TNX", "usdjpy": "JPY=X", "hyg": "HYG", "ief": "IEF",
    "wti": "CL=F", "gold": "GC=F", "copper": "HG=F",
}


def put(out, key, fn):
    """1項目ずつ計算。失敗してもほかの項目は続ける。"""
    try:
        out[key] = fn()
        log(f"  OK  {key} ({len(out[key]['d'])}点)")
    except Exception as e:  # noqa: BLE001
        log(f"  NG  {key}: {e}")


def group_market():
    out = {}
    close = yf_close(list(MARKET.values()), f"{DAILY_YEARS + 2}y")
    c = {k: close[v].dropna() for k, v in MARKET.items() if v in close.columns}
    # まとめて取ったとき、一部だけ失敗する（「database is locked」など）ことがあるので、取れなかった分は1本ずつ取り直す
    for k in [k for k in MARKET if k not in c or c[k].empty]:
        log(f"  取得し直し: {MARKET[k]}")
        try:
            c[k] = yf_close([MARKET[k]], f"{DAILY_YEARS + 2}y", threads=False).iloc[:, 0].dropna()
        except Exception as e:  # noqa: BLE001
            log(f"  取り直しも失敗 {MARKET[k]}: {e}")
    for k in ("n225", "t1306", "spx", "hyg", "ief"):  # 株価指数・ETFだけ（VIXや商品は大きく動くので対象外）
        if k in c and not c[k].empty:
            c[k] = drop_spikes(c[k])

    def need(*keys):
        for k in keys:
            if k not in c or c[k].empty:
                raise ValueError(f"{MARKET[k]} が取れていません")

    put(out, "n225", lambda: (need("n225"), pack(c["n225"], DAILY_YEARS, 1))[1])
    put(out, "spx", lambda: (need("spx"), pack(c["spx"], DAILY_YEARS, 1))[1])
    put(out, "n225_dev", lambda: (need("n225"), pack(dev200(c["n225"]), DAILY_YEARS, 2))[1])
    put(out, "t1306_dev", lambda: (need("t1306"), pack(dev200(c["t1306"]), DAILY_YEARS, 2))[1])
    put(out, "spx_dev", lambda: (need("spx"), pack(dev200(c["spx"]), DAILY_YEARS, 2))[1])
    put(out, "vix", lambda: (need("vix"), pack(c["vix"], DAILY_YEARS, 2))[1])
    try:
        need("vix")
        line, sig = macd_lines(c["vix"])
        out["vix_macd"] = pack(line, DAILY_YEARS, 3)
        out["vix_sig"] = pack(sig, DAILY_YEARS, 3)
        EVENTS["vix_cross"] = cross_events(line, sig)
        log(f"  OK  vix_macd（GC/DC {len(EVENTS['vix_cross'])}回）")
    except Exception as e:  # noqa: BLE001
        log(f"  NG  vix_macd: {e}")
    put(out, "tnx", lambda: (need("tnx"), pack(c["tnx"], DAILY_YEARS, 3))[1])
    put(out, "usdjpy", lambda: (need("usdjpy"), pack(c["usdjpy"], DAILY_YEARS, 2))[1])
    put(out, "hyg_ief", lambda: (need("hyg", "ief"), pack(c["hyg"] / c["ief"], DAILY_YEARS, 4))[1])
    # NT倍率は 日経平均 ÷ TOPIX。TOPIXの代わりに 1306（TOPIX連動ETF）を使う概算。
    # 1306は2026年4月に1口→10口の分割があり、調整後の価格は分割後の水準（TOPIXの約1/10）になる。
    # そのため倍率が50を超える（＝10倍になっている）ときは10で割る
    def nt_series():
        need("n225", "t1306")
        r = (c["n225"] / c["t1306"]).dropna()
        if r.tail(60).median() > 50:
            r = r / 10
        return pack(r, DAILY_YEARS, 3)
    put(out, "nt", nt_series)
    put(out, "wti", lambda: (need("wti"), pack(c["wti"], DAILY_YEARS, 2))[1])
    put(out, "gold", lambda: (need("gold"), pack(c["gold"], DAILY_YEARS, 1))[1])
    put(out, "cugold", lambda: (need("copper", "gold"),
                                pack(c["copper"] / c["gold"] * 1000, DAILY_YEARS, 3))[1])
    return out


# ------------------------------------------------------------------- FRED
FRED_KEY = os.environ.get("FRED_API_KEY", "").strip()


def fred(sid):
    """FREDの系列を取る。APIキー（FRED_API_KEY）があればAPI、なければ従来のCSV。
    2025年11月以降、FREDのCSVはクラウドからだと応答しないことが多く、無料のAPIキーが必要"""
    if FRED_KEY:
        def go_api():
            try:
                r = requests.get(
                    "https://api.stlouisfed.org/fred/series/observations",
                    params={"series_id": sid, "api_key": FRED_KEY, "file_type": "json",
                            "observation_start": "2005-01-01"},
                    headers=UA, timeout=60)
                r.raise_for_status()
                obs = r.json()["observations"]
            except Exception as e:  # noqa: BLE001
                # エラー文にキーが入らないようにする（公開リポジトリのログに残るため）
                raise RuntimeError(f"FRED API {sid}: {type(e).__name__} " + str(e).replace(FRED_KEY, "***")) from None
            s = pd.Series(pd.to_numeric([o["value"] for o in obs], errors="coerce"),
                          index=pd.to_datetime([o["date"] for o in obs]))
            return s.dropna()
        return retry(go_api)

    def go_csv():
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                         params={"id": sid}, headers=UA, timeout=25)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        d = pd.to_datetime(df.iloc[:, 0])
        v = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        return pd.Series(v.values, index=d).dropna()
    log("  （FRED_API_KEY が未設定のため、CSVで取得を試みます。タイムアウトする場合はAPIキーを設定してください）")
    return retry(go_csv, tries=2, wait=3)


def group_fred():
    out = {}
    put(out, "t10y2y", lambda: pack(fred("T10Y2Y"), DAILY_YEARS, 3))

    def us_m2():
        s = fred("M2SL")
        return pack((s / s.shift(12) - 1) * 100, MONTHLY_YEARS, 2)
    put(out, "us_m2_yoy", us_m2)
    # WALCL は百万ドル単位。兆ドルに直す
    put(out, "walcl", lambda: pack(fred("WALCL") / 1e6, 10, 3))
    return out


# -------------------------------------------------------------- 日本銀行API
BOJ = "https://www.stat-search.boj.or.jp/api/v1"


def boj_get(path, **params):
    q = {"format": "json", "lang": "jp"}
    q.update(params)
    r = requests.get(f"{BOJ}/{path}", params=q, headers=UA, timeout=60)
    r.raise_for_status()
    js = r.json()
    if js.get("STATUS") != 200:
        raise ValueError(f"日銀API STATUS={js.get('STATUS')} {js.get('MESSAGE')}")
    return js


def boj_series(code, start="200501"):
    js = boj_get("getDataCode", db="MD02", code=code, startDate=start)
    rs = js.get("RESULTSET") or []
    if not rs:
        raise ValueError(f"系列 {code} が空")
    v = rs[0]["VALUES"]
    idx = pd.to_datetime([str(x) for x in v["SURVEY_DATES"]], format="%Y%m")
    vals = [np.nan if x in (None, "") else float(x) for x in v["VALUES"]]
    return pd.Series(vals, index=idx).dropna()


def boj_m2_yoy():
    # 既知のコード候補（前年比 → 実数）。どちらも駄目ならメタデータから探す
    for code in ("MAM1YAM2M2MO", "MAM1NAM2M2MO"):
        try:
            s = boj_series(code)
            yoy = s if abs(s.median()) < 50 else (s / s.shift(12) - 1) * 100
            yoy = yoy.dropna()
            if len(yoy) > 24 and abs(yoy.median()) < 50:
                log(f"  日銀M2: コード {code} を使用")
                return yoy
        except Exception as e:  # noqa: BLE001
            log(f"  日銀M2 {code}: {e}")
    js = boj_get("getMetadata", db="MD02")
    cands = []
    for it in js.get("RESULTSET", []):
        name = str(it.get("NAME_OF_TIME_SERIES", ""))
        if "M2" in name and "CD" not in name and "M3" not in name:
            cands.append((it.get("SERIES_CODE"), name))
    for code, name in cands[:30]:
        log(f"  候補: {code} {name}")
    for code, name in cands:
        if "前年比" in name and "平均残高" in name and "季節" not in name:
            s = boj_series(code)
            if len(s) > 24:
                log(f"  日銀M2: メタデータから {code} を使用")
                return s
    raise ValueError("日本のM2の系列が見つかりません（ログの候補を確認）")


def group_boj():
    out = {}
    put(out, "jp_m2_yoy", lambda: pack(boj_m2_yoy(), MONTHLY_YEARS, 2))
    return out


# ------------------------------------------------------ 騰落（構成銘柄から計算）
def universe_jp():
    cache = os.path.join(ROOT, "data", "jp_universe.txt")
    try:
        def go():
            r = requests.get("https://indexes.nikkei.co.jp/nkave/index/component?idx=jpxnk400",
                             headers=UA, timeout=60)
            r.raise_for_status()
            r.encoding = "utf-8"
            return r.text
        html = retry(go)
        codes = sorted(set(re.findall(r"<td[^>]*>\s*(\d{3}[0-9A-Z])\s*</td>", html)))
        if len(codes) >= 300:
            with open(cache, "w", encoding="utf-8") as f:
                f.write("\n".join(codes))
            log(f"  日本の母集団: {len(codes)}銘柄（JPX日経400）")
            return [c + ".T" for c in codes]
        log(f"  日本の母集団が少なすぎます（{len(codes)}件）。保存済みの一覧を使います")
    except Exception as e:  # noqa: BLE001
        log(f"  日本の母集団の取得に失敗: {e}。保存済みの一覧を使います")
    with open(cache, encoding="utf-8") as f:
        return [c.strip() + ".T" for c in f if c.strip()]


def universe_us():
    cache = os.path.join(ROOT, "data", "us_universe.txt")
    try:
        def go():
            r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                             headers=UA, timeout=60)
            r.raise_for_status()
            return r.text
        html = retry(go)
        tbl = pd.read_html(io.StringIO(html), match="Symbol")[0]
        syms = sorted({str(x).strip().replace(".", "-") for x in tbl["Symbol"]})
        if len(syms) >= 400:
            with open(cache, "w", encoding="utf-8") as f:
                f.write("\n".join(syms))
            log(f"  米国の母集団: {len(syms)}銘柄（S&P500）")
            return syms
    except Exception as e:  # noqa: BLE001
        log(f"  米国の母集団の取得に失敗: {e}。保存済みの一覧を使います")
    with open(cache, encoding="utf-8") as f:
        return [c.strip() for c in f if c.strip()]


def breadth(tickers, batch=100):
    frames = []
    for i in range(0, len(tickers), batch):
        part = tickers[i:i + batch]
        try:
            frames.append(yf_close(part, f"{DAILY_YEARS + 1}y"))
            log(f"  取得 {min(i + batch, len(tickers))}/{len(tickers)}")
        except Exception as e:  # noqa: BLE001
            log(f"  バッチ失敗（{i}〜）: {e}")
        time.sleep(2)
    if not frames:
        raise ValueError("株価が1件も取れませんでした")
    px = pd.concat(frames, axis=1)
    px = px.loc[:, px.notna().sum() > 200]
    ret = px.pct_change(fill_method=None)
    keep = ret.notna().sum(axis=1) >= 0.5 * px.shape[1]
    adv = (ret > 0).sum(axis=1)[keep]
    dec = (ret < 0).sum(axis=1)[keep]
    line = (adv - dec).cumsum()
    ratio = adv.rolling(25).sum() / dec.rolling(25).sum() * 100
    return line, ratio, px.shape[1], len(tickers)


def group_breadth(market):
    out, cover = {}, {}
    for region, uni_fn in (("jp", universe_jp), ("us", universe_us)):
        try:
            tickers = uni_fn()
            line, ratio, n_ok, n_all = breadth(tickers)
            put(out, f"{region}_ad_line", lambda: pack(line, DAILY_YEARS, 0))
            put(out, f"{region}_ad_ratio", lambda: pack(ratio, DAILY_YEARS, 1))
            cover[region] = {"ok": int(n_ok), "total": int(n_all)}
        except Exception as e:  # noqa: BLE001
            log(f"  NG  {region} 騰落: {e}")
    return out, cover


# ---------------------------------------------------------------- 季節性
def season(ticker):
    c = yf_close([ticker], "max").iloc[:, 0].dropna()
    try:
        m = c.resample("ME").last()
    except ValueError:
        m = c.resample("M").last()
    r = m.pct_change().dropna() * 100
    y = dt.date.today().year
    r = r[(r.index.year >= y - 20) & (r.index.year < y)]  # 完結した直近20年
    avg, up = [], []
    for mo in range(1, 13):
        x = r[r.index.month == mo]
        avg.append(round(float(x.mean()), 2) if len(x) else None)
        up.append(round(float((x > 0).mean() * 100), 0) if len(x) else None)
    return {"avg": avg, "up": up, "years": int(r.index.year.nunique())}


def group_season():
    out = {}
    for key, t in (("n225", "^N225"), ("spx", "^GSPC")):
        try:
            out[key] = season(t)
            log(f"  OK  季節性 {key}")
        except Exception as e:  # noqa: BLE001
            log(f"  NG  季節性 {key}: {e}")
    return out


# ------------------------------------------------ 別システムの値（任意）
def group_external():
    out = {}
    for key, fname, nd in (("jp_oversold", "oversold_ratio.csv", 1),
                           ("jp_margin", "margin_ratio.csv", 2)):
        path = os.path.join(ROOT, "data", "external", fname)
        if not os.path.exists(path):
            continue

        def go(path=path, nd=nd):
            df = pd.read_csv(path)
            s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values,
                          index=pd.to_datetime(df.iloc[:, 0]))
            return pack(s, DAILY_YEARS, nd)
        put(out, key, go)
    return out


# ----------------------------------------------------------- 暗号化（パスワード保護）
def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def _derive_key(password: str, salt: bytes, iterations: int) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    return PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt,
                      iterations=iterations).derive(password.encode("utf-8"))


def encrypt_text(text: str, password: str) -> dict:
    """AES-256-GCM で暗号化する。鍵はパスワードから PBKDF2-SHA256 で作る（ブラウザ側の復号と同じ方式）"""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    salt, iv = os.urandom(16), os.urandom(12)
    ct = AESGCM(_derive_key(password, salt, PBKDF2_ITER)).encrypt(iv, text.encode("utf-8"), None)
    return {"v": 1, "iter": PBKDF2_ITER, "salt": _b64(salt), "iv": _b64(iv), "ct": _b64(ct)}


def decrypt_obj(obj: dict, password: str) -> str:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    key = _derive_key(password, base64.b64decode(obj["salt"]), int(obj["iter"]))
    return AESGCM(key).decrypt(base64.b64decode(obj["iv"]), base64.b64decode(obj["ct"]), None).decode("utf-8")


def load_old() -> dict:
    """前回のデータ（取れなかった項目を引き継ぐため）。平文がなければ、暗号化ファイルを復号して読む"""
    try:
        with open(OUT, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        pass
    if PASSWORD and os.path.exists(ENC):
        try:
            with open(ENC, encoding="utf-8") as f:
                return json.loads(decrypt_obj(json.load(f), PASSWORD))
        except Exception as e:  # noqa: BLE001
            log(f"  前回の暗号化データを読めませんでした（パスワードを変えた場合は正常）: {type(e).__name__}")
    return {}


def write_doc(doc: dict):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
    if PASSWORD:
        if len(PASSWORD) < 12:
            log("  ★ DECK_PASSWORD が短いです。暗号化ファイルは公開されるので、12文字以上のパスワードにしてください")
        with open(ENC, "w", encoding="utf-8") as f:
            json.dump(encrypt_text(text, PASSWORD), f, separators=(",", ":"))
        if os.path.exists(OUT):
            os.remove(OUT)  # 平文を残さない
        log("  暗号化して docs/data.enc.json に保存しました（平文の docs/data.json は作りません）")
    else:
        with open(OUT, "w", encoding="utf-8") as f:
            f.write(text)
        if os.path.exists(ENC):
            os.remove(ENC)
        log("  DECK_PASSWORD が未設定のため、平文の docs/data.json に保存しました")


# -------------------------------------------------------------------- main
EXPECTED = ["n225", "spx", "n225_dev", "t1306_dev", "spx_dev", "vix", "vix_macd", "vix_sig", "tnx", "usdjpy",
            "hyg_ief", "nt", "wti", "gold", "cugold", "t10y2y", "us_m2_yoy", "walcl",
            "jp_m2_yoy", "jp_ad_line", "jp_ad_ratio", "us_ad_line", "us_ad_ratio"]
OPTIONAL = ["jp_oversold", "jp_margin"]


def main():
    old = load_old()
    old_series = old.get("series", {})

    series = {}
    log("== 株価・金利・商品（yfinance）")
    try:
        series.update(group_market())
    except Exception as e:  # noqa: BLE001
        log(f"  NG  市場データ全体: {e}")
    log("== FRED")
    series.update(group_fred())
    log("== 日本銀行API")
    try:
        series.update(group_boj())
    except Exception as e:  # noqa: BLE001
        log(f"  NG  日銀: {e}")
    log("== 騰落（構成銘柄から計算）")
    breadth_series, cover = group_breadth(series)
    series.update(breadth_series)
    log("== 季節性")
    seas = group_season()
    log("== 外部ファイル")
    series.update(group_external())

    status = {}
    for k in EXPECTED + OPTIONAL:
        if k in series:
            status[k] = "ok"
        elif k in old_series:
            series[k] = old_series[k]
            status[k] = "stale"
        elif k in EXPECTED:
            status[k] = "missing"
    for k in ("n225", "spx"):
        if k not in seas and k in old.get("season", {}):
            seas[k] = old["season"][k]

    events = dict(old.get("events", {}))
    events.update(EVENTS)

    jst = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    doc = {
        "updated": jst.strftime("%Y-%m-%d %H:%M JST"),
        "status": status,
        "events": events,
        "cover": cover or old.get("cover", {}),
        "season": seas,
        "series": series,
    }
    write_doc(doc)

    ok = sum(1 for v in status.values() if v == "ok")
    bad = [k for k, v in status.items() if v != "ok"]
    log(f"\n完了: 取得OK {ok} / 期待 {len(EXPECTED)}。未取得・古い項目: {bad}")
    if ok < 5:
        sys.exit(1)


if __name__ == "__main__":
    main()
