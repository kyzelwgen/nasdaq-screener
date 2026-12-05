"""Nasdaq 50 + yapay zeka screener: veriyi çeker, metrikleri hesaplar, sayfayı üretir.

Kullanım:  python screener/update.py            (veriyi çek + docs/ altına yaz)
           python screener/update.py --offline  (yalnızca docs/data.json'dan sayfayı yeniden üret)

Kaynaklar: api.nasdaq.com (liste ve piyasa değeri), Yahoo Finance / yfinance
(5 yıllık günlük düzeltilmiş fiyat, ^IRX, QQQ, opsiyon zinciri, yıllık finansallar).
Bir hissenin verisi çekilemezse docs/data.json'daki önceki satır kullanılır.
"""
import datetime as dt
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOCS = os.path.join(ROOT, "docs")
sys.path.insert(0, HERE)
import universe as UV  # noqa: E402

PERM_REPS = 5000
IS_FRAC = 0.70
TARGET_DTE = 42
AY = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
AY_UZUN = ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"]


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def tdate(d, long=False):
    return f"{(AY_UZUN if long else AY)[d.month - 1]} {d.day}, {d.year}"


def fnum(x):
    """NaN/inf -> None, numpy -> float."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(x) or math.isinf(x)) else x


# ---------------------------------------------------------------- Nasdaq listesi
def nasdaq_top50():
    import requests
    url = "https://api.nasdaq.com/api/screener/stocks"
    hdr = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
           "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9",
           "Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/"}
    r = requests.get(url, params={"tableonly": "true", "exchange": "NASDAQ", "download": "true"},
                     headers=hdr, timeout=40)
    r.raise_for_status()
    rows = r.json()["data"]["rows"]
    out = []
    for x in rows:
        s = (x.get("symbol") or "").strip()
        try:
            mc = float(str(x.get("marketCap") or "0").replace(",", ""))
        except ValueError:
            continue
        if not s or "^" in s or "/" in s or s in UV.N50_EXCLUDE or mc <= 0:
            continue
        out.append(dict(t=s, mcap=mc / 1e9, name=x.get("name", s), sector=x.get("sector", "")))
    out.sort(key=lambda d: -d["mcap"])
    if len(out) < 50:
        raise RuntimeError(f"Nasdaq listesi kısa: {len(out)}")
    return out[:50]


def clean_name(n):
    for cut in [" Common Stock", " Class A", " Class B", " Class C", " Ordinary Shares",
                " American Depositary", " Inc.", ", Inc", " Corporation", " Holdings"]:
        i = n.find(cut)
        if i > 0:
            n = n[:i]
    return n.strip(" ,")


# ---------------------------------------------------------------- fiyat metrikleri
def sharpe(x):
    if len(x) < 2 or x.std(ddof=1) == 0:
        return None
    return float(x.mean() / x.std(ddof=1) * math.sqrt(252))


def perm_p(x, reps=PERM_REPS, seed=7):
    """Tek yönlü sign-flip permütasyon testi: H0 ortalama fazla getiri = 0."""
    x = np.asarray(x, float)
    if len(x) < 5:
        return None
    rng = np.random.default_rng(seed)
    obs = x.mean()
    cnt = 0
    for i in range(0, reps, 1000):
        k = min(1000, reps - i)
        s = rng.choice((-1.0, 1.0), size=(k, len(x)))
        cnt += int(((s * x).mean(axis=1) >= obs).sum())
    return (cnt + 1) / (reps + 1)


def price_metrics(px, rf, qqq, year):
    px = px.dropna()
    px = px[px > 0]
    n_px = len(px)
    if n_px < 6:
        return None
    r = px.pct_change().dropna()
    ex = (r - rf.reindex(r.index).ffill().fillna(0)).dropna()
    n = len(ex)
    cut_i = int(n * IS_FRAC)
    ins, oos = ex.iloc[:cut_i], ex.iloc[cut_i:]
    last = float(px.iloc[-1])
    dd = (px / px.cummax() - 1).min()
    prev_year = px[px.index.year < year]
    ytd = last / float(prev_year.iloc[-1]) - 1 if len(prev_year) else last / float(px.iloc[0]) - 1
    w = px.iloc[-252:]
    q = qqq.pct_change().reindex(r.index).dropna()
    rr = r.reindex(q.index)
    beta = float(np.cov(rr, q)[0, 1] / q.var()) if len(q) > 20 else None
    spark = [round(float(v), 1) for v in px.iloc[::-63][::-1]]
    if spark and spark[-1] != round(last, 1):
        spark.append(round(last, 1))
    return dict(
        start=px.index[0].strftime("%Y-%m-%d"), n=n_px,
        cut=ex.index[cut_i].strftime("%Y-%m-%d") if n > 1 else None,
        s=sharpe(ex), sIS=sharpe(ins), sOOS=sharpe(oos), p=perm_p(ex), pO=perm_p(oos),
        mdd=fnum(dd), r1=(last / float(px.iloc[-253]) - 1) if n_px > 252 else None, ytd=fnum(ytd),
        cagr=fnum((last / float(px.iloc[0])) ** (252 / max(n, 1)) - 1) if n >= 60 else None,
        vol=fnum(r.std() * math.sqrt(252)), rv=fnum(r.iloc[-21:].std() * math.sqrt(252)),
        beta=fnum(beta), hi=fnum(w.max()), lo=fnum(w.min()), spark=spark, last=last,
    )


# ---------------------------------------------------------------- opsiyon IV
def atm_iv(tk, spot, today):
    exps = tk.options
    if not exps:
        return None, None
    cands = []
    for e in exps:
        d = (dt.date.fromisoformat(e) - today).days
        if d >= 14:
            cands.append((abs(d - TARGET_DTE) + (0 if 25 <= d <= 60 else 100), e))
    if not cands:
        return None, None
    exp = min(cands)[1]
    ch = tk.option_chain(exp)
    vals = []
    for df in (ch.calls, ch.puts):
        df = df[(df["impliedVolatility"] > 0.03) & (df["impliedVolatility"] < 4)].copy()
        if "bid" in df and (df["bid"] > 0).sum() >= 2:
            df = df[df["bid"] > 0]
        if df.empty:
            continue
        df["dist"] = (df["strike"] - spot).abs()
        vals += list(df.nsmallest(2, "dist")["impliedVolatility"])
    if not vals:
        return None, exp
    return float(np.mean(vals)), exp


# ---------------------------------------------------------------- finansallar
def _row(df, names, col):
    for nm in names:
        if nm in df.index:
            v = fnum(df.loc[nm].iloc[col]) if df.shape[1] > col else None
            if v is not None:
                return v / 1e6
    return None


_FX = {}


def fx_to_usd(cur):
    """Conversion rate for statements reported in a non-USD currency (e.g. TSM: TWD, SKHY: KRW)."""
    import yfinance as yf
    if not cur or cur == "USD":
        return 1.0
    if cur not in _FX:
        rate = None
        try:
            rate = fnum(yf.Ticker(f"{cur}USD=X").fast_info.get("lastPrice"))
        except Exception as e:
            log(f"  FX {cur} hata: {e}")
        _FX[cur] = rate
    return _FX[cur]


MONEY_KEYS = ["rev", "ni", "niP", "ocf", "capex", "fcf", "cash", "debt", "nd", "eq", "assets"]


def financials(tk):
    F = _financials(tk)
    if F is None:
        return None
    try:
        cur = (tk.info or {}).get("financialCurrency") or "USD"
    except Exception:
        cur = "USD"
    rate = fx_to_usd(cur)
    if rate is None:
        log(f"  FX oranı yok ({cur}); finansallar atlandı")
        return None
    if rate != 1.0:
        for k in MONEY_KEYS:
            if F.get(k) is not None:
                F[k] *= rate
        F["cur"] = cur
    return F


def _financials(tk):
    inc, cf, bs = tk.income_stmt, tk.cashflow, tk.balance_sheet
    if inc is None or inc.empty or "Total Revenue" not in inc.index:
        return None
    inc = inc.loc[:, inc.loc["Total Revenue"].notna()]
    if inc.shape[1] == 0:
        return None
    fy = inc.columns[0]
    g = lambda df, n, c=0: _row(df, n, c) if df is not None and not df.empty else None
    rev = g(inc, ["Total Revenue"])
    revP = g(inc, ["Total Revenue"], 1)
    gp = g(inc, ["Gross Profit"])
    op = g(inc, ["Operating Income", "EBIT"])
    ni = g(inc, ["Net Income", "Net Income Common Stockholders"])
    niP = g(inc, ["Net Income", "Net Income Common Stockholders"], 1)
    intr = g(inc, ["Interest Expense", "Interest Expense Non Operating"])
    ocf = g(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    capex = g(cf, ["Capital Expenditure"])
    cash = g(bs, ["Cash And Cash Equivalents", "Cash Financial"])
    sti = g(bs, ["Other Short Term Investments"])
    std = g(bs, ["Current Debt"])
    ltd = g(bs, ["Long Term Debt"])
    eq = g(bs, ["Stockholders Equity", "Common Stock Equity"])
    assets = g(bs, ["Total Assets"])
    if not rev:
        return None
    fcf = (ocf + (capex or 0)) if ocf is not None else None
    c = (cash or 0) + (sti or 0)
    d = (std or 0) + (ltd or 0)
    nd = d - c
    div = lambda a, b: (a / b) if (a is not None and b not in (None, 0)) else None
    return dict(
        fy=f"{fy.month}/{fy.day}/{fy.year}", rev=rev, revG=(rev / revP - 1) if revP else None,
        gm=div(gp, rev), om=div(op, rev), nm=div(ni, rev), ni=ni, niP=niP, ocf=ocf, capex=capex,
        fcf=fcf, fcfm=div(fcf, rev), cash=c, debt=d, nd=nd, eq=eq,
        de=(d / eq if eq and eq > 0 else None), roe=(ni / eq if eq and eq > 0 and ni is not None else None),
        cov=(op / abs(intr) if intr and op is not None else None),
        ndocf=(nd / ocf if ocf and ocf > 0 else None), assets=assets,
    )


# ---------------------------------------------------------------- Türkçe özet
def tr(x, d=1):
    return f"{x:,.{d}f}"


def B(m):
    sg = "−" if m < 0 else ""
    m = abs(m)
    return sg + (("$" + tr(m / 1000, 1) + "B") if m >= 1000 else ("$" + tr(m, 0) + "M"))


def P(x, sign=False):
    return ("+" if sign and x > 0 else ("−" if x < 0 else "")) + tr(abs(x) * 100, 1) + "%"


FIN_KEYS = ["fy", "rev", "revG", "gm", "om", "nm", "ni", "fcf", "fcfm", "cash", "debt", "nd", "de",
            "roe", "cov", "ocf", "ndocf", "eq"]


def make_row(t, name, sec, mcap, price, iv, ivexp, p, F, year):
    r = dict(t=t, name=name, sec=sec, mcap=mcap, price=price, iv=iv, ivexp=ivexp, **p)
    r.pop("last", None)
    r["ivrv"] = (iv / p["rv"]) if (iv and p.get("rv")) else None
    tags, S = [], []
    if F:
        r.update(F)
        fy = F["fy"].split("/")[-1]
        s = f"FY{fy} revenue {B(F['rev'])}" + (f" ({P(F['revG'], True)} YoY). " if F["revG"] is not None else ". ")
        if F["ni"] is not None and F["om"] is not None:
            s += (f"Operating margin {P(F['om'])}, net margin {P(F['nm'])}." if F["ni"] > 0
                  else f"Operating margin {P(F['om'])}; net loss {B(-F['ni'])}.")
        S.append(s.strip())
        if F["fcf"] is not None:
            s = (f"Free cash flow {B(F['fcf'])} ({P(F['fcfm'])} of revenue)" if F["fcf"] > 0
                 else f"Free cash flow negative ({B(F['fcf'])})")
        else:
            s = "No cash flow data"
        if F["eq"] is not None and F["eq"] < 0:
            why = "accumulated losses" if (F["ni"] is not None and F["ni"] < 0) else "past buybacks"
            s += f"; negative equity ({B(F['eq'])}, {why}), total debt {B(F['debt'])}."
            tags.append("Negative equity")
        elif F["nd"] < 0:
            s += f"; {B(-F['nd'])} net cash on the balance sheet" + (f", debt/equity {tr(F['de'], 2)}." if F["de"] is not None else ".")
            tags.append("Net cash")
        else:
            s += f"; net debt {B(F['nd'])}" + (f", about {tr(F['ndocf'], 1)} years of operating cash flow" if F["ndocf"] is not None else "") \
                 + (f", debt/equity {tr(F['de'], 2)}." if F["de"] is not None else ".")
        if F["ndocf"] and F["ndocf"] > 3:
            tags.append("High leverage")
        if F["ni"] is not None and F["ni"] < 0:
            tags.append("Loss-making")
        S.append(s)
    else:
        for k in FIN_KEYS:
            r[k] = None
        S.append("No annual financial statements found (may be recently listed; first 10-K/20-F pending).")
    if p["n"] < 252:
        S.append(f"Only {p['n']} trading days of price history (since {p['start']}); Sharpe, OOS and permutation results are not reliable.")
        tags.append("Short history")
        if p["n"] < 60:
            for k in ["s", "sIS", "sOOS", "p", "pO", "r1", "cagr", "beta"]:
                r[k] = None
        r["short"] = True
    else:
        d = p["sOOS"] - p["sIS"]
        trend = "improved from" if d > 0.25 else ("fell from" if d < -0.25 else "similar to")
        S.append(f"Sharpe {tr(p['s'], 2)} (permutation p={tr(p['p'], 3)}{', significant at 5%' if p['p'] < 0.05 else ''}); "
                 f"OOS Sharpe {tr(p['sOOS'], 2)}, {trend} {tr(p['sIS'], 2)} in-sample. Max drawdown {P(p['mdd'])}.")
        if p["p"] < 0.05:
            tags.append("p<0.05")
        if d < -0.5:
            tags.append("OOS decay")
        r["short"] = False
    if p.get("ytd") is not None:
        S.append(("Year-to-date" if p["start"] < f"{year}-01-01" else "Since IPO") + f" return {P(p['ytd'], True)}.")
    if iv:
        e = dt.date.fromisoformat(ivexp) if ivexp else None
        ivs = (f"{tdate(e)} ATM options" if e else "Near-term ATM options") + f" price {tr(iv * 100, 1)}% annualized volatility; realized over the last 21 days: {tr(p['rv'] * 100, 1)}%"
        q = r["ivrv"]
        ivs += (", so the market expects things to calm down." if q and q < 0.7 else
                (", so options price more movement than recent weeks." if q and q > 1.3 else "."))
        S.append(ivs)
        if iv >= 0.65:
            tags.append("High IV")
    r["sum"] = " ".join(S)
    r["tags"] = tags
    return r


def meta(rows):
    full = [r for r in rows if not r["short"] and r.get("p") is not None]
    med = lambda v: sorted(v)[len(v) // 2] if v else None
    return dict(
        n_full=len(full), n_sig=sum(r["p"] < 0.05 for r in full),
        n_bonf=sum(r["p"] < 0.05 / len(full) for r in full) if full else 0,
        minp=min((r["p"] for r in full), default=None),
        n_decay=sum(r["sOOS"] < r["sIS"] for r in full), med_s=med([r["s"] for r in full]),
        med_iv=med([r["iv"] for r in rows if r.get("iv")]),
        n_netcash=sum(1 for r in rows if r.get("nd") is not None and r["nd"] < 0),
        n_fin=sum(1 for r in rows if r.get("nd") is not None),
    )


# ---------------------------------------------------------------- ana akış
def fetch_universe(members, prev_rows, prices, rf, qqq, today, year):
    """members: [(t, name, sec, mcap_or_None)]"""
    import yfinance as yf
    prev = {r["t"]: r for r in prev_rows}
    rows, failed = [], []
    for t, name, sec, mcap in members:
        try:
            px = prices.get(t)
            if px is None or px.dropna().empty:
                raise RuntimeError("fiyat yok")
            p = price_metrics(px, rf, qqq, year)
            if p is None:
                raise RuntimeError("fiyat geçmişi çok kısa")
            tk = yf.Ticker(t)
            if mcap is None:
                try:
                    mcap = fnum(tk.fast_info.get("marketCap"))
                    mcap = mcap / 1e9 if mcap else None
                except Exception:
                    mcap = None
                if mcap is None and t in prev:
                    mcap = prev[t]["mcap"]
            iv, ivexp = None, None
            for k in range(2):
                try:
                    iv, ivexp = atm_iv(tk, p["last"], today)
                    break
                except Exception as e:
                    log(f"  {t} IV hata: {e}")
                    time.sleep(2)
            if iv is None and t in prev and prev[t].get("iv"):
                iv, ivexp = prev[t]["iv"], prev[t].get("ivexp")
            F = None
            try:
                F = financials(tk)
            except Exception as e:
                log(f"  {t} finansal hata: {e}")
            if F is None and t in prev and prev[t].get("fy"):
                F = {k: prev[t].get(k) for k in FIN_KEYS + ["niP", "capex", "assets"]}
            rows.append(make_row(t, name, sec, mcap or 0, p["last"], iv, ivexp, p, F, year))
            log(f"  {t}: ok  s={p['s'] and round(p['s'], 2)} iv={iv and round(iv, 3)} fy={F and F['fy']} cur={F and F.get('cur', 'USD')} rev={F and round(F['rev'] or 0)}")
        except Exception as e:
            failed.append(t)
            log(f"  {t}: HATA {e}")
            if os.environ.get("DEBUG"):
                traceback.print_exc()
            if t in prev:
                r = dict(prev[t])
                r["name"], r["sec"] = name, sec
                if mcap:
                    r["mcap"] = mcap
                rows.append(r)
        time.sleep(0.3)
    rows.sort(key=lambda r: -(r["mcap"] or 0))
    return rows, failed


def download_prices(tickers):
    import yfinance as yf
    out = {}
    tickers = list(dict.fromkeys(tickers))
    for i in range(0, len(tickers), 25):
        chunk = tickers[i:i + 25]
        for attempt in range(3):
            try:
                df = yf.download(chunk, period="5y", interval="1d", auto_adjust=True, progress=False,
                                 group_by="ticker", threads=True)
                break
            except Exception as e:
                log(f"download hata ({attempt}): {e}")
                time.sleep(5)
        else:
            continue
        for t in chunk:
            try:
                s = df[t]["Close"] if isinstance(df.columns, pd.MultiIndex) else df["Close"]
                s = s.dropna()
                if len(s):
                    s.index = pd.to_datetime(s.index).tz_localize(None)
                    out[t] = s
            except KeyError:
                pass
    # tek tek yeniden dene
    for t in tickers:
        if t not in out:
            try:
                s = yf.Ticker(t).history(period="5y", auto_adjust=True)["Close"].dropna()
                if len(s):
                    s.index = pd.to_datetime(s.index).tz_localize(None)
                    out[t] = s
            except Exception as e:
                log(f"  {t} history hata: {e}")
    return out


def load_prev():
    p = os.path.join(DOCS, "data.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"rows": {"n50": [], "ai": []}, "meta": {}, "asof": None}


def render(data):
    asof = dt.date.fromisoformat(data["asof"])
    info = data["info"]
    tpl = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
    J = lambda x: json.dumps(x, ensure_ascii=False, separators=(",", ":"))
    rep = {
        "__DATA__": J(data["rows"]), "__META__": J(data["meta"]),
        "__ASOF_LONG__": tdate(asof, True), "__ASOF__": tdate(asof),
        "__FULL_RANGE__": info["full_range"], "__IS_RANGE__": info["is_range"],
        "__OOS_RANGE__": info["oos_range"], "__CUT__": info["cut"],
        "__IS_Y__": info["is_y"], "__OOS_Y__": info["oos_y"],
    }
    for k, v in rep.items():
        tpl = tpl.replace(k, v)
    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
        f.write(tpl)


def main():
    if "--offline" in sys.argv:
        render(load_prev())
        log("docs/index.html yeniden üretildi (offline).")
        return
    prev = load_prev()
    today = dt.datetime.now(dt.timezone.utc).date()

    # 1) Nasdaq 50 listesi
    try:
        top = nasdaq_top50()
        log(f"Nasdaq listesi alındı: {[x['t'] for x in top[:10]]} ...")
        n50 = [(x["t"], UV.N50_NAMES.get(x["t"]) or clean_name(x["name"]),
                UV.N50_SECTOR.get(x["t"]) or (x["sector"] or "Other"),
                x["mcap"]) for x in top]  # mcap: milyar $
        list_src = "nasdaq"
    except Exception as e:
        log(f"Nasdaq listesi alınamadı ({e}); son bilinen liste kullanılıyor.")
        tick = [r["t"] for r in prev["rows"]["n50"]] or UV.N50_FALLBACK
        n50 = [(t, UV.N50_NAMES.get(t, t), UV.N50_SECTOR.get(t, "Other"), None) for t in tick]
        list_src = "fallback"
    ai = [(t, UV.AI_NAMES[t], UV.AI_CAT[t], None) for t in UV.AI_NAMES]

    # 2) Fiyatlar
    allt = [m[0] for m in n50] + [m[0] for m in ai]
    prices = download_prices(allt + ["^IRX", "QQQ"])
    log(f"Fiyat alınan: {len(prices)} / {len(set(allt)) + 2}")
    if "QQQ" not in prices or len(prices) < 0.5 * len(set(allt)):
        raise SystemExit("Fiyat verisinin çoğu alınamadı; sayfa güncellenmedi.")
    irx = prices.get("^IRX")
    rf = (irx / 100 / 252) if irx is not None else pd.Series(dtype=float)
    qqq = prices["QQQ"]
    last_day = max(s.index[-1] for t, s in prices.items() if t in allt).date()
    year = last_day.year

    # 3) Metrikler
    log("Nasdaq 50:")
    R1, f1 = fetch_universe(n50, prev["rows"].get("n50", []), prices, rf, qqq, today, year)
    log("Yapay zeka:")
    R2, f2 = fetch_universe(ai, prev["rows"].get("ai", []), prices, rf, qqq, today, year)

    # tarih aralıkları (referans: QQQ)
    q = qqq.iloc[-1260:] if len(qqq) > 1260 else qqq
    ci = int((len(q) - 1) * IS_FRAC)
    s0, c0, e0 = q.index[0].date(), q.index[ci].date(), last_day
    my = lambda d: f"{AY[d.month - 1]} {d.year}"
    info = dict(full_range=f"{tdate(s0)} – {tdate(e0)}", is_range=f"{my(s0)} – {my(c0)}",
                oos_range=f"{my(c0)} – {my(e0)}", cut=tdate(c0),
                is_y=f"{s0.year}–{c0.year}", oos_y=f"{c0.year}–{e0.year}",
                list_source=list_src, failed=f1 + f2,
                generated=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
    data = dict(asof=last_day.isoformat(), info=info, rows={"n50": R1, "ai": R2},
                meta={"n50": meta(R1), "ai": meta(R2)})
    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(DOCS, "data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"), default=fnum)
    render(data)
    log(f"Tamam. Tarih {last_day}, liste kaynağı {list_src}, hatalı: {f1 + f2}")
    log(json.dumps(data["meta"], ensure_ascii=False))


if __name__ == "__main__":
    main()
