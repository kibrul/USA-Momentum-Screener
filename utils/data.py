"""
Data layer: ticker universe + price history fetching, all via yfinance (free).
Cached with Streamlit so repeated screener runs don't re-download everything.
"""
import re
import time

import pandas as pd
import requests
import yfinance as yf
import streamlit as st

# Nasdaq's own public symbol-directory files. Free, no API key, updated daily.
# nasdaqlisted.txt  -> stocks listed ON Nasdaq
# otherlisted.txt   -> stocks listed on NYSE, NYSE American, NYSE Arca, Cboe BZX, IEX
#                      (the "Exchange" column tells you which)
# Multiple mirrors are tried in order since nasdaqtrader.com has changed hosts before.
NASDAQ_LISTED_URLS = [
    "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
    "https://ftp.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
    "https://old.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
]
OTHER_LISTED_URLS = [
    "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
    "https://ftp.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
    "https://old.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
]

_REQUEST_HEADERS = {
    # A plain default User-Agent gets blocked by some Nasdaq endpoints.
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}


# GitHub-hosted DAILY copy of the Nasdaq stock-screener export (every NASDAQ / NYSE / NYSE American stock, with
# its last sale price). Used when Nasdaq's own symbol-directory server doesn't hand this host a usable file,
# which is common on cloud hosts such as Streamlit Community Cloud (datacenter IPs get blocked/challenged and
# the server answers with an HTML page instead of the file). raw.githubusercontent.com is reachable from them.
GITHUB_UNIVERSE_BASE = "https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/main"
GITHUB_UNIVERSE_FILES = {
    "nasdaq": [("NASDAQ", f"{GITHUB_UNIVERSE_BASE}/nasdaq/nasdaq_full_tickers.json")],
    "other": [("NYSE", f"{GITHUB_UNIVERSE_BASE}/nyse/nyse_full_tickers.json"),
              ("NYSE American", f"{GITHUB_UNIVERSE_BASE}/amex/amex_full_tickers.json")],
}
SOURCE_NASDAQTRADER = "Nasdaq Trader symbol directory"
SOURCE_GITHUB = "GitHub daily Nasdaq-screener copy"
UNIVERSE_COLUMNS = ["Symbol", "Name", "Exchange", "ETF", "TestIssue", "LastSale", "Source"]


def _parse_pipe_table(text: str, required_cols: list[str]) -> pd.DataFrame:
    """Parses a Nasdaq Trader pipe-delimited file, raising a clear ValueError if the response isn't one."""
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith("File Creation Time")]
    if len(lines) < 2 or "|" not in lines[0]:
        raise ValueError(f"response was not a symbol file (it starts with {text.strip()[:60]!r})")
    header = [h.strip() for h in lines[0].split("|")]
    missing = [c for c in required_cols if c not in header]
    if missing:
        raise ValueError(f"symbol file is missing columns {missing}")
    rows = [r.split("|") for r in lines[1:]]
    rows = [r for r in rows if len(r) == len(header)]  # drop malformed lines
    if not rows:
        raise ValueError("symbol file had no data rows")
    return pd.DataFrame(rows, columns=header)


def _fetch_nasdaqtrader(urls: list[str], required_cols: list[str]):
    """Tries each Nasdaq Trader mirror; returns (DataFrame | None, [reasons each mirror failed])."""
    reasons = []
    for url in urls:
        host = url.split("/")[2]
        try:
            resp = requests.get(url, headers=_REQUEST_HEADERS, timeout=20)
            resp.raise_for_status()
            return _parse_pipe_table(resp.text, required_cols), reasons
        except Exception as e:
            reasons.append(f"{host}: {str(e)[:140]}")
    return None, reasons


def _load_nasdaq_primary():
    df, reasons = _fetch_nasdaqtrader(NASDAQ_LISTED_URLS, ["Symbol", "Security Name", "Test Issue", "ETF"])
    if df is None:
        return None, reasons
    out = pd.DataFrame({
        "Symbol": df["Symbol"].str.strip(), "Name": df["Security Name"], "Exchange": "NASDAQ",
        "ETF": df["ETF"].str.strip(), "TestIssue": df["Test Issue"].str.strip(),
        "LastSale": float("nan"), "Source": SOURCE_NASDAQTRADER,
    })
    return out, reasons


def _load_other_primary():
    df, reasons = _fetch_nasdaqtrader(OTHER_LISTED_URLS, ["ACT Symbol", "Security Name", "Exchange", "ETF", "Test Issue"])
    if df is None:
        return None, reasons
    exch = df["Exchange"].str.strip()
    out = pd.DataFrame({
        "Symbol": df["ACT Symbol"].str.strip(), "Name": df["Security Name"],
        "Exchange": exch.map(OTHER_EXCHANGE_NAMES).fillna(exch),
        "ETF": df["ETF"].str.strip(), "TestIssue": df["Test Issue"].str.strip(),
        "LastSale": float("nan"), "Source": SOURCE_NASDAQTRADER,
    })
    return out, reasons


def _load_github(group: str):
    """GitHub fallback for "nasdaq" or "other" (NYSE + NYSE American). Returns (DataFrame | None, [reasons])."""
    frames, reasons = [], []
    for exchange, url in GITHUB_UNIVERSE_FILES[group]:
        try:
            resp = requests.get(url, headers=_REQUEST_HEADERS, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, list) or not data or "symbol" not in data[0]:
                raise ValueError("unexpected JSON layout")
            raw = pd.DataFrame(data)
            lastsale = raw["lastsale"] if "lastsale" in raw else pd.Series(float("nan"), index=raw.index)
            frames.append(pd.DataFrame({
                # Nasdaq's screener writes class shares as BRK/B; the rest of this app expects BRK.B
                "Symbol": raw["symbol"].astype(str).str.strip().str.replace("/", ".", regex=False),
                "Name": raw["name"] if "name" in raw else "",
                "Exchange": exchange, "ETF": "N", "TestIssue": "N",   # the stock screener excludes ETFs and test issues
                "LastSale": pd.to_numeric(lastsale.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce"),
                "Source": SOURCE_GITHUB,
            }))
        except Exception as e:
            reasons.append(f"{exchange} file on GitHub: {str(e)[:140]}")
    if not frames:
        return None, reasons
    return pd.concat(frames, ignore_index=True), reasons

OTHER_EXCHANGE_NAMES = {
    "A": "NYSE American",
    "N": "NYSE",
    "P": "NYSE Arca",
    "Z": "Cboe BZX",
    "V": "IEX",
}

# Security-name words that indicate a non-common-equity instrument. Matched as WHOLE WORDS (\b...\b): the old
# plain-substring match wrongly dropped real stocks ("Netflix" contains "etf", "United" contains "unit", ...).
# Plain "depositary shares" (ADRs like BABA, TSM) are NOT excluded; only *preferred* depositary shares are,
# via "preferred"/"pfd".
_NON_EQUITY_PATTERN = (
    r"\b(?:warrants?|rights?|units?|preferred|pfd|notes?|debentures?|bonds?|etf|etn|"
    r"exchange traded|index fund|funds?|trust preferred|convertible|subordinated)\b"
)


@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def _load_listed_universe(include_nasdaq: bool, include_nyse_other: bool):
    """
    Returns (DataFrame, notes). Each exchange group tries the Nasdaq Trader files first (they carry the reliable
    ETF / test-issue flags) and falls back to the GitHub daily copy. RAISES if nothing could be loaded, because
    Streamlit never caches an exception, so a failed download is retried on the next run instead of being
    remembered for 24 hours.
    """
    groups = []
    if include_nasdaq:
        groups.append(("NASDAQ", _load_nasdaq_primary, "nasdaq"))
    if include_nyse_other:
        groups.append(("NYSE/other", _load_other_primary, "other"))

    frames, notes = [], []
    for label, primary, github_key in groups:
        df, reasons = primary()
        if df is not None:
            frames.append(df)
            continue
        notes.append(f"{label}: Nasdaq Trader file not usable from this host ({'; '.join(reasons)}).")
        df, reasons = _load_github(github_key)
        if df is not None:
            frames.append(df)
            notes.append(f"{label}: using the GitHub-hosted daily copy of the Nasdaq stock screener instead.")
        else:
            notes.append(f"{label}: the GitHub copy failed too ({'; '.join(reasons)}).")

    if not frames:
        raise RuntimeError(" ".join(notes) if notes else "no exchange selected")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["Symbol"])
    combined = combined[combined["Symbol"].str.len() > 0]
    combined = combined.drop_duplicates(subset="Symbol")
    return combined.reset_index(drop=True), notes


def fetch_full_listed_universe(include_nasdaq: bool = True, include_nyse_other: bool = True) -> pd.DataFrame:
    """
    Every listed NASDAQ / NYSE symbol as a DataFrame with columns
    Symbol, Name, Exchange, ETF (Y/N), TestIssue (Y/N), LastSale (float, NaN if the source has no price), Source.
    Shows which source was used (and why a fallback was needed) in the app. Returns an empty frame on total failure.
    """
    try:
        df, notes = _load_listed_universe(include_nasdaq, include_nyse_other)
    except Exception as e:
        st.error(f"Could not load the NASDAQ/NYSE symbol list from any source. {e}")
        return pd.DataFrame(columns=UNIVERSE_COLUMNS)
    if notes:
        st.info("Symbol list: " + " ".join(notes))
    return df


def prices_from_listing(universe: pd.DataFrame) -> pd.Series:
    """
    Last sale prices carried by the symbol list itself (the GitHub copy has them), indexed by YF_Symbol.
    Lets the price filter run with no extra downloads. Empty Series when the list has no prices.
    """
    if "LastSale" not in universe.columns or "YF_Symbol" not in universe.columns:
        return pd.Series(dtype=float)
    s = universe.set_index("YF_Symbol")["LastSale"].dropna()
    return s[~s.index.duplicated()]


def filter_equities_only(universe: pd.DataFrame) -> pd.DataFrame:
    """
    Filters a raw listing down to plain common/ordinary equity shares:
    drops ETFs, ETNs, test issues, warrants, rights, units, preferreds,
    trusts/funds, and notes/bonds, based on the ETF flag and security name.
    """
    df = universe.copy()
    df = df[df["ETF"].str.upper() != "Y"]
    df = df[df["TestIssue"].str.upper() != "Y"]

    df = df[~df["Name"].fillna("").str.contains(_NON_EQUITY_PATTERN, case=False, regex=True)]

    # Keep only reasonably "normal" ticker symbols (letters, digits, . - ^)
    df = df[df["Symbol"].str.match(r"^[A-Za-z0-9.\-^]+$")]

    # yfinance wants '-' instead of '.' for share classes (e.g. BRK.B -> BRK-B)
    df["YF_Symbol"] = df["Symbol"].str.replace(".", "-", regex=False)

    return df.reset_index(drop=True)


def fetch_last_close_prices(tickers: list[str], chunk_size: int = 200, pause_sec: float = 1.0,
                             progress_callback=None) -> dict[str, float]:
    """
    Cheap first pass: pulls only the last 5 days of daily bars per ticker
    (fast) to get a current-ish last close, so we can apply the price filter
    BEFORE downloading full history for the whole universe.
    progress_callback(fraction_done) is called after each chunk if provided.
    """
    last_prices: dict[str, float] = {}
    chunks = [tickers[i:i + chunk_size] for i in range(0, len(tickers), chunk_size)]

    for i, chunk in enumerate(chunks):
        try:
            data = yf.download(
                chunk, period="5d", interval="1d", group_by="ticker",
                auto_adjust=True, threads=False, progress=False,
            )
        except Exception:
            data = None

        if data is not None and not data.empty:
            if len(chunk) == 1:
                t = chunk[0]
                try:
                    last_prices[t] = float(data["Close"].dropna().iloc[-1])
                except Exception:
                    pass
            else:
                for t in chunk:
                    try:
                        close = data[t]["Close"].dropna()
                        if not close.empty:
                            last_prices[t] = float(close.iloc[-1])
                    except (KeyError, TypeError, IndexError):
                        continue

        if progress_callback:
            progress_callback((i + 1) / len(chunks))
        time.sleep(pause_sec)

    return last_prices

# Small static fallback universe in case the Wikipedia scrape fails (offline, rate-limited, etc.)
FALLBACK_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD", "NFLX",
    "CRM", "ADBE", "COST", "PEP", "LIN", "TMO", "ABBV", "MRK", "JPM", "V",
    "MA", "UNH", "HD", "WMT", "PG", "XOM", "CVX", "CAT", "DE", "LMT",
]


@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def get_sp500_tickers() -> list[str]:
    """Scrape current S&P 500 constituents from Wikipedia. Falls back to a static list on failure."""
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        tickers = tables[0]["Symbol"].tolist()
        # yfinance uses '-' instead of '.' for share classes (e.g. BRK.B -> BRK-B)
        return [t.replace(".", "-") for t in tickers]
    except Exception:
        return FALLBACK_UNIVERSE


def fetch_price_history(tickers: tuple[str, ...], period: str = "6mo", interval: str = "1d",
                         chunk_size: int = 150, pause_sec: float = 1.0,
                         progress_callback=None) -> dict[str, pd.DataFrame]:
    """
    Batch-download OHLCV history for a list of tickers, chunked to avoid
    Yahoo rate limits on large universes (hundreds to thousands of tickers).
    Returns a dict of {ticker: DataFrame} with columns Open, High, Low, Close, Volume.
    Tickers with no/insufficient data are dropped.
    """
    tickers = list(tickers)
    result: dict[str, pd.DataFrame] = {}
    chunks = [tickers[i:i + chunk_size] for i in range(0, len(tickers), chunk_size)]

    for i, chunk in enumerate(chunks):
        try:
            data = yf.download(
                chunk, period=period, interval=interval, group_by="ticker",
                auto_adjust=True, threads=False, progress=False,
            )
        except Exception:
            data = None

        if data is not None and not data.empty:
            if len(chunk) == 1:
                t = chunk[0]
                df = data.dropna()
                if len(df) >= 30:
                    result[t] = df
            else:
                for t in chunk:
                    try:
                        df = data[t].dropna()
                        if len(df) >= 30:  # need enough history for MAs / breadth windows
                            result[t] = df
                    except (KeyError, TypeError):
                        continue

        if progress_callback:
            progress_callback((i + 1) / len(chunks))
        time.sleep(pause_sec)

    return result


@st.cache_data(ttl=60 * 30, show_spinner=False)
def fetch_benchmark(ticker: str = "SPY", period: str = "6mo") -> pd.DataFrame:
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    return df.dropna()
