#!/usr/bin/env python3
"""Universe providers and factor-based scoring for ticker selection."""

from __future__ import annotations

import json
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

import numpy as np
import pandas as pd
import yfinance as yf


# ---------------------------------------------------------------------------
# Universe Providers (Online Sources)
# ---------------------------------------------------------------------------

class UniverseProvider(ABC):
    """Abstract base class for universe providers."""
    
    # Cache for ticker -> name mapping
    _ticker_names: Dict[str, str] = {}
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for this universe."""
        pass
    
    @abstractmethod
    def fetch_tickers(self) -> List[str]:
        """Fetch list of tickers from the data source."""
        pass
    
    def get_ticker_names(self) -> Dict[str, str]:
        """Return ticker -> name mapping if available."""
        return self._ticker_names.copy()


class WikipediaIndexProvider(UniverseProvider):
    """Fetch index constituents from Wikipedia tables."""
    
    INDICES = {
        "sp500": {
            "url": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            "table_id": 0,
            "ticker_col": "Symbol",
            "name": "S&P 500",
        },
        "sp100": {
            "url": "https://en.wikipedia.org/wiki/S%26P_100",
            "table_id": 2,
            "ticker_col": "Symbol",
            "name": "S&P 100",
        },
        "nasdaq100": {
            "url": "https://en.wikipedia.org/wiki/Nasdaq-100",
            "table_id": 4,
            "ticker_col": "Ticker",
            "name": "NASDAQ 100",
        },
        "dowjones": {
            "url": "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average",
            "table_id": 1,
            "ticker_col": "Symbol",
            "name": "Dow Jones Industrial Average",
        },
        "tsx60": {
            "url": "https://en.wikipedia.org/wiki/S%26P/TSX_60",
            "table_id": 1,
            "ticker_col": "Symbol",
            "name": "S&P/TSX 60",
        },
    }
    
    def __init__(self, index_key: str):
        if index_key not in self.INDICES:
            raise ValueError(
                f"Unknown index '{index_key}'. "
                f"Available: {', '.join(self.INDICES.keys())}"
            )
        self.index_key = index_key
        self.config = self.INDICES[index_key]
    
    @property
    def name(self) -> str:
        return self.config["name"]
    
    def fetch_tickers(self) -> List[str]:
        """Scrape index constituents from Wikipedia."""
        try:
            tables = pd.read_html(self.config["url"])
        except Exception as exc:
            raise RuntimeError(
                f"Failed to fetch {self.name} from Wikipedia: {exc}"
            ) from exc
        
        table_id = self.config["table_id"]
        if table_id >= len(tables):
            raise RuntimeError(
                f"Expected table {table_id} not found on Wikipedia page for {self.name}"
            )
        
        df = tables[table_id]
        ticker_col = self.config["ticker_col"]
        
        # Try to find the ticker column (case-insensitive)
        actual_col = None
        for col in df.columns:
            if isinstance(col, str) and col.lower() == ticker_col.lower():
                actual_col = col
                break
            # Handle MultiIndex columns
            if isinstance(col, tuple):
                for part in col:
                    if isinstance(part, str) and ticker_col.lower() in part.lower():
                        actual_col = col
                        break
        
        if actual_col is None:
            # Fallback: try first column or look for common patterns
            for col in df.columns:
                col_str = str(col).lower()
                if any(x in col_str for x in ["symbol", "ticker", "code"]):
                    actual_col = col
                    break
        
        if actual_col is None:
            raise RuntimeError(
                f"Could not find ticker column '{ticker_col}' in {self.name} table. "
                f"Available columns: {list(df.columns)}"
            )
        
        tickers = df[actual_col].dropna().astype(str).tolist()
        
        # Clean up tickers (remove footnotes, normalize)
        cleaned = []
        for ticker in tickers:
            # Remove footnote references like [1], (note), etc.
            clean = ticker.split("[")[0].split("(")[0].strip()
            # Replace dots with dashes for Yahoo Finance (BRK.B -> BRK-B)
            clean = clean.replace(".", "-")
            if clean and clean not in cleaned:
                cleaned.append(clean)
        
        # Add .TO suffix for TSX tickers
        if self.index_key == "tsx60":
            cleaned = [f"{t}.TO" if not t.endswith(".TO") else t for t in cleaned]
        
        return cleaned


class CoinGeckoProvider(UniverseProvider):
    """Fetch top cryptocurrencies from CoinGecko API."""
    
    API_URL = "https://api.coingecko.com/api/v3/coins/markets"
    
    def __init__(self, top_n: int = 100, vs_currency: str = "usd"):
        self.top_n = top_n
        self.vs_currency = vs_currency
    
    @property
    def name(self) -> str:
        return f"Top {self.top_n} Crypto (CoinGecko)"
    
    def fetch_tickers(self) -> List[str]:
        """Fetch top cryptocurrencies by market cap."""
        params = f"?vs_currency={self.vs_currency}&order=market_cap_desc&per_page={self.top_n}&page=1"
        url = self.API_URL + params
        
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(req, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
        except URLError as exc:
            raise RuntimeError(f"Failed to fetch crypto data from CoinGecko: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid response from CoinGecko API: {exc}") from exc
        
        # Convert to Yahoo Finance format (BTC -> BTC-USD)
        tickers = []
        for coin in data:
            symbol = coin.get("symbol", "").upper()
            if symbol:
                yf_ticker = f"{symbol}-USD"
                tickers.append(yf_ticker)
        
        return tickers


class MassiveProvider(UniverseProvider):
    """
    Fetch tickers from Massive API - reliable financial data source.
    
    Supports filtering by type (ETF, CS, etc.) and market (stocks, crypto, fx).
    Requires MASSIVE_API_KEY environment variable.
    """
    
    BASE_URL = "https://api.massive.com/v3/reference/tickers"
    
    # Common ticker types (from Massive Ticker Types API)
    TYPES = {
        "etf": "ETF",      # Exchange Traded Fund
        "stock": "CS",     # Common Stock
        "adr": "ADRC",     # American Depositary Receipt
        "warrant": "WARRANT",
        "right": "RIGHT",
        "unit": "UNIT",
        "pfd": "PFD",      # Preferred Stock
    }
    
    # ETF category keywords for search-based filtering
    ETF_CATEGORIES = {
        "equity": ["equity", "stock", "s&p", "nasdaq", "dow", "russell", "total market", "growth", "value", "dividend"],
        "bond": ["bond", "treasury", "fixed income", "aggregate", "corporate", "municipal", "tips", "yield"],
        "commodity": ["commodity", "gold", "silver", "oil", "natural gas", "agriculture", "metals", "energy"],
        "real-estate": ["real estate", "reit", "property", "mortgage"],
        "international": ["international", "emerging", "developed", "europe", "asia", "china", "japan", "global"],
        "sector": ["technology", "healthcare", "financial", "energy", "utilities", "consumer", "industrial"],
    }
    
    def __init__(
        self,
        ticker_type: str = None,
        market: str = "stocks",
        limit: int = 1000,
        api_key: str = None,
        search: str = None,
        category: str = None,
    ):
        """
        Args:
            ticker_type: Type filter - 'etf', 'stock', 'adr', etc. or raw type code.
            market: Market filter - 'stocks', 'crypto', 'fx', 'otc', 'indices'.
            limit: Maximum tickers to fetch (will paginate if needed).
            api_key: Massive API key. Falls back to MASSIVE_API_KEY env var.
            search: Search term to filter by name/ticker.
            category: ETF category - 'equity', 'bond', 'commodity', 'real-estate', 
                      'international', 'sector'. Uses keyword search.
        """
        import os
        self.ticker_type = self.TYPES.get(ticker_type, ticker_type) if ticker_type else None
        self.market = market
        self.limit = limit
        self.api_key = api_key or os.environ.get("MASSIVE_API_KEY")
        self.search = search
        self.category = category.lower() if category else None
        
        if not self.api_key:
            raise ValueError(
                "Massive API key required. Set MASSIVE_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        # Validate category
        if self.category and self.category not in self.ETF_CATEGORIES:
            raise ValueError(
                f"Unknown ETF category '{category}'. "
                f"Available: {', '.join(self.ETF_CATEGORIES.keys())}"
            )
    
    @property
    def name(self) -> str:
        type_desc = self.ticker_type or "All"
        if self.category:
            return f"{self.category.title()} ETFs from Massive"
        if self.search:
            return f"{type_desc} tickers matching '{self.search}' (Massive)"
        return f"{type_desc} tickers from Massive ({self.market})"
    
    def fetch_tickers(self) -> List[str]:
        """Fetch tickers from Massive API with pagination."""
        self._ticker_names = {}  # Reset names cache
        
        # If category specified, do multiple searches for each keyword
        if self.category:
            return self._fetch_by_category()
        
        return self._fetch_with_search(self.search)
    
    def _fetch_by_category(self) -> List[str]:
        """Fetch ETFs matching category keywords."""
        keywords = self.ETF_CATEGORIES.get(self.category, [])
        all_tickers: List[str] = []
        seen: set = set()
        
        for keyword in keywords:
            try:
                tickers = self._fetch_with_search(keyword)
                for t in tickers:
                    if t not in seen:
                        seen.add(t)
                        all_tickers.append(t)
                    if len(all_tickers) >= self.limit:
                        break
            except Exception:
                # Continue with other keywords if one fails
                continue
            
            if len(all_tickers) >= self.limit:
                break
        
        return all_tickers[:self.limit]
    
    def _fetch_with_search(self, search_term: str = None) -> List[str]:
        """Fetch tickers with optional search term."""
        import time
        
        tickers: List[str] = []
        url = self._build_url(search_term)
        page = 0
        
        while url and len(tickers) < self.limit:
            # Rate limiting: pause between pages (API limit ~5 req/min for free tier)
            if page > 0:
                time.sleep(0.5)  # 500ms between pagination requests
            
            try:
                req = Request(url, headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "Mozilla/5.0",
                })
                with urlopen(req, timeout=30) as response:
                    data = json.loads(response.read().decode("utf-8"))
            except HTTPError as exc:
                if exc.code == 429:
                    # Rate limited - wait and retry once
                    time.sleep(2)
                    try:
                        req = Request(url, headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "User-Agent": "Mozilla/5.0",
                        })
                        with urlopen(req, timeout=30) as response:
                            data = json.loads(response.read().decode("utf-8"))
                    except Exception:
                        break  # Give up on pagination if still rate limited
                else:
                    raise RuntimeError(f"Failed to fetch from Massive API: {exc}") from exc
            except URLError as exc:
                raise RuntimeError(f"Failed to fetch from Massive API: {exc}") from exc
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid response from Massive API: {exc}") from exc
            
            if data.get("status") != "OK":
                raise RuntimeError(f"Massive API error: {data.get('status')}")
            
            results = data.get("results", [])
            for item in results:
                if item.get("active", True):
                    ticker = item.get("ticker", "")
                    if ticker and ticker not in tickers:
                        tickers.append(ticker)
                        # Store the name
                        if item.get("name"):
                            self._ticker_names[ticker] = item["name"]
            
            # Handle pagination
            url = data.get("next_url")
            if url and not url.startswith("http"):
                url = f"https://api.massive.com{url}"
            
            page += 1
        
        return tickers[:self.limit]
    
    def _build_url(self, search_term: str = None) -> str:
        """Build the initial API URL with query parameters."""
        from urllib.parse import quote
        
        params = [
            "active=true",
            f"limit={min(self.limit, 1000)}",  # API max is 1000 per page
            "order=asc",
            "sort=ticker",
        ]
        
        if self.ticker_type:
            params.append(f"type={self.ticker_type}")
        if self.market:
            params.append(f"market={self.market}")
        if search_term:
            params.append(f"search={quote(search_term)}")
        
        return f"{self.BASE_URL}?{'&'.join(params)}"


class ETFDatabaseProvider(UniverseProvider):
    """Fetch largest ETFs from Wikipedia's list of largest ETFs."""
    
    # Wikipedia page listing largest ETFs by AUM
    URL = "https://en.wikipedia.org/wiki/List_of_American_exchange-traded_funds"
    
    def __init__(self, category: str = "all"):
        """
        Args:
            category: 'all', 'equity', 'bond', 'commodity', 'sector'
        """
        self.category = category.lower()
    
    @property
    def name(self) -> str:
        if self.category == "all":
            return "US ETFs (Wikipedia)"
        return f"US {self.category.title()} ETFs (Wikipedia)"
    
    def fetch_tickers(self) -> List[str]:
        """Scrape ETF listings from Wikipedia."""
        try:
            # Need to use User-Agent to avoid 403 errors
            req = Request(self.URL, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            })
            with urlopen(req, timeout=30) as response:
                html = response.read().decode("utf-8")
            tables = pd.read_html(html)
        except Exception as exc:
            raise RuntimeError(f"Failed to fetch ETF list from Wikipedia: {exc}") from exc
        
        all_tickers: List[str] = []
        
        # Wikipedia page has multiple tables for different ETF categories
        # We'll extract tickers from all tables that have a Symbol/Ticker column
        for table_idx, df in enumerate(tables):
            # Find ticker column
            ticker_col = None
            for col in df.columns:
                col_str = str(col).lower()
                if any(x in col_str for x in ["symbol", "ticker"]):
                    ticker_col = col
                    break
            
            if ticker_col is None:
                continue
            
            # Determine table category based on position/content
            table_category = self._identify_table_category(df, table_idx)
            
            # Filter by category if specified
            if self.category != "all" and table_category != self.category:
                continue
            
            tickers = df[ticker_col].dropna().astype(str).tolist()
            
            for ticker in tickers:
                # Clean up ticker
                clean = ticker.split("[")[0].split("(")[0].strip().upper()
                clean = clean.replace(".", "-")
                if clean and len(clean) <= 5 and clean.isalpha() and clean not in all_tickers:
                    all_tickers.append(clean)
        
        if not all_tickers:
            raise RuntimeError("No ETF tickers found on Wikipedia page")
        
        return all_tickers
    
    def _identify_table_category(self, df: pd.DataFrame, table_idx: int) -> str:
        """Try to identify the category of an ETF table."""
        # Convert all column names to lowercase string for matching
        cols_lower = " ".join(str(c).lower() for c in df.columns)
        
        # Check for category indicators in column names or first few rows
        df_str = df.head(5).to_string().lower()
        combined = cols_lower + " " + df_str
        
        if any(x in combined for x in ["bond", "fixed income", "treasury", "aggregate"]):
            return "bond"
        if any(x in combined for x in ["commodity", "gold", "silver", "oil"]):
            return "commodity"
        if any(x in combined for x in ["sector", "technology", "healthcare", "financial"]):
            return "sector"
        if any(x in combined for x in ["equity", "stock", "s&p", "total market"]):
            return "equity"
        
        return "equity"  # Default


class NasdaqETFProvider(UniverseProvider):
    """Fetch ETFs from NASDAQ API - the most reliable free source."""
    
    API_URL = "https://api.nasdaq.com/api/screener/etf"
    
    def __init__(self, limit: int = 500):
        self.limit = limit
    
    @property
    def name(self) -> str:
        return f"ETFs from NASDAQ ({self.limit} max)"
    
    def fetch_tickers(self) -> List[str]:
        """Fetch ETF list from NASDAQ API."""
        params = f"?tableonly=true&limit={self.limit}&offset=0&download=true"
        url = self.API_URL + params
        
        try:
            req = Request(url, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/json"
            })
            with urlopen(req, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
        except URLError as exc:
            raise RuntimeError(f"Failed to fetch ETFs from NASDAQ: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid response from NASDAQ API: {exc}") from exc
        
        # Extract rows from nested structure
        try:
            rows = data["data"]["data"]["rows"]
        except (KeyError, TypeError):
            try:
                rows = data["data"]["records"]["data"]["rows"]
            except (KeyError, TypeError):
                raise RuntimeError("Unexpected NASDAQ API response structure")
        
        tickers = []
        for row in rows:
            symbol = row.get("symbol", "")
            if symbol and symbol not in tickers:
                tickers.append(symbol)
        
        return tickers[:self.limit]


class LargestETFProvider(UniverseProvider):
    """
    Top ETFs by AUM - using curated list since dynamic AUM data 
    requires paid APIs. This list is regularly updated based on 
    public AUM rankings.
    """
    
    # Top 200 ETFs by AUM (as of 2024, updated periodically)
    # Sources: etf.com, ETF Database rankings
    TOP_ETFS_BY_AUM = [
        # Top 50 - Mega funds
        "SPY", "IVV", "VOO", "VTI", "QQQ", "VEA", "VTV", "IEFA", "BND",
        "VWO", "AGG", "IEMG", "IWF", "VIG", "IJH", "IJR", "VUG", "IWM",
        "GLD", "VNQ", "VXUS", "EFA", "VO", "VGT", "SCHD", "IWD", "VB",
        "VCIT", "BNDX", "TLT", "VCSH", "VYM", "BSV", "LQD", "IEF",
        "XLK", "ITOT", "SCHX", "MUB", "IGSB", "JPST", "VEU", "SCHF",
        "IWB", "XLV", "XLF", "VBR", "USMV", "QUAL", "SCHA",
        # 51-100 - Large liquid funds
        "ESGU", "DGRO", "XLE", "VTEB", "XLY", "XLI", "MBB", "GOVT",
        "VGK", "SHV", "DVY", "SPLG", "VXF", "IWN", "SCHB", "RSP", "SDY",
        "EEM", "XLP", "IWR", "SCHG", "PFF", "VHT", "SCHV", "XLU",
        "SPDW", "EMB", "HYG", "IXUS", "JEPI", "VBK", "SCHO", "MINT",
        "IVW", "VT", "DFAC", "IWP", "IWS", "IJK", "TIP", "FVD",
        "NOBL", "VGSH", "VMBS", "FTCS", "SHY", "VPU", "IJJ", "IYW",
        # 101-150 - Popular sector & factor funds
        "MTUM", "VLUE", "VONV", "VTIP", "SCHZ", "VOOG", "VOOV", "IYR",
        "FDN", "SPYG", "XLB", "IVE", "XLRE", "SPYV", "BIV", "VGIT",
        "VDE", "VIS", "VAW", "FXI", "EWJ", "VFH", "VOX", "MGK", "MGV",
        "IJT", "IJS", "KWEB", "ARKK", "SMH", "SOXX", "XBI", "IBB",
        "KRE", "KBE", "XOP", "OIH", "XHB", "ITB", "HACK", "SKYY",
        "CLOU", "BOTZ", "ROBO", "ICLN", "TAN", "QCLN", "PBW",
        "HERO", "ESPO", "NERD",
        # 151-200 - Diversified exposure
        "VDC", "FNDX", "PRF", "FNDF", "PKW", "PDP", "FPE", "SPHD",
        "DGRW", "VTV", "SCHP", "STIP", "IGIB", "USIG", "VCLT",
        "VGLT", "TLH", "SPTL", "EDV", "ZROZ", "SPLB", "SPAB",
        "JNK", "USHY", "SHYG", "SJNK", "HYLB", "FALN",
        "EWZ", "EWG", "EWT", "EWY", "EWC", "EWA", "EWU", "EWH", "EWS",
        "EWM", "THD", "VNM", "INDA", "EPI", "MCHI", "ASHR", "GXC",
        "FM", "IEMG", "SPEM", "SCHE", "DFAE", "DFAS", "AVUV",
    ]
    
    # Category-specific ETF lists for filtering
    EQUITY_ETFS = [
        "SPY", "IVV", "VOO", "VTI", "QQQ", "VEA", "VTV", "IEFA",
        "VWO", "IEMG", "IWF", "VIG", "IJH", "IJR", "VUG", "IWM",
        "VNQ", "VXUS", "EFA", "VO", "VGT", "SCHD", "IWD", "VB",
        "VYM", "ITOT", "SCHX", "VEU", "SCHF", "IWB", "VBR",
        "USMV", "QUAL", "SCHA", "ESGU", "DGRO", "VGK", "DVY",
        "SPLG", "VXF", "IWN", "SCHB", "RSP", "SDY", "EEM",
        "IWR", "SCHG", "VHT", "SCHV", "SPDW", "IXUS", "JEPI",
        "VBK", "IVW", "VT", "DFAC", "IWP", "IWS", "IJK", "FVD",
        "NOBL", "FTCS", "VPU", "IJJ", "IYW", "MTUM", "VLUE",
        "VONV", "VOOG", "VOOV", "IYR", "FDN", "SPYG", "IVE",
        "XLRE", "SPYV", "VDE", "VIS", "VAW", "FXI", "EWJ",
        "VFH", "VOX", "MGK", "MGV", "IJT", "IJS", "KWEB", "ARKK",
    ]
    
    SECTOR_ETFS = [
        "XLK", "XLV", "XLF", "XLE", "XLY", "XLI", "XLP", "XLU",
        "XLB", "XLRE", "VGT", "VHT", "VFH", "VDE", "VIS", "VAW",
        "VDC", "VNQ", "VOX", "VPU", "SMH", "SOXX", "XBI", "IBB",
        "KRE", "KBE", "XOP", "OIH", "XHB", "ITB", "HACK", "SKYY",
        "CLOU", "BOTZ", "ROBO", "ICLN", "TAN", "QCLN", "PBW",
        "HERO", "ESPO", "NERD", "IYW", "IYR", "FDN",
    ]
    
    def __init__(self, top_n: int = 100, category: str = None):
        self.category = category
        if category == "equity":
            self._pool = self.EQUITY_ETFS
        elif category == "sector":
            self._pool = self.SECTOR_ETFS
        else:
            self._pool = self.TOP_ETFS_BY_AUM
        self.top_n = min(top_n, len(self._pool))
    
    @property
    def name(self) -> str:
        if self.category:
            return f"Top {self.top_n} {self.category.title()} ETFs"
        return f"Top {self.top_n} ETFs by AUM"
    
    def fetch_tickers(self) -> List[str]:
        """Return top N ETFs from the appropriate pool."""
        return self._pool[:self.top_n]


class StaticListProvider(UniverseProvider):
    """Provide a static/curated list of tickers (fallback)."""
    
    def __init__(self, name: str, tickers: List[str]):
        self._name = name
        self._tickers = tickers
    
    @property
    def name(self) -> str:
        return self._name
    
    def fetch_tickers(self) -> List[str]:
        return self._tickers.copy()


# ---------------------------------------------------------------------------
# Curated Lists (for asset classes without good online sources)
# ---------------------------------------------------------------------------

# Bond ETFs - relatively stable universe, online sources are paywalled
BOND_ETFS = [
    # US Aggregate
    "BND", "AGG", "SCHZ", "IUSB",
    # US Treasury
    "GOVT", "IEF", "TLT", "SHY", "VGSH", "VGIT", "VGLT", "SCHO", "SCHR",
    "IEI", "TLH", "SPTL",
    # TIPS (Inflation Protected)
    "TIP", "SCHP", "VTIP", "STIP",
    # Corporate Investment Grade
    "LQD", "VCIT", "IGIB", "VCSH", "IGSB",
    # Corporate High Yield
    "HYG", "JNK", "USHY", "SHYG",
    # Municipal
    "MUB", "VTEB", "TFI", "HYD",
    # International Bonds
    "BNDX", "IAGG", "EMB", "VWOB",
    # Short-term / Money Market proxies
    "SHV", "BIL", "SGOV", "USFR",
]

# Gold and precious metals ETFs
GOLD_ETFS = [
    # Physical Gold
    "GLD", "IAU", "SGOL", "GLDM", "BAR",
    # Gold Miners
    "GDX", "GDXJ", "RING",
    # Silver
    "SLV", "SIVR",
    # Platinum / Palladium
    "PPLT", "PALL",
    # Broad Precious Metals
    "GLTR", "DBP",
]

# Broad, liquid US ETFs (fallback if dynamic fetch fails)
ETF_FALLBACK = [
    "SPY", "VOO", "IVV", "VTI", "QQQ", "IWM", "DIA",
    "VEA", "VWO", "EFA", "EEM",
    "XLK", "XLF", "XLV", "XLE", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE",
    "VNQ", "BND", "AGG", "TLT", "GLD",
]


# ---------------------------------------------------------------------------
# Universe Registry
# ---------------------------------------------------------------------------

def _has_massive_api_key() -> bool:
    """Check if Massive API key is available."""
    import os
    return bool(os.environ.get("MASSIVE_API_KEY"))


def _get_provider(universe_key: str) -> UniverseProvider:
    """Get the appropriate provider for a universe key."""
    key = universe_key.lower()
    
    # Index-based universes (Wikipedia)
    if key in WikipediaIndexProvider.INDICES:
        return WikipediaIndexProvider(key)
    
    # Massive API universes (requires API key)
    if key.startswith("massive-"):
        if not _has_massive_api_key():
            raise ValueError(
                f"Universe '{key}' requires MASSIVE_API_KEY environment variable."
            )
        subkey = key[8:]  # Remove "massive-" prefix
        
        # Basic type filters
        if subkey == "etf":
            return MassiveProvider(ticker_type="etf", market="stocks", limit=5000)
        if subkey == "stocks":
            return MassiveProvider(ticker_type="stock", market="stocks", limit=5000)
        if subkey == "all":
            return MassiveProvider(ticker_type=None, market="stocks", limit=10000)
        
        # ETF category filters (using search)
        if subkey.startswith("etf-"):
            category = subkey[4:]  # Remove "etf-" prefix
            valid_categories = list(MassiveProvider.ETF_CATEGORIES.keys())
            if category in valid_categories:
                return MassiveProvider(
                    ticker_type="etf", 
                    market="stocks", 
                    limit=500,
                    category=category
                )
            raise ValueError(
                f"Unknown ETF category '{category}'. "
                f"Available: {', '.join(valid_categories)}"
            )
        
        raise ValueError(f"Unknown Massive universe: {key}")
    
    # ETF universes - top by AUM (curated list)
    if key == "etf":
        return LargestETFProvider(top_n=100)
    if key == "etf50":
        return LargestETFProvider(top_n=50)
    if key == "etf200":
        return LargestETFProvider(top_n=200)
    
    # ETF universes - full NASDAQ listing
    if key == "etf-nasdaq":
        return NasdaqETFProvider(limit=500)
    if key == "etf-all":
        return NasdaqETFProvider(limit=2000)
    
    # ETF categories (curated lists)
    if key == "etf-equity":
        return LargestETFProvider(top_n=100, category="equity")
    if key == "etf-sector":
        return LargestETFProvider(top_n=100, category="sector")
    if key == "etf-bond":
        return StaticListProvider("Bond ETFs (curated)", BOND_ETFS)
    
    # Crypto (CoinGecko)
    if key == "crypto":
        return CoinGeckoProvider(top_n=50)
    if key == "crypto100":
        return CoinGeckoProvider(top_n=100)
    
    # Static/curated lists
    if key == "bond":
        return StaticListProvider("Bond ETFs (curated)", BOND_ETFS)
    if key == "gold":
        return StaticListProvider("Gold & Precious Metals ETFs", GOLD_ETFS)
    
    raise ValueError(
        f"Unknown universe '{universe_key}'. "
        f"Available: {', '.join(SUPPORTED_UNIVERSES)}"
    )


# Global cache for ticker names from providers
_ticker_names_cache: Dict[str, str] = {}


def fetch_universe(universe_key: str) -> Tuple[str, List[str]]:
    """
    Fetch tickers for a universe.
    
    Returns:
        Tuple of (provider_name, list_of_tickers)
    """
    global _ticker_names_cache
    provider = _get_provider(universe_key)
    tickers = provider.fetch_tickers()
    
    # Merge any ticker names from the provider
    _ticker_names_cache.update(provider.get_ticker_names())
    
    return provider.name, tickers


def get_cached_ticker_names() -> Dict[str, str]:
    """Get all cached ticker names from previous fetches."""
    return _ticker_names_cache.copy()


def clear_universe_cache() -> None:
    """Clear the universe fetch cache and ticker names."""
    global _ticker_names_cache
    _ticker_names_cache = {}


def fetch_ticker_names_yfinance(tickers: List[str]) -> Dict[str, str]:
    """Fetch ticker names from yfinance for tickers not already cached."""
    names: Dict[str, str] = {}
    missing = [t for t in tickers if t not in _ticker_names_cache]
    
    if not missing:
        return _ticker_names_cache.copy()
    
    # Batch fetch info - yfinance can be slow, so we do this efficiently
    for ticker in missing:
        try:
            info = yf.Ticker(ticker).info
            name = info.get("longName") or info.get("shortName") or ""
            if name:
                names[ticker] = name
        except Exception:
            pass  # Skip tickers that fail
    
    # Update cache
    _ticker_names_cache.update(names)
    return _ticker_names_cache.copy()


# Supported universe keys
SUPPORTED_UNIVERSES = (
    # Online index sources (Wikipedia)
    "sp500", "sp100", "nasdaq100", "dowjones", "tsx60",
    # ETF sources - by AUM (curated list, most reliable)
    "etf", "etf50", "etf200",
    # ETF sources - NASDAQ API (full listing)
    "etf-nasdaq", "etf-all",
    # ETF sources - by category (curated)
    "etf-equity", "etf-sector",
    # Massive API sources (requires MASSIVE_API_KEY)
    "massive-etf", "massive-stocks", "massive-all",
    # Massive API - ETF categories
    "massive-etf-equity", "massive-etf-bond", "massive-etf-commodity",
    "massive-etf-real-estate", "massive-etf-international", "massive-etf-sector",
    # Online crypto (CoinGecko)
    "crypto", "crypto100",
    # Curated static lists
    "bond", "gold",
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ScoringWeights:
    """Weights for factor scoring. Negative weight = lower is better."""
    # Risk-adjusted returns
    sharpe: float = 0.15
    sortino: float = 0.15
    information_ratio: float = 0.10
    # Capture ratios (upside good, downside bad)
    upside_capture: float = 0.10
    downside_capture: float = -0.10  # Lower is better
    # Consistency
    batting_average: float = 0.10
    # Risk metrics (lower is better)
    tracking_error: float = -0.05
    max_drawdown: float = -0.15  # Lower (less negative) is better
    # Cost metrics (lower is better)
    expense_ratio: float = -0.05
    turnover: float = 0.0  # Default 0 - data not available from yfinance

    def as_dict(self) -> Dict[str, float]:
        return {
            "sharpe": self.sharpe,
            "sortino": self.sortino,
            "information_ratio": self.information_ratio,
            "upside_capture": self.upside_capture,
            "downside_capture": self.downside_capture,
            "batting_average": self.batting_average,
            "tracking_error": self.tracking_error,
            "max_drawdown": self.max_drawdown,
            "expense_ratio": self.expense_ratio,
            "turnover": self.turnover,
        }


@dataclass
class ScreenerConfig:
    """Configuration for the universe screener."""
    universes: List[str] = field(default_factory=lambda: ["etf"])
    weights: ScoringWeights = field(default_factory=ScoringWeights)
    top_n: int = 20
    # Benchmark for relative metrics (Information Ratio, Capture Ratios, etc.)
    benchmark: str = "SPY"
    # Lookback for risk metrics - None means use full history
    risk_lookback_days: Optional[int] = 252 * 5  # 5 years, or None for max
    # Minimum history days required
    min_history_days: int = 252  # Require at least 1 year of data
    # Minimum years of price history required (for ETFs, use 10 for established funds)
    min_history_years: Optional[float] = None  # If set, overrides min_history_days
    risk_free_rate: float = 0.02


# ---------------------------------------------------------------------------
# Factor Calculations
# ---------------------------------------------------------------------------

def compute_returns(prices: pd.Series) -> pd.Series:
    """Compute daily returns from price series."""
    return prices.pct_change().dropna()


def compute_annualized_volatility(
    returns: pd.Series,
    frequency: int = 252,
) -> Optional[float]:
    """Compute annualized volatility from returns."""
    if len(returns) < 20:
        return None
    return float(returns.std() * np.sqrt(frequency))


def compute_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.02,
    frequency: int = 252,
) -> Optional[float]:
    """Compute annualized Sharpe ratio."""
    if len(returns) < 20:
        return None
    excess_returns = returns - risk_free_rate / frequency
    if excess_returns.std() == 0:
        return None
    sharpe = excess_returns.mean() / excess_returns.std() * np.sqrt(frequency)
    return float(sharpe)


def compute_sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.02,
    frequency: int = 252,
) -> Optional[float]:
    """Compute annualized Sortino ratio (downside deviation only)."""
    if len(returns) < 20:
        return None
    excess_returns = returns - risk_free_rate / frequency
    downside_returns = returns[returns < 0]
    if len(downside_returns) < 5 or downside_returns.std() == 0:
        return None
    downside_std = downside_returns.std() * np.sqrt(frequency)
    annualized_return = excess_returns.mean() * frequency
    sortino = annualized_return / downside_std
    return float(sortino)


def compute_information_ratio(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    frequency: int = 252,
) -> Optional[float]:
    """
    Compute Information Ratio: excess return vs benchmark / tracking error.
    Higher is better.
    """
    if len(returns) < 20:
        return None
    # Align returns
    aligned = pd.concat([returns, benchmark_returns], axis=1, join="inner")
    if len(aligned) < 20:
        return None
    aligned.columns = ["asset", "benchmark"]
    
    excess = aligned["asset"] - aligned["benchmark"]
    tracking_error = excess.std() * np.sqrt(frequency)
    if tracking_error == 0:
        return None
    
    annualized_excess = excess.mean() * frequency
    return float(annualized_excess / tracking_error)


def compute_upside_capture(
    returns: pd.Series,
    benchmark_returns: pd.Series,
) -> Optional[float]:
    """
    Compute Upside Capture Ratio: asset return in up markets / benchmark return.
    Higher is better (>100% means outperforming in up markets).
    """
    aligned = pd.concat([returns, benchmark_returns], axis=1, join="inner")
    if len(aligned) < 20:
        return None
    aligned.columns = ["asset", "benchmark"]
    
    # Up markets = when benchmark is positive
    up_mask = aligned["benchmark"] > 0
    up_periods = aligned[up_mask]
    
    if len(up_periods) < 10:
        return None
    
    asset_up_return = (1 + up_periods["asset"]).prod() - 1
    benchmark_up_return = (1 + up_periods["benchmark"]).prod() - 1
    
    if benchmark_up_return == 0:
        return None
    
    return float(asset_up_return / benchmark_up_return * 100)


def compute_downside_capture(
    returns: pd.Series,
    benchmark_returns: pd.Series,
) -> Optional[float]:
    """
    Compute Downside Capture Ratio: asset return in down markets / benchmark return.
    Lower is better (<100% means losing less in down markets).
    """
    aligned = pd.concat([returns, benchmark_returns], axis=1, join="inner")
    if len(aligned) < 20:
        return None
    aligned.columns = ["asset", "benchmark"]
    
    # Down markets = when benchmark is negative
    down_mask = aligned["benchmark"] < 0
    down_periods = aligned[down_mask]
    
    if len(down_periods) < 10:
        return None
    
    asset_down_return = (1 + down_periods["asset"]).prod() - 1
    benchmark_down_return = (1 + down_periods["benchmark"]).prod() - 1
    
    if benchmark_down_return == 0:
        return None
    
    return float(asset_down_return / benchmark_down_return * 100)


def compute_batting_average(
    returns: pd.Series,
    benchmark_returns: pd.Series,
) -> Optional[float]:
    """
    Compute Batting Average: % of periods outperforming benchmark.
    Higher is better.
    """
    aligned = pd.concat([returns, benchmark_returns], axis=1, join="inner")
    if len(aligned) < 20:
        return None
    aligned.columns = ["asset", "benchmark"]
    
    outperform = (aligned["asset"] > aligned["benchmark"]).sum()
    return float(outperform / len(aligned) * 100)


def compute_tracking_error(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    frequency: int = 252,
) -> Optional[float]:
    """
    Compute Tracking Error: std dev of excess returns vs benchmark.
    Lower is better for index-tracking; context-dependent for active management.
    """
    aligned = pd.concat([returns, benchmark_returns], axis=1, join="inner")
    if len(aligned) < 20:
        return None
    aligned.columns = ["asset", "benchmark"]
    
    excess = aligned["asset"] - aligned["benchmark"]
    return float(excess.std() * np.sqrt(frequency))


def compute_max_drawdown(prices: pd.Series) -> Optional[float]:
    """
    Compute Maximum Drawdown: largest peak-to-trough decline.
    Returns negative value (e.g., -0.30 for 30% drawdown). Less negative is better.
    """
    if len(prices) < 20:
        return None
    
    # Compute running maximum
    running_max = prices.expanding().max()
    drawdown = (prices - running_max) / running_max
    
    return float(drawdown.min())


def fetch_fund_info(tickers: List[str], timeout: float = 10.0) -> Dict[str, Dict[str, Optional[float]]]:
    """
    Fetch fund info (expense ratio, turnover, name) from yfinance.
    Returns dict of {ticker: {"expense_ratio": float, "turnover": float}}
    Also updates global ticker names cache.
    """
    import time
    import sys
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
    global _ticker_names_cache
    
    info_cache: Dict[str, Dict[str, Optional[float]]] = {}
    total = len(tickers)
    
    def fetch_single_info(ticker: str) -> Tuple[str, Dict[str, Optional[float]], Optional[str]]:
        """Fetch info for a single ticker. Returns (ticker, info_dict, name)."""
        try:
            fund = yf.Ticker(ticker)
            info = fund.info
            
            # Try multiple field names for expense ratio
            expense_ratio = (
                info.get("netExpenseRatio") or 
                info.get("annualReportExpenseRatio") or 
                info.get("expenseRatio")
            )
            turnover = info.get("annualHoldingsTurnover")
            
            # Get name
            name = info.get("longName") or info.get("shortName") or ""
            
            # Convert to percentage if needed (some are returned as decimals)
            if expense_ratio is not None and expense_ratio < 1:
                expense_ratio = expense_ratio * 100  # Convert to percentage
            if turnover is not None and turnover < 10:
                turnover = turnover * 100  # Convert to percentage
                
            return (ticker, {"expense_ratio": expense_ratio, "turnover": turnover}, name)
        except Exception as e:
            return (ticker, {"expense_ratio": None, "turnover": None}, None)
    
    # Process tickers with progress bar
    for i, ticker in enumerate(tickers):
        # Progress indicator
        progress = (i + 1) / total
        bar_len = 40
        filled = int(bar_len * progress)
        bar = "=" * filled + "-" * (bar_len - filled)
        sys.stdout.write(f"\rFetching fund info: [{bar}] {i+1}/{total} ({ticker})    ")
        sys.stdout.flush()
        
        # Use thread with timeout to avoid hanging
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(fetch_single_info, ticker)
            try:
                ticker_result, info_dict, name = future.result(timeout=timeout)
                info_cache[ticker_result] = info_dict
                if name and ticker_result not in _ticker_names_cache:
                    _ticker_names_cache[ticker_result] = name
            except FuturesTimeoutError:
                info_cache[ticker] = {"expense_ratio": None, "turnover": None}
            except Exception:
                info_cache[ticker] = {"expense_ratio": None, "turnover": None}
        
        time.sleep(0.05)  # Small rate limiting delay
    
    # Clear progress line
    sys.stdout.write("\r" + " " * 80 + "\r")
    sys.stdout.flush()
    
    return info_cache


def compute_factors(
    prices: pd.Series,
    benchmark_prices: pd.Series,
    risk_free_rate: float = 0.02,
    risk_lookback_days: Optional[int] = 252 * 5,
    expense_ratio: Optional[float] = None,
    turnover: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """
    Compute all factors for a single ticker.
    
    Args:
        prices: Price series for the asset
        benchmark_prices: Price series for the benchmark (e.g., SPY)
        risk_free_rate: Annual risk-free rate
        risk_lookback_days: Days to use for risk metrics (None = full history)
        expense_ratio: Fund expense ratio (from fund info)
        turnover: Fund turnover ratio (from fund info)
    """
    # Full returns for the entire price history
    full_returns = compute_returns(prices)
    benchmark_returns = compute_returns(benchmark_prices)
    
    # Apply lookback if specified
    if risk_lookback_days is not None:
        lookback = min(risk_lookback_days, len(full_returns))
        returns = full_returns.iloc[-lookback:] if lookback > 0 else full_returns
        bench_lookback = min(risk_lookback_days, len(benchmark_returns))
        bench_returns = benchmark_returns.iloc[-bench_lookback:] if bench_lookback > 0 else benchmark_returns
        price_lookback = min(risk_lookback_days, len(prices))
        prices_for_dd = prices.iloc[-price_lookback:] if price_lookback > 0 else prices
    else:
        returns = full_returns
        bench_returns = benchmark_returns
        prices_for_dd = prices
    
    return {
        "sharpe": compute_sharpe_ratio(returns, risk_free_rate),
        "sortino": compute_sortino_ratio(returns, risk_free_rate),
        "information_ratio": compute_information_ratio(returns, bench_returns),
        "upside_capture": compute_upside_capture(returns, bench_returns),
        "downside_capture": compute_downside_capture(returns, bench_returns),
        "batting_average": compute_batting_average(returns, bench_returns),
        "tracking_error": compute_tracking_error(returns, bench_returns),
        "max_drawdown": compute_max_drawdown(prices_for_dd),
        "expense_ratio": expense_ratio,
        "turnover": turnover,
    }


# ---------------------------------------------------------------------------
# Data Fetching
# ---------------------------------------------------------------------------

def fetch_universe_prices(
    tickers: List[str],
    lookback_days: int = 252 * 5,
    batch_size: int = 50,
    delay_between_batches: float = 2.0,
) -> pd.DataFrame:
    """
    Fetch historical prices for a list of tickers via yfinance.
    
    For large ticker lists, fetches in batches with rate limiting to avoid
    being blocked by Yahoo Finance.
    
    Args:
        tickers: List of ticker symbols
        lookback_days: Number of trading days of history
        batch_size: Number of tickers per batch (default 50)
        delay_between_batches: Seconds to wait between batches (default 2.0)
    """
    import time
    import sys
    
    end_date = pd.Timestamp.today().normalize()
    start_date = end_date - pd.Timedelta(days=int(lookback_days * 1.5))  # Buffer for holidays
    
    # For small ticker lists, fetch all at once
    if len(tickers) <= batch_size:
        return _fetch_prices_batch(
            tickers, 
            start_date.strftime("%Y-%m-%d"), 
            end_date.strftime("%Y-%m-%d")
        )
    
    # For large lists, batch with rate limiting and progress indicator
    all_prices: List[pd.DataFrame] = []
    num_batches = (len(tickers) + batch_size - 1) // batch_size
    failed_tickers: List[str] = []
    
    print(f"Fetching data for {len(tickers)} unique tickers...")
    
    for i in range(0, len(tickers), batch_size):
        batch_num = i // batch_size + 1
        batch = tickers[i:i + batch_size]
        
        # Progress indicator
        progress = batch_num / num_batches
        bar_len = 40
        filled = int(bar_len * progress)
        bar = "█" * filled + "░" * (bar_len - filled)
        sys.stdout.write(f"\r  [{bar}] {batch_num}/{num_batches} batches")
        sys.stdout.flush()
        
        # Rate limiting between batches
        if i > 0:
            time.sleep(delay_between_batches)
        
        # Try fetching with retry on rate limit
        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                batch_prices = _fetch_prices_batch(
                    batch,
                    start_date.strftime("%Y-%m-%d"),
                    end_date.strftime("%Y-%m-%d")
                )
                if not batch_prices.empty:
                    all_prices.append(batch_prices)
                    # Track tickers that didn't return data
                    missing = set(batch) - set(batch_prices.columns)
                    failed_tickers.extend(missing)
                else:
                    failed_tickers.extend(batch)
                break  # Success, exit retry loop
            except Exception as e:
                if attempt < max_retries and "rate" in str(e).lower():
                    # Rate limited - wait longer and retry
                    sys.stdout.write(f" (rate limited, retrying...)")
                    sys.stdout.flush()
                    time.sleep(5 * (attempt + 1))  # Exponential backoff: 5s, 10s
                else:
                    # Give up on this batch
                    failed_tickers.extend(batch)
                    break
    
    # Clear progress line and show summary
    sys.stdout.write("\r" + " " * 80 + "\r")
    sys.stdout.flush()
    
    if not all_prices:
        return pd.DataFrame()
    
    # Combine all batches
    combined = pd.concat(all_prices, axis=1)
    # Remove duplicate columns (in case of overlaps)
    combined = combined.loc[:, ~combined.columns.duplicated()]
    
    # Show summary
    success_count = len(combined.columns)
    if failed_tickers:
        print(f"  Fetched {success_count} tickers, {len(set(failed_tickers))} failed/unavailable")
    
    return combined.sort_index()


def _fetch_prices_batch(
    tickers: List[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Fetch prices for a single batch of tickers."""
    price_frame = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        interval="1d",
        progress=False,
        group_by="ticker",
        auto_adjust=False,
        threads=True,
    )

    if price_frame.empty:
        return pd.DataFrame()

    # Extract adjusted close prices
    if isinstance(price_frame.columns, pd.MultiIndex):
        level_values = price_frame.columns.get_level_values(1)
        if "Adj Close" in level_values:
            prices = price_frame.xs("Adj Close", axis=1, level=1)
        elif "Close" in level_values:
            prices = price_frame.xs("Close", axis=1, level=1)
        else:
            return pd.DataFrame()
    else:
        if "Adj Close" in price_frame.columns:
            prices = price_frame[["Adj Close"]]
            prices.columns = tickers[:1]
        elif "Close" in price_frame.columns:
            prices = price_frame[["Close"]]
            prices.columns = tickers[:1]
        else:
            return pd.DataFrame()

    return prices


# ---------------------------------------------------------------------------
# Scoring and Ranking
# ---------------------------------------------------------------------------

def normalize_factors(factor_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize factors to z-scores (mean=0, std=1)."""
    normalized = factor_df.copy()
    for col in normalized.columns:
        series = normalized[col]
        valid = series.dropna()
        if len(valid) > 1 and valid.std() > 0:
            normalized[col] = (series - valid.mean()) / valid.std()
        else:
            normalized[col] = 0.0
    return normalized


def compute_composite_score(
    factor_df: pd.DataFrame,
    weights: ScoringWeights,
) -> pd.Series:
    """Compute weighted composite score from normalized factors."""
    weight_dict = weights.as_dict()
    score = pd.Series(0.0, index=factor_df.index)

    for factor_name, weight in weight_dict.items():
        if factor_name in factor_df.columns:
            # Fill NaN with 0 (neutral score) for missing factors
            factor_values = factor_df[factor_name].fillna(0.0)
            score += weight * factor_values

    return score


def screen_universe(
    config: ScreenerConfig,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Screen universe(s) and return scored DataFrame and top-N tickers.

    Returns:
        Tuple of (full_scores_df, top_n_tickers)
    """
    # Collect tickers from all specified universes using providers
    all_tickers: List[str] = []
    universe_sources: List[str] = []
    
    for universe in config.universes:
        universe_key = universe.lower()
        if universe_key not in SUPPORTED_UNIVERSES:
            raise ValueError(
                f"Unknown universe '{universe}'. "
                f"Supported: {', '.join(SUPPORTED_UNIVERSES)}"
            )
        
        try:
            source_name, tickers = fetch_universe(universe_key)
            universe_sources.append(f"{source_name} ({len(tickers)} tickers)")
            all_tickers.extend(tickers)
        except Exception as exc:
            warnings.warn(f"Failed to fetch universe '{universe}': {exc}")
            continue

    # Deduplicate while preserving order
    seen = set()
    unique_tickers = []
    for ticker in all_tickers:
        ticker_upper = ticker.upper()
        if ticker_upper not in seen:
            seen.add(ticker_upper)
            unique_tickers.append(ticker)

    if not unique_tickers:
        raise ValueError("No tickers found in specified universe(s).")

    print(f"Universe sources: {', '.join(universe_sources)}")
    
    # Calculate minimum history requirement
    if config.min_history_years is not None:
        min_history_days = int(config.min_history_years * 252)
    else:
        min_history_days = config.min_history_days
    
    # Fetch enough data for the longest lookback period or min history requirement
    # If risk_lookback_days is None (max), we need to fetch max available data
    if config.risk_lookback_days is None:
        max_lookback = max(252 * 20, min_history_days)
    else:
        max_lookback = max(config.risk_lookback_days, min_history_days)
    
    # Include benchmark in the fetch
    tickers_with_benchmark = unique_tickers + [config.benchmark]
    prices = fetch_universe_prices(tickers_with_benchmark, max_lookback)

    if prices.empty:
        raise RuntimeError("Failed to fetch price data for universe.")
    
    # Extract benchmark prices
    if config.benchmark not in prices.columns:
        raise RuntimeError(f"Failed to fetch benchmark '{config.benchmark}' prices.")
    benchmark_prices = prices[config.benchmark].dropna()
    
    # Fetch fund info (expense ratio, turnover) for all tickers
    print("Fetching fund info (expense ratios, turnover)...")
    fund_info = fetch_fund_info(unique_tickers)

    # Compute factors for each ticker
    results: List[Dict] = []
    skipped: List[str] = []
    skipped_short_history: List[str] = []

    for ticker in unique_tickers:
        if ticker not in prices.columns:
            skipped.append(ticker)
            continue

        ticker_prices = prices[ticker].dropna()

        if len(ticker_prices) < min_history_days:
            skipped_short_history.append(ticker)
            continue

        ticker_info = fund_info.get(ticker, {})
        factors = compute_factors(
            ticker_prices,
            benchmark_prices=benchmark_prices,
            risk_free_rate=config.risk_free_rate,
            risk_lookback_days=config.risk_lookback_days,
            expense_ratio=ticker_info.get("expense_ratio"),
            turnover=ticker_info.get("turnover"),
        )
        factors["ticker"] = ticker
        results.append(factors)

    if skipped:
        warnings.warn(
            f"Skipped {len(skipped)} tickers (no price data): "
            f"{', '.join(skipped[:10])}{'...' if len(skipped) > 10 else ''}"
        )
    
    if skipped_short_history:
        years_req = min_history_days / 252
        print(f"Filtered out {len(skipped_short_history)} tickers with < {years_req:.0f} years of history")

    if not results:
        raise RuntimeError("No tickers had sufficient data for scoring.")

    # Build DataFrame
    factor_df = pd.DataFrame(results).set_index("ticker")
    factor_cols = [
        "sharpe", "sortino", "information_ratio", 
        "upside_capture", "downside_capture", "batting_average",
        "tracking_error", "max_drawdown", "expense_ratio", "turnover"
    ]

    # Normalize factors (only those present)
    available_cols = [c for c in factor_cols if c in factor_df.columns]
    normalized_df = normalize_factors(factor_df[available_cols])

    # Compute composite score
    composite_scores = compute_composite_score(normalized_df, config.weights)

    # Build output DataFrame
    output_df = factor_df.copy()
    output_df["composite_score"] = composite_scores
    
    # Add ticker names from cache
    ticker_names = get_cached_ticker_names()
    output_df["name"] = output_df.index.map(lambda t: ticker_names.get(t, ""))
    
    output_df = output_df.sort_values("composite_score", ascending=False)

    # Select top N
    top_n_tickers = output_df.head(config.top_n).index.tolist()

    return output_df, top_n_tickers


def format_screener_results(
    scores_df: pd.DataFrame,
    top_n: int,
    show_all: bool = False,
    show_names: bool = True,
) -> str:
    """Format screener results for display."""
    display_df = scores_df if show_all else scores_df.head(top_n)
    
    has_names = "name" in display_df.columns and show_names

    lines = [f"Top {min(top_n, len(display_df))} tickers by composite score:\n"]
    
    # Helper to format values
    def fmt(val, fmt_str, suffix=""):
        if pd.isna(val):
            return "N/A"
        return f"{val:{fmt_str}}{suffix}"
    
    if has_names:
        lines.append(
            f"{'Ticker':<6} {'Name':<24} {'Score':>5} {'Sharpe':>6} {'Sortn':>5} "
            f"{'IR':>5} {'Up%':>5} {'Dn%':>5} {'Bat%':>4} {'TE':>4} {'MDD':>5} {'ER%':>5} {'TO%':>5}"
        )
        lines.append("-" * 115)
    else:
        lines.append(
            f"{'Ticker':<8} {'Score':>7} {'Sharpe':>7} {'Sortino':>7} "
            f"{'IR':>6} {'Up%':>6} {'Dn%':>6} {'Bat%':>5} {'TE':>5} {'MDD':>6} {'ER%':>6} {'TO%':>6}"
        )
        lines.append("-" * 95)

    for ticker, row in display_df.iterrows():
        sharpe = fmt(row.get('sharpe'), '.2f')
        sortino = fmt(row.get('sortino'), '.2f')
        ir = fmt(row.get('information_ratio'), '.2f')
        up_cap = fmt(row.get('upside_capture'), '.0f')
        dn_cap = fmt(row.get('downside_capture'), '.0f')
        bat_avg = fmt(row.get('batting_average'), '.0f')
        te = fmt(row.get('tracking_error'), '.1f')
        mdd = fmt(row.get('max_drawdown'), '.0%') if pd.notna(row.get('max_drawdown')) else "N/A"
        er = fmt(row.get('expense_ratio'), '.2f') if pd.notna(row.get('expense_ratio')) else "N/A"
        to = fmt(row.get('turnover'), '.0f') if pd.notna(row.get('turnover')) else "N/A"

        if has_names:
            name = str(row.get('name', ''))[:24] if pd.notna(row.get('name', '')) else ''
            lines.append(
                f"{ticker:<6} {name:<24} {row['composite_score']:>5.2f} {sharpe:>6} {sortino:>5} "
                f"{ir:>5} {up_cap:>5} {dn_cap:>5} {bat_avg:>4} {te:>4} {mdd:>5} {er:>5} {to:>5}"
            )
        else:
            lines.append(
                f"{ticker:<8} {row['composite_score']:>7.3f} {sharpe:>7} {sortino:>7} "
                f"{ir:>6} {up_cap:>6} {dn_cap:>6} {bat_avg:>5} {te:>5} {mdd:>6} {er:>6} {to:>6}"
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entry Point (standalone usage)
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    universe_help = (
        "Universe(s) to screen. Indices: sp500, sp100, nasdaq100, dowjones, tsx60. "
        "ETFs: etf (top 100), etf50, etf200, etf-all, etf-equity, etf-bond, etf-sector. "
        "Crypto: crypto (top 50), crypto100. Curated: bond, gold."
    )

    parser = argparse.ArgumentParser(
        description="Screen and rank tickers by factor-weighted score using online data sources.",
    )
    parser.add_argument(
        "--universe",
        nargs="+",
        default=["sp500"],
        choices=SUPPORTED_UNIVERSES,
        help=universe_help,
    )
    parser.add_argument(
        "--list-universes",
        action="store_true",
        help="List all available universes and exit.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Number of top tickers to select (default: 20).",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="SPY",
        help="Benchmark ticker for relative metrics (default: SPY).",
    )
    
    # Weight arguments for each factor
    parser.add_argument(
        "--sharpe-weight",
        type=float,
        default=0.15,
        help="Weight for Sharpe ratio factor (default: 0.15).",
    )
    parser.add_argument(
        "--sortino-weight",
        type=float,
        default=0.15,
        help="Weight for Sortino ratio factor (default: 0.15).",
    )
    parser.add_argument(
        "--ir-weight",
        type=float,
        default=0.10,
        help="Weight for Information Ratio factor (default: 0.10).",
    )
    parser.add_argument(
        "--upside-capture-weight",
        type=float,
        default=0.10,
        help="Weight for Upside Capture Ratio (default: 0.10).",
    )
    parser.add_argument(
        "--downside-capture-weight",
        type=float,
        default=-0.10,
        help="Weight for Downside Capture Ratio (negative = lower is better, default: -0.10).",
    )
    parser.add_argument(
        "--batting-avg-weight",
        type=float,
        default=0.10,
        help="Weight for Batting Average (default: 0.10).",
    )
    parser.add_argument(
        "--tracking-error-weight",
        type=float,
        default=-0.05,
        help="Weight for Tracking Error (negative = lower is better, default: -0.05).",
    )
    parser.add_argument(
        "--max-drawdown-weight",
        type=float,
        default=-0.15,
        help="Weight for Maximum Drawdown (negative = less negative is better, default: -0.15).",
    )
    parser.add_argument(
        "--expense-ratio-weight",
        type=float,
        default=-0.05,
        help="Weight for Expense Ratio (negative = lower is better, default: -0.05).",
    )
    parser.add_argument(
        "--turnover-weight",
        type=float,
        default=0.0,
        help="Weight for Portfolio Turnover (negative = lower is better, default: 0.0). "
             "Note: Turnover data not available from yfinance for most ETFs.",
    )
    parser.add_argument(
        "--risk-lookback-years",
        type=str,
        default="5",
        help="Years of data for risk metrics. Use 'max' for full history (default: 5).",
    )
    parser.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.02,
        help="Annual risk-free rate (default: 0.02).",
    )
    parser.add_argument(
        "--output-tickers-only",
        action="store_true",
        help="Output only the ticker symbols (for piping to optimizer).",
    )
    parser.add_argument(
        "--min-history-years",
        type=float,
        default=None,
        help="Minimum years of price history required (e.g., 10 for ETFs). "
             "Tickers with less history are filtered out.",
    )

    args = parser.parse_args()

    # Handle --list-universes
    if args.list_universes:
        print("Available universes:\n")
        print("Online sources (fetched dynamically):")
        print("  sp500      - S&P 500 constituents (Wikipedia)")
        print("  sp100      - S&P 100 constituents (Wikipedia)")
        print("  nasdaq100  - NASDAQ 100 constituents (Wikipedia)")
        print("  dowjones   - Dow Jones Industrial Average (Wikipedia)")
        print("  tsx60      - S&P/TSX 60 Canadian stocks (Wikipedia)")
        print("  crypto     - Top 50 cryptocurrencies (CoinGecko)")
        print("  crypto100  - Top 100 cryptocurrencies (CoinGecko)")
        print("\nETF sources - by AUM ranking (curated, most reliable):")
        print("  etf        - Top 100 ETFs by AUM")
        print("  etf50      - Top 50 ETFs by AUM")
        print("  etf200     - Top 200 ETFs by AUM")
        print("\nETF sources - NASDAQ API (full listing):")
        print("  etf-nasdaq - 500 ETFs from NASDAQ")
        print("  etf-all    - ~2000 ETFs from NASDAQ")
        print("\nETF sources - by category (curated):")
        print("  etf-equity - Equity ETFs (~90 tickers)")
        print("  etf-sector - Sector ETFs (~45 tickers)")
        print("\nMassive API sources (requires MASSIVE_API_KEY env var):")
        print("  massive-etf    - All ETFs (~2000)")
        print("  massive-stocks - All common stocks (~5000)")
        print("  massive-all    - All tickers (~10000)")
        print("\nMassive API - ETF by category:")
        print("  massive-etf-equity        - Equity ETFs (S&P, total market, etc.)")
        print("  massive-etf-bond          - Bond ETFs (treasury, corporate, etc.)")
        print("  massive-etf-commodity     - Commodity ETFs (gold, oil, etc.)")
        print("  massive-etf-real-estate   - Real estate / REIT ETFs")
        print("  massive-etf-international - International / emerging market ETFs")
        print("  massive-etf-sector        - Sector ETFs (tech, healthcare, etc.)")
        print("\nCurated static lists:")
        print("  bond       - Bond ETFs (~35 tickers)")
        print("  gold       - Gold & precious metals ETFs (~15 tickers)")
        raise SystemExit(0)

    weights = ScoringWeights(
        sharpe=args.sharpe_weight,
        sortino=args.sortino_weight,
        information_ratio=args.ir_weight,
        upside_capture=args.upside_capture_weight,
        downside_capture=args.downside_capture_weight,
        batting_average=args.batting_avg_weight,
        tracking_error=args.tracking_error_weight,
        max_drawdown=args.max_drawdown_weight,
        expense_ratio=args.expense_ratio_weight,
        turnover=args.turnover_weight,
    )

    # Parse risk lookback - 'max' means use all available history
    if args.risk_lookback_years.lower() == "max":
        risk_lookback_days = None  # Signal to use full history
    else:
        risk_lookback_days = int(float(args.risk_lookback_years) * 252)

    config = ScreenerConfig(
        universes=args.universe,
        weights=weights,
        top_n=args.top_n,
        risk_lookback_days=risk_lookback_days,
        risk_free_rate=args.risk_free_rate,
        min_history_years=args.min_history_years,
        benchmark=args.benchmark,
    )

    try:
        scores_df, top_tickers = screen_universe(config)
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)

    if args.output_tickers_only:
        print(" ".join(top_tickers))
    else:
        print(format_screener_results(scores_df, args.top_n))
        print(f"\nSelected tickers: {' '.join(top_tickers)}")


if __name__ == "__main__":
    main()
