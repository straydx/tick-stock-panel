"""ELTDX(通达信 7709 行情直连) 客户端封装。

ELTDX 是通达信行情服务器的原生协议实现(Rust 扩展 wheel, cp310-abi3),
TCP 直连 7709 行情端口, **无需 API Key**。本模块只负责三件事:

1. 连接生命周期(惰性建连、进程内单例、close 时释放 Rust worker 线程);
2. 代码格式互转 —— 项目内 `000001.SZ` / `600519.SH` / `430047.BJ`,
   ELTDX 用 `sz000001` / `sh600519` / `bj430047`;
3. 批次切分的原子取数方法(快照 / 五档 / K线 / 股本变迁)。

字段口径与单位换算全部在 provider.py 处理, 这里只透传原生模型。

分批规模是实测的并发安全阈值(ELTDX 3.3.7, 2026-12-07 复测):
  - `quotes.get_snapshots` 600 只/批 376ms; 800 只触发
    `ConnectionClosedError: 7709 TCP stream closed during response wait`
  - `quotes.get_depth` 单次 0x0547 请求上限 100 码(库内硬限制)
  - `bars.get` 批量 100 只 1m×300 根 2.5s / 日K 全历史 2.9s; 400 只开始
    线性放大(8.3s), 故取 100
  - `corporate.capital_changes` 库默认 75 码/批, 300 只 230ms
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # eltdx 为后端默认依赖, 运行期由 _client_cls() 惰性导入
    from eltdx import TdxClient

logger = logging.getLogger(__name__)

SNAPSHOT_BATCH = 600
DEPTH_BATCH = 100
BARS_BATCH = 100
GBBQ_BATCH = 75

PAGE_MAX = 800  # bars.get 单页上限(库内 MAX_KLINE_PAGE_SIZE)
_CACHE_TTL_S = 12 * 3600.0  # 股票池/合约维表缓存

_SUFFIX_BY_EXCHANGE = {"sh": "SH", "sz": "SZ", "bj": "BJ"}
_EXCHANGE_BY_CATEGORY = {"stock": "a_share", "etf": "etf", "index": "index"}


def _guess_exchange(code: str) -> str:
    """无交易所后缀时按代码段推断(北交所先判, 92 开头属北交所新股)。"""
    if code.startswith(("92", "4", "8")):
        return "bj"
    if code.startswith(("6", "9")):
        # 6xx = 沪主板/科创, 9xx = 沪 B 股
        return "sh"
    return "sz"


def to_eltdx(symbol: str) -> str | None:
    """项目标准代码 → ELTDX 代码。无法识别时返回 None(不猜)。"""
    text = (symbol or "").strip().lower()
    if not text:
        return None
    if "." in text:
        code, _, suffix = text.partition(".")
        code = code.strip()
        if not code.isdigit():
            return None
        exchange = suffix.strip()
        if exchange not in _SUFFIX_BY_EXCHANGE:
            exchange = _guess_exchange(code)
        return f"{exchange}{code}"
    # 已是 sz000001 形态(先判前缀: 带字母时 isdigit 为假, 顺序颠倒会把原生代码全判死)
    if text[:2] in _SUFFIX_BY_EXCHANGE and text[2:].isdigit():
        return text
    if not text.isdigit():
        return None
    return f"{_guess_exchange(text)}{text}"


def from_eltdx(full_code: str) -> str | None:
    """ELTDX 代码 → 项目标准代码。无法识别时返回 None(不猜)。"""
    text = (full_code or "").strip().lower()
    if len(text) < 8:
        return None
    exchange, code = text[:2], text[2:]
    suffix = _SUFFIX_BY_EXCHANGE.get(exchange)
    if suffix is None or not code.isdigit():
        return None
    return f"{code}.{suffix}"


def _client_cls():
    """惰性取 TdxClient 类: 未安装 eltdx 时本模块仍可导入, 由 availability() 报安装提示。"""
    from eltdx import TdxClient

    return TdxClient


def canonical(full_code: str) -> str | None:
    """原生返回的代码统一转项目口径; 已带后缀的直接归一。"""
    text = (full_code or "").strip()
    if not text:
        return None
    native = to_eltdx(text)
    return from_eltdx(native) if native else None


def _normalize_codes(codes: list[str]) -> list[str]:
    """项目代码 → ELTDX 代码, 去重保序, 无法识别的直接丢弃(不猜)。"""
    out: list[str] = []
    seen: set[str] = set()
    for code in codes or ():
        native = to_eltdx(code)
        if native is None or native in seen:
            continue
        seen.add(native)
        out.append(native)
    return out


class EltdxSession:
    """TdxClient 的薄封装: 惰性建连 + 批次原语。

    线程安全: 建连与关闭持锁; 取数本身由 Rust 侧连接池并发处理,
    本层不额外加锁(否则会把批量取数串行化)。
    """

    def __init__(self, *, timeout: float = 8.0) -> None:
        self._timeout = timeout
        self._client: TdxClient | None = None
        self._lock = threading.RLock()
        self._universe: list[str] = []
        self._universe_at = 0.0
        self._instruments: dict[str, list[Any]] = {}
        self._instruments_at: dict[str, float] = {}

    # ---- 生命周期 ----
    def _get(self):
        with self._lock:
            if self._client is None:
                self._client = _client_cls()(timeout=self._timeout)
            return self._client

    def close(self) -> None:
        with self._lock:
            client, self._client = self._client, None
            self._universe, self._universe_at = [], 0.0
            self._instruments, self._instruments_at = {}, {}
        if client is not None:
            try:
                client.close()
            except Exception as exc:  # noqa: BLE001 — 关闭失败不影响换源
                logger.warning("ELTDX 连接关闭失败: %s", exc)

    # ---- 标的池 / 维表 ----
    def stock_universe(self) -> list[str]:
        """全 A 代码(项目口径, 带交易所后缀)。12h 缓存, 避免每轮重复枚举。"""
        now = time.time()
        if self._universe and now - self._universe_at < _CACHE_TTL_S:
            return list(self._universe)
        rows = self._get().codes.latest_stock_list()
        out = [s for s in (from_eltdx(getattr(item, "full_code", "")) for item in rows) if s]
        if out:
            self._universe, self._universe_at = out, now
        return list(out)

    def instruments(self, asset_type: str = "stock") -> list[Any]:
        """标的维表(SecurityCode 行, 含 name/category)。按资产类别 12h 缓存。"""
        category = _EXCHANGE_BY_CATEGORY.get(asset_type, "a_share")
        now = time.time()
        cached = self._instruments.get(category)
        if cached and now - self._instruments_at.get(category, 0.0) < _CACHE_TTL_S:
            return list(cached)
        rows = [item for item in self._get().codes.all_markets()
                if getattr(item, "category", None) == category]
        if rows:
            self._instruments[category] = rows
            self._instruments_at[category] = now
        return rows

    # ---- 报表原语 ----
    def snapshot_batch(self, codes: list[str]) -> list[Any]:
        """单批快照(≤ SNAPSHOT_BATCH)。缺失代码跳过, 不抛 MissingCodesError。"""
        native = _normalize_codes(codes)
        if not native:
            return []
        return list(self._get().quotes.get_snapshots(native, on_missing="skip") or [])

    def depth_batch(self, codes: list[str]) -> list[Any]:
        """单批五档(≤ DEPTH_BATCH)。返回 QuoteRefreshRecord 列表。"""
        native = _normalize_codes(codes)
        if not native:
            return []
        page = self._get().quotes.get_depth(native)
        return list(getattr(page, "records", ()) or ())

    def bars_batch(
        self,
        codes: list[str],
        *,
        period: str = "day",
        count: int = PAGE_MAX,
        max_bars: int | None = None,
        max_pages: int | None = None,
    ) -> dict[str, Any]:
        """单批 K 线 → {项目代码: KlineSeries}。缺失代码返回空 series, 不抛。

        深历史自行翻页: 库的 ``all_pages`` 只在翻到空页时才停, 撞上 ``max_pages``
        会抛 RuntimeError —— 上市十几年的老股(如 000001.SZ 8000+ 根)在限定根数
        取数时必踩。故先批量取首屏, 再对不足的代码按 ``start`` 偏移向前翻页,
        累计到 ``max_bars`` 根即止。
        """
        native = _normalize_codes(codes)
        if not native:
            return {}
        raw = self._get().bars.get(
            native,
            period=period,
            count=max(1, min(int(count), PAGE_MAX)),
            adjust=None,
        )
        items = raw.items() if isinstance(raw, dict) else [(None, raw)]
        out: dict[str, Any] = {}
        for key, series in items:
            symbol = canonical(getattr(series, "full_code", "") or str(key or ""))
            if symbol is None:
                continue
            out[symbol] = self._deepen(series, period=period, max_bars=max_bars, max_pages=max_pages)
        return out

    def _deepen(self, series: Any, *, period: str, max_bars: int | None, max_pages: int | None):
        """把首屏 K 线补到 max_bars 根(页序新→旧, 合并时反转页序保持时间升序)。"""
        if max_bars is None or max_bars <= 0:
            return series
        got = len(getattr(series, "bars", ()) or ())
        code = getattr(series, "full_code", None)
        if got == 0 or got >= max_bars or not code:
            return series
        pages, parts = 1, [tuple(series.bars)]
        while got < max_bars and (max_pages is None or pages < max_pages):
            page = self._get().bars.get(code, period=period, start=got, count=PAGE_MAX, adjust=None)
            bars = tuple(getattr(page, "bars", ()) or ())
            if not bars:
                break
            parts.append(bars)
            got += len(bars)
            pages += 1
        if len(parts) == 1:
            return series
        merged = tuple(bar for part in reversed(parts) for bar in part)
        return replace(series, request_count=len(merged), bars=merged, raw_payload=b"")

    def gbbq_batch(self, codes: list[str]) -> dict[str, tuple]:
        """单批股本变迁(除权除息事件) → {项目代码: records 元组}。"""
        native = _normalize_codes(codes)
        if not native:
            return {}
        raw = self._get().corporate.capital_changes(native, batch_size=GBBQ_BATCH)
        blocks = getattr(raw, "blocks", None)
        if blocks is None:
            blocks = (raw,)
        out: dict[str, tuple] = {}
        for block in blocks:
            symbol = canonical(getattr(block, "full_code", ""))
            if symbol is not None:
                out[symbol] = tuple(getattr(block, "records", ()) or ())
        return out


__all__ = [
    "BARS_BATCH",
    "DEPTH_BATCH",
    "GBBQ_BATCH",
    "PAGE_MAX",
    "SNAPSHOT_BATCH",
    "EltdxSession",
    "canonical",
    "from_eltdx",
    "to_eltdx",
]