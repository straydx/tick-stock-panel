"""ELTDX(通达信 7709 行情直连) 内置数据源 provider。

方法签名对齐 custom.GenericHTTPProvider / tickflow_provider, 插件被 loader 扫描
注册后各 service 无需改动即可路由。

实现数据集:
  - realtime    A 股全市场快照(0x044d 股票池, 600 只/批)
  - depth5      五档盘口(0x0547 单次 ≤100 码)
  - daily       A 股/ETF/指数日K, 原始价(adjust=None), 批量取数
  - adj_factor  除权因子: GBBQ 类别 1 事件 + 本地收盘价配价, 交易所公式推导, 涨跌停自检
  - minute      1 分钟K(batch 取数, 约 93 个交易日历史, 原始价)
  - full_minute 全量分钟: 修复轮 get_intraday_batch(当日窗口) + 增量轮 get_intraday_latest
未声明 financial → provider_has_dataset 为 False, 自动回退 TickFlow。

单位与口径 (CONTRIBUTING §3, 2026-12 ELTDX 3.3.7 实测, 不可凭字段名推断):
  - 快照 total_hand 已是手、amount 已是元, 零换算(实测与日K volume_lots / amount 一致)。
  - 快照 change_pct 是百分数值(-0.082 表示 -0.082%)→ 本层一律用价格重算小数制,
    不采用原生字段, 避免单位歧义。
  - 快照 time_raw 实测不可解析(7 位乱码, 解出 14:94:57 非法) → 回退本地 epoch ms;
    五档 QuoteRefreshRecord.update_time_raw 是合法 6 位 HHMMSS, 正常解析。
  - 日K volume_lots 实测可为小数(966968.8) → math.floor 转 int 手; amount 已是元。
  - 日K time 带 Asia/Shanghai tzinfo → 取 .date()。
  - 分钟 bar_time="start" 才落在 09:31~15:00; "end" 会推出 15:01 越界, 故固定 start。
  - GBBQ 类别 1: c1=每十股现金分红, c2=配股价格, c3=每十股送转股数, c4=每十股配股数
    → 前三个 ÷10 转每股口径后进 _ref_price, 与 tdxquant 的 Bonus/ShareBonus/Allotment 同语义。
"""

from __future__ import annotations

import importlib.util
import logging
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import polars as pl

from app.data_providers.base import ProviderRequestError
from app.plugins.eltdx.client import (
    BARS_BATCH,
    DEPTH_BATCH,
    GBBQ_BATCH,
    PAGE_MAX,
    SNAPSHOT_BATCH,
    EltdxSession,
    canonical,
)

try:  # eltdx 缺失时本模块仍需可导入, 由 availability() 给出安装提示
    from eltdx.exceptions import EltdxError
except ImportError:  # pragma: no cover - 后端默认依赖, 正常不会走到

    class EltdxError(Exception):
        """占位异常: eltdx 未安装, availability() 已拦截, 取数路径不可达。"""


# ELTDX 抛 EltdxError/OSError; 库的分页上限与内部校验抛裸 RuntimeError, 一并归为取数失败
_FETCH_ERRORS = (EltdxError, OSError, RuntimeError)

logger = logging.getLogger(__name__)

# 只声明真实提供的数据集; 其余数据集 provider_has_dataset 返回 False → 回退 tickflow
_DATASETS = ("realtime", "depth5", "daily", "adj_factor", "minute", "full_minute")
_ASSET_TYPES = ("stock", "etf", "index")

_DAILY_MAX_PAGES = 4  # 日K 分页上限 4×800=3200 根(≈13 年), 足够覆盖项目深窗口
_MINUTE_MAX_PAGES = 30  # 分钟分页上限 30×800=24000 根(≈100 交易日)
_DAILY_MAX_BARS = PAGE_MAX * _DAILY_MAX_PAGES
_MINUTE_MAX_BARS = PAGE_MAX * _MINUTE_MAX_PAGES
_MINUTE_BARS_PER_DAY = 240  # A 股 1m 一交易日根数

_MINUTE_OUTPUT_ROWS = 100_000  # 输出合并控制写放大
_MINUTE_OUTPUT_SYMBOLS = 50
_ADJ_BACKDAYS = 30  # 推导因子时向前找"除权日前收盘"的回看天数(容忍长期停牌)
_ADJ_FUTURE_DAYS = 15  # 未来已公告事件窗口: 无前收盘自然跳过, 滚动增量轮补上
_BEIJING = ZoneInfo("Asia/Shanghai")
_MINUTE_HISTORY_DAYS = 93  # 实测 1m 深历史 22320 根 / 240 = 93 个交易日

_DAILY_SCHEMA = {
    "symbol": pl.String,
    "date": pl.Date,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Int64,
    "amount": pl.Float64,
}
_ADJ_SCHEMA = {
    "symbol": pl.String,
    "trade_date": pl.Date,
    "ex_factor": pl.Float64,
    "dividend": pl.Float64,
    "bonus": pl.Float64,
    "allot": pl.Float64,
    "allot_price": pl.Float64,
    "prev_close": pl.Float64,
}
_MINUTE_SCHEMA = {
    "symbol": pl.String,
    "datetime": pl.Datetime("us"),
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
    "amount": pl.Float64,
}


class EltdxProviderError(ProviderRequestError):
    """ELTDX 取数失败(连接/协议/解析)。历史类方法必须抛此异常, 不得静默返回空。"""


# ---- 可用性检测 ----
def _parse_version(text: str) -> tuple[int, ...] | None:
    """'3.3.7' → (3, 3, 7)。无法解析返回 None(不据此判定不可用)。"""
    try:
        parts = [int(p) for p in str(text).split(".")[:3]]
    except (TypeError, ValueError):
        return None
    return tuple(parts) if parts else None


def availability() -> tuple[bool, str]:
    """依赖是否就绪。不抛异常(loader 的 _call_check 直接取返回值)。"""
    if importlib.util.find_spec("eltdx") is None:
        return False, "eltdx 未安装(后端默认依赖, 请在后端执行 uv sync 后重载插件)"
    try:
        from eltdx import __version__ as _v

        parsed = _parse_version(_v)
        if parsed is not None and parsed < (3, 3, 7):
            return False, f"eltdx {_v} 版本过低(需要 >=3.3.7, 请 uv sync 后重载插件)"
    except Exception as exc:  # noqa: BLE001 — 版本读取失败不影响可用性判定
        logger.debug("ELTDX 版本读取失败(忽略): %s", exc)
    return True, "ok"


@dataclass
class _EltdxConfig:
    """provider.config: 只需提供 .datasets(capability 路由按它判断)。"""

    name: str = "eltdx"
    display_name: str = "ELTDX (通达信行情直连)"
    datasets: dict = field(default_factory=lambda: dict.fromkeys(_DATASETS))
    path: None = None
    builtin: bool = True


# ---- 通用小工具 ----
def _to_float(value) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _decode_hhmmss(raw, fallback_ms: int) -> int:
    """6 位 HHMMSS(北京墙钟) + 今日北京日期 → epoch ms; 不可解析回退本地时钟。

    ELTDX 快照 time_raw 实测为 7~8 位乱码, 经 6 位合法性校验后自然落到 fallback;
    五档 update_time_raw 是合法 6 位, 正常解析。
    """
    text = str(raw if raw is not None else "").strip()
    if not text.isdigit() or len(text) not in (6, 8):
        return fallback_ms
    hhmmss = text[:6]
    hh, mm, ss = int(hhmmss[:2]), int(hhmmss[2:4]), int(hhmmss[4:6])
    if hh > 23 or mm > 59 or ss > 59:
        return fallback_ms
    now_bj = datetime.now(_BEIJING)
    try:
        stamp = datetime(now_bj.year, now_bj.month, now_bj.day, hh, mm, ss, tzinfo=_BEIJING)
    except ValueError:
        return fallback_ms
    return int(stamp.timestamp() * 1000)


def _ref_price(
    prev_close: float, dividend: float, bonus: float, allot: float, allot_price: float
) -> float | None:
    """交易所除权参考价: (P - D + AR·AP) / (1 + S + AR), 四舍五入(half-up)保留 2 位。"""
    denom = 1.0 + bonus + allot
    if denom <= 0:
        return None
    x = (prev_close - dividend + allot * allot_price) / denom
    return math.floor(x * 100 + 0.5) / 100


def _price_limit(symbol: str) -> float:
    """按代码前缀给涨跌停幅度(自检容差用): 创业板/科创板 20%, 北交所 30%, 主板 10%。"""
    code = symbol.split(".")[0]
    if code.startswith(("300", "301", "302", "688", "689")):
        return 0.20
    if code.startswith(("8", "4", "92")):
        return 0.30
    return 0.10


def _bar_dt(value) -> datetime | None:
    """KlineBar.time → 北京墙钟 naive; 非 datetime 返回 None。"""
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is not None:
        return value.astimezone(_BEIJING).replace(tzinfo=None)
    return value


def _daily_plan(start_d: date | None, end_d: date) -> tuple[int, int | None, int | None]:
    """窗口 → (单页根数, 目标总根数, 分页页数上限)。

    交易日≈自然日×5/7, 加停牌与新股冗余; 超过单页 800 根时由 client 按 start
    偏移向前翻页到目标根数(库的 all_pages 撞上限会抛错, 深历史老股必踩)。
    """
    need = (
        _DAILY_MAX_BARS
        if start_d is None
        else max(30, int((end_d - start_d).days * 5 / 7) + 20)
    )
    need = max(1, min(need, _DAILY_MAX_BARS))
    if need <= PAGE_MAX:
        return need, None, None
    return PAGE_MAX, need, math.ceil(need / PAGE_MAX)


def _minute_plan(start_dt: datetime | None, end_dt: datetime) -> tuple[int, int | None, int | None]:
    """分钟窗口 → (单页根数, 目标总根数, 分页页数上限)。"""
    span_days = (end_dt.date() - start_dt.date()).days if start_dt else 30
    need = max(_MINUTE_BARS_PER_DAY, int(span_days * 5 / 7 * _MINUTE_BARS_PER_DAY) + 480)
    need = max(1, min(need, _MINUTE_MAX_BARS))
    if need <= PAGE_MAX:
        return need, None, None
    return PAGE_MAX, need, math.ceil(need / PAGE_MAX)


# ---- 行映射 ----
def _map_snapshot_row(snap, fallback_ms: int) -> dict | None:
    """QuoteSnapshot → 内部 realtime record(15 字段)。无价格则丢弃, 不伪造。"""
    symbol = canonical(getattr(snap, "full_code", ""))
    if symbol is None:
        return None
    last = _to_float(getattr(snap, "last_price", None))
    prev = _to_float(getattr(snap, "pre_close_price", None))
    if last is not None and last <= 0:
        last = None  # 0 不是合法成交价(停牌/未开盘), 视为未提供
    if prev is not None and prev <= 0:
        prev = None
    if last is None and prev is None:
        return None

    change_amount = last - prev if (last is not None and prev is not None) else None
    # 与 quote_service 推导同口径: 小数制, 不乘 100
    change_pct = change_amount / prev if (change_amount is not None and prev) else None

    return {
        "symbol": symbol,
        "name": None,  # 快照无名称, 由下游 instruments 维表关联
        "last_price": last,
        "prev_close": prev,
        "open": _to_float(getattr(snap, "open_price", None)),
        "high": _to_float(getattr(snap, "high_price", None)),
        "low": _to_float(getattr(snap, "low_price", None)),
        "volume": int(getattr(snap, "total_hand", 0) or 0),  # 已是手
        "amount": _to_float(getattr(snap, "amount", None)),  # 已是元
        "change_pct": change_pct,
        "change_amount": change_amount,
        "amplitude": None,  # 快照未提供, 不启发式造数
        "turnover_rate": None,  # 需股本口径(§3.4), 交给 enriched 管道
        "timestamp": _decode_hhmmss(getattr(snap, "time_raw", None), fallback_ms),
        "session": None,
    }


def _depth_entry(record, fallback_ms: int) -> dict | None:
    """QuoteRefreshRecord → 标准盘口字典。量单位手(原生即手), 价格 float, 一档→五档。"""
    buy = tuple(getattr(record, "buy_levels", ()) or ())
    sell = tuple(getattr(record, "sell_levels", ()) or ())
    if not buy and not sell:
        return None
    bid_prices = [_to_float(level.price) for level in buy]
    ask_prices = [_to_float(level.price) for level in sell]
    dead = (None, 0.0)
    if all(p in dead for p in bid_prices) and all(p in dead for p in ask_prices):
        return None  # 全零档位 = 无盘口(停牌/未开盘)
    return {
        "bid_prices": bid_prices,
        "bid_volumes": [int(level.volume or 0) for level in buy],
        "ask_prices": ask_prices,
        "ask_volumes": [int(level.volume or 0) for level in sell],
        "timestamp": _decode_hhmmss(getattr(record, "update_time_raw", None), fallback_ms),
    }


def _daily_rows(symbol: str, series, start_d: date | None, end_d: date) -> list[dict]:
    """KlineSeries → 日K行(原始价, volume 手, amount 元)。"""
    out: list[dict] = []
    for bar in getattr(series, "bars", ()) or ():
        dt = _bar_dt(getattr(bar, "time", None))
        if dt is None:
            continue
        day = dt.date()
        if day > end_d or (start_d is not None and day < start_d):
            continue
        volume = _to_float(getattr(bar, "volume_lots", None))
        out.append({
            "symbol": symbol,
            "date": day,
            "open": _to_float(bar.open),
            "high": _to_float(bar.high),
            "low": _to_float(bar.low),
            "close": _to_float(bar.close),
            "volume": math.floor(volume) if volume is not None else None,
            "amount": _to_float(getattr(bar, "amount", None)),
        })
    out.sort(key=lambda row: row["date"])
    return out


def _minute_rows(
    symbol: str,
    series,
    start_dt: datetime | None,
    end_dt: datetime | None,
    *,
    today_only: date | None = None,
) -> list[dict]:
    """KlineSeries → 分钟行(datetime 北京墙钟 naive, volume 手, amount 元)。"""
    out: list[dict] = []
    for bar in getattr(series, "bars", ()) or ():
        dt = _bar_dt(getattr(bar, "time", None))
        if dt is None:
            continue
        if today_only is not None and dt.date() != today_only:
            continue
        if end_dt is not None and dt > end_dt:
            continue
        if start_dt is not None and dt < start_dt:
            continue
        out.append({
            "symbol": symbol,
            "datetime": dt,
            "open": _to_float(bar.open),
            "high": _to_float(bar.high),
            "low": _to_float(bar.low),
            "close": _to_float(bar.close),
            "volume": _to_float(getattr(bar, "volume_lots", None)),
            "amount": _to_float(getattr(bar, "amount", None)),
        })
    out.sort(key=lambda row: row["datetime"])
    return out


# ---- 复权与时间小工具 ----
def _naive_beijing(value: datetime | None) -> datetime | None:
    """带时区的时间统一转北京墙钟 naive(K线返回列同口径, 便于窗口比较)。"""
    if value is None:
        return None
    if value.tzinfo is not None:
        return value.astimezone(_BEIJING).replace(tzinfo=None)
    return value


def _event_date(record) -> date | None:
    """CapitalChangeRecord.date → date; 不可解析返回 None(整条事件丢弃)。"""
    value = getattr(record, "date", None)
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return None


def _event_amount(record, idx: int) -> float:
    """GBBQ 类别 1 的 c1..c4(每 10 股口径原值)。优先 c*_value, 回退 c*_float, 再缺按 0。"""
    raw = _to_float(getattr(record, f"c{idx}_value", None))
    if raw is None:
        raw = _to_float(getattr(record, f"c{idx}_float", None))
    return raw if raw is not None else 0.0


def _closes_from_rows(rows: list[dict]) -> dict[date, float]:
    """日K行 → {交易日: 原始收盘价}(除权前收盘选取与涨跌停自检共用)。"""
    out: dict[date, float] = {}
    for row in rows:
        close = row.get("close")
        if row.get("date") is not None and close is not None:
            out[row["date"]] = close
    return out


def _factor_rows(
    symbol: str,
    events: list,
    closes: dict[date, float],
    start_d: date | None,
    end_d: date,
) -> list[dict]:
    """GBBQ 类别 1 事件 → ex_factor 行(单事件比值, 非累积)+ 事件明细(每股口径)。

    单个事件无法计算(配价缺失/自检不过)只跳过该事件并告警;
    整批拉取失败必须由调用方上抛, 不能表现为"该股无除权"。
    """
    days = sorted(closes)
    rows: list[dict] = []
    for ev in events:
        exd = _event_date(ev)
        if exd is None or exd > end_d + timedelta(days=_ADJ_FUTURE_DAYS):
            continue
        if start_d is not None and exd < start_d:
            continue
        # GBBQ 类别 1 每 10 股口径 → 每股: c1=现金分红, c2=配股价, c3=送转股数, c4=配股数
        # 原生是 float32(2.5760000228881834), 统一收到 6 位小数避免把二进制噪声落库
        dividend = round(_event_amount(ev, 1) / 10.0, 6)
        allot_price = round(_event_amount(ev, 2), 6)
        bonus = round(_event_amount(ev, 3) / 10.0, 6)
        allot = round(_event_amount(ev, 4) / 10.0, 6)
        prev_days = [d for d in days if d < exd]
        if not prev_days:
            continue  # 日K窗口未覆盖(远古事件或未来已公告事件), 滚动增量轮补上
        p = closes[prev_days[-1]]
        ref = _ref_price(p, dividend, bonus, allot, allot_price)
        if ref is None or ref <= 0:
            logger.warning(
                "ELTDX 除权因子: %s %s 参考价无法计算(P=%s D=%s S=%s AR=%s AP=%s), 跳过",
                symbol, exd, p, dividend, bonus, allot, allot_price,
            )
            continue
        factor = p / ref
        ex_days = [d for d in days if d >= exd]
        if ex_days:  # 自检: 错误因子会令复权后除权日涨跌幅超出板限
            ret = closes[ex_days[0]] / (p / factor) - 1.0
            if abs(ret) > _price_limit(symbol) + 0.02:
                logger.warning(
                    "ELTDX 除权因子自检剔除 %s %s: 复权后除权日涨跌幅 %.1f%% 超出涨跌停",
                    symbol, exd, ret * 100,
                )
                continue
        rows.append({
            "symbol": symbol,
            "trade_date": exd,
            "ex_factor": factor,
            "dividend": dividend,
            "bonus": bonus,
            "allot": allot,
            "allot_price": allot_price if allot_price > 0 else None,
            "prev_close": p,
        })
    return rows


def _preview_head(df: pl.DataFrame, limit: int = 5) -> dict:
    """取前若干行并转 JSON 可序列化(date/datetime → ISO 字符串)。"""
    head = df.head(limit).to_dicts()
    for row in head:
        for key, value in list(row.items()):
            if isinstance(value, (date, datetime)):
                row[key] = value.isoformat()
    return {"rows": df.height, "columns": df.columns, "preview": head}


class EltdxProvider:
    """通达信行情直连数据源。realtime/depth5/daily/minute 均为批量取数。"""

    name = "eltdx"
    builtin = True
    minute_history_days = _MINUTE_HISTORY_DAYS

    def __init__(self) -> None:
        self.config = _EltdxConfig()
        self._session = EltdxSession()
        self.last_realtime_meta: dict | None = None

    def close(self) -> None:  # loader 重建注册表时对每个 provider 调用
        self._session.close()

    def _reset(self, reason: str) -> None:
        """连接级失败后重建 TCP 会话; 不清池的话后续每批都会撞同一个断流。"""
        logger.warning("ELTDX 连接重置(%s)", reason)
        self._session.close()

    # ---- realtime ----
    def get_realtime(self) -> list[dict]:
        """全市场实时快照 → 内部 realtime records。失败软返回空列表(不阻断轮询)。"""
        self.last_realtime_meta = None
        try:
            universe = self._session.stock_universe()
        except _FETCH_ERRORS as exc:
            self._reset(f"股票池枚举失败: {exc}")
            self.last_realtime_meta = {
                "requested": 0,
                "received": 0,
                "failed_batches": 1,
                "total_batches": 1,
                "errors": [f"股票池枚举失败: {exc}"],
            }
            return []

        fallback_ms = int(time.time() * 1000)
        records: list[dict] = []
        dropped = failed_batches = 0
        total_batches = math.ceil(len(universe) / SNAPSHOT_BATCH) if universe else 0
        batch_errors: list[str] = []
        for i in range(0, len(universe), SNAPSHOT_BATCH):
            codes = universe[i : i + SNAPSHOT_BATCH]
            batch_no = i // SNAPSHOT_BATCH + 1
            try:
                rows = self._session.snapshot_batch(codes)
            except _FETCH_ERRORS as exc:
                failed_batches += 1
                batch_errors.append(f"第{batch_no}批({len(codes)}只): {exc}")
                logger.warning("ELTDX 快照批次失败(%d 只, 第 %d 批): %s", len(codes), batch_no, exc)
                self._reset(f"快照第 {batch_no} 批: {exc}")
                continue
            for snap in rows:
                rec = _map_snapshot_row(snap, fallback_ms)
                if rec is not None:
                    records.append(rec)
                else:
                    dropped += 1
        self.last_realtime_meta = {
            "requested": len(universe),
            "received": len(records),
            "failed_batches": failed_batches,
            "total_batches": total_batches,
            "errors": batch_errors,
        }
        if failed_batches:
            logger.warning("ELTDX 快照 %d/%d 批失败, 本轮仅返回 %d 条",
                           failed_batches, total_batches, len(records))
        elif not records and universe:
            logger.warning("ELTDX 实时行情本轮 0 条(请求 %d 只), 疑似连接或协议异常", len(universe))
        elif dropped:
            logger.info("ELTDX 实时行情拉取完成: %d 条(丢弃 %d 行无价快照)", len(records), dropped)
        return records

    def get_realtime_symbols(
        self, symbols: list[str], *, asset_type: str = "stock"
    ) -> list[dict] | None:
        """定向行情(自选/监控标的补拉)。失败返回已拿到的部分或 None。"""
        records: list[dict] = []
        fallback_ms = int(time.time() * 1000)
        for i in range(0, len(symbols), SNAPSHOT_BATCH):
            batch = symbols[i : i + SNAPSHOT_BATCH]
            try:
                rows = self._session.snapshot_batch(batch)
            except _FETCH_ERRORS as exc:
                logger.warning("ELTDX 定向行情补拉失败: %s", exc)
                self._reset(f"定向行情: {exc}")
                return records or None
            for snap in rows:
                rec = _map_snapshot_row(snap, fallback_ms)
                if rec is not None:
                    records.append(rec)
        return records

    def get_realtime_indices(self, symbols: list[str]) -> list[dict] | None:
        """指数实时快照。ELTDX 原生直接支持指数代码(000001.SH → sh000001), 无需别名映射。

        失败返回 None 保留上轮有效缓存, 成功但无数据返回 []。
        """
        wanted = [s for s in dict.fromkeys(symbols) if s]
        if not wanted:
            return []
        try:
            rows = self._session.snapshot_batch(wanted)
        except _FETCH_ERRORS as exc:
            logger.warning("ELTDX 指数行情拉取失败: %s", exc)
            self._reset(f"指数行情: {exc}")
            return None
        fallback_ms = int(time.time() * 1000)
        records = [rec for rec in (_map_snapshot_row(snap, fallback_ms) for snap in rows) if rec]
        logger.info("ELTDX 指数行情拉取完成: %d 条(请求 %d 只)", len(records), len(wanted))
        return records

    # ---- daily ----
    def get_daily(
        self,
        symbols: list[str],
        start_time: datetime | None,
        end_time: datetime | None,
        asset_type: str = "stock",
        on_chunk_done: Callable[[int, int], None] | None = None,
    ) -> pl.DataFrame:
        """日K → 内部契约(原始价, volume 手, amount 元)。"""
        chunks = [
            df
            for df in self.iter_daily(
                symbols,
                start_time=start_time,
                end_time=end_time,
                asset_type=asset_type,
                on_chunk_done=on_chunk_done,
            )
            if not df.is_empty()
        ]
        return (
            pl.concat(chunks, how="diagonal_relaxed")
            if chunks
            else pl.DataFrame(schema=_DAILY_SCHEMA)
        )

    def iter_daily(
        self,
        symbols: list[str],
        start_time: datetime | None,
        end_time: datetime | None,
        asset_type: str = "stock",
        on_chunk_done: Callable[[int, int], None] | None = None,
    ) -> Iterator[pl.DataFrame]:
        """批量拉日K(100 只/批), 窗口超出单页 800 根时自动走分页。

        实测 ELTDX 原生支持 A股/ETF/指数日K(sh510300 / sh000001 均直接返回),
        故三种 asset_type 都真实提供; 其它类别空手而归交上层回退。
        """
        if not symbols or asset_type not in _ASSET_TYPES:
            if on_chunk_done:
                on_chunk_done(0, 0)
            return
        start_d = start_time.date() if start_time else None
        end_d = end_time.date() if end_time else datetime.now(_BEIJING).date()
        count, max_bars, max_pages = _daily_plan(start_d, end_d)
        total = len(symbols)
        for i in range(0, total, BARS_BATCH):
            batch = symbols[i : i + BARS_BATCH]
            batch_no = i // BARS_BATCH + 1
            try:
                series_map = self._session.bars_batch(
                    batch,
                    period="day",
                    count=count,
                    max_bars=max_bars,
                    max_pages=max_pages,
                )
            except _FETCH_ERRORS as exc:
                # 历史类失败必须上抛: 静默返回空会被任务层当成"该批标的无行情"
                self._reset(f"日K第 {batch_no} 批: {exc}")
                raise EltdxProviderError(
                    f"ELTDX 日K拉取失败(第 {batch_no} 批, {len(batch)} 只): {exc}"
                ) from exc
            for symbol in batch:
                series = series_map.get(symbol)
                if series is None:
                    continue  # 退市/无效代码, ELTDX 返空 series 不抛
                rows = _daily_rows(symbol, series, start_d, end_d)
                if not rows:
                    continue
                if start_d is not None and rows[0]["date"] > start_d:
                    logger.info(
                        "ELTDX 日K %s: 仅覆盖到 %s(窗口起点 %s 更早的数据不在返回内)",
                        symbol, rows[0]["date"], start_d,
                    )
                yield pl.DataFrame(rows, schema=_DAILY_SCHEMA)
            if on_chunk_done:
                on_chunk_done(min(i + BARS_BATCH, total), total)

    # ---- adj_factor ----
    def get_adj_factors(
        self,
        symbols: list[str],
        start_time: datetime | None,
        end_time: datetime | None,
        asset_type: str = "stock",
        on_chunk_done: Callable[[int, int], None] | None = None,
    ) -> pl.DataFrame:
        """除权因子 → 内部契约(symbol/trade_date/ex_factor 单事件比值, 非累积)。

        数据链: GBBQ 股本变迁(类别 1 = 除权除息, 每 10 股口径 ÷10 转每股)
        → 同批标的批量取日K拿到现成原始收盘价 → 交易所公式推导 → 涨跌停自检剔除。
        同时输出事件明细列(dividend/bonus/allot/allot_price/prev_close, 每股口径)。
        ETF/指数无 GBBQ 除权语义, asset_type 仅接受 stock, 其余空手而归还上层回退。
        未来已公告事件无前收盘自然跳过, 滚动增量窗口会补上。
        """
        if not symbols or asset_type != "stock":
            if on_chunk_done:
                on_chunk_done(0, 0)
            return pl.DataFrame(schema=_ADJ_SCHEMA)
        start_d = start_time.date() if start_time else None
        end_d = end_time.date() if end_time else datetime.now(_BEIJING).date()
        horizon = end_d + timedelta(days=_ADJ_FUTURE_DAYS)
        total = len(symbols)
        out_rows: list[dict] = []
        for i in range(0, total, GBBQ_BATCH):
            batch = symbols[i : i + GBBQ_BATCH]
            batch_no = i // GBBQ_BATCH + 1
            try:
                events_map = self._session.gbbq_batch(batch)
            except _FETCH_ERRORS as exc:
                # 失败不能当作「该股无除权」: 抛出让任务层标记失败, 整轮不写入残缺因子
                self._reset(f"股本变迁第 {batch_no} 批: {exc}")
                raise EltdxProviderError(
                    f"ELTDX 除权事件拉取失败(第 {batch_no} 批, {len(batch)} 只): {exc}"
                ) from exc
            relevant: dict[str, list] = {}
            for symbol in batch:
                events = [
                    ev
                    for ev in events_map.get(symbol, ())
                    if getattr(ev, "category", None) == 1 and _event_date(ev) is not None
                ]
                if not events:
                    continue
                events.sort(key=_event_date)
                # 只留窗口相关事件: 既定配价窗口, 也省掉无谓的深分页日K
                events = [
                    ev
                    for ev in events
                    if _event_date(ev) <= horizon
                    and (start_d is None or _event_date(ev) >= start_d)
                ]
                if events:
                    relevant[symbol] = events
            if relevant:
                earliest = min(_event_date(evs[0]) for evs in relevant.values())
                close_start = earliest - timedelta(days=_ADJ_BACKDAYS)
                count, max_bars, max_pages = _daily_plan(close_start, end_d)
                try:
                    series_map = self._session.bars_batch(
                        list(relevant),
                        period="day",
                        count=count,
                        max_bars=max_bars,
                        max_pages=max_pages,
                    )
                except _FETCH_ERRORS as exc:
                    self._reset(f"除权配价第 {batch_no} 批: {exc}")
                    raise EltdxProviderError(
                        f"ELTDX 除权配价日K失败(第 {batch_no} 批, {len(relevant)} 只): {exc}"
                    ) from exc
                for symbol, events in relevant.items():
                    series = series_map.get(symbol)
                    if series is None:
                        continue
                    closes = _closes_from_rows(_daily_rows(symbol, series, close_start, end_d))
                    out_rows.extend(_factor_rows(symbol, events, closes, start_d, end_d))
            if on_chunk_done:
                on_chunk_done(min(i + GBBQ_BATCH, total), total)
        if not out_rows:
            return pl.DataFrame(schema=_ADJ_SCHEMA)
        return (
            pl.DataFrame(out_rows, schema=_ADJ_SCHEMA)
            .unique(subset=["symbol", "trade_date"], keep="last")
            .sort(["symbol", "trade_date"])
        )

    # ---- minute / full_minute ----
    def get_minute(
        self,
        symbols: list[str],
        start_time: datetime | None,
        end_time: datetime | None,
        asset_type: str = "stock",
        freq: str = "1m",
        on_chunk_done: Callable[[int, int], None] | None = None,
    ) -> pl.DataFrame:
        """分钟K → 内部契约(symbol/datetime 北京墙钟 naive/ohlcv/volume 手/amount 元)。"""
        chunks = list(
            self.iter_minute(
                symbols,
                start_time=start_time,
                end_time=end_time,
                asset_type=asset_type,
                freq=freq,
                on_chunk_done=on_chunk_done,
            )
        )
        parts = [df for df in chunks if not df.is_empty()]
        return (
            pl.concat(parts, how="diagonal_relaxed")
            if parts
            else pl.DataFrame(schema=_MINUTE_SCHEMA)
        )

    def iter_minute(
        self,
        symbols: list[str],
        start_time: datetime | None,
        end_time: datetime | None,
        asset_type: str = "stock",
        freq: str = "1m",
        on_chunk_done: Callable[[int, int], None] | None = None,
    ) -> Iterator[pl.DataFrame]:
        """批量拉 1 分钟K(100 只/批), 实测 1m 深历史约 93 个交易日。

        bar_time 固定 "start"(默认值): 实测 "end" 会把 15:00 那根推成 15:01 越界。
        freq 仅支持 1m(ELTDX 有 5m 等档位, 但项目契约按 1m 路由), 其余空手而归。
        """
        if not symbols or asset_type not in _ASSET_TYPES or freq != "1m":
            if on_chunk_done:
                on_chunk_done(0, 0)
            return
        start_dt = _naive_beijing(start_time)
        end_dt = _naive_beijing(end_time) or datetime.now(_BEIJING).replace(tzinfo=None)
        count, max_bars, max_pages = _minute_plan(start_dt, end_dt)
        total = len(symbols)
        parts: list[pl.DataFrame] = []
        pending_rows = 0
        for i in range(0, total, BARS_BATCH):
            batch = symbols[i : i + BARS_BATCH]
            batch_no = i // BARS_BATCH + 1
            try:
                series_map = self._session.bars_batch(
                    batch,
                    period="1m",
                    count=count,
                    max_bars=max_bars,
                    max_pages=max_pages,
                )
            except _FETCH_ERRORS as exc:
                self._reset(f"分钟K第 {batch_no} 批: {exc}")
                raise EltdxProviderError(
                    f"ELTDX 分钟K拉取失败(第 {batch_no} 批, {len(batch)} 只): {exc}"
                ) from exc
            for symbol in batch:
                series = series_map.get(symbol)
                if series is None:
                    continue
                rows = _minute_rows(symbol, series, start_dt, end_dt)
                if not rows:
                    continue
                part = pl.DataFrame(rows, schema=_MINUTE_SCHEMA)
                if parts and pending_rows + part.height > _MINUTE_OUTPUT_ROWS:
                    yield pl.concat(parts, how="diagonal_relaxed")
                    parts, pending_rows = [], 0
                parts.append(part)
                pending_rows += part.height
                if len(parts) >= _MINUTE_OUTPUT_SYMBOLS or pending_rows >= _MINUTE_OUTPUT_ROWS:
                    yield pl.concat(parts, how="diagonal_relaxed")
                    parts, pending_rows = [], 0
            if on_chunk_done:
                on_chunk_done(min(i + BARS_BATCH, total), total)
        if parts:
            yield pl.concat(parts, how="diagonal_relaxed")

    def get_intraday_batch(
        self, symbols: list[str], count: int = 300, asset_type: str = "stock"
    ) -> pl.DataFrame:
        """全量分钟修复轮: 批量取 count 根 1m, 只保留今日行。

        count 模式天然带前一日余量, 按 today_only 过滤; 100 只/批,
        全市场一轮调用量约为逐标的源的 1/50。
        """
        if not symbols or asset_type not in _ASSET_TYPES:
            return pl.DataFrame(schema=_MINUTE_SCHEMA)
        today = datetime.now(_BEIJING).date()
        fetch = max(_MINUTE_BARS_PER_DAY, min(int(count), 480)) + _MINUTE_BARS_PER_DAY
        total = len(symbols)
        out: list[pl.DataFrame] = []
        failures = 0
        first_error = ""
        for i in range(0, total, BARS_BATCH):
            batch = symbols[i : i + BARS_BATCH]
            batch_no = i // BARS_BATCH + 1
            try:
                series_map = self._session.bars_batch(batch, period="1m", count=fetch)
            except _FETCH_ERRORS as exc:
                failures += len(batch)
                first_error = first_error or str(exc)
                logger.warning("ELTDX 修复轮第 %d 批失败(%d 只): %s", batch_no, len(batch), exc)
                self._reset(f"分钟修复轮第 {batch_no} 批: {exc}")
                continue
            for symbol in batch:
                series = series_map.get(symbol)
                if series is None:
                    continue
                rows = _minute_rows(symbol, series, None, None, today_only=today)
                if rows:
                    out.append(pl.DataFrame(rows, schema=_MINUTE_SCHEMA))
        if failures:
            logger.warning(
                "ELTDX 修复轮: %d/%d 只标的失败 (首个错误: %s)", failures, total, first_error
            )
        return (
            pl.concat(out, how="diagonal_relaxed")
            if out
            else pl.DataFrame(schema=_MINUTE_SCHEMA)
        )

    def get_intraday_latest(self, symbols: list[str] | None = None, count: int = 3) -> pl.DataFrame:
        """全量分钟稳态增量轮: 每只标的最新 count 根 1m(symbols 缺省 = 全市场股票池)。

        失败批次跳过(增量轮下一轮自愈), 空轮由调用方按空处理。
        """
        targets = list(symbols) if symbols else []
        if not targets:
            try:
                targets = self._session.stock_universe()
            except _FETCH_ERRORS as exc:
                logger.warning("ELTDX 增量轮股票池枚举失败: %s", exc)
                self._reset(f"增量轮股票池: {exc}")
                return pl.DataFrame(schema=_MINUTE_SCHEMA)
        count = max(1, min(int(count), 30))
        total = len(targets)
        out: list[pl.DataFrame] = []
        failures = 0
        first_error = ""
        for i in range(0, total, BARS_BATCH):
            batch = targets[i : i + BARS_BATCH]
            batch_no = i // BARS_BATCH + 1
            try:
                series_map = self._session.bars_batch(batch, period="1m", count=count)
            except _FETCH_ERRORS as exc:
                failures += len(batch)
                first_error = first_error or str(exc)
                logger.warning("ELTDX 增量轮第 %d 批失败(%d 只): %s", batch_no, len(batch), exc)
                self._reset(f"分钟增量轮第 {batch_no} 批: {exc}")
                continue
            for symbol in batch:
                series = series_map.get(symbol)
                if series is None:
                    continue
                rows = _minute_rows(symbol, series, None, None)
                if rows:
                    out.append(pl.DataFrame(rows, schema=_MINUTE_SCHEMA))
            if (i + BARS_BATCH) % 1000 < BARS_BATCH:
                logger.info("ELTDX 增量轮进度: %d/%d", min(i + BARS_BATCH, total), total)
        if failures:
            logger.warning(
                "ELTDX 增量轮: %d/%d 只标的失败 (首个错误: %s)", failures, total, first_error
            )
        return (
            pl.concat(out, how="diagonal_relaxed")
            if out
            else pl.DataFrame(schema=_MINUTE_SCHEMA)
        )

    # ---- depth5 ----
    def get_depth_batch(self, symbols: list[str]) -> dict[str, dict]:
        """五档盘口 → {symbol: 标准盘口字典}。量单位手(原生即手), 价格转 float。"""
        out: dict[str, dict] = {}
        fallback_ms = int(time.time() * 1000)
        total = len(symbols)
        for i in range(0, total, DEPTH_BATCH):
            batch = symbols[i : i + DEPTH_BATCH]
            batch_no = i // DEPTH_BATCH + 1
            try:
                records = self._session.depth_batch(batch)
            except _FETCH_ERRORS as exc:
                logger.warning("ELTDX 五档批次失败(第 %d 批, %d 只): %s", batch_no, len(batch), exc)
                self._reset(f"五档第 {batch_no} 批: {exc}")
                continue
            for record in records:
                symbol = canonical(getattr(record, "full_code", ""))
                if symbol is None:
                    continue
                entry = _depth_entry(record, fallback_ms)
                if entry is not None:
                    out[symbol] = entry
        return out

    # ---- instruments ----
    def get_instruments(self, asset_type: str = "stock") -> list[dict]:
        """标的维表 → tickflow Instrument 形状的行, 供 instrument_sync 复用 flatten。

        ELTDX 目录只给代码/名称/类别, 没有上市日、股本、最小变动价位, 故 ext 全 None:
        由 instrument_sync._preserve_instrument_fields 用既有 parquet 补齐,
        绝不能用 null 覆盖(否则 turnover_rate / 市值全空, 策略筛不出标的)。
        """
        if asset_type not in _ASSET_TYPES:
            return []
        try:
            rows = self._session.instruments(asset_type)
        except _FETCH_ERRORS as exc:
            logger.warning("ELTDX 标的维表拉取失败(%s): %s", asset_type, exc)
            self._reset(f"标的维表 {asset_type}: {exc}")
            raise EltdxProviderError(f"ELTDX 标的维表拉取失败({asset_type}): {exc}") from exc
        out: list[dict] = []
        for item in rows:
            symbol = canonical(getattr(item, "full_code", ""))
            if symbol is None:
                continue
            code, _, suffix = symbol.partition(".")
            out.append({
                "symbol": symbol,
                "name": getattr(item, "name", None) or None,
                "code": code,
                "exchange": suffix,
                "region": None,
                "type": asset_type,
                "ext": {
                    "listing_date": None,
                    "total_shares": None,
                    "float_shares": None,
                    "tick_size": None,
                    "limit_up": None,
                    "limit_down": None,
                },
            })
        logger.info("ELTDX 标的维表(%s): %d 行", asset_type, len(out))
        return out

    # ---- 设置页试拉 ----
    def test_dataset(self, dataset: str, symbols: list[str] | None = None) -> dict:
        """设置页「试拉」: 只做单次探测, 失败把原因原样回给前端。"""
        if dataset in ("daily", "adj_factor"):
            syms = [s for s in (symbols or [])][:3] or ["000001.SZ"]
            now = datetime.now()
            try:
                if dataset == "daily":
                    df = self.get_daily(syms, now - timedelta(days=30), now)
                else:
                    df = self.get_adj_factors(syms, now - timedelta(days=365), now)
            except _FETCH_ERRORS as exc:
                return {"provider": self.name, "dataset": dataset, "rows": 0, "error": str(exc)}
            return {"provider": self.name, "dataset": dataset, **_preview_head(df)}
        if dataset in ("minute", "full_minute"):
            syms = [s for s in (symbols or [])][:3] or ["600519.SH"]
            try:
                end = datetime.now()
                df = (
                    self.get_intraday_batch(syms)
                    if dataset == "full_minute"
                    else self.get_minute(syms, end - timedelta(days=3), end)
                )
            except _FETCH_ERRORS as exc:
                return {"provider": self.name, "dataset": dataset, "rows": 0, "error": str(exc)}
            return {"provider": self.name, "dataset": dataset, **_preview_head(df)}
        if dataset in ("realtime", "depth5"):
            syms = [s for s in (symbols or [])][:5] or ["600519.SH", "000001.SZ"]
            fallback_ms = int(time.time() * 1000)
            try:
                if dataset == "realtime":
                    snaps = self._session.snapshot_batch(syms)
                    head = [
                        rec
                        for rec in (_map_snapshot_row(s, fallback_ms) for s in snaps)
                        if rec is not None
                    ]
                    return {
                        "provider": self.name,
                        "dataset": dataset,
                        "rows": len(head),
                        "columns": list(head[0].keys()) if head else [],
                        "preview": head[:5],
                    }
                records = self._session.depth_batch(syms)
            except _FETCH_ERRORS as exc:
                return {"provider": self.name, "dataset": dataset, "rows": 0, "error": str(exc)}
            depths: dict[str, dict] = {}
            for record in records:
                symbol = canonical(getattr(record, "full_code", ""))
                if symbol is None:
                    continue
                entry = _depth_entry(record, fallback_ms)
                if entry is not None:
                    depths[symbol] = entry
            return {
                "provider": self.name,
                "dataset": dataset,
                "rows": len(depths),
                "columns": [
                    "symbol", "bid_prices", "bid_volumes",
                    "ask_prices", "ask_volumes", "timestamp",
                ],
                "preview": [{"symbol": c, **d} for c, d in list(depths.items())[:5]],
            }
        return {
            "provider": self.name,
            "dataset": dataset,
            "rows": 0,
            "error": f"eltdx 插件未接入 {dataset} 数据集(自动回退 TickFlow)",
        }


__all__ = ["EltdxProvider", "EltdxProviderError", "availability"]

