"""ELTDX provider 契约与单位标准化测试。

不依赖真实网络: 用假 EltdxSession 返回实测形态的快照/五档/K线/股本变迁, 验证
字段映射、单位口径 (CONTRIBUTING §3: ELTDX 原生 volume 已是手、amount 已是元、
change_pct 原生是百分数故一律按价格重算小数制)、日K/分钟窗口过滤与分页、
除权因子推导 (GBBQ 每十股口径 ÷10 + 交易所公式 half-up + 涨跌停自检)、
能力声明 (未声明 financial → 回退 tickflow)、维表 ext 全 None 交给
instrument_sync 补全、loader 注册与设置页试拉。
"""

from __future__ import annotations

import math
import sys
import types
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from app.plugins.eltdx import client as ec
from app.plugins.eltdx import provider as ep
from app.plugins.eltdx.provider import EltdxProvider, EltdxProviderError

_BJ = ZoneInfo("Asia/Shanghai")


# ---- 假会话: 只提供 provider 用到的属性, 不建任何 TCP 连接 ----


class _FakeSession:
    """按预置字典返回原生形态对象, 记录调用参数供分页/分批断言。

    fail 里的方法名会抛 EltdxError(模拟断流); fail_bars_at / fail_depth_at
    按批次序号(1 起)失败, 用于覆盖"部分批次失败"的降级路径。
    """

    def __init__(
        self,
        *,
        universe=(),
        snapshots=None,
        depths=None,
        bars=None,
        gbbq=None,
        instruments=None,
        fail=(),
        fail_bars_at=(),
        fail_depth_at=(),
    ):
        self.universe = list(universe)
        self.snapshots = snapshots or {}
        self.depths = depths or {}
        self.bars = bars or {}
        self.gbbq = gbbq or {}
        self.instruments_map = instruments or {}
        self.fail = set(fail)
        self.fail_bars_at = set(fail_bars_at)
        self.fail_depth_at = set(fail_depth_at)
        self.calls: list[dict] = []
        self.closed = 0

    # -- 通用 --
    def _boom(self, name: str):
        raise ep.EltdxError(f"{name} 断流")

    def close(self) -> None:
        self.closed += 1

    # -- 取数原语 --
    def stock_universe(self) -> list[str]:
        self.calls.append({"m": "universe"})
        if "universe" in self.fail:
            self._boom("股票池")
        return list(self.universe)

    def snapshot_batch(self, codes: list[str]) -> list:
        self.calls.append({"m": "snapshot", "codes": list(codes)})
        if "snapshot" in self.fail:
            self._boom("快照")
        out = []
        for code in codes:
            out.extend(self.snapshots.get(code, []))
        return out

    def depth_batch(self, codes: list[str]) -> list:
        batch_no = sum(1 for c in self.calls if c["m"] == "depth") + 1
        self.calls.append({"m": "depth", "codes": list(codes)})
        if "depth" in self.fail or batch_no in self.fail_depth_at:
            self._boom("五档")
        return [r for code in codes for r in self.depths.get(code, [])]

    def bars_batch(self, codes: list[str], **kwargs):
        batch_no = sum(1 for c in self.calls if c["m"] == "bars") + 1
        self.calls.append({"m": "bars", "codes": list(codes), **kwargs})
        if "bars" in self.fail or batch_no in self.fail_bars_at:
            self._boom("K线")
        return {code: self.bars[code] for code in codes if code in self.bars}

    def gbbq_batch(self, codes: list[str]) -> dict:
        self.calls.append({"m": "gbbq", "codes": list(codes)})
        if "gbbq" in self.fail:
            self._boom("股本变迁")
        return {code: tuple(self.gbbq[code]) for code in codes if code in self.gbbq}

    def instruments(self, asset_type: str = "stock") -> list:
        self.calls.append({"m": "instruments", "asset_type": asset_type})
        if "instruments" in self.fail:
            self._boom("维表")
        return list(self.instruments_map.get(asset_type, ()))


def _provider(fake: _FakeSession) -> EltdxProvider:
    p = EltdxProvider()
    p._session = fake
    return p


def _calls(fake: _FakeSession, method: str) -> list[dict]:
    """取某种原语的调用记录, 供分批/分页/窗口参数断言。"""
    return [c for c in fake.calls if c["m"] == method]


# ---- 原生对象替身(provider 只按属性取值) ----


def _snap(
    full_code: str = "sz000001",
    *,
    last: float | None = 12.0,
    prev: float | None = 11.9,
    open_: float | None = 11.95,
    high: float | None = 12.10,
    low: float | None = 11.85,
    hand: int = 123456,
    amount: float | None = 1.50e8,
    time_raw=None,
):
    return SimpleNamespace(
        full_code=full_code,
        last_price=last,
        pre_close_price=prev,
        open_price=open_,
        high_price=high,
        low_price=low,
        total_hand=hand,
        amount=amount,
        time_raw=time_raw,
    )


def _level(price: float, volume: int):
    return SimpleNamespace(price=price, volume=volume)


def _depth_record(full_code: str = "sz000001", *, time_raw="150000", dead: bool = False):
    if dead:
        bids = [_level(0.0, 0) for _ in range(5)]
        asks = [_level(0.0, 0) for _ in range(5)]
    else:
        bids = [_level(12.0 - i * 0.01, 100 * (i + 1)) for i in range(5)]
        asks = [_level(12.01 + i * 0.01, 50 * (i + 1)) for i in range(5)]
    return SimpleNamespace(
        full_code=full_code,
        buy_levels=tuple(bids),
        sell_levels=tuple(asks),
        update_time_raw=time_raw,
    )


def _bar(
    when: datetime,
    close: float,
    *,
    lots: float | None = 1000.0,
    amount: float | None = 1.0e7,
    spread: float = 0.05,
):
    return SimpleNamespace(
        time=when,
        open=close - spread,
        high=close + spread,
        low=close - spread,
        close=close,
        volume_lots=lots,
        amount=amount,
    )


def _series(full_code: str, bars: list):
    return SimpleNamespace(full_code=full_code, bars=tuple(bars))


def _gbbq_event(
    when: date,
    *,
    cat: int = 1,
    c1: float = 0.0,
    c2: float = 0.0,
    c3: float = 0.0,
    c4: float = 0.0,
    full_code: str = "sz000001",
):
    """GBBQ 记录替身: c1..c4 为每十股口径原值(与 CapitalChangeRecord.c*_value 同义)。"""
    return SimpleNamespace(
        full_code=full_code,
        category=cat,
        date=when,
        c1_value=c1,
        c2_value=c2,
        c3_value=c3,
        c4_value=c4,
    )


def _inst(full_code: str, name: str, category: str = "a_share"):
    return SimpleNamespace(full_code=full_code, name=name, category=category)


def _day(y: int, m: int, d: int) -> datetime:
    """日K bar 时间: 北京 15:00 带 tzinfo(实测 ELTDX 返回形态)。"""
    return datetime(y, m, d, 15, 0, tzinfo=_BJ)


def _minute(y: int, m: int, d: int, hh: int, mm: int) -> datetime:
    return datetime(y, m, d, hh, mm, tzinfo=_BJ)


# ---- 代码互转 (client) ----


def test_code_conversion_both_directions():
    """项目口径 ↔ ELTDX 口径, 两个方向都必须通(单边通会让原生代码全被丢弃)。"""
    assert ec.to_eltdx("000001.SZ") == "sz000001"
    assert ec.to_eltdx("600519.SH") == "sh600519"
    assert ec.to_eltdx("430047.BJ") == "bj430047"
    assert ec.from_eltdx("sz000001") == "000001.SZ"
    assert ec.from_eltdx("bj430047") == "430047.BJ"
    # canonical 收到原生格式必须能回到项目口径(快照/五档/维表全靠它)
    assert ec.canonical("sz000001") == "000001.SZ"
    assert ec.canonical("000001.SZ") == "000001.SZ"
    assert ec.canonical("sh000001") == "000001.SH"
    assert ec.canonical("") is None
    assert ec.canonical("bogus") is None


def test_to_eltdx_guesses_exchange_for_bare_code():
    assert ec.to_eltdx("600519") == "sh600519"
    assert ec.to_eltdx("000001") == "sz000001"
    assert ec.to_eltdx("830799") == "bj830799"
    assert ec.to_eltdx("920001") == "bj920001"
    assert ec.to_eltdx("") is None
    assert ec.to_eltdx("abc") is None


def test_normalize_codes_dedupes_and_drops_invalid():
    assert ec._normalize_codes(["000001.SZ", "000001.SZ", "600519.SH", "bogus"]) == [
        "sz000001",
        "sh600519",
    ]


# ---- realtime: 单位与字段映射 ----


def test_realtime_units_are_native_lots_and_yuan():
    """实测口径: total_hand 已是手、amount 已是元, 一个乘法都不能加。"""
    fake = _FakeSession(universe=["000001.SZ"], snapshots={"000001.SZ": [_snap()]})
    p = _provider(fake)
    recs = p.get_realtime()
    assert len(recs) == 1
    r = recs[0]
    assert r["symbol"] == "000001.SZ"
    assert r["volume"] == 123456  # 手, 零换算(1245.67 万股会变 1.2 亿)
    assert r["amount"] == pytest.approx(1.50e8)
    assert r["last_price"] == 12.0
    assert r["prev_close"] == 11.9
    assert r["change_amount"] == pytest.approx(0.1)
    assert r["change_pct"] == pytest.approx((12.0 - 11.9) / 11.9)  # 小数制
    assert r["amplitude"] is None and r["turnover_rate"] is None  # 交 enriched 管道
    assert r["name"] is None  # 快照无名称, 由维表关联
    assert r["session"] is None


def test_realtime_change_pct_recomputed_not_native_percent():
    """原生 change_pct 是百分数, 本层必须按价格重算, 不得直采。"""
    snap = _snap(last=11.0, prev=10.0)
    snap.change_pct = -0.082  # 原生字段(百分数值), provider 不应读取它
    fake = _FakeSession(universe=["000001.SZ"], snapshots={"000001.SZ": [snap]})
    rec = _provider(fake).get_realtime()[0]
    assert rec["change_pct"] == pytest.approx(0.1)


def test_realtime_timestamp_falls_back_when_time_raw_garbage():
    """快照 time_raw 实测是 7~8 位乱码 → 回退本地 epoch ms, 不伪造 14:94:57。"""
    before = int(datetime.now().timestamp() * 1000)
    fake = _FakeSession(
        universe=["000001.SZ"],
        snapshots={"000001.SZ": [_snap(time_raw="1494257")]},
    )
    rec = _provider(fake).get_realtime()[0]
    after = int(datetime.now().timestamp() * 1000)
    assert before <= rec["timestamp"] <= after


def test_realtime_timestamp_parsed_from_valid_hhmmss():
    fake = _FakeSession(
        universe=["000001.SZ"],
        snapshots={"000001.SZ": [_snap(time_raw="143025")]},
    )
    rec = _provider(fake).get_realtime()[0]
    parsed = datetime.fromtimestamp(rec["timestamp"] / 1000, _BJ)
    assert parsed.strftime("%H%M%S") == "143025"


def test_realtime_drops_rows_without_price():
    """last/prev 全缺或为 0 视为无行情, 丢弃而不是补 0(否则会污染涨跌幅)。"""
    fake = _FakeSession(
        universe=["000001.SZ", "600519.SH", "300750.SZ"],
        snapshots={
            "000001.SZ": [_snap(last=0.0, prev=0.0)],
            "600519.SH": [_snap("sh600519", last=None, prev=None)],
            "300750.SZ": [_snap("sz300750", last=200.0, prev=0.0)],
        },
    )
    recs = _provider(fake).get_realtime()
    assert [r["symbol"] for r in recs] == ["300750.SZ"]
    assert recs[0]["change_pct"] is None  # prev 无效 → 不算涨跌幅


def test_realtime_meta_counts_batches(monkeypatch):
    monkeypatch.setattr(ep, "SNAPSHOT_BATCH", 2)
    codes = [f"00000{i}.SZ" for i in range(1, 6)]
    fake = _FakeSession(
        universe=codes, snapshots={c: [_snap(ec.to_eltdx(c))] for c in codes}
    )
    p = _provider(fake)
    assert len(p.get_realtime()) == 5
    assert p.last_realtime_meta == {
        "requested": 5,
        "received": 5,
        "failed_batches": 0,
        "total_batches": 3,
        "errors": [],
    }


def test_realtime_soft_failure_returns_empty_with_meta():
    """轮询类失败软返回空, 但 meta 必须留痕(market_access 据此判断是否全盘失败)。"""
    fake = _FakeSession(universe=["000001.SZ"], fail={"snapshot"})
    p = _provider(fake)
    assert p.get_realtime() == []
    assert p.last_realtime_meta["failed_batches"] == 1
    assert p.last_realtime_meta["total_batches"] == 1
    assert "断流" in p.last_realtime_meta["errors"][0]
    assert fake.closed == 1  # 断流后重建会话, 避免后续批次撞同一个池


def test_realtime_universe_failure_returns_empty():
    fake = _FakeSession(fail={"universe"})
    p = _provider(fake)
    assert p.get_realtime() == []
    assert p.last_realtime_meta["requested"] == 0
    assert "股票池" in p.last_realtime_meta["errors"][0]


def test_realtime_empty_universe_keeps_meta_clean():
    p = _provider(_FakeSession(universe=[]))
    assert p.get_realtime() == []
    assert p.last_realtime_meta["requested"] == 0
    assert p.last_realtime_meta["total_batches"] == 0
    assert p.last_realtime_meta["failed_batches"] == 0


# ---- realtime: 定向与指数 ----


def test_realtime_symbols_returns_partial_on_failure():
    fake = _FakeSession(
        universe=["000001.SZ"],
        snapshots={"000001.SZ": [_snap()]},
    )
    p = _provider(fake)
    recs = p.get_realtime_symbols(["000001.SZ"])
    assert recs and recs[0]["symbol"] == "000001.SZ"

    fake.fail = {"snapshot"}
    assert p.get_realtime_symbols(["000001.SZ"]) is None  # 一条没拿到 → None 保留旧缓存


def test_realtime_indices_uses_native_codes_without_alias_map():
    """实测 ELTDX 直接支持指数代码(000001.SH → sh000001), 不需要别名映射表。"""
    fake = _FakeSession(
        snapshots={"000001.SH": [_snap("sh000001", last=3600.0, prev=3618.69, hand=455226318)]}
    )
    recs = _provider(fake).get_realtime_indices(["000001.SH"])
    assert recs and recs[0]["symbol"] == "000001.SH"
    assert recs[0]["volume"] == 455226318  # 指数成交量同为手
    assert fake.calls[0]["codes"] == ["000001.SH"]


def test_realtime_indices_empty_request_and_failure():
    p = _provider(_FakeSession())
    assert p.get_realtime_indices([]) == []
    assert p.get_realtime_indices(["", ""]) == []

    fake = _FakeSession(snapshots={"000001.SH": [_snap("sh000001")]}, fail={"snapshot"})
    p2 = _provider(fake)
    assert p2.get_realtime_indices(["000001.SH"]) is None  # 失败 → None 保留上轮缓存


# ---- 分页计划: 深历史必须自己翻页 ----

def test_daily_plan_pages_only_when_window_exceeds_one_page():
    """交易日≈自然日×5/7; 只有超过单页 800 根才走分页, 上限 4 页(≈13 年)。"""
    assert ep._daily_plan(date(2026, 6, 1), date(2026, 6, 30)) == (40, None, None)
    assert ep._daily_plan(date(2010, 1, 1), date(2026, 12, 7)) == (800, 3200, 4)
    assert ep._daily_plan(None, date(2026, 12, 7)) == (800, 3200, 4)  # 无起点=尽量深


def test_minute_plan_clamps_to_bar_cap():
    assert ep._minute_plan(datetime(2026, 12, 4, 9, 30), datetime(2026, 12, 7, 15, 0)) == (
        800,
        994,
        2,
    )
    count, max_bars, pages = ep._minute_plan(
        datetime(2026, 8, 1, 9, 30), datetime(2026, 12, 7, 15, 0)
    )
    assert count == 800
    assert max_bars == 22422
    assert pages == math.ceil(max_bars / count)


# ---- daily: 窗口过滤与单位 ----

def test_daily_rows_floor_volume_and_keep_raw_prices():
    """volume_lots 实测可为小数(966968.8) → floor 成手; OHLC 原始价, 本地不做复权。"""
    fake = _FakeSession(
        bars={
            "000001.SZ": _series(
                "sz000001",
                [
                    _bar(_day(2026, 6, 1), 10.0, lots=966968.8),
                    _bar(_day(2026, 6, 3), 10.5, lots=None),
                    _bar(_day(2026, 6, 30), 11.0),
                    _bar(_day(2026, 7, 1), 11.5),
                ],
            )
        }
    )
    df = _provider(fake).get_daily(
        ["000001.SZ"], datetime(2026, 6, 1), datetime(2026, 6, 30, 23, 59)
    )
    assert df.columns == list(ep._DAILY_SCHEMA)
    assert df["date"].to_list() == [date(2026, 6, 1), date(2026, 6, 3), date(2026, 6, 30)]
    assert df["volume"].to_list() == [966968, None, 1000]
    assert df["open"].to_list() == [
        pytest.approx(9.95),
        pytest.approx(10.45),
        pytest.approx(10.95),
    ]
    assert df["high"].to_list()[0] == pytest.approx(10.05)
    assert df["amount"].to_list()[0] == pytest.approx(1.0e7)


def test_iter_daily_batches_and_reports_progress(monkeypatch):
    monkeypatch.setattr(ep, "BARS_BATCH", 2)
    codes = [f"00000{i}.SZ" for i in range(1, 6)]
    fake = _FakeSession(
        bars={c: _series(ec.to_eltdx(c), [_bar(_day(2026, 6, 2), 10.0)]) for c in codes}
    )
    progress: list[tuple[int, int]] = []
    df = _provider(fake).get_daily(
        codes,
        None,
        datetime(2026, 6, 10),
        on_chunk_done=lambda done, total: progress.append((done, total)),
    )
    assert df.height == 5
    assert progress == [(2, 5), (4, 5), (5, 5)]
    calls = _calls(fake, "bars")
    assert [c["period"] for c in calls] == ["day"] * 3
    assert [c["codes"] for c in calls] == [codes[0:2], codes[2:4], codes[4:5]]


def test_iter_daily_skips_missing_series_and_unsupported_assets():
    fake = _FakeSession(bars={"000001.SZ": _series("sz000001", [_bar(_day(2026, 6, 2), 10.0)])})
    progress: list[tuple[int, int]] = []
    df = _provider(fake).get_daily(
        ["000001.SZ", "600519.SH"],
        None,
        datetime(2026, 6, 10),
        on_chunk_done=lambda done, total: progress.append((done, total)),
    )
    assert df["symbol"].to_list() == ["000001.SZ"]  # 退市/无效代码返空 series, 跳过不炸
    assert progress == [(2, 2)]

    fake2 = _FakeSession()
    empty_progress: list[tuple[int, int]] = []
    p2 = _provider(fake2)
    assert p2.get_daily(
        ["000001.SZ"],
        None,
        None,
        asset_type="fund",
        on_chunk_done=lambda done, total: empty_progress.append((done, total)),
    ).is_empty()
    assert _calls(fake2, "bars") == []
    assert empty_progress == [(0, 0)]
    assert p2.get_daily([], None, None).columns == list(ep._DAILY_SCHEMA)


def test_iter_daily_raises_on_batch_failure():
    """历史类失败必须上抛: 静默空表会被任务层当作「该股无行情」并写入残缺数据。"""
    fake = _FakeSession(bars={"000001.SZ": _series("sz000001", [])}, fail={"bars"})
    with pytest.raises(EltdxProviderError, match="日K拉取失败"):
        _provider(fake).get_daily(["000001.SZ"], None, datetime(2026, 6, 10))
    assert fake.closed == 1  # 断流后重建会话


# ---- adj_factor: GBBQ 每十股口径 → 每股 + 交易所公式 ----

def test_adj_factor_cash_dividend_uses_per_share_units():
    """GBBQ c1=5.0 是每十股 5 元 → 每股 0.5; 当成每股 5 元会让因子翻十倍。"""
    fake = _FakeSession(
        gbbq={"000001.SZ": [_gbbq_event(date(2026, 6, 26), cat=1, c1=5.0)]},
        bars={
            "000001.SZ": _series(
                "sz000001",
                [_bar(_day(2026, 6, 25), 10.0), _bar(_day(2026, 6, 26), 9.5)],
            )
        },
    )
    df = _provider(fake).get_adj_factors(
        ["000001.SZ"], datetime(2026, 6, 1), datetime(2026, 6, 30)
    )
    assert df.columns == list(ep._ADJ_SCHEMA)
    assert df.height == 1
    row = df.row(0, named=True)
    assert row["trade_date"] == date(2026, 6, 26)
    assert row["dividend"] == pytest.approx(0.5)
    assert row["bonus"] == pytest.approx(0.0)
    assert row["allot_price"] is None  # 无配股留空, 不写 0 混淆下游
    assert row["prev_close"] == pytest.approx(10.0)
    assert row["ex_factor"] == pytest.approx(10.0 / 9.5)  # ref=9.5 → 因子 1.0526


def test_adj_factor_bonus_and_allot_keep_allot_price_as_yuan():
    """c3=5→每股送 0.5; c4=2,c2=4.0→配股 0.2 股@4 元; ref=10.8/1.7→6.35。"""
    fake = _FakeSession(
        gbbq={"000001.SZ": [_gbbq_event(date(2026, 6, 26), c2=4.0, c3=5.0, c4=2.0)]},
        bars={
            "000001.SZ": _series(
                "sz000001",
                [_bar(_day(2026, 6, 25), 10.0), _bar(_day(2026, 6, 26), 6.35)],
            )
        },
    )
    row = (
        _provider(fake)
        .get_adj_factors(["000001.SZ"], datetime(2026, 6, 1), datetime(2026, 6, 30))
        .row(0, named=True)
    )
    assert row["bonus"] == pytest.approx(0.5)
    assert row["allot"] == pytest.approx(0.2)
    assert row["allot_price"] == pytest.approx(4.0)  # 配股价是每股口径, 不除 10
    assert row["ex_factor"] == pytest.approx(10.0 / 6.35)


def test_adj_factor_rejects_event_breaking_price_limit():
    """ref=9.5 而除权日收 12.0 → 复权后 +26%, 超主板 10%+容差 → 剔除而非落坏因子。"""
    fake = _FakeSession(
        gbbq={"000001.SZ": [_gbbq_event(date(2026, 6, 26), c1=5.0)]},
        bars={
            "000001.SZ": _series(
                "sz000001",
                [_bar(_day(2026, 6, 25), 10.0), _bar(_day(2026, 6, 26), 12.0)],
            )
        },
    )
    df = _provider(fake).get_adj_factors(
        ["000001.SZ"], datetime(2026, 6, 1), datetime(2026, 6, 30)
    )
    assert df.is_empty()
    assert df.columns == list(ep._ADJ_SCHEMA)


def test_adj_factor_ignores_other_categories_and_skips_price_fetch():
    fake = _FakeSession(
        gbbq={"000001.SZ": [_gbbq_event(date(2026, 6, 26), cat=2, c1=3.0)]},
        bars={"000001.SZ": _series("sz000001", [_bar(_day(2026, 6, 25), 10.0)])},
    )
    df = _provider(fake).get_adj_factors(
        ["000001.SZ"], datetime(2026, 6, 1), datetime(2026, 6, 30)
    )
    assert df.is_empty()
    assert _calls(fake, "bars") == []  # 无类别 1 事件 → 不白拉日K


def test_adj_factor_window_filters_past_and_far_future_events():
    fake = _FakeSession(
        gbbq={
            "000001.SZ": [
                _gbbq_event(date(2025, 6, 26), c1=5.0),  # 窗口起点之前
                _gbbq_event(date(2026, 8, 30), c1=5.0),  # 超出 +15 天公告窗口
                _gbbq_event(date(2026, 6, 2), c1=5.0),  # 窗口内, 但日K未覆盖其前收盘 → 跳过
            ]
        },
        bars={"000001.SZ": _series("sz000001", [_bar(_day(2026, 6, 25), 10.0)])},
    )
    df = _provider(fake).get_adj_factors(
        ["000001.SZ"], datetime(2026, 6, 1), datetime(2026, 6, 30)
    )
    assert df.is_empty()
    assert len(_calls(fake, "bars")) == 1  # 只有窗口内事件触发配价


def test_adj_factor_raises_on_event_or_price_failure():
    fake = _FakeSession(fail={"gbbq"})
    p = _provider(fake)
    with pytest.raises(EltdxProviderError, match="除权事件拉取失败"):
        p.get_adj_factors(["000001.SZ"], None, datetime(2026, 6, 30))
    assert fake.closed == 1

    fake2 = _FakeSession(
        gbbq={"000001.SZ": [_gbbq_event(date(2026, 6, 26), c1=5.0)]},
        fail={"bars"},
    )
    with pytest.raises(EltdxProviderError, match="除权配价日K失败"):
        _provider(fake2).get_adj_factors(["000001.SZ"], None, datetime(2026, 6, 30))


def test_adj_factor_rejects_non_stock_asset_type():
    fake = _FakeSession()
    p = _provider(fake)
    assert p.get_adj_factors(["510300.SH"], None, None, asset_type="etf").is_empty()
    assert _calls(fake, "gbbq") == []  # ETF/指数无 GBBQ 除权语义, 交上层回退


# ---- minute: 窗口、单位与 1m 限制 ----

def test_minute_rows_window_units_and_naive_beijing():
    """分钟量保留小数手(不 floor); datetime 落北京墙钟 naive, 输出 15:01 越界行被窗口剔除。"""
    fake = _FakeSession(
        bars={
            "600519.SH": _series(
                "sh600519",
                [
                    _bar(_minute(2026, 12, 4, 14, 59), 1500.0, lots=12.5),
                    _bar(_minute(2026, 12, 7, 9, 31), 1501.0),
                    _bar(_minute(2026, 12, 7, 15, 0), 1502.0),
                    _bar(_minute(2026, 12, 7, 15, 1), 1503.0),
                ],
            )
        }
    )
    df = _provider(fake).get_minute(
        ["600519.SH"], datetime(2026, 12, 7, 9, 30), datetime(2026, 12, 7, 15, 0)
    )
    assert df.columns == list(ep._MINUTE_SCHEMA)
    assert df["datetime"].to_list() == [
        datetime(2026, 12, 7, 9, 31),
        datetime(2026, 12, 7, 15, 0),
    ]
    assert df.schema["datetime"] == pl.Datetime("us")
    assert df["datetime"].to_list()[0].tzinfo is None
    assert df["volume"].to_list() == [pytest.approx(1000.0), pytest.approx(1000.0)]


def test_minute_rejects_unsupported_freq_and_asset_type():
    fake = _FakeSession()
    p = _provider(fake)
    progress: list[tuple[int, int]] = []
    assert p.get_minute(
        ["600519.SH"],
        None,
        None,
        freq="5m",
        on_chunk_done=lambda done, total: progress.append((done, total)),
    ).is_empty()
    assert progress == [(0, 0)]
    assert _calls(fake, "bars") == []
    assert p.get_minute(["600519.SH"], None, None, asset_type="fund").is_empty()


def test_iter_minute_batches_and_raises_on_failure(monkeypatch):
    monkeypatch.setattr(ep, "BARS_BATCH", 2)
    codes = ["600519.SH", "000001.SZ", "300750.SZ"]
    bars = {c: _series(ec.to_eltdx(c), [_bar(_minute(2026, 12, 7, 9, 31), 10.0)]) for c in codes}
    progress: list[tuple[int, int]] = []
    df = _provider(_FakeSession(bars=bars)).get_minute(
        codes,
        None,
        datetime(2026, 12, 7, 15, 0),
        on_chunk_done=lambda done, total: progress.append((done, total)),
    )
    assert df.height == 3
    assert progress == [(2, 3), (3, 3)]

    fake = _FakeSession(bars=bars, fail={"bars"})
    with pytest.raises(EltdxProviderError, match="分钟K拉取失败"):
        _provider(fake).get_minute(codes, None, datetime(2026, 12, 7, 15, 0))
    assert fake.closed == 1


# ---- full_minute: 修复轮 / 增量轮 ----

def test_intraday_batch_keeps_today_only_and_requests_extra_window():
    today = datetime.now(ep._BEIJING).date()
    yesterday = today - timedelta(days=1)
    fake = _FakeSession(
        bars={
            "600519.SH": _series(
                "sh600519",
                [
                    _bar(
                        datetime(yesterday.year, yesterday.month, yesterday.day, 14, 59, tzinfo=_BJ),
                        9.0,
                    ),
                    _bar(datetime(today.year, today.month, today.day, 9, 31, tzinfo=_BJ), 10.0),
                ],
            )
        }
    )
    df = _provider(fake).get_intraday_batch(["600519.SH"], count=5000)
    assert df.height == 1
    assert df["datetime"].to_list()[0].date() == today
    assert _calls(fake, "bars")[0]["count"] == 720  # count 钳到 480 + 240 前置余量


def test_intraday_batch_skips_failed_batches():
    """修复轮失败跳过(下一轮自愈), 不抛; 返回空表但 schema 稳定。"""
    fake = _FakeSession(fail={"bars"})
    df = _provider(fake).get_intraday_batch(["600519.SH"])
    assert df.is_empty()
    assert df.columns == list(ep._MINUTE_SCHEMA)
    assert fake.closed == 1


def test_intraday_latest_uses_universe_and_clamps_count():
    today = datetime.now(ep._BEIJING).date()
    codes = ["600519.SH", "000001.SZ"]
    bars = {
        c: _series(
            ec.to_eltdx(c),
            [_bar(datetime(today.year, today.month, today.day, 9, 31, tzinfo=_BJ), 10.0)],
        )
        for c in codes
    }
    fake = _FakeSession(universe=codes, bars=bars)
    df = _provider(fake).get_intraday_latest(count=999)
    assert df.height == 2
    assert all(call["count"] == 30 for call in _calls(fake, "bars"))  # 增量轮钳到 30 根


def test_intraday_latest_universe_failure_returns_empty():
    fake = _FakeSession(fail={"universe"})
    df = _provider(fake).get_intraday_latest()
    assert df.is_empty()
    assert df.columns == list(ep._MINUTE_SCHEMA)
    assert fake.closed == 1


# ---- depth5 ----

def test_depth_batch_maps_five_levels_in_lots():
    fake = _FakeSession(depths={"000001.SZ": [_depth_record()]})
    entry = _provider(fake).get_depth_batch(["000001.SZ"])["000001.SZ"]
    assert entry["bid_prices"] == [pytest.approx(12.0 - i * 0.01) for i in range(5)]
    assert entry["ask_prices"] == [pytest.approx(12.01 + i * 0.01) for i in range(5)]
    assert entry["bid_volumes"] == [100, 200, 300, 400, 500]  # 原生即手, 零换算
    assert entry["ask_volumes"] == [50, 100, 150, 200, 250]
    assert entry["timestamp"] > 0


def test_depth_batch_drops_dead_levels_and_unknown_codes():
    fake = _FakeSession(
        depths={
            "000001.SZ": [_depth_record(dead=True)],
            "600519.SH": [_depth_record("sh600519")],
        }
    )
    out = _provider(fake).get_depth_batch(["000001.SZ", "600519.SH", "bogus"])
    assert list(out) == ["600519.SH"]  # 全零档=无盘口; 坏代码无记录


def test_depth_batch_skips_failed_batch(monkeypatch):
    monkeypatch.setattr(ep, "DEPTH_BATCH", 1)
    fake = _FakeSession(
        depths={"000001.SZ": [_depth_record()], "600519.SH": [_depth_record("sh600519")]},
        fail_depth_at={1},
    )
    out = _provider(fake).get_depth_batch(["000001.SZ", "600519.SH"])
    assert list(out) == ["600519.SH"]
    assert fake.closed == 1


# ---- instruments: ext 全 None, 交给 instrument_sync 补齐 ----

def test_instruments_flatten_with_uppercase_suffix_and_null_ext():
    fake = _FakeSession(
        instruments={
            "stock": [
                _inst("sz000001", "平安银行"),
                _inst("sh600519", "贵州茅台"),
                _inst("bogus", "坏代码"),
            ]
        }
    )
    rows = _provider(fake).get_instruments("stock")
    assert [r["symbol"] for r in rows] == ["000001.SZ", "600519.SH"]
    assert rows[0]["code"] == "000001"
    assert rows[0]["exchange"] == "SZ"  # 大写后缀, 与项目代码口径一致
    assert rows[0]["type"] == "stock" and rows[0]["region"] is None
    assert rows[0]["name"] == "平安银行"
    # ext 全 None: instrument_sync 用既有 parquet 补齐, 绝不能拿 null 覆盖
    assert set(rows[0]["ext"]) == {
        "listing_date",
        "total_shares",
        "float_shares",
        "tick_size",
        "limit_up",
        "limit_down",
    }
    assert all(value is None for value in rows[0]["ext"].values())


def test_instruments_raises_on_failure_and_rejects_unknown_type():
    fake = _FakeSession(fail={"instruments"})
    p = _provider(fake)
    with pytest.raises(EltdxProviderError, match="标的维表拉取失败"):
        p.get_instruments("stock")
    assert fake.closed == 1
    assert p.get_instruments("fund") == []


def test_instruments_empty_name_becomes_none():
    fake = _FakeSession(instruments={"etf": [_inst("sh510300", "")]})
    row = _provider(fake).get_instruments("etf")[0]
    assert row["name"] is None and row["type"] == "etf"


# ---- 设置页试拉 ----

def test_test_dataset_previews_realtime_and_depth():
    fake = _FakeSession(
        snapshots={"000001.SZ": [_snap()]},
        depths={"000001.SZ": [_depth_record()]},
    )
    p = _provider(fake)
    rt = p.test_dataset("realtime")
    assert rt["rows"] == 1 and "symbol" in rt["columns"]
    assert rt["preview"][0]["symbol"] == "000001.SZ"
    d5 = p.test_dataset("depth5")
    assert d5["rows"] == 1
    assert d5["preview"][0]["symbol"] == "000001.SZ"
    assert d5["preview"][0]["bid_volumes"][0] == 100


def test_test_dataset_daily_and_minute_serialize_dates():
    today = datetime.now(ep._BEIJING).date()
    fake = _FakeSession(
        bars={
            "000001.SZ": _series(
                "sz000001",
                [_bar(datetime(today.year, today.month, today.day, 15, 0, tzinfo=_BJ), 10.0)],
            )
        }
    )
    res = _provider(fake).test_dataset("daily")
    assert res["rows"] == 1
    assert res["preview"][0]["date"] == today.isoformat()  # date 必须转 ISO, 否则 JSON 不可序列化

    fake2 = _FakeSession(
        bars={
            "600519.SH": _series(
                "sh600519",
                [_bar(_minute(today.year, today.month, today.day, 9, 31), 1500.0)],
            )
        }
    )
    res2 = _provider(fake2).test_dataset("minute")
    assert res2["rows"] == 1
    assert res2["preview"][0]["datetime"].startswith(today.isoformat())


def test_test_dataset_explains_fallback_and_reports_errors():
    res = _provider(_FakeSession()).test_dataset("financial")
    assert res["rows"] == 0 and "回退 TickFlow" in res["error"]  # 未接线时给明确文案

    err = _provider(_FakeSession(fail={"bars"})).test_dataset("daily")
    assert err["rows"] == 0 and "断流" in err["error"]  # 失败原因原样回前端, 不抛


# ---- availability: 依赖与版本门禁 ----

def test_availability_reports_missing_dependency(monkeypatch):
    monkeypatch.setattr(ep.importlib.util, "find_spec", lambda name: None)
    ok, reason = ep.availability()
    assert ok is False and "未安装" in reason


def test_availability_rejects_old_version(monkeypatch):
    monkeypatch.setattr(ep.importlib.util, "find_spec", lambda name: object())
    module = types.ModuleType("eltdx")
    module.__version__ = "3.3.6"
    monkeypatch.setitem(sys.modules, "eltdx", module)
    ok, reason = ep.availability()
    assert ok is False and "版本过低" in reason and "3.3.7" in reason


def test_availability_accepts_current_and_unparsable_versions(monkeypatch):
    monkeypatch.setattr(ep.importlib.util, "find_spec", lambda name: object())
    module = types.ModuleType("eltdx")
    module.__version__ = "3.3.7"
    monkeypatch.setitem(sys.modules, "eltdx", module)
    assert ep.availability() == (True, "ok")
    module.__version__ = "3.4.0rc1"  # 解析失败不判死, 避免新版本被误拦
    assert ep.availability() == (True, "ok")


# ---- loader 集成: 清单可加载 + 能力路由 ----

def test_loader_registers_eltdx_with_declared_datasets():
    from app.data_providers.custom import loader

    loader.load_bundled_manifest("eltdx")
    info = {item["name"]: item for item in loader.list_plugins()}["eltdx"]
    assert info["available"] is True and info["status"] == "ok"
    assert set(info["datasets"]) == {
        "realtime",
        "depth5",
        "daily",
        "adj_factor",
        "minute",
        "full_minute",
    }
    # 未声明 financial → 能力路由回退 TickFlow
    assert "financial" not in info["datasets"]
    assert loader.provider_has_dataset("eltdx", "daily") is True
    assert loader.provider_has_dataset("eltdx", "financial") is False


def test_plugin_manifest_entry_points_at_provider():
    from app.data_providers.custom import loader

    doc = loader.plugin_manifest("eltdx")
    assert doc is not None
    assert doc["entry"] == "app.plugins.eltdx.provider:EltdxProvider"
    assert loader._load_entry(doc["entry"]) is EltdxProvider
    assert loader._call_check(doc["check"]) == (True, "ok")
