"""Unit tests for Phase 4: Historical News Impact Analysis.

Covers trading-day alignment (pre-close, post-close, weekends, holidays),
no-look-ahead-bias enforcement, timezone conversion (US ET & India IST),
1/3/5/10-day return math, missing/pending stock prices, multi-event
sentiment aggregation, and relevance eligibility filtering.
"""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import historical_impact as hi


def _make_price_df(dates: list[str], closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "Date": pd.to_datetime(dates),
        "Open": closes,
        "High": [c * 1.01 for c in closes],
        "Low": [c * 0.99 for c in closes],
        "Close": closes,
        "Volume": [1_000_000] * len(dates),
    })


def _utc_ts(year: int, month: int, day: int, hour: int, minute: int = 0) -> float:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp()


class TestTimezoneAndAlignment(unittest.TestCase):
    def test_market_timezone_mapping(self):
        us = hi.get_market_schedule("NVDA")
        self.assertEqual(us["tz_name"], "America/New_York")
        india = hi.get_market_schedule("INFY.NS")
        self.assertEqual(india["tz_name"], "Asia/Kolkata")
        bse = hi.get_market_schedule("TCS.BO")
        self.assertEqual(bse["tz_name"], "Asia/Kolkata")

    def test_us_pre_close_alignment_no_look_ahead(self):
        # 2025-01-06 Mon 15:00 UTC = 10:00 EST (BEFORE 16:00 ET close)
        df = _make_price_df(
            ["2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"],
            [100.0, 105.0, 107.0, 110.0],
        )
        al = hi.align_news_to_trading_sessions(_utc_ts(2025, 1, 6, 15, 0), "NVDA", df)
        self.assertTrue(al["aligned"])
        self.assertFalse(al["published_after_close"])
        self.assertEqual(al["pre_date"], "2025-01-03")
        self.assertEqual(al["event_date"], "2025-01-06")

    def test_us_after_close_alignment_next_session_reacts(self):
        # 2025-01-06 Mon 22:00 UTC = 17:00 EST (AFTER 16:00 ET close)
        df = _make_price_df(
            ["2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"],
            [100.0, 105.0, 110.0, 112.0],
        )
        al = hi.align_news_to_trading_sessions(_utc_ts(2025, 1, 6, 22, 0), "NVDA", df)
        self.assertTrue(al["aligned"])
        self.assertTrue(al["published_after_close"])
        self.assertEqual(al["pre_date"], "2025-01-06")
        self.assertEqual(al["event_date"], "2025-01-07")

    def test_weekend_and_holiday_alignment(self):
        # 2025-01-04 is Saturday; 2025-01-01 is holiday (absent from df)
        df = _make_price_df(
            ["2024-12-31", "2025-01-02", "2025-01-03", "2025-01-06"],
            [100.0, 102.0, 104.0, 108.0],
        )
        sat = hi.align_news_to_trading_sessions(_utc_ts(2025, 1, 4, 14, 0), "AAPL", df)
        self.assertTrue(sat["aligned"])
        self.assertEqual(sat["pre_date"], "2025-01-03")
        self.assertEqual(sat["event_date"], "2025-01-06")
        self.assertIn("weekend", sat["timing_label"].lower())

        hol = hi.align_news_to_trading_sessions(_utc_ts(2025, 1, 1, 15, 0), "AAPL", df)
        self.assertTrue(hol["aligned"])
        self.assertEqual(hol["pre_date"], "2024-12-31")
        self.assertEqual(hol["event_date"], "2025-01-02")
        self.assertIn("holiday", hol["timing_label"].lower())

    def test_india_ist_timezone_cutoff(self):
        # 10:30 UTC = 16:00 IST (AFTER 15:30 IST NSE close!)
        df = _make_price_df(
            ["2025-01-06", "2025-01-07", "2025-01-08"],
            [1500.0, 1520.0, 1550.0],
        )
        al = hi.align_news_to_trading_sessions(_utc_ts(2025, 1, 6, 10, 30), "INFY.NS", df)
        self.assertTrue(al["aligned"])
        self.assertTrue(al["published_after_close"])
        self.assertEqual(al["pre_date"], "2025-01-06")
        self.assertEqual(al["event_date"], "2025-01-07")
        self.assertIn("IST", al["market_tz_label"])


class TestEventStudyCalculations(unittest.TestCase):
    def test_returns_1_3_5_10_trading_days(self):
        dates = pd.bdate_range("2025-01-01", periods=20).strftime("%Y-%m-%d").tolist()
        # Baseline at index 4 (2025-01-07) = 100.0
        # Event session at index 5 (2025-01-08) = 102 (+2%)
        # +3d (idx 7) = 106 (+6%), +5d (idx 9) = 110 (+10%), +10d (idx 14) = 120 (+20%)
        closes = [96, 97, 98, 99, 100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 121, 122, 123, 124, 125]
        df = _make_price_df(dates, closes)
        article = {
            "headline": "NVIDIA beats estimates",
            "publisher": "Reuters",
            "published_ts": _utc_ts(2025, 1, 8, 14, 0),  # 09:00 EST -> pre=Jan 7, event=Jan 8
            "sentiment": "Positive",
            "confidence": 0.92,
            "polarity": 0.88,
            "relevance_pct": 85,
            "relevance_tier": "High",
        }
        ev = hi.calculate_event_impact(article, "NVDA", df)
        self.assertEqual(ev["status"], "ok")
        self.assertAlmostEqual(ev["pre_price"], 100.0, places=2)
        self.assertAlmostEqual(ev["horizons"][1]["pct_return"], 2.0, places=2)
        self.assertAlmostEqual(ev["horizons"][3]["pct_return"], 6.0, places=2)
        self.assertAlmostEqual(ev["horizons"][5]["pct_return"], 10.0, places=2)
        self.assertAlmostEqual(ev["horizons"][10]["pct_return"], 20.0, places=2)
        self.assertAlmostEqual(ev["horizons"][5]["abs_change"], 10.0, places=2)
        self.assertTrue(len(ev["window_series"]) > 5)

    def test_missing_future_prices_marked_pending_not_invented(self):
        df = _make_price_df(
            ["2025-01-03", "2025-01-06", "2025-01-07"],
            [100.0, 104.0, 106.0],
        )
        article = {
            "headline": "Recent NVIDIA update",
            "published_ts": _utc_ts(2025, 1, 6, 14, 0),
            "sentiment": "Positive",
            "relevance_pct": 80,
        }
        ev = hi.calculate_event_impact(article, "NVDA", df)
        self.assertEqual(ev["horizons"][1]["status"], "ok")
        self.assertAlmostEqual(ev["horizons"][1]["pct_return"], 4.0, places=2)
        # 3, 5, 10 trading days don't exist yet -> pending / None
        for h in (3, 5, 10):
            self.assertEqual(ev["horizons"][h]["status"], "pending")
            self.assertIsNone(ev["horizons"][h]["pct_return"])

    def test_missing_stock_df_handled_safely(self):
        article = {"headline": "Test", "published_ts": _utc_ts(2025, 1, 6, 14, 0), "sentiment": "Neutral"}
        ev = hi.calculate_event_impact(article, "NVDA", None)
        self.assertEqual(ev["status"], "unavailable")
        self.assertIsNone(ev["pre_price"])


class TestMultipleEventAggregation(unittest.TestCase):
    def _mock_event(self, sentiment: str, h1: float | None, h3: float | None):
        return {
            "sentiment": sentiment,
            "status": "ok",
            "horizons": {
                1: {"status": "ok" if h1 is not None else "pending", "pct_return": h1},
                3: {"status": "ok" if h3 is not None else "pending", "pct_return": h3},
                5: {"status": "pending", "pct_return": None},
                10: {"status": "pending", "pct_return": None},
            },
        }

    def test_aggregates_by_sentiment_with_missing_counts(self):
        events = [
            self._mock_event("Positive", 2.0, 4.0),
            self._mock_event("Positive", 4.0, None),
            self._mock_event("Negative", -3.0, -5.0),
            self._mock_event("Neutral", 0.5, 1.0),
        ]
        agg = hi.aggregate_event_impacts(events)
        self.assertEqual(agg["total_events"], 4)
        self.assertAlmostEqual(agg["by_sentiment"]["Positive"]["horizons"][1]["mean_pct"], 3.0, places=2)
        self.assertEqual(agg["by_sentiment"]["Positive"]["horizons"][3]["n_obs"], 1)
        self.assertEqual(agg["by_sentiment"]["Positive"]["horizons"][3]["n_missing"], 1)
        self.assertAlmostEqual(agg["by_sentiment"]["Negative"]["horizons"][1]["mean_pct"], -3.0, places=2)
        self.assertAlmostEqual(agg["by_sentiment"]["Neutral"]["horizons"][1]["mean_pct"], 0.5, places=2)
        self.assertEqual(agg["missing_by_horizon"][5], 4)
        self.assertIn("do not imply causation", agg["disclaimer"].lower())

    def test_filter_eligible_historical_news(self):
        articles = [
            {"headline": "High rel", "published_ts": 1000.0, "relevance_pct": 85},
            {"headline": "Low rel", "published_ts": 1100.0, "relevance_pct": 15},
            {"headline": "Missing ts", "published_ts": 0.0, "relevance_pct": 90},
            {"headline": "Med rel", "published_ts": 1200.0, "relevance_pct": 55},
        ]
        eligible = hi.filter_eligible_historical_news(articles, min_relevance_pct=40)
        self.assertEqual([a["headline"] for a in eligible], ["Med rel", "High rel"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
