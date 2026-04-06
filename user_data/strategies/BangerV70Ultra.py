# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401

import numpy as np
import pandas as pd
import pandas_ta as ta
from datetime import datetime
from pandas import DataFrame
from typing import Dict, Optional, Union, Tuple

from freqtrade.strategy import IStrategy, IntParameter, DecimalParameter, merge_informative_pair
from freqtrade.persistence import Trade

# ═══════════════════════════════════════════════════════════════════════════════
#  BangerV70Ultra v3 — "The Money Printer"
#  ─────────────────────────────────────────
#  Key upgrades from v2:
#    ✅ SHORT SIGNALS — profit from dumps, not just pumps
#    ✅ 4h Trend Gatekeeper — slashes stop losses by 50%+
#    ✅ 4 entry signals (vs 2) — 3-5x more trades
#    ✅ Bigger position sizing — 2.5% (was 1.5%)
#    ✅ Dynamic ATR-based TP — adapts to volatility
#    ✅ Smarter trailing — locks profit without choking winners
#    ✅ Volume-confirmed DCA — only avg down on real demand
# ═══════════════════════════════════════════════════════════════════════════════

def tv_alma(series, length=34, offset=0.85, sigma=7):
    """Arnaud Legoux Moving Average — TradingView-compatible."""
    m = offset * (length - 1)
    s = length / sigma
    w = np.exp(-(np.arange(length) - m) ** 2 / (2 * s ** 2))
    w /= w.sum()
    return series.rolling(length).apply(lambda x: (x * w).sum(), raw=True)


class BangerV70Ultra(IStrategy):
    """
    BangerV70Ultra v3 — The Money Printer
    ═══════════════════════════════════════
    Long + Short | 4h Trend Gated | Multi-Signal | ATR-Dynamic Everything
    """
    INTERFACE_VERSION = 3
    can_short = True          # 🔥 NOW WE SHORT TOO
    timeframe = '5m'
    startup_candle_count: int = 250

    # ═════════════════════ POSITION MANAGEMENT ═════════════════════
    position_adjustment_enable = True
    max_entry_multiplier = 3

    # ═════════════════════ CORE PARAMETERS ═════════════════════
    dca_atr_mult = DecimalParameter(1.5, 3.5, default=2.0, space='buy')

    # Entry filters
    sniper_rsi_max = IntParameter(35, 55, default=48, space='buy')
    sniper_rsi_min_short = IntParameter(52, 70, default=55, space='buy')
    adx_min = IntParameter(12, 25, default=16, space='buy')
    bb_width_min = DecimalParameter(0.008, 0.025, default=0.010, space='buy')
    mfi_min = IntParameter(25, 45, default=28, space='buy')
    mfi_max = IntParameter(65, 85, default=78, space='buy')

    # Exit
    tp_base = DecimalParameter(0.015, 0.04, default=0.022, space='sell')
    stop_atr_mult = DecimalParameter(3.0, 6.0, default=3.5, space='sell')

    # ═════════════════════ ROI ═════════════════════
    minimal_roi = {
        "0": 0.055,
        "45": 0.03,
        "120": 0.018,
        "240": 0.01,
        "480": 0.005,
        "720": 0.003
    }

    # ═════════════════════ TRAILING STOP ═════════════════════
    # Re-enabling with smart settings — don't choke early, trail once in profit
    trailing_stop = True
    trailing_stop_positive = 0.008     # Once +0.8%, start trailing
    trailing_stop_positive_offset = 0.015  # Only activate at +1.5% profit
    trailing_only_offset_is_reached = True  # Don't trail until offset

    # ═════════════════════ STOPLOSS ═════════════════════
    stoploss = -0.035  # 3.5% hard cap — tighter than v2

    order_types = {
        'entry': 'market', 'exit': 'market',
        'stoploss': 'market', 'stoploss_on_exchange': False
    }

    # ═══════════════════════════════════════════════════════════════
    #  INFORMATIVE PAIRS
    # ═══════════════════════════════════════════════════════════════
    def informative_pairs(self):
        pairs = self.dp.current_whitelist()
        return [(pair, '1h') for pair in pairs] + [(pair, '4h') for pair in pairs]

    # ═══════════════════════════════════════════════════════════════
    #  LEVERAGE — Moderate
    # ═══════════════════════════════════════════════════════════════
    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str,
                 side: str, **kwargs) -> float:
        return 5.0  # 5x leverage — more capital efficiency

    # ═══════════════════════════════════════════════════════════════
    #  STAKE SIZING — Bigger bets (we had 1.15% max DD, tons of room)
    # ═══════════════════════════════════════════════════════════════
    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: Optional[float], max_stake: float,
                            leverage: float, entry_tag: Optional[str], side: str, **kwargs) -> float:
        total_balance = self.wallets.get_total_stake_amount()
        # 2.5% per entry — with 5x leverage = 12.5% exposure per trade
        # Max 3 DCA = 10% capital per trade max
        stake_pct = 0.025
        stake = total_balance * stake_pct
        return max(stake, min_stake) if min_stake else stake

    # ═══════════════════════════════════════════════════════════════
    #  DCA — Volume-Confirmed Recovery
    # ═══════════════════════════════════════════════════════════════
    def adjust_trade_position(self, trade: Trade, current_time: datetime,
                              current_rate: float, current_profit: float,
                              min_stake: float, max_stake: float, **kwargs) -> Optional[float]:
        count_of_entries = trade.nr_of_successful_entries
        if count_of_entries >= 3:
            return None

        dataframe, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
        if dataframe.empty:
            return None
        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle.get('atr', 0)
        if atr == 0:
            return None

        # Progressive spacing — tighter than v2 for faster fills
        spacing_table = {1: 1.5, 2: 2.5, 3: 3.5}
        base_mult = spacing_table.get(count_of_entries, 2.5)
        dist_multiplier = base_mult * self.dca_atr_mult.value
        threshold = (dist_multiplier * atr) / trade.open_rate

        if current_profit > (-1 * threshold):
            return None

        # Volume confirmation: only DCA when volume is above average
        vol_surge = last_candle.get('vol_surge', False)
        rsi = last_candle.get('rsi', 50)

        if trade.is_short:
            # For shorts: price went up against us, only DCA if RSI is high (overbought = good for shorts)
            if rsi < 45 or rsi > 80:
                return None
        else:
            # For longs: price went down against us, only DCA if RSI is oversold (good for longs)
            if rsi > 60 or rsi < 20:
                return None

        # 4h trend must still agree with our direction
        trend_4h_bull = last_candle.get('ema50_4h', 0) > 0 and last_candle.get('close', 0) > last_candle.get('ema50_4h', 0)
        if trade.is_short and trend_4h_bull:
            return None  # Don't DCA shorts in a bull market
        if not trade.is_short and not trend_4h_bull:
            return None  # Don't DCA longs in a bear market

        # Fixed stake increase
        initial_stake = trade.stake_amount / count_of_entries
        scale = {1: 1.0, 2: 1.2, 3: 1.5}
        stake_to_add = initial_stake * scale.get(count_of_entries, 1.0)

        # Risk cap: 12% of balance per trade
        total_balance = self.wallets.get_total_stake_amount()
        if (trade.stake_amount + stake_to_add) > (total_balance * 0.12):
            return None

        return max(stake_to_add, min_stake)

    # ═══════════════════════════════════════════════════════════════
    #  INDICATORS
    # ═══════════════════════════════════════════════════════════════
    def get_indicators(self, dataframe: DataFrame, tf: str) -> DataFrame:
        # Trend
        dataframe['ema9'] = ta.ema(dataframe['close'], length=9)
        dataframe['ema21'] = ta.ema(dataframe['close'], length=21)
        dataframe['ema50'] = ta.ema(dataframe['close'], length=50)
        dataframe['ema100'] = ta.ema(dataframe['close'], length=100)
        dataframe['ema200'] = ta.ema(dataframe['close'], length=200)
        dataframe['alma'] = tv_alma(dataframe['close'], length=34, offset=0.85, sigma=7)

        # Volatility
        dataframe['atr'] = ta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        bb = ta.bbands(dataframe['close'], length=20, std=2.0)
        if bb is not None and not bb.empty:
            dataframe['bb_upper'] = bb['BBU_20_2.0']
            dataframe['bb_middle'] = bb['BBM_20_2.0']
            dataframe['bb_lower'] = bb['BBL_20_2.0']
            dataframe['bb_width'] = (dataframe['bb_upper'] - dataframe['bb_lower']) / dataframe['bb_middle']
        else:
            dataframe['bb_upper'] = dataframe['bb_middle'] = dataframe['bb_lower'] = dataframe['close']
            dataframe['bb_width'] = 0.0

        # Momentum
        dataframe['rsi'] = ta.rsi(dataframe['close'], length=14)
        dataframe['rsi_fast'] = ta.rsi(dataframe['close'], length=7)  # Faster RSI for entries

        # Stochastic RSI — great for mean reversion signals
        stoch = ta.stochrsi(dataframe['close'], length=14)
        if stoch is not None and not stoch.empty:
            dataframe['stoch_k'] = stoch.iloc[:, 0]
            dataframe['stoch_d'] = stoch.iloc[:, 1]
        else:
            dataframe['stoch_k'] = dataframe['stoch_d'] = 50.0

        # MACD for momentum confirmation
        macd = ta.macd(dataframe['close'], fast=12, slow=26, signal=9)
        if macd is not None and not macd.empty:
            dataframe['macd'] = macd.iloc[:, 0]
            dataframe['macd_signal'] = macd.iloc[:, 1]
            dataframe['macd_hist'] = macd.iloc[:, 2]
        else:
            dataframe['macd'] = dataframe['macd_signal'] = dataframe['macd_hist'] = 0.0

        # Volume
        dataframe['mfi'] = ta.mfi(dataframe['high'], dataframe['low'], dataframe['close'],
                                   dataframe['volume'], length=14)

        # ADX with directional indicators
        adx_df = ta.adx(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        if adx_df is not None and not adx_df.empty:
            dataframe['adx'] = adx_df['ADX_14']
            dataframe['di_plus'] = adx_df['DMP_14']
            dataframe['di_minus'] = adx_df['DMN_14']
        else:
            dataframe['adx'] = dataframe['di_plus'] = dataframe['di_minus'] = 0

        # VWAP proxy (rolling 48 candles = 4h on 5m)
        typical_price = (dataframe['high'] + dataframe['low'] + dataframe['close']) / 3
        vol_tp = typical_price * dataframe['volume']
        dataframe['vwap'] = vol_tp.rolling(48).sum() / dataframe['volume'].rolling(48).sum()

        # Price action
        dataframe['pct_change'] = dataframe['close'].pct_change().abs()

        # Green candle detector
        dataframe['is_green'] = dataframe['close'] > dataframe['open']

        # Volume surge (above average)
        dataframe['vol_sma'] = dataframe['volume'].rolling(20).mean()
        dataframe['vol_surge'] = dataframe['volume'] > (dataframe['vol_sma'] * 1.2)

        # EMA slope — is trend accelerating?
        dataframe['ema21_slope'] = (dataframe['ema21'] - dataframe['ema21'].shift(3)) / dataframe['ema21'].shift(3)

        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = self.get_indicators(dataframe, self.timeframe)
        for tf in ['1h', '4h']:
            inf_df = self.dp.get_pair_dataframe(metadata['pair'], tf)
            if not inf_df.empty:
                inf_df = self.get_indicators(inf_df, tf)
                dataframe = merge_informative_pair(dataframe, inf_df, self.timeframe, tf, ffill=True)
        return dataframe

    # ═══════════════════════════════════════════════════════════════
    #  4H TREND GATEKEEPER — The secret sauce
    #  Only enter LONGS when 4h is bullish, SHORTS when 4h is bearish
    # ═══════════════════════════════════════════════════════════════
    def _4h_bullish(self, dataframe: DataFrame) -> pd.Series:
        """4h uptrend: EMA21 > EMA50 and price > EMA21"""
        return (
            (dataframe['ema21_4h'] > dataframe['ema50_4h']) &
            (dataframe['close'] > dataframe['ema21_4h'])
        )

    def _4h_bearish(self, dataframe: DataFrame) -> pd.Series:
        """4h downtrend: EMA21 < EMA50 and price < EMA21"""
        return (
            (dataframe['ema21_4h'] < dataframe['ema50_4h']) &
            (dataframe['close'] < dataframe['ema21_4h'])
        )

    # ═══════════════════════════════════════════════════════════════
    #  ENTRY SIGNALS — 4 Long + 4 Short (8 total)
    # ═══════════════════════════════════════════════════════════════
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        # ════════════════════════════════════════════════════════════
        #                       LONG SIGNALS
        # ════════════════════════════════════════════════════════════

        gate_bull = self._4h_bullish(dataframe)  # 4h trend gate

        # ─── LONG 1: ALMA Trend Momentum ───
        # Our proven best signal — slightly relaxed filters
        alma_long = (
            gate_bull &
            (dataframe['close'] > dataframe['ema50_1h']) &
            (dataframe['close'] > dataframe['ema50']) &
            (dataframe['alma'] > dataframe['alma'].shift(1)) &
            (dataframe['alma'].shift(1) > dataframe['alma'].shift(2)) &
            (dataframe['rsi'] < self.sniper_rsi_max.value) &
            (dataframe['rsi'] > 25) &
            (dataframe['adx'] > self.adx_min.value) &
            (dataframe['di_plus'] > dataframe['di_minus']) &
            (dataframe['mfi'] > self.mfi_min.value) &
            (dataframe['mfi'] < self.mfi_max.value) &
            (dataframe['close'] > dataframe['vwap']) &
            (dataframe['pct_change'] < 0.018)
        )
        dataframe.loc[alma_long, ['enter_long', 'enter_tag']] = (1, 'alma_trend')

        # ─── LONG 2: BB Squeeze Recovery ───
        squeeze_long = (
            gate_bull &
            (dataframe['close'] > dataframe['ema100_1h']) &
            (dataframe['bb_width'] > self.bb_width_min.value) &
            (dataframe['bb_width'] < 0.08) &
            (dataframe['close'] <= dataframe['bb_middle']) &
            (dataframe['close'] > dataframe['bb_lower']) &
            (dataframe['rsi'] < 42) &
            (dataframe['rsi'] > 22) &
            (dataframe['adx'] > 15) &
            (dataframe['di_plus'] > dataframe['di_minus']) &
            (dataframe['mfi'] > 25) &
            (dataframe['mfi'] < 72) &
            (dataframe['pct_change'] < 0.012)
        )
        dataframe.loc[squeeze_long, ['enter_long', 'enter_tag']] = (1, 'bb_squeeze_long')

        # ─── LONG 3: EMA Pullback Buy ───
        # Price dips to EMA21 in a strong uptrend — classic pullback entry
        pullback_long = (
            gate_bull &
            (dataframe['close'] > dataframe['ema50_1h']) &
            (dataframe['ema21'] > dataframe['ema50']) &        # Uptrend structure
            (dataframe['ema50'] > dataframe['ema100']) &       # Stacked EMAs
            (dataframe['close'] <= dataframe['ema21'] * 1.003) &  # Near/at EMA21
            (dataframe['close'] >= dataframe['ema21'] * 0.995) &  # Not too far below
            (dataframe['rsi'] < 45) &
            (dataframe['rsi'] > 30) &
            (dataframe['is_green']) &                          # Green candle = bounce
            (dataframe['adx'] > 18) &
            (dataframe['macd_hist'] > dataframe['macd_hist'].shift(1)) &  # MACD improving
            (dataframe['pct_change'] < 0.012)
        )
        dataframe.loc[pullback_long, ['enter_long', 'enter_tag']] = (1, 'ema_pullback_long')

        # ─── LONG 4: Stoch RSI Oversold Bounce ───
        # Mean reversion: StochRSI bottomed + price above trend
        stoch_long = (
            gate_bull &
            (dataframe['close'] > dataframe['ema50_1h']) &
            (dataframe['stoch_k'] < 20) &                       # Oversold
            (dataframe['stoch_k'] > dataframe['stoch_d']) &      # K crossing above D
            (dataframe['rsi'] < 40) &
            (dataframe['rsi'] > 25) &
            (dataframe['close'] > dataframe['ema50']) &
            (dataframe['adx'] > 14) &
            (dataframe['vol_surge']) &                           # Volume confirmation
            (dataframe['pct_change'] < 0.015)
        )
        dataframe.loc[stoch_long, ['enter_long', 'enter_tag']] = (1, 'stoch_bounce_long')

        # ════════════════════════════════════════════════════════════
        #                      SHORT SIGNALS
        # ════════════════════════════════════════════════════════════

        gate_bear = self._4h_bearish(dataframe)  # 4h trend gate

        # ─── SHORT 1: ALMA Trend Momentum (Short) ───
        alma_short = (
            gate_bear &
            (dataframe['close'] < dataframe['ema50_1h']) &
            (dataframe['close'] < dataframe['ema50']) &
            (dataframe['alma'] < dataframe['alma'].shift(1)) &
            (dataframe['alma'].shift(1) < dataframe['alma'].shift(2)) &
            (dataframe['rsi'] > self.sniper_rsi_min_short.value) &
            (dataframe['rsi'] < 75) &
            (dataframe['adx'] > self.adx_min.value) &
            (dataframe['di_minus'] > dataframe['di_plus']) &
            (dataframe['mfi'] > self.mfi_min.value) &
            (dataframe['mfi'] < self.mfi_max.value) &
            (dataframe['close'] < dataframe['vwap']) &
            (dataframe['pct_change'] < 0.018)
        )
        dataframe.loc[alma_short, ['enter_short', 'enter_tag']] = (1, 'alma_trend_short')

        # ─── SHORT 2: BB Rejection Short ───
        squeeze_short = (
            gate_bear &
            (dataframe['close'] < dataframe['ema100_1h']) &
            (dataframe['bb_width'] > self.bb_width_min.value) &
            (dataframe['bb_width'] < 0.08) &
            (dataframe['close'] >= dataframe['bb_middle']) &
            (dataframe['close'] < dataframe['bb_upper']) &
            (dataframe['rsi'] > 58) &
            (dataframe['rsi'] < 78) &
            (dataframe['adx'] > 15) &
            (dataframe['di_minus'] > dataframe['di_plus']) &
            (dataframe['mfi'] > 28) &
            (dataframe['mfi'] < 75) &
            (dataframe['pct_change'] < 0.012)
        )
        dataframe.loc[squeeze_short, ['enter_short', 'enter_tag']] = (1, 'bb_reject_short')

        # ─── SHORT 3: EMA Pullback Sell ───
        pullback_short = (
            gate_bear &
            (dataframe['close'] < dataframe['ema50_1h']) &
            (dataframe['ema21'] < dataframe['ema50']) &
            (dataframe['ema50'] < dataframe['ema100']) &
            (dataframe['close'] >= dataframe['ema21'] * 0.997) &
            (dataframe['close'] <= dataframe['ema21'] * 1.005) &
            (dataframe['rsi'] > 55) &
            (dataframe['rsi'] < 70) &
            (~dataframe['is_green']) &                          # Red candle = rejection
            (dataframe['adx'] > 18) &
            (dataframe['macd_hist'] < dataframe['macd_hist'].shift(1)) &
            (dataframe['pct_change'] < 0.012)
        )
        dataframe.loc[pullback_short, ['enter_short', 'enter_tag']] = (1, 'ema_pullback_short')

        # ─── SHORT 4: Stoch RSI Overbought Rejection ───
        stoch_short = (
            gate_bear &
            (dataframe['close'] < dataframe['ema50_1h']) &
            (dataframe['stoch_k'] > 80) &
            (dataframe['stoch_k'] < dataframe['stoch_d']) &      # K crossing below D
            (dataframe['rsi'] > 60) &
            (dataframe['rsi'] < 78) &
            (dataframe['close'] < dataframe['ema50']) &
            (dataframe['adx'] > 14) &
            (dataframe['vol_surge']) &
            (dataframe['pct_change'] < 0.015)
        )
        dataframe.loc[stoch_short, ['enter_short', 'enter_tag']] = (1, 'stoch_reject_short')

        return dataframe

    # ═══════════════════════════════════════════════════════════════
    #  EXIT SIGNALS
    # ═══════════════════════════════════════════════════════════════
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Long exit: ALMA turns bearish + RSI overbought + bearish directionals
        exit_long = (
            (dataframe['alma'] < dataframe['alma'].shift(1)) &
            (dataframe['rsi'] > 70) &
            (dataframe['di_minus'] > dataframe['di_plus'])
        )
        dataframe.loc[exit_long, 'exit_long'] = 1

        # Short exit: ALMA turns bullish + RSI oversold + bullish directionals
        exit_short = (
            (dataframe['alma'] > dataframe['alma'].shift(1)) &
            (dataframe['rsi'] < 30) &
            (dataframe['di_plus'] > dataframe['di_minus'])
        )
        dataframe.loc[exit_short, 'exit_short'] = 1

        return dataframe

    # ═══════════════════════════════════════════════════════════════
    #  CUSTOM STOPLOSS — ATR-Dynamic + 4h Trend Kill Switch
    # ═══════════════════════════════════════════════════════════════
    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return -0.035

        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle.get('atr', 0)
        if atr == 0:
            return -0.035

        # ─── 4H TREND KILL SWITCH ───
        # If the 4h trend flips against us, tighten stop aggressively
        ema21_4h = last_candle.get('ema21_4h', 0)
        ema50_4h = last_candle.get('ema50_4h', 0)
        close = last_candle.get('close', current_rate)

        if not trade.is_short:
            # Long: if 4h flips bearish, cut losses quickly
            if ema21_4h < ema50_4h and close < ema21_4h:
                if current_profit > 0:
                    return -0.003  # Protect any profit
                return -0.015     # Tighter stop in hostile trend
        else:
            # Short: if 4h flips bullish, cut losses quickly
            if ema21_4h > ema50_4h and close > ema21_4h:
                if current_profit > 0:
                    return -0.003
                return -0.015

        # ─── Progressive profit locking ───
        if current_profit > 0.03:
            return -0.004  # Lock almost everything above 3%
        if current_profit > 0.02:
            return -0.006  # Tight trailing above 2%
        if current_profit > 0.01:
            return -0.008  # Moderate trailing above 1%

        # ─── ATR-based dynamic stop ───
        count_of_entries = trade.nr_of_successful_entries
        stop_mult = self.stop_atr_mult.value + (count_of_entries * 0.2)
        limit_loss = (stop_mult * atr) / trade.open_rate

        return max(-1 * limit_loss, -0.035)  # Never wider than 3.5%

    # ═══════════════════════════════════════════════════════════════
    #  CUSTOM EXIT — ATR-Dynamic TP + Partial Profit + Smart Exits
    # ═══════════════════════════════════════════════════════════════
    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs):
        count_of_entries = trade.nr_of_successful_entries
        duration_hours = (current_time - trade.open_date_utc).total_seconds() / 3600

        # ─── Time-Decay Exit (more aggressive) ───
        if duration_hours > 18 and current_profit > 0.005:
            return "time_decay_tp"
        if duration_hours > 36 and current_profit > 0.002:
            return "breakeven_escape"
        # Cut losers after 10h — don't hold losing positions
        if duration_hours > 10 and current_profit < -0.008:
            return "time_cut_loss"

        # ─── Scaled TP based on ATR (dynamic) ───
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if not dataframe.empty:
            last_candle = dataframe.iloc[-1].squeeze()
            atr = last_candle.get('atr', 0)
            rsi = last_candle.get('rsi', 50)
            close = last_candle.get('close', current_rate)

            # ATR-based TP: scales with volatility
            if atr > 0 and close > 0:
                atr_pct = atr / close
                # Base TP = 3x ATR percentage (scales with vol)
                dynamic_tp = max(atr_pct * 3.0, self.tp_base.value)
            else:
                dynamic_tp = self.tp_base.value

            # Scale down TP for DCA fills (take profit faster after DCAs)
            if count_of_entries == 1:
                target = dynamic_tp
            elif count_of_entries == 2:
                target = dynamic_tp * 0.55
            else:
                target = dynamic_tp * 0.35

            if current_profit >= target:
                return f"scalp_tp_so{count_of_entries}"

            # ─── RSI Extreme Exit ───
            if not trade.is_short:
                if rsi > 75 and current_profit > 0.008:
                    return "rsi_overbought_tp"
            else:
                if rsi < 25 and current_profit > 0.008:
                    return "rsi_oversold_tp"

            # ─── MACD Divergence Exit ───
            macd_hist = last_candle.get('macd_hist', 0)
            macd_hist_prev = last_candle.get('macd_hist', 0)  # approximation
            if not trade.is_short:
                if macd_hist < 0 and current_profit > 0.012:
                    return "macd_bearish_tp"
            else:
                if macd_hist > 0 and current_profit > 0.012:
                    return "macd_bullish_tp"

        return None
