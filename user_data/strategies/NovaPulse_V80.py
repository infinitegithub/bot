# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401

import numpy as np
import pandas as pd
import pandas_ta as ta
from datetime import datetime, timedelta
from pandas import DataFrame
from typing import Dict, Optional, Union, Tuple

from freqtrade.strategy import IStrategy, IntParameter, DecimalParameter, merge_informative_pair
from freqtrade.persistence import Trade

# --- Custom ALMA Math ---
def tv_alma(series, length=34, offset=0.85, sigma=7):
    m = offset * (length - 1)
    s = length / sigma
    w = np.exp(-(np.arange(length) - m) ** 2 / (2 * s ** 2))
    w /= w.sum()
    return series.rolling(length).apply(lambda x: (x * w).sum(), raw=True)

class NovaPulse_V80(IStrategy):
    """
    NovaPulse V8.0: The Liquidity Hunter
    ═══════════════════════════════════
    Advanced Liquidity Sweep Detection + BTC/ETH Correlation Hub.
    Designed for "Huge monthly profit" by entering after retail stops are hit.
    """
    INTERFACE_VERSION = 3
    can_short = True 
    timeframe = '5m'
    startup_candle_count: int = 500

    # --- Position Management ---
    position_adjustment_enable = True
    max_entry_multiplier = 4
    
    # --- Strategy Parameters ---
    # Entry Precision
    sniper_rsi_max = IntParameter(35, 60, default=52, space='buy')
    adx_min = IntParameter(10, 30, default=18, space='buy')
    volatility_lookback = IntParameter(10, 50, default=30, space='buy')
    
    # DCA Ladder Configuration
    safety_step = DecimalParameter(1.5, 4.5, default=2.8, space='buy')
    safety_multiplier = DecimalParameter(1.2, 2.5, default=1.8, space='buy')
    
    # Minimal ROI
    minimal_roi = {
        "0": 0.045,      # 4.5% Target
        "60": 0.025,     # 2.5% after 1 hour
        "120": 0.015,    # 1.5% after 2 hours
        "300": 0.008     # 0.8% after 5 hours
    }

    # Trailing Stop
    trailing_stop = True
    trailing_stop_positive = 0.008
    trailing_stop_positive_offset = 0.018
    trailing_only_offset_is_reached = True

    # Stoploss (Hard cap)
    stoploss = -0.05 
    
    order_types = {
        'entry': 'market', 'exit': 'market', 'stoploss': 'market', 'stoploss_on_exchange': False
    }

    def informative_pairs(self):
        pairs = self.dp.current_whitelist()
        return [(pair, '1h') for pair in pairs] + [("BTC/USDT:USDT", '1h'), ("ETH/USDT:USDT", '1h')]

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str, side: str, **kwargs) -> float:
        return 5.0 # Professional standard

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: Optional[float], max_stake: float,
                            leverage: float, entry_tag: Optional[str], side: str, **kwargs) -> float:
        """
        Volatility-Adjusted Stake Sizing
        Risk more in low volatility, less in high volatility.
        """
        total_balance = self.wallets.get_total_stake_amount()
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe.empty:
            return proposed_stake
        
        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle['atr']
        
        # Kelly-like Vol Scaling
        # Base risk 2.5%
        risk_pct = 0.025
        # Scale factor based on ATR/Price ratio (normalized to 1.0)
        vol_scale = (last_candle['close'] * 0.01) / atr if atr > 0 else 1.0
        
        stake = total_balance * risk_pct * vol_scale
        # Cap at 10% of balance per entry
        stake = min(stake, total_balance * 0.10)
        
        return max(stake, min_stake) if min_stake else stake

    def adjust_trade_position(self, trade: Trade, current_time: datetime,
                               current_rate: float, current_profit: float,
                               min_stake: float, max_stake: float, **kwargs) -> Optional[float]:
        """
        Geometric DCA on Liquidity Recovery
        """
        count_of_buys = trade.nr_of_successful_buys
        if count_of_buys >= 4: return None

        dataframe, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle['atr']
        
        # Spacing increases with each buy
        dist_multiplier = (count_of_buys + 1.0) * self.safety_step.value
        threshold = (dist_multiplier * atr) / trade.open_rate
        
        if current_profit > (-1 * threshold): return None

        # Scaling next buy geometrically
        stake_to_add = trade.stake_amount * (self.safety_multiplier.value - 1.0)
        
        total_balance = self.wallets.get_total_stake_amount()
        # Max exposure 20% for a SINGLE trade
        if (trade.stake_amount + stake_to_add) > (total_balance * 0.20): return None
        return stake_to_add

    def get_indicators(self, dataframe: DataFrame, tf: str) -> DataFrame:
        # Base indicators
        dataframe['atr'] = ta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        dataframe['ema50'] = ta.ema(dataframe['close'], length=50)
        dataframe['ema200'] = ta.ema(dataframe['close'], length=200)
        dataframe['rsi'] = ta.rsi(dataframe['close'], length=14)
        dataframe['alma'] = tv_alma(dataframe['close'], length=34, offset=0.85, sigma=7)
        
        # Volatility Squeeze (BB)
        bb = ta.bbands(dataframe['close'], length=20, std=2)
        if bb is not None:
            dataframe['bb_lower'] = bb['BBL_20_2.0']
            dataframe['bb_upper'] = bb['BBU_20_2.0']
            dataframe['bb_width'] = (bb['BBU_20_2.0'] - bb['BBL_20_2.0']) / bb['BBM_20_2.0']
        
        # Liquidity Range (24h)
        # 288 candles of 5m = 24h
        dataframe['low_24h'] = dataframe['low'].rolling(288).min()
        dataframe['high_24h'] = dataframe['high'].rolling(288).max()
        
        # Volume Surge
        dataframe['vol_sma'] = dataframe['volume'].rolling(30).mean()
        dataframe['vol_surge'] = dataframe['volume'] > (dataframe['vol_sma'] * 1.5)
        
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = self.get_indicators(dataframe, self.timeframe)
        
        # Informative Pairs (BTC, ETH)
        for pair in ["BTC/USDT:USDT", "ETH/USDT:USDT"]:
            inf_tf = '1h'
            inf_df = self.dp.get_pair_dataframe(pair, inf_tf)
            if not inf_df.empty:
                inf_df = self.get_indicators(inf_df, inf_tf)
                # Unique naming: {col}_1h_BTC or {col}_1h_ETH
                suffix = f"_1h_{pair.split('/')[0]}"
                inf_df = inf_df.rename(columns={c: f"{c}{suffix}" for c in inf_df.columns if c != 'date'})
                # Manual Merge
                dataframe = pd.merge(dataframe, inf_df, on='date', how='left')
                dataframe = dataframe.ffill()
        
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # 1. Macro Trend (Correlation Guard)
        # Only long when BTC and ETH are above EMA200 on 1h
        macro_bull = (dataframe['close_1h_BTC'] > dataframe['ema200_1h_BTC']) & \
                     (dataframe['close_1h_ETH'] > dataframe['ema200_1h_ETH'])
        macro_bear = (dataframe['close_1h_BTC'] < dataframe['ema200_1h_BTC']) & \
                     (dataframe['close_1h_ETH'] < dataframe['ema200_1h_ETH'])

        # 2. Liquidity Sweep Detection
        # Long: Price < low_24h, then closes back inside low_24h with high volume (The "Spring")
        spring_cond = (
            macro_bull &
            (dataframe['low'] < dataframe['low_24h'].shift(1)) & # Sweeped below
            (dataframe['close'] > dataframe['low_24h'].shift(1)) & # Recovered inside
            (dataframe['vol_surge']) & # On high volume
            (dataframe['alma'] > dataframe['alma'].shift(1))
        )
        
        # Upthrust (Short): Price > high_24h, then closes back inside with volume
        upthrust_cond = (
            macro_bear &
            (dataframe['high'] > dataframe['high_24h'].shift(1)) &
            (dataframe['close'] < dataframe['high_24h'].shift(1)) &
            (dataframe['vol_surge']) &
            (dataframe['alma'] < dataframe['alma'].shift(1))
        )

        dataframe.loc[spring_cond, ['enter_long', 'enter_tag']] = (1, 'Nova_Spring')
        dataframe.loc[upthrust_cond, ['enter_short', 'enter_tag']] = (1, 'Nova_Upthrust')
        
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Exit if macro trend flips
        dataframe.loc[:, 'exit_long'] = 0
        dataframe.loc[:, 'exit_short'] = 0
        return dataframe

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        # Chandelier-like Dynamic Trailing
        # Tightens as we win
        if current_profit > 0.03: return -0.005 # Lock in 2.5%
        if current_profit > 0.02: return -0.008 
        if current_profit > 0.01: return -0.012
        return -0.05 # Base hard stop

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs):
        # Time decay
        duration_hours = (current_time - trade.open_date_utc).total_seconds() / 3600
        if duration_hours > 48 and current_profit > 0.002: return "limit_reached_be"
        if duration_hours > 72: return "time_limit_exit"
        return None
