# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401

import numpy as np
import pandas as pd
import pandas_ta as ta
from datetime import datetime, timedelta, timezone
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

class dcamaws_v69(IStrategy):
    """
    DCAMaws V6.9: The Platinum Edge
    Hybrid Scalper: High-frequency logic combined with "Safety-First" Trend Filtering.
    """
    INTERFACE_VERSION = 3
    can_short = False 
    timeframe = '5m'
    startup_candle_count: int = 2400 

    # --- DCA SETTINGS ---
    position_adjustment_enable = True
    max_entry_multiplier = 5 
    
    # --- Parameters ---
    dca_atr_mult = DecimalParameter(2.0, 4.0, default=2.8, space='buy')
    tp_atr_mult = DecimalParameter(0.5, 1.5, default=1.0, space='sell')
    stop_atr_mult = DecimalParameter(4.0, 10.0, default=7.0, space='sell')
    
    # Entry Triggers - Optimized for Market Rotation
    sniper_rsi_max = IntParameter(30, 50, default=42, space='buy') 
    adx_min = IntParameter(15, 35, default=20, space='buy')

    minimal_roi = {"0": 100.0} 
    stoploss = -0.99 
    
    order_types = {
        'entry': 'market', 'exit': 'market', 'stoploss': 'market', 'stoploss_on_exchange': False
    }

    def informative_pairs(self):
        pairs = self.dp.current_whitelist()
        return [(pair, '1h') for pair in pairs] + [(pair, '4h') for pair in pairs]

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str, side: str, **kwargs) -> float:
        return 7.0 

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: Optional[float], max_stake: float,
                            leverage: float, entry_tag: Optional[str], side: str, **kwargs) -> float:
        total_balance = self.wallets.get_total_stake_amount()
        stake_pct = 0.002 # 0.2% per entry
        stake = total_balance * stake_pct
        return max(stake, min_stake) if min_stake else stake

    def adjust_trade_position(self, trade: Trade, current_time: datetime,
                               current_rate: float, current_profit: float,
                               min_stake: float, max_stake: float, **kwargs) -> Optional[float]:
        count_of_buys = trade.nr_of_successful_buys
        if count_of_buys > 5: return None

        dataframe, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle['atr']
        
        # Adaptive Spacing (3.0x to 6.0x ATR)
        dist_multiplier = (count_of_buys + 2.0) * self.dca_atr_mult.value
        threshold = (dist_multiplier * atr) / trade.open_rate
        
        if current_profit > (-1 * threshold): return None

        # LINEAR SCALE: No exponential explosion
        initial_stake = trade.stake_amount / count_of_buys
        stake_to_add = initial_stake * 1.1 # Moderate 10% increase per step for better recovery

        total_balance = self.wallets.get_total_stake_amount()
        if (trade.stake_amount + stake_to_add) > (total_balance * 0.12): return None
        return stake_to_add

    def get_indicators(self, dataframe: DataFrame, tf: str) -> DataFrame:
        dataframe['atr'] = ta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        dataframe['ema100'] = ta.ema(dataframe['close'], length=100)
        dataframe['ema200'] = ta.ema(dataframe['close'], length=200)
        dataframe['rsi'] = ta.rsi(dataframe['close'], length=14)
        dataframe['alma'] = tv_alma(dataframe['close'], length=34, offset=0.85, sigma=7)
        adx = ta.adx(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        dataframe['adx'] = adx['ADX_14'] if adx is not None else 0
        dataframe['pct_change'] = dataframe['close'].pct_change().abs()
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = self.get_indicators(dataframe, self.timeframe)
        for tf in ['1h', '4h']:
            inf_df = self.dp.get_pair_dataframe(metadata['pair'], tf)
            inf_df = self.get_indicators(inf_df, tf)
            dataframe = merge_informative_pair(dataframe, inf_df, self.timeframe, tf, ffill=True)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # V6.9 HYBRID FILTERS
        long_cond = (
            (dataframe['close'] > dataframe['ema200_4h']) & # Use 200 for more entries
            (dataframe['close'] > dataframe['ema200_1h']) &
            (dataframe['rsi'] < self.sniper_rsi_max.value) & 
            (dataframe['adx'] > self.adx_min.value) &
            (dataframe['alma'] > dataframe['alma'].shift(1)) &
            (dataframe['pct_change'] < 0.015)
        )
        dataframe.loc[long_cond, ['enter_long', 'enter_tag']] = (1, 'V6.9_Edge')
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[:, 'exit_long'] = 0
        return dataframe

    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle['atr']
        limit_loss = (self.stop_atr_mult.value * atr) / trade.open_rate
        return -1 * limit_loss

    def custom_exit(self, pair: str, trade: 'Trade', current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs):
        count_of_buys = trade.nr_of_successful_buys
        duration_hours = (current_time - trade.open_date_utc).total_seconds() / 3600
        
        # Smart Stop Loss (ATR-based instead of time-based)
        if duration_hours > 96 and current_profit > 0.002: return "breakeven_escape"

        if count_of_buys == 1: target_profit = 0.012
        elif count_of_buys <= 2: target_profit = 0.007
        else: target_profit = 0.003
        
        if current_profit >= target_profit: return "scalp_tp"
        return None
