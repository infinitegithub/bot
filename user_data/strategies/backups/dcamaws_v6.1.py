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

class dcamaws(IStrategy):
    """
    DCAMaws V6.1: The True Machine Gun
    Ultra-high frequency micro-scalping system.
    Optimized for hundreds of trades per day across 20+ pairs.
    """
    INTERFACE_VERSION = 3
    can_short = False # LONG ONLY 
    timeframe = '5m'
    startup_candle_count: int = 2400 

    # --- DCA SETTINGS ---
    position_adjustment_enable = True
    max_entry_multiplier = 15 
    initial_stake_amount = 0.50 # $0.50 Micro-entry

    # --- Hyper Parameters (Scalping Focused) ---
    dca_atr_mult = DecimalParameter(0.8, 2.5, default=1.2, space='buy')
    tp_atr_mult = DecimalParameter(0.2, 1.0, default=0.5, space='sell')
    stop_atr_mult = DecimalParameter(4.0, 8.0, default=6.0, space='sell')
    
    # Loosened filters for high frequency
    sniper_rsi_max = IntParameter(35, 55, default=45, space='buy')

    minimal_roi = {"0": 100.0}
    stoploss = -0.99 
    
    order_types = {
        'entry': 'market',
        'exit': 'market',
        'stoploss': 'market',
        'stoploss_on_exchange': False
    }

    def informative_pairs(self):
        pairs = self.dp.current_whitelist()
        tfs = ['1h']
        informative_list = []
        for pair in pairs:
            for tf in tfs:
                informative_list.append((pair, tf))
        return informative_list

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str, side: str,
                 **kwargs) -> float:
        return 20.0 # Extreme leverage to allow $0.50 margin trades to meet $10 notional

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: Optional[float], max_stake: float,
                            leverage: float, entry_tag: Optional[str], side: str,
                            **kwargs) -> float:
        if min_stake and self.initial_stake_amount < min_stake:
            return min_stake
        return self.initial_stake_amount

    def adjust_trade_position(self, trade: Trade, current_time: datetime,
                              current_rate: float, current_profit: float,
                              min_stake: float, max_stake: float,
                              **kwargs) -> Optional[float]:
        count_of_buys = trade.nr_of_successful_buys
        if count_of_buys > 10: # V6.1: 10-Step Recovery
            return None

        dataframe, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle['atr']
        
        # Ultra-Tight DCA (0.4% - 0.7% spacing)
        dist_multiplier = (count_of_buys + 0.5) * self.dca_atr_mult.value
        threshold = (dist_multiplier * atr) / trade.open_rate
        
        if current_profit > (-1 * threshold):
            return None

        multipliers = [1.2, 1.5, 1.5, 2.0, 2.0, 2.5, 2.5, 3.0, 3.0, 3.5]
        multiplier = multipliers[count_of_buys - 1]

        stake_to_add = trade.stake_amount * multiplier
        total_balance = self.wallets.get_total_stake_amount()
        if (trade.stake_amount + stake_to_add) > (total_balance * 0.40): # Capped at 40%
            return None
            
        return stake_to_add

    def get_indicators(self, dataframe: DataFrame, tf: str) -> DataFrame:
        if len(dataframe) < 40:
            return dataframe
        dataframe['atr'] = ta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        dataframe['ema200'] = ta.ema(dataframe['close'], length=200) # Global Anchor
        dataframe['rsi'] = ta.rsi(dataframe['close'], length=14)
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = self.get_indicators(dataframe, self.timeframe)
        for tf in ['1h']:
            inf_df = self.dp.get_pair_dataframe(metadata['pair'], tf)
            inf_df = self.get_indicators(inf_df, tf)
            dataframe = merge_informative_pair(dataframe, inf_df, self.timeframe, tf, ffill=True)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # V6.1 "Machine Gun" Entry: Global 1h Bull Market + Local 5m Dip
        long_cond = (
            (dataframe['close'] > dataframe['ema200_1h']) & # Global 1h Bullish
            (dataframe['rsi'] < self.sniper_rsi_max.value)   # Local 5m Local Dip
        )
        
        dataframe.loc[long_cond, ['enter_long', 'enter_tag']] = (1, 'V6.1_Machine_Gun')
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
        
        # 1. 12-Hour Safety Valve (Ultra-fast rotation)
        if duration_hours > 12:
            return "time_exit_12h"

        # 2. Breakeven Escape
        if duration_hours > 4 and current_profit > 0.001:
            return "breakeven_escape"

        # 3. V6.1 Micro-Targets (0.5% - 0.8%)
        if count_of_buys == 1:
            target_profit = 0.008
        elif count_of_buys <= 3:
            target_profit = 0.005
        else: # Large Recovery Target
            target_profit = 0.003 
        
        if current_profit >= target_profit:
            # Check if profit starts to drop from high
            max_profit = trade.calc_profit_ratio(trade.max_rate)
            if (max_profit - current_profit) > 0.002: # Trail by 0.2%
                return "scalp_tp_trailing"
            
        return None
