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

class bangerv5_1(IStrategy):
    """
    DCAMaws V5.1: The Ultimate Banger
    Optimized for a $3,000 account with 1h timeframe, "Sniper" 15m entry, 
    7-step safety ladder, and specialized exit logic.
    """
    INTERFACE_VERSION = 3
    can_short = False # LONG ONLY 
    timeframe = '1h'
    startup_candle_count: int = 2400 

    # --- DCA SETTINGS ---
    position_adjustment_enable = True
    max_entry_multiplier = 10 
    initial_stake_amount = 2.0 # $2 Micro-Seed entry

    # --- Hyper Parameters ---
    dca_atr_mult = DecimalParameter(1.5, 4.0, default=2.4, space='buy')
    tp_atr_mult = DecimalParameter(0.5, 2.0, default=1.0, space='sell')
    stop_atr_mult = DecimalParameter(4.0, 7.0, default=6.0, space='sell')
    adx_min = IntParameter(20, 35, default=25, space='buy')
    sniper_rsi_max = IntParameter(30, 50, default=40, space='buy')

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
        tfs = ['15m', '4h', '1d'] # Added 15m for Sniper Entry
        informative_list = []
        for pair in pairs:
            for tf in tfs:
                informative_list.append((pair, tf))
        return informative_list

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str, side: str,
                 **kwargs) -> float:
        return 3.0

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
        if count_of_buys > 7: # V5.1: 7-Step Recovery
            return None

        dataframe, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle['atr']
        
        # Scaling Distance
        dist_multiplier = (count_of_buys + 1.2) * self.dca_atr_mult.value
        threshold = (dist_multiplier * atr) / trade.open_rate
        
        if current_profit > (-1 * threshold):
            return None

        # Scaling Multipliers: 1.5x to 3.5x
        multipliers = [1.5, 2.0, 2.0, 2.5, 3.0, 3.5, 4.0]
        multiplier = multipliers[count_of_buys - 1]

        stake_to_add = trade.stake_amount * multiplier
        total_balance = self.wallets.get_total_stake_amount()
        if (trade.stake_amount + stake_to_add) > (total_balance * 0.30): # Capped at 30%
            return None
            
        return stake_to_add

    def get_indicators(self, dataframe: DataFrame, tf: str) -> DataFrame:
        if len(dataframe) < 40:
            return dataframe
        dataframe['atr'] = ta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        dataframe['ema100'] = ta.ema(dataframe['close'], length=100)
        dataframe['rsi'] = ta.rsi(dataframe['close'], length=14)
        dataframe['alma'] = tv_alma(dataframe['close'], length=34, offset=0.85, sigma=7)
        adx_df = ta.adx(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        if adx_df is not None:
            dataframe['adx'] = adx_df['ADX_14']
        else:
            dataframe['adx'] = 0
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = self.get_indicators(dataframe, self.timeframe)
        
        # Handle Faster Timeframe (15m) separately
        inf_15m = self.dp.get_pair_dataframe(metadata['pair'], '15m')
        inf_15m = self.get_indicators(inf_15m, '15m')
        
        # Resample 15m RSI to base timeframe (1h)
        # We ensure 'date' is a datetime object and set as index for resampling
        inf_15m['date'] = pd.to_datetime(inf_15m['date'])
        resampled_15m = inf_15m.set_index('date')['rsi'].resample('1h').last().ffill().reset_index()
        resampled_15m.columns = ['date', 'rsi_15m']
        
        # Ensure main dataframe date is also datetime for merging
        dataframe['date'] = pd.to_datetime(dataframe['date'])
        dataframe = pd.merge(dataframe, resampled_15m, on='date', how='left')

        # Handle Slower Timeframes (4h, 1d) using standard merge
        for tf in ['4h', '1d']:
            inf_df = self.dp.get_pair_dataframe(metadata['pair'], tf)
            inf_df = self.get_indicators(inf_df, tf)
            dataframe = merge_informative_pair(dataframe, inf_df, self.timeframe, tf, ffill=True)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # V5.1 sniper momentum burst + 15m RSI dip check
        alma_slope_up = (dataframe['alma'] > dataframe['alma'].shift(1))
        
        long_cond = (
            (dataframe['close'] > dataframe['ema100_4h']) & # Bullish 4h Trend
            (dataframe['adx'] > self.adx_min.value) &       # Trend Power
            (dataframe['rsi_15m'] < self.sniper_rsi_max.value) & # Sniper Dip Entry
            alma_slope_up                                    # Local momentum
        )
        
        dataframe.loc[long_cond, ['enter_long', 'enter_tag']] = (1, 'V5.1_Ultimate_Banger')
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[:, 'exit_long'] = 0
        return dataframe

    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        # ATR-Based Hard Stop from average price
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle['atr']
        limit_loss = (self.stop_atr_mult.value * atr) / trade.open_rate
        return -1 * limit_loss

    def custom_exit(self, pair: str, trade: 'Trade', current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs):
        count_of_buys = trade.nr_of_successful_buys
        duration_hours = (current_time - trade.open_date_utc).total_seconds() / 3600
        
        # 1. 5-Day Safety Valve
        if duration_hours > 120:
            return "time_exit_5d"

        # 2. Breakeven Escape
        if duration_hours > 48 and current_profit > 0.002:
            return "breakeven_escape"

        # 3. V5.1 DYNAMIC TARGETS: Fast Rotation
        if count_of_buys == 1:
            target_profit = 0.025
        elif count_of_buys <= 3:
            target_profit = 0.012
        else: # Heavy Trade Recovery
            target_profit = 0.008 
        
        if current_profit >= target_profit:
            max_profit = trade.calc_profit_ratio(trade.max_rate)
            if (max_profit - current_profit) > 0.005: # Trail by 0.5%
                return "dca_tp_trailing"
            
        return None
