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
    DCAMaws V6.7: The Sniper Guard
    Zero DCA (disabled), high precision entry, and tight stoploss.
    Designed to find where the strategy's "edge" actually is.
    """
    INTERFACE_VERSION = 3
    can_short = False 
    timeframe = '5m'
    startup_candle_count: int = 2400 

    # --- DCA DISABLED FOR VALIDATION ---
    position_adjustment_enable = False
    
    # --- Parameters ---
    dca_atr_mult = DecimalParameter(3.0, 6.0, default=4.0, space='buy')
    tp_atr_mult = DecimalParameter(0.5, 2.0, default=1.2, space='sell')
    stop_atr_mult = DecimalParameter(2.0, 6.0, default=4.0, space='sell')
    
    # Entry Triggers - Ultra Tight
    sniper_rsi_max = IntParameter(20, 40, default=30, space='buy') 
    adx_min = IntParameter(20, 50, default=35, space='buy')

    minimal_roi = {"0": 0.02} # 2% profit target
    stoploss = -0.05 # 5% hard stop
    
    order_types = {
        'entry': 'market',
        'exit': 'market',
        'stoploss': 'market',
        'stoploss_on_exchange': False
    }

    def informative_pairs(self):
        pairs = self.dp.current_whitelist()
        tfs = ['1h', '4h']
        informative_list = []
        for pair in pairs:
            for tf in tfs:
                informative_list.append((pair, tf))
        return informative_list

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str, side: str,
                 **kwargs) -> float:
        return 3.0 # Safer leverage

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: Optional[float], max_stake: float,
                            leverage: float, entry_tag: Optional[str], side: str,
                            **kwargs) -> float:
        total_balance = self.wallets.get_total_stake_amount()
        stake_pct = 0.05 # 5% of account per trade
        stake = total_balance * stake_pct
        
        if min_stake and stake < min_stake:
            return min_stake
        return stake

    def get_indicators(self, dataframe: DataFrame, tf: str) -> DataFrame:
        if len(dataframe) < 40:
            return dataframe
        dataframe['atr'] = ta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        dataframe['ema100'] = ta.ema(dataframe['close'], length=100)
        dataframe['ema200'] = ta.ema(dataframe['close'], length=200)
        dataframe['rsi'] = ta.rsi(dataframe['close'], length=14)
        dataframe['alma'] = tv_alma(dataframe['close'], length=34, offset=0.85, sigma=7)
        
        adx_df = ta.adx(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        if adx_df is not None:
            dataframe['adx'] = adx_df['ADX_14']
        else:
            dataframe['adx'] = 0
            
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
        # V6.7 ULTRA-SNIPER
        alma_slope_up = (dataframe['alma'] > dataframe['alma'].shift(1))
        
        long_cond = (
            (dataframe['close'] > dataframe['ema100_4h']) & # Market is definitely bullish
            (dataframe['close'] > dataframe['ema200_1h']) &
            (dataframe['rsi'] < self.sniper_rsi_max.value) & # Deep dip
            (dataframe['adx'] > self.adx_min.value) & # Strong trendpower
            alma_slope_up &
            (dataframe['pct_change'] < 0.01) # Stable market
        )
        
        dataframe.loc[long_cond, ['enter_long', 'enter_tag']] = (1, 'V6.7_Sniper')
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Exit if trend breaks
        alma_slope_down = (dataframe['alma'] < dataframe['alma'].shift(1))
        dataframe.loc[alma_slope_down, 'exit_long'] = 1
        return dataframe

    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        return -0.05 # 5% static stop

    def custom_exit(self, pair: str, trade: 'Trade', current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs):
        if current_profit > 0.02:
            return "profit_target"
        return None
