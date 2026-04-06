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

def tv_alma(series, length=34, offset=0.85, sigma=7):
    m = offset * (length - 1)
    s = length / sigma
    w = np.exp(-(np.arange(length) - m) ** 2 / (2 * s ** 2))
    w /= w.sum()
    return series.rolling(length).apply(lambda x: (x * w).sum(), raw=True)

class dcamaws_v67(IStrategy):
    def __init__(self, config: dict) -> None:
        super().__init__(config)
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        print("DEBUG: LOADED V6.7 SNIPER - IF YOU SEE THIS IT WORKS")
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")

    INTERFACE_VERSION = 3
    can_short = False 
    timeframe = '5m'
    startup_candle_count: int = 2400 
    position_adjustment_enable = False
    
    sniper_rsi_max = IntParameter(20, 40, default=30, space='buy') 
    adx_min = IntParameter(20, 50, default=35, space='buy')
    dca_atr_mult = DecimalParameter(3.0, 6.0, default=4.0, space='buy')
    tp_atr_mult = DecimalParameter(0.5, 2.0, default=1.2, space='sell')
    stop_atr_mult = DecimalParameter(2.0, 6.0, default=4.0, space='sell')

    minimal_roi = {"0": 1.0} 
    stoploss = -0.10 
    
    def informative_pairs(self):
        pairs = self.dp.current_whitelist()
        return [(pair, '1h') for pair in pairs] + [(pair, '4h') for pair in pairs]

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
        long_cond = (
            (dataframe['close'] > dataframe['ema100_4h']) & 
            (dataframe['close'] > dataframe['ema200_1h']) &
            (dataframe['rsi'] < 30) & 
            (dataframe['adx'] > 35) &
            (dataframe['alma'] > dataframe['alma'].shift(1))
        )
        dataframe.loc[long_cond, ['enter_long', 'enter_tag']] = (1, 'V6.7_Sniper')
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[:, 'exit_long'] = 0
        return dataframe
