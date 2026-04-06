import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional
from pandas import DataFrame

from freqtrade.strategy import (
    IStrategy,
    IntParameter,
    DecimalParameter,
    merge_informative_pair
)
from freqtrade.persistence import Trade
import talib.abstract as ta
from technical import qtpylib

# Performance Optimization: Using Numba for the GMA calculation
try:
    from numba import njit
except ImportError:
    def njit(func): return func

@njit
def _calc_gma_numba(avp, sigma, length, vol_period):
    n = len(avp)
    gma = np.full(n, np.nan)
    for idx in range(max(length, vol_period), n):
        s = sigma[idx]
        if s == 0: s = 0.0001
        sum_val = 0.0
        sum_weight = 0.0
        for i in range(length):
            weight = np.exp(- (((i - (length - 1)) / (2 * s)) ** 2) / 2)
            window_size = i + 1
            start = idx - window_size + 1
            curr_max = avp[start]
            curr_min = avp[start]
            for j in range(start + 1, idx + 1):
                if avp[j] > curr_max: curr_max = avp[j]
                if avp[j] < curr_min: curr_min = avp[j]
            val = (curr_max + curr_min)
            sum_val += val * weight
            sum_weight += weight
        gma[idx] = sum_val / sum_weight / 2
    return gma

def tv_alma(series, length=25, offset=0.85, sigma=7):
    m = offset * (length - 1)
    s = length / sigma
    w = np.exp(-(np.arange(length) - m)**2 / (2 * s**2))
    w /= w.sum()
    return series.rolling(length).apply(lambda x: (x * w).sum(), raw=True)

def calc_gma(avpchange, close, length=20, vol_period=20):
    sigma = close.rolling(vol_period).std().fillna(1.0).values
    avp = avpchange.values
    gma = _calc_gma_numba(avp, sigma, length, vol_period)
    return pd.Series(gma, index=close.index)

class QuantumMomentum(IStrategy):
    INTERFACE_VERSION = 3
    can_short: bool = True
    
    # V24 Quantum Singularity - Harmonized MTF
    timeframe = '1h'
    inf_timeframe = '4h'
    cust_leverage = 10.0
    
    startup_candle_count: int = 200
    stoploss = -0.03 # Tight 3% stop (30% margin at 10x)
    trailing_stop = True
    trailing_stop_positive = 0.01 
    trailing_stop_positive_offset = 0.03
    trailing_only_offset_is_reached = True
    minimal_roi = {"0": 0.05} 

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: Optional[str], side: str,
                 **kwargs) -> float:
        return self.cust_leverage

    def informative_pairs(self):
        pairs = self.dp.current_whitelist()
        return [(pair, self.inf_timeframe) for pair in pairs]

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Informative 4h Trend
        informative = self.dp.get_pair_dataframe(pair=metadata['pair'], timeframe=self.inf_timeframe)
        informative['ema_200'] = ta.EMA(informative, timeperiod=200)
        dataframe = merge_informative_pair(dataframe, informative, self.timeframe, self.inf_timeframe, ffill=True)
        
        # Harmonized Indicators
        dataframe['pchange'] = dataframe['close'].pct_change(1) * 100
        dataframe['avpchange'] = tv_alma(dataframe['pchange'], length=25, offset=0.85, sigma=7)
        dataframe['gma'] = calc_gma(dataframe['avpchange'], dataframe['close'], length=20, vol_period=20)
        dataframe['rsi'] = ta.RSI(dataframe, timeperiod=14)
        
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Final Harmonized Entry: 4h Trend + 1h Momentum Cross
        dataframe.loc[
            (
                (dataframe[f'ema_200_{self.inf_timeframe}'] > 0) &
                (dataframe['close'] > dataframe[f'ema_200_{self.inf_timeframe}']) &
                (qtpylib.crossed_above(dataframe['avpchange'], dataframe['gma'])) &
                (dataframe['rsi'] < 40) # Pullback entry
            ),
            ['enter_long', 'enter_tag']
        ] = (1, 'v24_pullback_long')

        dataframe.loc[
            (
                (dataframe[f'ema_200_{self.inf_timeframe}'] > 0) &
                (dataframe['close'] < dataframe[f'ema_200_{self.inf_timeframe}']) & # Bear market
                (qtpylib.crossed_below(dataframe['avpchange'], dataframe['gma'])) &
                (dataframe['rsi'] > 60) # Relief rally entry
            ),
            ['enter_short', 'enter_tag']
        ] = (1, 'v24_relief_short')

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Rapid exit on reverse sentiment
        dataframe.loc[
            (dataframe['rsi'] > 50) |
            (qtpylib.crossed_below(dataframe['avpchange'], dataframe['gma'])),
            'exit_long'
        ] = 1
        
        dataframe.loc[
            (dataframe['rsi'] < 50) |
            (qtpylib.crossed_above(dataframe['avpchange'], dataframe['gma'])),
            'exit_short'
        ] = 1
        
        return dataframe
