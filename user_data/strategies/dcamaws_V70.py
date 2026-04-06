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

# --- Custom ALMA Math ---
def tv_alma(series, length=34, offset=0.85, sigma=7):
    m = offset * (length - 1)
    s = length / sigma
    w = np.exp(-(np.arange(length) - m) ** 2 / (2 * s ** 2))
    w /= w.sum()
    return series.rolling(length).apply(lambda x: (x * w).sum(), raw=True)

class dcamaws_V70(IStrategy):
    """
    DCAMaws V7.0: The Golden Gun
    Professional-grade scalping engine with trailing guards and trend-aware recovery.
    Designed for exponential growth while maintaining near-zero liquidation risk.
    """
    INTERFACE_VERSION = 3
    can_short = False 
    timeframe = '5m'
    startup_candle_count: int = 2400 

    # --- Position Management ---
    position_adjustment_enable = True
    max_entry_multiplier = 4 # Optimized safety steps
    
    # --- Strategy Parameters ---
    dca_atr_mult = DecimalParameter(2.5, 4.5, default=3.0, space='buy')
    tp_atr_mult = DecimalParameter(0.8, 1.5, default=1.2, space='sell')
    stop_atr_mult = DecimalParameter(4.0, 8.0, default=6.0, space='sell')
    
    # Entry Precision
    sniper_rsi_max = IntParameter(35, 60, default=48, space='buy')
    adx_min = IntParameter(5, 30, default=15, space='buy') 
    volatility_threshold = DecimalParameter(0.3, 1.0, default=0.7, space='buy')

    # DCA Ladder Configuration
    safety_step = DecimalParameter(1.5, 3.5, default=2.5, space='buy')
    safety_multiplier = DecimalParameter(1.2, 2.0, default=1.5, space='buy')
    max_dca_buys = IntParameter(3, 6, default=5, space='buy')

    minimal_roi = {
        "0": 0.04,      # 4% Target
        "60": 0.02,     # 2% Target after 1 hour
        "120": 0.012,   # 1.2% Target after 2 hours
        "240": 0.005    # 0.5% Target after 4 hours
    }

    # Trailing Stop Management
    trailing_stop = True
    trailing_stop_positive = 0.01
    trailing_stop_positive_offset = 0.02
    trailing_only_offset_is_reached = True

    stoploss = -0.15 # 15% Max Hard Stop (Guarded by DCA)
    
    order_types = {
        'entry': 'market', 'exit': 'market', 'stoploss': 'market', 'stoploss_on_exchange': False
    }

    def informative_pairs(self):
        pairs = self.dp.current_whitelist()
        return [(pair, '1h') for pair in pairs] + [(pair, '4h') for pair in pairs]

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str, side: str, **kwargs) -> float:
        return 5.0 # Professional standard leverage

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: Optional[float], max_stake: float,
                            leverage: float, entry_tag: Optional[str], side: str, **kwargs) -> float:
        total_balance = self.wallets.get_total_stake_amount()
        stake_pct = 0.005 # 0.5% per entry
        stake = total_balance * stake_pct
        return max(stake, min_stake) if min_stake else stake

    def adjust_trade_position(self, trade: Trade, current_time: datetime,
                               current_rate: float, current_profit: float,
                               min_stake: float, max_stake: float, **kwargs) -> Optional[float]:
        """
        Geometric Safety Order Ladder
        Scales entries exponentially to recover from drawdown aggressively but with cap.
        """
        count_of_buys = trade.nr_of_successful_buys
        if count_of_buys >= self.max_dca_buys.value:
            return None

        dataframe, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle['atr']
        
        # Adaptive spacing: deeper buys require more price movement
        dist_multiplier = (count_of_buys + 1.0) * self.safety_step.value
        threshold = (dist_multiplier * atr) / trade.open_rate
        
        if current_profit > (-1 * threshold):
            return None

        # Geometric Stake Scaling
        # Each new buy is M^N * initial_stake
        # We estimate initial stake as trade.stake_amount / sum(multipliers)
        # However, it's easier to just use a multiplier on the LAST stake or a relative one.
        # We will use: next_stake = current_total_stake * multiplier
        stake_to_add = trade.stake_amount * (self.safety_multiplier.value - 1.0)
        
        # Ensure it meets min_stake
        if stake_to_add < min_stake:
            stake_to_add = min_stake

        total_balance = self.wallets.get_total_stake_amount()
        # Max exposure 15% for a SINGLE trade (Risk reduction)
        if (trade.stake_amount + stake_to_add) > (total_balance * 0.15):
            return None

        return stake_to_add

    def get_indicators(self, dataframe: DataFrame, tf: str) -> DataFrame:
        dataframe['atr'] = ta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        dataframe['atr_mean'] = dataframe['atr'].rolling(30).mean()
        dataframe['ema200'] = ta.ema(dataframe['close'], length=200)
        dataframe['rsi'] = ta.rsi(dataframe['close'], length=14)
        dataframe['alma'] = tv_alma(dataframe['close'], length=34, offset=0.85, sigma=7)
        adx = ta.adx(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        dataframe['adx'] = adx['ADX_14'] if adx is not None else 0
        dataframe['pct_change'] = dataframe['close'].pct_change().abs()
        
        # BB for volatility squeeze/expansion
        bb = ta.bbands(dataframe['close'], length=20, std=2)
        if bb is not None:
            dataframe['bb_width'] = (bb['BBU_20_2.0'] - bb['BBL_20_2.0']) / bb['BBM_20_2.0']
        else:
            dataframe['bb_width'] = 0
            
        # Dip Detection (StochRSI)
        stoch = ta.stochrsi(dataframe['close'], length=14, rsi_length=14, k=3, d=3)
        if stoch is not None:
            dataframe['stoch_k'] = stoch['STOCHRSIk_14_14_3_3']
            dataframe['stoch_d'] = stoch['STOCHRSId_14_14_3_3']
        else:
            dataframe['stoch_k'] = 50
            dataframe['stoch_d'] = 50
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
            (dataframe['close'] > dataframe['ema200_4h']) & 
            (dataframe['close'] > dataframe['ema200_1h']) &
            (dataframe['rsi'] < self.sniper_rsi_max.value) & 
            (dataframe['stoch_k'] < 30) & # Conservative dip check
            (dataframe['adx'] > self.adx_min.value) &
            (dataframe['alma'] > dataframe['alma'].shift(1)) &
            (dataframe['atr'] > dataframe['atr_mean'] * self.volatility_threshold.value) & 
            (dataframe['pct_change'] < 0.015)
        )
        dataframe.loc[long_cond, ['enter_long', 'enter_tag']] = (1, 'V7.1_Golden_Strike')
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe.loc[:, 'exit_long'] = 0
        return dataframe

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        last_candle = dataframe.iloc[-1].squeeze()
        atr = last_candle['atr']
        limit_loss = (self.stop_atr_mult.value * atr) / trade.open_rate
        return -1 * limit_loss

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs):
        # 1. Breakeven Escape for stale trades
        duration_hours = (current_time - trade.open_date_utc).total_seconds() / 3600
        if duration_hours > 72 and current_profit > 0.002:
            return "breakeven_escape"
        
        # 2. Position-based exit reduction
        # If we have many buys, lower the profit target to clear risk
        buys = trade.nr_of_successful_buys
        if buys >= 4 and current_profit > 0.005:
            return "dca_target_reduced_4"
        if buys >= 3 and current_profit > 0.01:
            return "dca_target_reduced_3"
        
        return None
