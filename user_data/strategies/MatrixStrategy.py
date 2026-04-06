# pragma pylint: disable=missing-docstring, invalid-name, pointless-string-statement
# flake8: noqa: F401

import numpy as np
import pandas as pd
import pandas_ta as ta
from datetime import datetime
from pandas import DataFrame

from freqtrade.strategy import IStrategy
from freqtrade.persistence import Trade

# --- Custom ALMA Math from your script ---
def tv_alma(series, length=25, offset=0.65, sigma=7):
    m = offset * (length - 1)
    s = length / sigma
    w = np.exp(-(np.arange(length) - m) ** 2 / (2 * s ** 2))
    w /= w.sum()
    return series.rolling(length).apply(lambda x: (x * w).sum(), raw=True)

class MatrixStrategy(IStrategy):
    """
    Matrix Strategy: Ported from custom ccxt trading engine.
    Executes SQUEEZE and ALMA momentum breakouts with dynamic ATR Risk:Reward parameters.
    """
    # Strategy interface version
    INTERFACE_VERSION = 3

    # Enable Futures and Shorting
    can_short = True

    # Your script required at least 210 candles to warm up the indicators
    startup_candle_count: int = 210

    # We disable standard Freqtrade ROI and Stoploss because your strategy
    # uses dynamic, ATR-based Take Profits and Stop Losses.
    minimal_roi = { "0": 100 }  # 10000% (Disabled)
    stoploss = -0.99            # -99% (Disabled, controlled by custom_exit)

    # We define standard order types
    order_types = {
        'entry': 'market',
        'exit': 'market',
        'stoploss': 'market',
        'stoploss_on_exchange': False
    }

    # Apply the 20x Leverage from your script
    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str, side: str,
                 **kwargs) -> float:
        return 20.0

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # 1. Calculate ATR for dynamic risk targeting
        dataframe['atr'] = ta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)

        # 2. Calculate your custom ALMA indicator
        dataframe['alma'] = tv_alma(dataframe['close'], length=25, offset=0.65, sigma=7)

        # 3. Calculate Squeeze (Using pandas_ta squeeze)
        sqz = ta.squeeze(dataframe['high'], dataframe['low'], dataframe['close'])
        # pandas_ta returns multiple columns. SQZ_ON tells us if the squeeze is firing.
        if sqz is not None and not sqz.empty:
            # The exact column name varies by pandas_ta version, usually it's the second column for 'SQZ_ON'
            dataframe['sqz_on'] = sqz.iloc[:, 1]
        else:
            dataframe['sqz_on'] = 0

        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # --- ALMA Strategy Entries ---
        dataframe.loc[
            (
                (dataframe['close'] > dataframe['alma']) &
                (dataframe['close'].shift(1) <= dataframe['alma'].shift(1)) & # Just crossed above
                (dataframe['volume'] > 0)
            ),
            ['enter_long', 'enter_tag']] = (1, 'ALMA')

        dataframe.loc[
            (
                (dataframe['close'] < dataframe['alma']) &
                (dataframe['close'].shift(1) >= dataframe['alma'].shift(1)) & # Just crossed below
                (dataframe['volume'] > 0)
            ),
            ['enter_short', 'enter_tag']] = (1, 'ALMA')


        # --- SQUEEZE Strategy Entries ---
        dataframe.loc[
            (
                (dataframe['sqz_on'] > 0) & # Squeeze is firing
                (dataframe['close'] > dataframe['close'].shift(1)) & # Price is moving up
                (dataframe['volume'] > 0)
            ),
            ['enter_long', 'enter_tag']] = (1, 'SQUEEZE')

        dataframe.loc[
            (
                (dataframe['sqz_on'] > 0) & # Squeeze is firing
                (dataframe['close'] < dataframe['close'].shift(1)) & # Price is moving down
                (dataframe['volume'] > 0)
            ),
            ['enter_short', 'enter_tag']] = (1, 'SQUEEZE')

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Exits are entirely handled dynamically by `custom_exit` below based on your ATR math.
        dataframe.loc[:, 'exit_long'] = 0
        dataframe.loc[:, 'exit_short'] = 0
        return dataframe

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                    current_profit: float, **kwargs):
        """
        Replicates your exact `execute_entry` dynamic risk-to-reward math.
        Constantly checks the current price against the ATR-calculated targets.
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe is None or dataframe.empty:
            return None

        # Get the ATR value from the candle where the trade was opened
        trade_date = trade.open_date_utc
        filtered = dataframe.loc[dataframe['date'] <= trade_date]
        if filtered.empty:
            # Fallback: use the earliest available candle (e.g. during startup warmup)
            open_candle = dataframe.iloc[0]
        else:
            open_candle = filtered.iloc[-1]
        atr = open_candle['atr']
        if atr is None or (hasattr(atr, '__float__') and not atr == atr):  # NaN guard
            return None

        # --- ALMA EXITS (3.5x RR) ---
        if trade.enter_tag == 'ALMA':
            # Stop Loss: Entry +/- (ATR * 2.2)
            sl_price = trade.open_rate - (atr * 2.2) if not trade.is_short else trade.open_rate + (atr * 2.2)

            # Take Profit: Risk Unit * 3.5
            risk_unit = abs(trade.open_rate - sl_price)
            tp_price = trade.open_rate + (risk_unit * 3.5) if not trade.is_short else trade.open_rate - (risk_unit * 3.5)

            if not trade.is_short: # LONG EXITS
                if current_rate <= sl_price: return 'alma_sl'
                if current_rate >= tp_price: return 'alma_tp'
            else:                  # SHORT EXITS
                if current_rate >= sl_price: return 'alma_sl'
                if current_rate <= tp_price: return 'alma_tp'

        # --- SQUEEZE EXITS (2.5x RR) ---
        elif trade.enter_tag == 'SQUEEZE':
            # Stop Loss: Entry +/- (ATR * 2.8)
            sl_price = trade.open_rate - (atr * 2.8) if not trade.is_short else trade.open_rate + (atr * 2.8)

            # Take Profit: Risk Unit * 2.5
            risk_unit = abs(trade.open_rate - sl_price)
            tp_price = trade.open_rate + (risk_unit * 2.5) if not trade.is_short else trade.open_rate - (risk_unit * 2.5)

            if not trade.is_short: # LONG EXITS
                if current_rate <= sl_price: return 'squeeze_sl'
                if current_rate >= tp_price: return 'squeeze_tp'
            else:                  # SHORT EXITS
                if current_rate >= sl_price: return 'squeeze_sl'
                if current_rate <= tp_price: return 'squeeze_tp'

        return None
