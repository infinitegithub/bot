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

# --- Custom ALMA Math from the standalone script ---
def tv_alma(series, length=34, offset=0.85, sigma=7):
    """
    Arnaud Legoux Moving Average (ALMA)
    Matches the Pine Script and Standalone Python implementation exactly.
    """
    m = offset * (length - 1)
    s = length / sigma
    w = np.exp(-(np.arange(length) - m) ** 2 / (2 * s ** 2))
    w /= w.sum()
    return series.rolling(length).apply(lambda x: (x * w).sum(), raw=True)

class mawssystem(IStrategy):
    """
    MAWSSystem: Matrix ALMA Weekly Squeeze Ensemble Strategy.
    Ported from a high-performance standalone ccxt bot.
    Features:
    - Multi-timeframe execution (15m, 30m, 1h, 4h)
    - SQUEEZE Volatility Breakouts
    - ALMA Momentum Tracks
    - ATR-based dynamic trailing stops and TP/SL.
    - Leverage: 20x
    """
    # Strategy interface version
    INTERFACE_VERSION = 3

    # Enable Futures and Shorting
    can_short = True

    # Main timeframe for the strategy loop
    timeframe = '15m'

    # Warmup period required for indicators
    startup_candle_count: int = 210

    # --- Hyperoptable Parameters ---
    # ALMA Logic
    long_alma_rsi_min = IntParameter(50, 70, default=64, space='buy')
    long_alma_rsi_max = IntParameter(60, 80, default=69, space='buy')
    short_alma_rsi_min = IntParameter(20, 40, default=31, space='sell')
    short_alma_rsi_max = IntParameter(35, 50, default=45, space='sell')
    
    alma_adx_min = IntParameter(20, 35, default=32, space='buy')
    
    # Squeeze Logic (High-Conviction Whale 2.0)
    long_squeeze_rvol = DecimalParameter(1.2, 2.5, default=1.5, space='buy')
    short_squeeze_rvol = DecimalParameter(1.2, 2.5, default=1.5, space='sell')
    
    # ATR Multipliers (Sniper Mode)
    alma_sl_mult = DecimalParameter(1.5, 3.5, default=2.2, space='sell')
    squeeze_sl_mult = DecimalParameter(2.0, 4.5, default=2.8, space='sell')
    
    # --- END Hyperopt ---

    # Minimum ROI (Set very high, exits are handled by custom_exit)
    minimal_roi = {
        "0": 100.0  # 10000%
    }

    # Stoploss (Set very deep, handled by custom_stoploss/custom_exit)
    stoploss = -0.99

    # Custom Trailing Stop Logic (Handled in custom_stoploss)
    trailing_stop = True
    trailing_only_offset_is_reached = False
    trailing_stop_positive = None
    trailing_stop_positive_offset = 0.0

    # Standard order types
    order_types = {
        'entry': 'market',
        'exit': 'market',
        'stoploss': 'market',
        'stoploss_on_exchange': False
    }

    # Custom variables for tracking cooldowns and streaks
    custom_info: Dict = {}

    def informative_pairs(self):
        """
        Define pairs and timeframes to be fetched for informative analysis.
        Automatically syncs 30m, 1h, and 4h data for each pair in the whitelist.
        """
        # Get the current whitelist
        pairs = self.dp.current_whitelist()
        # Define the target timeframes from the original Matrix script
        tfs = ['30m', '1h', '4h']
        informative_list = []
        for pair in pairs:
            for tf in tfs:
                informative_list.append((pair, tf))
        return informative_list

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: str, side: str,
                 **kwargs) -> float:
        """
        Dynamic Leverage Scaling:
        - Scaled by volatility (ATR / Price).
        - Prevents stop-loss hunting on volatile coins.
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        last_candle = dataframe.iloc[-1]
        atr = last_candle['atr']
        volatility = atr / current_rate
        
        # High Volatility (>4%) -> 2x Leverage
        if volatility > 0.04:
            return 2.0
        # Medium Volatility (>2%) -> 5x Leverage
        elif volatility > 0.02:
            return 5.0
        # Low Volatility -> 10x Leverage
        return 10.0

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: Optional[float], max_stake: float,
                            leverage: float, entry_tag: Optional[str], side: str,
                            **kwargs) -> float:
        """
        ATR-based Position Sizing:
        - Risks exactly 2% of the total account balance per trade.
        - Stake = Risk_Amount / Stop_Loss_Distance_Percentage
        - Example: $200 account, 2% risk = $4. If stop is 5% away, stake = 4 / 0.05 = $80.
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        last_candle = dataframe.iloc[-1]
        atr = last_candle['atr']
        
        # Determine which multiplier to use based on the tag (ALMA vs SQUEEZE)
        is_alma = entry_tag and "ALMA" in entry_tag
        sl_mult = self.alma_sl_mult.value if is_alma else self.squeeze_sl_mult.value
        
        # Stop loss distance as a percentage of current price
        stop_dist_pct = (atr * sl_mult) / current_rate
        
        # --- EXPONENTIAL COMPOUNDING (Alpha-Sniper v4.1) ---
        # Risk exactly 2% of the CURRENT total account balance ($4 on a $200 account)
        total_balance = self.wallets.get_total_stake_amount()
        risk_amount = total_balance * 0.02
        
        if stop_dist_pct == 0:
            return proposed_stake
            
        # Position Value (Notional) needed to lose risk_amount
        position_value = risk_amount / stop_dist_pct
        
        # Stake (Margin) needed given the leverage
        calculated_stake = position_value / leverage
        
        # Limit stake to 30% of account for safety
        return min(calculated_stake, total_balance * 0.3)

    def get_indicators(self, dataframe: DataFrame, tf: str) -> DataFrame:
        """
        Calculates all indicators for a given dataframe (main or informative).
        """
        # ATR for risk scaling
        dataframe['atr'] = ta.atr(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        
        # ALMA (34, 0.85, 7) - The "Main Smoothing"
        dataframe['alma'] = tv_alma(dataframe['close'], length=34, offset=0.85, sigma=7)
        
        # EMA 200 for trend filter
        dataframe['ema200'] = ta.ema(dataframe['close'], length=200)
        
        # Squeeze Detection logic (Manual BB vs KC)
        bb = ta.bbands(dataframe['close'], length=20, std=2.0)
        kc = ta.kc(dataframe['high'], dataframe['low'], dataframe['close'], length=20, scalar=1.5)
        
        # Using exact column names from pandas_ta
        dataframe['bb_u'] = bb['BBU_20_2.0']
        dataframe['bb_l'] = bb['BBL_20_2.0']
        dataframe['kc_u'] = kc['KCUe_20_1.5']
        dataframe['kc_l'] = kc['KCLe_20_1.5']
        
        # Is the squeeze ON? (BB compressed inside KC)
        dataframe['squeeze_on'] = (dataframe['bb_u'] <= dataframe['kc_u']) & (dataframe['bb_l'] >= dataframe['kc_l'])
        # Was there a squeeze recently (within 3 bars)?
        dataframe['squeeze_recent'] = dataframe['squeeze_on'].rolling(window=3).max().shift(1).fillna(0)
        
        # ADX (14)
        adx_df = ta.adx(dataframe['high'], dataframe['low'], dataframe['close'], length=14)
        dataframe['adx'] = adx_df['ADX_14']
        
        # RSI (14)
        dataframe['rsi'] = ta.rsi(dataframe['close'], length=14)
        
        # Relative Volume (RVOL)
        dataframe['avg_vol'] = ta.ema(dataframe['volume'], length=20)
        dataframe['rvol'] = dataframe['volume'] / dataframe['avg_vol']
        
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Populate all indicators for the main (15m) and informative (30m, 1h, 4h) timeframes.
        """
        # 1. Base (15m) Indicators
        dataframe = self.get_indicators(dataframe, self.timeframe)
        
        # 2. Informative Indicators (30m, 1h, 4h)
        for tf in ['30m', '1h', '4h']:
            inf_df = self.dp.get_pair_dataframe(metadata['pair'], tf)
            inf_df = self.get_indicators(inf_df, tf)
            # Merge with suffixes for identification
            dataframe = merge_informative_pair(dataframe, inf_df, self.timeframe, tf, ffill=True)
            
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Iterates across all timeframes (15m, 30m, 1h, 4h) to identify entry signals.
        Signals are tagged by their strategy and timeframe (e.g. SQUEEZE_15m or ALMA_4h).
        """
        # Ensure we are not in cooldown for this pair
        # (Freqtrade naturally handles one trade per pair, so we don't need to check in_trade here)
        
        timeframes = [self.timeframe, '30m', '1h', '4h']
        
        for tf in timeframes:
            # Use appropriate column suffixes
            suffix = f"_{tf}" if tf != self.timeframe else ""
            
            # 4h Trend Filter (Macro Protection)
            # Longs only if 4h Close > 4h EMA 200
            # Shorts only if 4h Close < 4h EMA 200
            bullish_4h = dataframe['close_4h'] > dataframe['ema200_4h']
            bearish_4h = dataframe['close_4h'] < dataframe['ema200_4h']
            
            # --- ALMA STRATEGY LOGIC ---
            # Slope Up: cur > last and last <= prev
            slope_up = (dataframe[f'alma{suffix}'] > dataframe[f'alma{suffix}'].shift(1)) & \
                       (dataframe[f'alma{suffix}'].shift(1) <= dataframe[f'alma{suffix}'].shift(2))
            
            # Slope Down: cur < last and last >= prev
            slope_down = (dataframe[f'alma{suffix}'] < dataframe[f'alma{suffix}'].shift(1)) & \
                         (dataframe[f'alma{suffix}'].shift(1) >= dataframe[f'alma{suffix}'].shift(2))
            
            # ADX Rising (confirmed over 2 bars)
            adx_rising = (dataframe[f'adx{suffix}'] > dataframe[f'adx{suffix}'].shift(1)) & \
                         (dataframe[f'adx{suffix}'].shift(1) > dataframe[f'adx{suffix}'].shift(2))
            
            # ALMA LONG
            alma_long_cond = (
                bullish_4h &
                slope_up & 
                (dataframe['close'] > dataframe[f'ema200{suffix}']) & 
                (dataframe[f'adx{suffix}'] >= self.alma_adx_min.value) & adx_rising & 
                (dataframe[f'rsi{suffix}'] >= self.long_alma_rsi_min.value) & 
                (dataframe[f'rsi{suffix}'] <= self.long_alma_rsi_max.value) & 
                (dataframe[f'rvol{suffix}'] > 1.1)
            )
            
            # ALMA SHORT
            alma_short_cond = (
                bearish_4h &
                slope_down & 
                (dataframe['close'] < dataframe[f'ema200{suffix}']) & 
                (dataframe[f'adx{suffix}'] >= self.alma_adx_min.value) & adx_rising & 
                (dataframe[f'rsi{suffix}'] <= self.short_alma_rsi_max.value) & 
                (dataframe[f'rsi{suffix}'] >= self.short_alma_rsi_min.value) & 
                (dataframe[f'rvol{suffix}'] > 1.1)
            )

            # Long: Cross KC Upper, No Squeeze today, but Squeeze recently, High RVOL
            squeeze_long_cond = (
                bullish_4h &
                (dataframe['close'] > dataframe[f'kc_u{suffix}']) & 
                (dataframe[f'squeeze_on{suffix}'] == False) & 
                (dataframe[f'squeeze_recent{suffix}'] > 0) & 
                (dataframe[f'rvol{suffix}'] > self.long_squeeze_rvol.value)
            )
            
            # Short: Cross KC Lower, No Squeeze today, but Squeeze recently, High RVOL
            squeeze_short_cond = (
                bearish_4h &
                (dataframe['close'] < dataframe[f'kc_l{suffix}']) & 
                (dataframe[f'squeeze_on{suffix}'] == False) & 
                (dataframe[f'squeeze_recent{suffix}'] > 0) & 
                (dataframe[f'rvol{suffix}'] > self.short_squeeze_rvol.value)
            )
            
            # Apply signals with enter_tag
            dataframe.loc[alma_long_cond, ['enter_long', 'enter_tag']] = (1, f"ALMA{suffix}")
            dataframe.loc[alma_short_cond, ['enter_short', 'enter_tag']] = (1, f"ALMA{suffix}")
            dataframe.loc[squeeze_long_cond, ['enter_long', 'enter_tag']] = (1, f"SQUEEZE{suffix}")
            dataframe.loc[squeeze_short_cond, ['enter_short', 'enter_tag']] = (1, f"SQUEEZE{suffix}")

        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Exits are handled by custom_exit and custom_stoploss.
        Standard exit trend logic is set to 0 to avoid conflicts.
        """
        dataframe.loc[:, 'exit_long'] = 0
        dataframe.loc[:, 'exit_short'] = 0
        return dataframe

    def custom_stoploss(self, pair: str, trade: 'Trade', current_time: datetime,
                        current_rate: float, current_profit: float, **kwargs) -> float:
        """
        Replaces the dynamic ATR Trailing Stop from your standalone bot.
        Uses trade.max_rate (for longs) and trade.min_rate (for shorts) to track trailing peak.
        """
        tag = trade.enter_tag or ""
        is_alma = "ALMA" in tag
        
        # Get the dataframe row for the pair
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        last_candle = dataframe.iloc[-1]
        atr = last_candle['atr']
        rsi = last_candle['rsi']

        # ATR Multiplier Logic (CurMult * 0.8 if RSI extreme)
        mult = self.alma_sl_mult.value if is_alma else self.squeeze_sl_mult.value
        if is_alma:
            if (not trade.is_short and rsi > 80) or (trade.is_short and rsi < 20):
                mult *= 0.8
                
        # --- SMART-TRAILING GUARD (Alpha-Sniper 4.1 Lock) ---
        # If profit > 1.5% Net, move SL to the lowest low (for longs) 
        # or highest high (for shorts) of the last 3 candles.
        atr_sl_dist = atr * mult
        
        if current_profit > 0.015:
            # Smart-Trail to the extreme of the last 3 candles
            if not trade.is_short:
                sl_price = dataframe['low'].iloc[-3:].min()
            else:
                sl_price = dataframe['high'].iloc[-3:].max()
        else:
            # Standard Trailing Logic: Track against the highest/lowest price reached
            if not trade.is_short:
                peak_price = trade.max_rate
                sl_price = peak_price - atr_sl_dist
            else:
                peak_price = trade.min_rate
                sl_price = peak_price + atr_sl_dist
            
        relative_sl = (sl_price - current_rate) / current_rate
        if trade.is_short:
            # For shorts, Freqtrade expects a profit ratio from the current price.
            # (current - SL)/current? No, Freqtrade's custom_stoploss is relative to current_rate.
            # For shorts: (current_rate - sl_price) / current_rate
            return (current_rate - sl_price) / current_rate
            
        return relative_sl

    def custom_exit(self, pair: str, trade: 'Trade', current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs):
        """
        Handles Take Profits based on the fixed RR from the script.
        - ALMA: 3.5 RR
        - SQUEEZE: 2.5 RR
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        # Get ATR from the candle where the trade was OPENED for consistent RR
        # Using open_date_utc minus some buffer to find the correct candle
        open_date = trade.open_date_utc
        # Find the ATR value at entry
        matching_rows = dataframe.loc[dataframe['date'] <= open_date]
        if not matching_rows.empty:
            entry_row = matching_rows.iloc[-1]
            atr_at_entry = entry_row['atr']
        else:
            atr_at_entry = dataframe.iloc[0]['atr']

        # Fallback to current ATR if at_entry is NaN
        if np.isnan(atr_at_entry):
            atr_at_entry = dataframe.iloc[-1]['atr']
            if np.isnan(atr_at_entry):
                atr_at_entry = 0.0
        
        tag = trade.enter_tag or ""
        is_alma = "ALMA" in tag
        
        # Mult for SL distance at entry
        sl_mult = self.alma_sl_mult.value if is_alma else self.squeeze_sl_mult.value
        risk_unit = atr_at_entry * sl_mult
        
        # Reward Multiplier
        reward_mult = 3.5 if is_alma else 2.5
        
        # Target Profit in currency units
        tp_price = trade.open_rate + (risk_unit * reward_mult) \
                   if not trade.is_short else trade.open_rate - (risk_unit * reward_mult)

        # Check if TP hit
        if not trade.is_short:
            if current_rate >= tp_price:
                return f"{tag.lower()}_tp"
        else:
            if current_rate <= tp_price:
                return f"{tag.lower()}_tp"
        
        return None

    def confirm_trade_exit(self, pair: str, trade: 'Trade', order_type: str, amount: float,
                           rate: float, time_in_force: str, exit_reason: str,
                           current_time: datetime, **kwargs) -> bool:
        """
        Record the result of the trade to handle the 3-loss cooldown system.
        """
        if not trade.is_open:
            # Trade closed, check PnL
            profit = trade.realized_profit
            
            if pair not in self.custom_info:
                self.custom_info[pair] = {'streak': 0, 'cooldown_until': None}
            
            if profit < 0:
                self.custom_info[pair]['streak'] += 1
            else:
                self.custom_info[pair]['streak'] = 0
                
            # If 3 losses, lock the pair for 1 hour
            if self.custom_info[pair]['streak'] >= 3:
                # Lock pair for 1 hour
                self.lock_pair(pair, until=current_time + timedelta(hours=1), reason="MAWS Cooldown")
                self.custom_info[pair]['streak'] = 0 # Reset streak after locking
                
        return True
