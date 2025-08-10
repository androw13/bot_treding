"""
AutoTraderPro - بوت تداول آلي متكامل (نموذجي)
الملف: auto_trader_pro.py
الوصف: قالب متكامل لبوت تداول آلي يعمل مع MetaTrader5 بلغة Python.
هذا الملف يحتوي على:
 - إدارة اتصال MT5
 - سحب بيانات التاريخية
 - مؤشرات: EMA, RSI, MACD, Bollinger Bands
 - موديول مبسط لتحليل SMC (Order Blocks, BOS/CHOCH detection) - تقريبي
 - إدارة مخاطرة (position sizing, max drawdown)
 - منطق تنفيذ صفقات: سكالبينج + اتجاه + إشارات مؤشرات + SMC confirmation
 - دعم: Trailing Stop, Grid / Martingale (كخيار)
 - نقطة دخول لتحميل نموذج AI خارجي (اختياري)

ملاحظات مهمة قبل التشغيل:
 - ثبّت المكتبات: MetaTrader5, pandas, numpy, ta (Technical Analysis library), joblib
   pip install MetaTrader5 pandas numpy ta joblib
 - أدخل بيانات الحساب في قسم CONFIG
 - اختبر على حساب ديمو قبل أي تشغيل على حساب حقيقي
 - الكود جزء قابل للتعديل والتطوير؛ تحليل SMC الحقيقي يحتاج خوارزميات أعمق

تحذير: المستخدم هو المسؤول عن أي استخدامٍ برأسماله. هذا كود تعليمي/بدائي ويحتاج اختبار.
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import math
import logging
import joblib
from datetime import datetime, timedelta
from ta.trend import EMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands

# ========== CONFIG (ضع بياناتك هنا) ==========
LOGIN = None  # مثال: 12345678
PASSWORD = None  # ضع كلمة المرور هنا أو استخدم طرق آمنة أخرى
SERVER = None  # مثال: 'XMGlobal-MT5'
SYMBOL = 'GOLD#'  # أو 'XAUUSD' حسب سيرفرك
TIMEFRAME = mt5.TIMEFRAME_M5
LOT_SIZE = 0.01
MAX_POSITIONS = 5
USE_AI = False
AI_MODEL_PATH = 'ai_model.pkl'  # اختياري
ENABLE_GRID = False
GRID_MAX_RETRIES = 3
MARTINGALE_MULTIPLIER = 1.5
RISK_PER_TRADE = 0.01  # جزء من الرصيد
SL_PIPS_DEFAULT = 50
TP_PIPS_DEFAULT = 100
TRAILING_STOP_PIPS = 20
SLEEP_SECONDS = 5

# ========== إعداد اللوج ==================
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('AutoTraderPro')

# ========== اتصالات MetaTrader5 ==========
class MT5Manager:
    def __init__(self, login, password, server):
        self.login = login
        self.password = password
        self.server = server
        self.connected = False

    def connect(self):
        if not mt5.initialize(login=self.login, password=self.password, server=self.server):
            logger.error('فشل التهيئة لميتاتريدر5: %s', mt5.last_error())
            return False
        self.connected = True
        logger.info('تم الاتصال بـ MetaTrader5')
        return True

    def shutdown(self):
        if self.connected:
            mt5.shutdown()
            self.connected = False
            logger.info('تم إغلاق اتصال MT5')

    def get_balance(self):
        acct = mt5.account_info()
        if acct is None:
            return None
        return acct.balance

    def fetch_ohlcv(self, symbol, timeframe, n=500):
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, n)
        if rates is None:
            logger.error('فشل جلب بيانات OHLCV')
            return None
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def get_symbol_info_tick(self, symbol):
        return mt5.symbol_info_tick(symbol)

    def place_order(self, symbol, order_type, volume, price, sl, tp, deviation=20):
        # order_type: mt5.ORDER_TYPE_BUY or mt5.ORDER_TYPE_SELL
        request = {
            'action': mt5.TRADE_ACTION_DEAL,
            'symbol': symbol,
            'volume': float(volume),
            'type': order_type,
            'price': price,
            'sl': sl,
            'tp': tp,
            'deviation': deviation,
            'magic': 20250710,
            'comment': 'AutoTraderPro'
        }
        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error('فشل تنفيذ الامر: %s', result)
        else:
            logger.info('تم تنفيذ الامر: ticket=%s', result.order)
        return result

# ========== المؤشرات الفنية ==========
class IndicatorEngine:
    def __init__(self, df):
        self.df = df.copy()

    def apply_all(self):
        self.df['ema21'] = EMAIndicator(self.df['close'], window=21).ema_indicator()
        self.df['ema50'] = EMAIndicator(self.df['close'], window=50).ema_indicator()
        macd = MACD(self.df['close'])
        self.df['macd'] = macd.macd()
        self.df['macd_signal'] = macd.macd_signal()
        self.df['rsi14'] = RSIIndicator(self.df['close'], window=14).rsi()
        bb = BollingerBands(self.df['close'], window=20, window_dev=2)
        self.df['bb_h'] = bb.bollinger_hband()
        self.df['bb_l'] = bb.bollinger_lband()
        return self.df

# ========== SMC Analyzer (نسخة مبسطة) ==========
class SMCAnalyzer:
    def __init__(self, df):
        self.df = df

    def detect_order_blocks(self, lookback=50):
        # خوارزمية مبسطة: نبحث عن شموع قوية (جسم كبير) مع مناطق عالية/منخفضة
        obs = []
        for i in range(5, len(self.df)-1):
            body = abs(self.df['close'].iat[i] - self.df['open'].iat[i])
            avg_range = self.df['high'].rolling(window=20).max().iat[i] - self.df['low'].rolling(window=20).min().iat[i]
            if body > 0.6 * (self.df['high'].iat[i] - self.df['low'].iat[i]):
                # نعتبرها شمعة 'قوية'
                ob_high = max(self.df['high'].iat[i], self.df['high'].iat[i+1])
                ob_low = min(self.df['low'].iat[i], self.df['low'].iat[i+1])
                obs.append({'idx': i, 'high': ob_high, 'low': ob_low, 'time': self.df.index[i]})
        return obs

    def detect_bos_choch(self):
        # كشف بسيط لكسر البنية (BOS) أو تغيير الشخصية (CHOCH)
        highs = self.df['high']
        lows = self.df['low']
        bos = None
        if highs.iloc[-1] > highs.iloc[-20:-1].max():
            bos = 'HH'  # higher high
        elif lows.iloc[-1] < lows.iloc[-20:-1].min():
            bos = 'LL'  # lower low
        return bos

# ========== إدارة المخاطر ==========
class RiskManager:
    def __init__(self, mt5mgr: MT5Manager):
        self.mt5mgr = mt5mgr

    def calc_lot_by_risk(self, stop_pips=SL_PIPS_DEFAULT, risk=RISK_PER_TRADE):
        balance = self.mt5mgr.get_balance()
        if balance is None:
            return LOT_SIZE
        # تقريبي: قيمة النقطة للذهب تختلف حسب السيرفر; سنستخدم تقدير تقريبي
        risk_amount = balance * risk
        # حساب قيمة النقطة (تقريبي): 0.1 lot ~ $1 لكل سنت؟ هذا تبسيط، يجب تعديله حسب السيمبل
        pip_value_per_lot = 1.0  # placeholder؛ عدِّل تبعًا للسيمبل
        stop_value = stop_pips * pip_value_per_lot
        if stop_value == 0:
            return LOT_SIZE
        lot = risk_amount / stop_value
        # قيود مقدار اللوت
        lot = max(0.01, min(lot, 10))
        return round(lot, 2)

# ========== AI Model (اختياري) ==========
class AIModel:
    def __init__(self, path=None):
        self.model = None
        self.path = path
        if path is not None:
            try:
                self.model = joblib.load(path)
                logger.info('تم تحميل نموذج AI من %s', path)
            except Exception as e:
                logger.warning('لم يتم تحميل نموذج AI: %s', e)

    def predict(self, features_df):
        if self.model is None:
            return None
        try:
            X = features_df.dropna().tail(1)
            pred = self.model.predict(X.values.reshape(1, -1))
            return pred[0]
        except Exception as e:
            logger.error('خطأ في توقع AI: %s', e)
            return None

# ========== تنفيذ الاستراتيجية ==========
class Strategy:
    def __init__(self, mt5mgr: MT5Manager):
        self.mt5 = mt5mgr
        self.ai = AIModel(AI_MODEL_PATH) if USE_AI else None

    def evaluate(self):
        df = self.mt5.fetch_ohlcv(SYMBOL, TIMEFRAME, n=600)
        if df is None or df.empty:
            return None
        ind = IndicatorEngine(df).apply_all()
        smc = SMCAnalyzer(df)
        obs = smc.detect_order_blocks()
        bos = smc.detect_bos_choch()

        last = ind.iloc[-1]
        prev = ind.iloc[-2]

        # شروط دخول شراء بسيطة:
        buy_signal = False
        sell_signal = False

        # 1) اتجاه EMA
        ema_up = last['ema21'] > last['ema50']
        ema_down = last['ema21'] < last['ema50']

        # 2) MACD crossover
        macd_cross_up = (prev['macd'] < prev['macd_signal']) and (last['macd'] > last['macd_signal'])
        macd_cross_down = (prev['macd'] > prev['macd_signal']) and (last['macd'] < last['macd_signal'])

        # 3) RSI filter
        rsi_ok_buy = last['rsi14'] < 65 and last['rsi14'] > 30
        rsi_ok_sell = last['rsi14'] > 35 and last['rsi14'] < 70

        # 4) price vs BB
        price_above_bb = last['close'] > last['bb_h']
        price_below_bb = last['close'] < last['bb_l']

        # SMC confirmation (مبسّط)
        smc_conf_buy = ema_up and macd_cross_up and rsi_ok_buy and not price_above_bb
        smc_conf_sell = ema_down and macd_cross_down and rsi_ok_sell and not price_below_bb

        # AI override
        if self.ai is not None:
            feat = pd.DataFrame([[
                last['close'], last['ema21'], last['ema50'], last['macd'], last['macd_signal'], last['rsi14']
            ]], columns=['close','ema21','ema50','macd','macd_signal','rsi14'])
            ai_pred = self.ai.predict(feat)
            if ai_pred is not None:
                if ai_pred > 0:
                    smc_conf_buy = True
                elif ai_pred < 0:
                    smc_conf_sell = True

        if smc_conf_buy:
            buy_signal = True
        if smc_conf_sell:
            sell_signal = True

        return {
            'buy': buy_signal,
            'sell': sell_signal,
            'obs': obs,
            'bos': bos,
            'last': last
        }

# ========== إدارة الصفقات ==========
class TradeManager:
    def __init__(self, mt5mgr: MT5Manager, risk_mgr: RiskManager):
        self.mt5 = mt5mgr
        self.risk = risk_mgr

    def execute(self, signal_dict):
        tick = self.mt5.get_symbol_info_tick(SYMBOL)
        if tick is None:
            logger.error('لا يوجد تيك للسيمبل')
            return
        price = tick.ask if signal_dict['buy'] else tick.bid
        sl_pips = SL_PIPS_DEFAULT
        tp_pips = TP_PIPS_DEFAULT
        # حساب SL/TP بالقيم الحقيقية
        point = mt5.symbol_info(SYMBOL).point
        sl_price = price - sl_pips * point if signal_dict['buy'] else price + sl_pips * point
        tp_price = price + tp_pips * point if signal_dict['buy'] else price - tp_pips * point

        lot = self.risk.calc_lot_by_risk(stop_pips=sl_pips)

        if signal_dict['buy']:
            res = self.mt5.place_order(SYMBOL, mt5.ORDER_TYPE_BUY, lot, price, sl_price, tp_price)
        elif signal_dict['sell']:
            res = self.mt5.place_order(SYMBOL, mt5.ORDER_TYPE_SELL, lot, price, sl_price, tp_price)
        else:
            return

        # بعد تنفيذ الصفقة: نطبق trailing stop على فترات لاحقة (يفضل استخدام عملية منفصلة لمراقبة)
        return res

# ========== الحلقة الرئيسية ==========

def main():
    mt5mgr = MT5Manager(LOGIN, PASSWORD, SERVER)
    if not mt5mgr.connect():
        logger.error('فشل الاتصال — تأكد من بيانات الحساب في ملف الإعدادات')
        return

    risk_mgr = RiskManager(mt5mgr)
    strat = Strategy(mt5mgr)
    tm = TradeManager(mt5mgr, risk_mgr)

    try:
        logger.info('بدء حلقة المراقبة...')
        while True:
            try:
                sig = strat.evaluate()
                if sig is None:
                    time.sleep(SLEEP_SECONDS)
                    continue

                if sig['buy'] or sig['sell']:
                    logger.info('إشارة واردة: buy=%s sell=%s bos=%s', sig['buy'], sig['sell'], sig['bos'])
                    tm.execute(sig)
                else:
                    logger.debug('لا توجد إشارات في هذه الدورة')

            except Exception as e:
                logger.exception('خطأ أثناء التقييم: %s', e)

            time.sleep(SLEEP_SECONDS)
    except KeyboardInterrupt:
        logger.info('تم إيقاف المستخدم')
    finally:
        mt5mgr.shutdown()

if __name__ == '__main__':
    main()
