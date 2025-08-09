import MetaTrader5 as mt5
from strategies import Strategy1, Strategy2
from utils import initialize_logger
from config.settings import MT5_LOGIN, MT5_PASSWORD, MT5_SERVER, TRADING_PAIR, TRADE_AMOUNT

class TradingBot:
    def __init__(self):
        self.strategies = [Strategy1(), Strategy2()]
        self.logger = initialize_logger()
        self.current_market_data = None
        self.connect_mt5()

    def connect_mt5(self):
        if not mt5.initialize(server=XMGlobal-MT5 7, login=313944278, password=Andro13112001@):
            raise Exception("Failed to connect to MT5")
        self.logger.info("Connected to MT5")    
    def place_trade(self, decision):
        # مثال: تنفيذ صفقة شراء أو بيع
        order_type = mt5.ORDER_TYPE_BUY if decision == "buy" else mt5.ORDER_TYPE_SELL
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": TRADING_PAIR,
            "volume": TRADE_AMOUNT,
            "type": order_type,
            "price": mt5.symbol_info_tick(TRADING_PAIR).ask if order_type == mt5.ORDER_TYPE_BUY else mt5.symbol_info_tick(TRADING_PAIR).bid,
            "deviation": 10,
            "magic": 234000,
            "comment": "python script open",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(request)
        self.logger.info(f"Trade result: {result}")

    def run(self):
        self.load_market_data()
        self.execute_trades()

if __name__ == "__main__":
    bot = TradingBot()
    bot.run()