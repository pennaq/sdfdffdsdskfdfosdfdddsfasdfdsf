import os
import telebot
import requests
import time
import hmac
import hashlib
import numpy as np
import talib
import threading
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from datetime import datetime, timedelta
import logging
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from dotenv import load_dotenv
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
import pandas as pd
import math

# Загрузка переменных окружения
load_dotenv()

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('bot_enhanced.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Конфигурация (ВАШИ КЛЮЧИ И ТОКЕНЫ)
TELEGRAM_TOKEN = '7775733185:AAEzWxZfvyjHy1pgN9UBivRfag-DJragb6U'
TELEGRAM_CHAT_IDS = ['773593693', '1287140572']
BYBIT_API_KEY = 'H7ajjqfP3WSCRCRQLh'
BYBIT_API_SECRET = 'fBqxPBxt1Gqon1QHJ03tJRuLXtVghzxZRZxI'

# Параметры приложения
MAX_MESSAGE_LENGTH = 4000
MAX_REJECTED_MESSAGES = 5
REQUEST_TIMEOUT = 15
MAX_API_WORKERS = 20
CONNECTION_POOL_SIZE = 50
MAX_RETRIES = 3

# Приоритетные пары
PRIORITY_SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT', 'ADAUSDT']

# Создаем папки
os.makedirs('charts', exist_ok=True)
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('training_data', exist_ok=True)

# Проверим доступность папки для записи
try:
    test_file = os.path.join('charts', 'test.txt')
    with open(test_file, 'w') as f:
        f.write('test')
    os.remove(test_file)
    logger.info("Successfully verified write access to 'charts' directory.")
except Exception as e:
    logger.error(f"Cannot write to charts directory: {str(e)}")
    raise

# Глобальные переменные
active_scanning = False
signal_history = {}
rejected_pairs = {}
active_positions = {}
position_history = {}
last_hourly_signal_time = 0
last_signal_time = 0
last_position_report_time = 0
problematic_pairs = set()
symbol_multi_tf_data_cache = {}

# --- Helper function for Markdown escaping ---
def escape_markdown(text):
    if text is None:
        return ""
    escape_chars = '_*[]()~`>#+-=|{}.!'
    return ''.join(f'\\{char}' if char in escape_chars else char for char in str(text))

# --- КЛАСС EnhancedBybitAPI ---
class EnhancedBybitAPI:
    def __init__(self, api_key, api_secret):
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = 'https://api.bybit.com'
        self.max_retries = MAX_RETRIES
        self.session = self._create_session()
        self.last_request_time = 0
        self.rate_limit_delay = 0.3
    
    def _create_session(self):
        session = requests.Session()
        retry = Retry(
            total=self.max_retries,
            backoff_factor=1,
            status_forcelist=[408, 429, 500, 502, 503, 504],
            respect_retry_after_header=True
        )
        adapter = HTTPAdapter(
            max_retries=retry,
            pool_connections=CONNECTION_POOL_SIZE,
            pool_maxsize=CONNECTION_POOL_SIZE
        )
        session.mount('https://', adapter)
        session.mount('http://', adapter)
        return session
    
    def _sign_request(self, params):
        params['api_key'] = self.api_key
        params['timestamp'] = int(time.time() * 1000)
        params['recv_window'] = 5000
        query_string = urlencode(sorted(params.items()))
        signature = hmac.new(
            self.api_secret.encode('utf-8'),
            query_string.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
        return f'{query_string}&signature={signature}'
    
    def _rate_limit(self):
        now = time.time()
        if now - self.last_request_time < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - (now - self.last_request_time))
        self.last_request_time = time.time()
    
    def _make_request(self, method, endpoint, params=None, signed=False):
        self._rate_limit()
        url = f"{self.base_url}{endpoint}"
        
        for attempt in range(self.max_retries):
            try:
                if signed:
                    url = f"{url}?{self._sign_request(params or {})}"
                elif params:
                    url = f"{url}?{urlencode(params)}"
                
                response = self.session.request(method, url, timeout=REQUEST_TIMEOUT)
                response.raise_for_status()
                data = response.json()
                
                if data.get('retCode') == 10006:
                    logger.warning(f"Rate limit hit for {endpoint}. Retrying in 5 seconds.")
                    time.sleep(5)
                    continue
                
                if data.get('retCode') != 0:
                    logger.error(f"API error for {endpoint}: {data.get('retMsg', 'Unknown error')}")
                    return None
                    
                return data.get('result')
                
            except requests.exceptions.RequestException as e:
                logger.error(f"Request failed (attempt {attempt + 1}) for {endpoint}: {str(e)}")
                if attempt == self.max_retries - 1:
                    raise
                time.sleep((attempt + 1) * 2)
            except Exception as e:
                logger.error(f"Unexpected error in request for {endpoint}: {str(e)}")
                return None
        return None
    
    def get_klines(self, symbol, interval='5', limit=200):
        params = {
            'category': 'linear',
            'symbol': symbol,
            'interval': interval,
            'limit': limit
        }
        try:
            result = self._make_request('GET', '/v5/market/kline', params)
            if not result or not result.get('list'):
                logger.warning(f"No klines data for {symbol} on {interval} timeframe.")
                return None
                
            valid_klines = []
            for item in result['list']:
                try:
                    if len(item) >= 6 and all(item[i] is not None and item[i] != '' for i in range(6)):
                        float(item[4])
                        valid_klines.append(item[:6])
                except (ValueError, IndexError, TypeError):
                    logger.debug(f"Skipping invalid kline data for {symbol}: {item}")
                    continue
                    
            return valid_klines if valid_klines else None
        except Exception as e:
            logger.error(f"Error getting klines for {symbol} on {interval} timeframe: {str(e)}")
            return None
    
    def parallel_get_klines(self, symbols, interval='15', limit=200):
        with ThreadPoolExecutor(max_workers=MAX_API_WORKERS) as executor:
            futures = {
                executor.submit(self.get_klines, symbol, interval, limit): symbol
                for symbol in symbols
            }
            results = {}
            for future in concurrent.futures.as_completed(futures):
                symbol = futures[future]
                try:
                    results[symbol] = future.result()
                except Exception as e:
                    logger.error(f"Error getting klines for {symbol}: {str(e)}")
                    results[symbol] = None
            return results
    
    def get_ticker_price(self, symbol):
        params = {'category': 'linear', 'symbol': symbol}
        result = self._make_request('GET', '/v5/market/tickers', params)
        if result and result.get('list'):
            ticker = result['list'][0]
            try:
                return {
                    'lastPrice': float(ticker['lastPrice']),
                    'highPrice': float(ticker['highPrice24h']),
                    'lowPrice': float(ticker['lowPrice24h']),
                    'volume': float(ticker['volume24h']),
                    'fundingRate': float(ticker['fundingRate']),
                    'nextFundingTime': ticker['nextFundingTime']
                }
            except (KeyError, ValueError, TypeError) as e:
                logger.warning(f"Invalid ticker data for {symbol}: {ticker} - {e}")
                return None
        return None
    
    def parallel_get_tickers(self, symbols):
        with ThreadPoolExecutor(max_workers=MAX_API_WORKERS) as executor:
            futures = {
                executor.submit(self.get_ticker_price, symbol): symbol
                for symbol in symbols
            }
            results = {}
            for future in concurrent.futures.as_completed(futures):
                symbol = futures[future]
                try:
                    results[symbol] = future.result()
                except Exception as e:
                    logger.error(f"Error getting ticker for {symbol}: {str(e)}")
                    results[symbol] = None
            return results
    
    def get_symbols(self):
        params = {'category': 'linear'}
        result = self._make_request('GET', '/v5/market/instruments-info', params)
        return result.get('list', []) if result else []
    
    def get_funding_rate(self, symbol):
        ticker = self.get_ticker_price(symbol)
        return ticker.get('fundingRate') if ticker else None
    
    def get_volume_profile(self, symbol, lookback=100):
        klines = self.get_klines(symbol, '15', lookback)
        if not klines: 
            return None
        
        price_levels = {}
        for candle in klines:
            try:
                high, low, volume = float(candle[2]), float(candle[3]), float(candle[5])
                if high == low: 
                    continue
                for level in np.linspace(low, high, 10):
                    price = round(level, 4)
                    price_levels[price] = price_levels.get(price, 0) + volume/10
            except (ValueError, IndexError, TypeError):
                logger.warning(f"Skipping invalid candle data in get_volume_profile for {symbol}: {candle}")
                continue
        
        return dict(sorted(price_levels.items(), key=lambda x: x[1], reverse=True)[:5])

    def get_volume_profile_with_poc(self, symbol, lookback=100):
        klines = self.get_klines(symbol, '15', lookback)
        if not klines: 
            return None
        
        price_levels = {}
        for candle in klines:
            try:
                high, low, volume = float(candle[2]), float(candle[3]), float(candle[5])
                if high == low: 
                    continue
                price_range = np.linspace(low, high, 20)
                for level in price_range:
                    price = round(level, 4)
                    price_levels[price] = price_levels.get(price, 0) + volume/20
            except (ValueError, IndexError, TypeError):
                logger.warning(f"Skipping invalid candle data in get_volume_profile_with_poc for {symbol}: {candle}")
                continue
        
        if not price_levels: 
            return None
        
        sorted_levels = sorted(price_levels.items(), key=lambda x: x[1], reverse=True)
        poc = sorted_levels[0][0]
        
        ticker_data = self.get_ticker_price(symbol)
        current_price = ticker_data['lastPrice'] if ticker_data else poc
        
        return {
            'levels': dict(sorted_levels[:10]),
            'poc': poc,
            'current_poc_distance': (current_price - poc) / poc * 100 if poc != 0 else 0
        }
    
    def detect_big_orders(self, symbol, big_order_multiplier):
        trades = self._make_request('GET', '/v5/market/recent-trade', 
                                  {'symbol': symbol, 'limit': 100})
        if not trades or not trades.get('list'): 
            return None
        
        try:
            total_volume = sum(float(t['size']) for t in trades['list'])
            avg_volume = total_volume / len(trades['list']) if len(trades['list']) > 0 else 0
            
            big_buys = []
            big_sells = []
            
            for trade in trades['list']:
                size = float(trade['size'])
                if avg_volume > 0 and size > avg_volume * big_order_multiplier:
                    if trade['side'] == 'Buy':
                        big_buys.append(size)
                    else:
                        big_sells.append(size)
            
            if not big_buys and not big_sells: 
                return None
            
            total_big_volume = sum(big_buys) + sum(big_sells)
            if total_big_volume == 0: 
                return None

            buy_ratio = sum(big_buys) / total_big_volume
            
            if buy_ratio > 0.7: 
                return 'BUY'
            elif buy_ratio < 0.3: 
                return 'SELL'
            return None
        except (ValueError, KeyError, TypeError) as e:
            logger.warning(f"Error processing trade data for {symbol} in detect_big_orders: {e}")
            return None
    
    def get_position(self, symbol):
        params = {
            'category': 'linear',
            'symbol': symbol
        }
        result = self._make_request('GET', '/v5/position/list', params, signed=True)
        if result and result.get('list'):
            open_positions = []
            for p in result['list']:
                try:
                    if float(p['size']) > 0:
                        open_positions.append(p)
                except (ValueError, TypeError):
                    logger.warning(f"Skipping invalid position data for {symbol}: {p}")
                    continue

            if open_positions:
                position = open_positions[0]
                try:
                    return {
                        'symbol': position['symbol'],
                        'side': position['side'],
                        'size': float(position['size']),
                        'entryPrice': float(position['avgPrice']),
                        'liqPrice': float(position['liqPrice']),
                        'takeProfit': float(position['takeProfit']) if position['takeProfit'] else None,
                        'stopLoss': float(position['stopLoss']) if position['stopLoss'] else None,
                        'unrealisedPnl': float(position['unrealisedPnl']),
                        'leverage': float(position['leverage']),
                        'markPrice': float(position['markPrice'])
                    }
                except (ValueError, KeyError, TypeError) as e:
                    logger.warning(f"Error parsing position data for {symbol}: {e} - {position}")
                    return None
        return None
    
    def get_balance(self):
        params = {
            'accountType': 'CONTRACT',
            'coin': 'USDT'
        }
        result = self._make_request('GET', '/v5/account/wallet-balance', params, signed=True)
        if result and result.get('list'):
            balance_info = result['list'][0]
            try:
                return {
                    'total': float(balance_info['totalEquity']),
                    'available': float(balance_info['availableToWithdraw']),
                    'used': float(balance_info['totalUsedMargin'])
                }
            except (ValueError, KeyError, TypeError) as e:
                logger.warning(f"Error parsing balance data: {e} - {balance_info}")
                return None
        return None
    
    def get_orderbook(self, symbol, depth=20):
        params = {'category': 'linear', 'symbol': symbol, 'limit': depth}
        result = self._make_request('GET', '/v5/market/orderbook', params)
        if result:
            return {
                'bids': result.get('b', []),
                'asks': result.get('a', [])
            }
        return None

# Инициализация API клиента Bybit
bybit = EnhancedBybitAPI(BYBIT_API_KEY, BYBIT_API_SECRET)

# Добавляем новый класс для динамического управления параметрами
class DynamicTradingParams:
    def __init__(self):
        self.base_params = {
            'min_volatility': 0.1,
            'max_trade_time': 1800,
            'base_risk_reward': 1.2,
            'max_loss': 0.5,
            'min_positive_candles': 2,
            'ema_period': 50,
            'ema_fast': 8,
            'ema_slow': 20,
            'ema_trend': 100,
            'rsi_period': 12,
            'rsi_limits': (20, 80),
            'min_profit': 1.0,
            'max_signals_per_hour': 50,
            'symbol_blacklist': [],
            'avoid_high_vol': False,
            'entry_range': 0.05,
            'leverage': 10,
            'position_mode': 'Both',
            'margin_mode': 'Isolated',
            'min_volume': 30000,
            'confirm_candles': 2,
            'trend_confirmation': 0.1,
            'volume_spike_multiplier': 1.1,
            'min_candles_for_level': 6,
            'min_rr_ratio': 0.15,
            'force_trade': True,
            'max_price_discrepancy': 0,
            'exclude_futures': True,
            'candle_pattern_weight': 0.5,
            'min_pattern_confirmation': 0.7,
            'min_liquidity': 30000,
            'volume_cluster_threshold': 0.1,
            'big_order_multiplier': 0.5,
            'max_position_size': 0.2,
            'trailing_stop': True,
            'trailing_stop_distance': 0.5,
            'move_to_breakeven': True,
            'breakeven_threshold': 0.5,
            'max_active_positions': 10,
            'auto_close_unprofitable': True,
            'unprofitable_threshold': -5.0,
            'min_position_size': 3,
            'fixed_position_size': 30,
            'high_price_threshold': 0.95,
            'min_level_strength': 3,
            'min_tp_distance': 0.003,
            'max_tp_distance': 0.05,
            'min_reliability_score': 60,
            'btc_impact_threshold': 1.5,
            'btc_trend_confirmation': 2,
            'btc_volume_multiplier': 1.2,
            'follow_btc_trend': True,
            'btc_dominant_move_weight': 0.5,
            'trend_threshold': 0.02,
            'consolidation_threshold': 0.02,
            'min_trend_candles': 6,
            'min_consolidation_candles': 8,
            'trend_entry_range': 0.03,
            'trend_leverage': 12,
            'trend_min_rr': 2.5,
            'consolidation_entry_range': 0.015,
            'consolidation_leverage': 6,
            'consolidation_min_rr': 1.5,
            'consolidation_rsi_range': (25, 75),
            'consolidation_volume_multiplier': 0.8,
            'consolidation_trade_size': 0.8,
            'pattern_weights': {
                'engulfing': 0.8, 'doji': 0.5, 'harami': 0.7, 'dark_cloud': 0.7,
                'piercing': 0.8, 'star': 0.9, 'hanging_man': 0.6, 'hammer': 0.7
            },
            'breakeven_profit_pct': 0.3,
            'add_position_loss_pct': -2.0,
            'add_position_max_times': 2,
            'partial_close_profit_pct': 0.8,
            'full_close_unprofitable_pct': -8.0,
            'tp_sl_reposition_threshold_pct': 0.3,
            'min_rsi_for_sell': 35,
            'max_volatility_for_sell': 5.0,
            'min_rsi_for_long': 30,
            'max_rsi_for_long': 65,
            'long_volume_multiplier': 1.3,
            'min_support_strength': 2,
            'poc_distance_threshold': 1.5,
        }
        self.current_params = self.base_params.copy()
        self.last_update = datetime.now()
        
    def update_params(self, market_context):
        try:
            volatility = market_context.get('volatility', 1.0)
            btc_trend = market_context.get('btc_trend', 'neutral')
            btc_strength = market_context.get('btc_strength', 0)
            market_sentiment = market_context.get('sentiment', 50)
            total_volume = market_context.get('total_volume', 0)
            
            vol_adjustment = min(max(volatility / 2.0, 0.7), 1.5)
            trend_adjustment = 1.1 if btc_trend != 'neutral' else 1.0
            sentiment_adjustment = 0.8 + (market_sentiment / 50.0 * 0.4)
            volume_adjustment = min(max(total_volume / 50000000, 0.9), 1.1)
            
            composite_multiplier = vol_adjustment * trend_adjustment * sentiment_adjustment * volume_adjustment
            
            rsi_limits_base = self.base_params['rsi_limits']
            new_rsi_low = max(25, min(40, round(rsi_limits_base[0] * (0.95 if btc_trend == 'up' else 1.05))))
            new_rsi_high = min(75, max(60, round(rsi_limits_base[1] * (1.05 if btc_trend == 'up' else 0.95))))

            updated_params = {
                'min_profit': max(0.5, min(3.0, self.base_params['min_profit'] * composite_multiplier)),
                'min_reliability_score': max(50, min(85, 60 + btc_strength * 5)),
                'base_risk_reward': max(1.1, min(3.5, self.base_params['base_risk_reward'] * (1.2 if volatility > 2.0 else 1.0))),
                'entry_range': max(0.02, min(0.08, self.base_params['entry_range'] * (1.3 if volatility > 2.0 else 0.9))),
                'rsi_limits': (new_rsi_low, new_rsi_high),
                'volume_spike_multiplier': max(1.05, min(3.0, self.base_params['volume_spike_multiplier'] * (1.1 if total_volume > 100000000 else 1.0))),
                'min_level_strength': max(1, min(4, 2 + (btc_strength if btc_trend != 'neutral' else 0))),
                'trend_confirmation': 0.2 if btc_trend != 'neutral' else 0.15,
                'min_pattern_confirmation': 0.6 if market_sentiment > 60 or market_sentiment < 40 else 0.5
            }
            
            for key, value in self.base_params.items():
                if key not in updated_params:
                    updated_params[key] = value

            self.current_params = updated_params
            self.last_update = datetime.now()
            logger.info(f"Updated dynamic params: {self.current_params}")
            return self.current_params
            
        except Exception as e:
            logger.error(f"Error updating dynamic params: {str(e)}")
            return self.base_params.copy()

# Инициализируем динамические параметры
dynamic_params = DynamicTradingParams()

# НОВЫЕ КЛАССЫ ДЛЯ PUMP/DUMP ТОРГОВЛИ

class RiskManagement:
    def __init__(self):
        self.max_risk_per_trade = 0.02  # 2% от депозита на сделку
        self.max_daily_loss = 0.05  # 5% максимальный дневной убыток
        self.positions = {}
        
    def calculate_position_size(self, signal, balance):
        """Рассчитывает размер позиции с учетом риска"""
        risk_amount = balance * self.max_risk_per_trade
        price_diff = abs(signal['entry_price'] - signal['stop_loss'])
        
        if price_diff == 0:
            return 0
            
        position_size = risk_amount / price_diff
        return min(position_size, balance * 0.1)  # не более 10% на одну сделку
        
    def check_daily_limit(self, daily_pnl):
        """Проверяет не превышен ли дневной лимит убытков"""
        return daily_pnl < -self.max_daily_loss
        
    def track_position(self, symbol, entry_price, position_size, direction):
        """Отслеживает открытые позиции"""
        self.positions[symbol] = {
            'entry_price': entry_price,
            'size': position_size,
            'direction': direction,
            'opened_at': time.time()
        }

class PumpDumpStrategy:
    def __init__(self):
        self.entry_multiplier = 0.7  # войти на 70% от движения
        self.tp_levels = [0.3, 0.5, 0.7]  # уровни фиксации прибыли
        self.max_holding_time = 4 * 3600  # 4 часа максимальное удержание
        
    def detect_pump_dump(self, symbol, klines, ticker_data):
        """Обнаружение пампа/дампа"""
        if not klines or len(klines) < 20:
            return None
            
        closes = np.array([float(c[4]) for c in klines])
        volumes = np.array([float(c[5]) for c in klines])
        
        # 1. Проверяем резкое движение цены (5% за 15 минут)
        price_change = (closes[-1] - closes[-5]) / closes[-5] if closes[-5] != 0 else 0
        if abs(price_change) < 0.05:  # 5%
            return None
            
        # 2. Проверяем объем
        avg_volume = np.mean(volumes[-20:-5])
        current_volume = volumes[-1]
        if current_volume < avg_volume * 2.5:
            return None
            
        # 3. Проверяем ликвидность
        liquidity = self.analyze_liquidity_zones(symbol)
        if not liquidity or liquidity['liquidity_imbalance'] < 1.5:
            return None
            
        return {
            'symbol': symbol,
            'type': 'PUMP' if price_change > 0 else 'DUMP',
            'peak_price': closes[-1],
            'initial_move': abs(price_change),
            'volume_ratio': current_volume / avg_volume if avg_volume > 0 else 1,
            'liquidity_imbalance': liquidity['liquidity_imbalance']
        }

    def analyze_liquidity_zones(self, symbol, depth=20):
        """Анализирует зоны ликвидности на стакане"""
        try:
            orderbook = bybit.get_orderbook(symbol)
            if not orderbook:
                return None
                
            bids = sorted([(float(p), float(q)) for p, q in orderbook['bids']], reverse=True)[:depth]
            asks = sorted([(float(p), float(q)) for p, q in orderbook['asks']])[:depth]
            
            # Находим значимые уровни ликвидности
            significant_bids = [p for p, q in bids if q > np.mean([q for _, q in bids]) * 1.5]
            significant_asks = [p for p, q in asks if q > np.mean([q for _, q in asks]) * 1.5]
            
            return {
                'support_liquidity': significant_bids,
                'resistance_liquidity': significant_asks,
                'liquidity_imbalance': sum(q for _, q in asks) / sum(q for _, q in bids) if sum(q for _, q in bids) > 0 else 1.0
            }
        except Exception as e:
            logger.error(f"Error analyzing liquidity for {symbol}: {str(e)}")
            return None
        
    def generate_signal(self, symbol, detection_data):
        """Генерирует сигнал на основе обнаруженного пампа/дампа"""
        if detection_data['type'] == 'PUMP':
            direction = 'BUY'
            entry_price = detection_data['peak_price'] * (1 - self.entry_multiplier * detection_data.get('retracement', 0.1))
            tp_levels = [entry_price * (1 + tp * detection_data['initial_move']) for tp in self.tp_levels]
            sl = entry_price * (1 - 0.02)  # 2% стоп-лосс
        else:  # DUMP
            direction = 'SELL'
            entry_price = detection_data['peak_price'] * (1 + self.entry_multiplier * detection_data.get('retracement', 0.1))
            tp_levels = [entry_price * (1 - tp * detection_data['initial_move']) for tp in self.tp_levels]
            sl = entry_price * (1 + 0.02)  # 2% стоп-лосс
            
        return {
            'symbol': symbol,
            'direction': direction,
            'entry_price': entry_price,
            'take_profit_levels': tp_levels,
            'stop_loss': sl,
            'expiry_time': time.time() + self.max_holding_time,
            'type': 'PUMP_DUMP_TRADE',
            'reason': f"Сильный {detection_data['type']} (объем: x{detection_data['volume_ratio']:.1f}, движение: {detection_data['initial_move']*100:.1f}%)"
        }

class PostEventMonitor:
    def __init__(self):
        self.events = {}
        
    def track_event(self, symbol, event_type, peak_price, initial_move):
        """Начинает отслеживание события"""
        self.events[symbol] = {
            'type': event_type,
            'peak_price': peak_price,
            'initial_move': initial_move,
            'start_time': time.time(),
            'retracement_levels': self._calculate_fib_levels(peak_price, initial_move, event_type)
        }
        
    def check_retracement(self, symbol, current_price):
        """Проверяет коррекцию после события"""
        if symbol not in self.events:
            return None
            
        event = self.events[symbol]
        move_size = event['initial_move'] * event['peak_price']
        
        if event['type'] == 'PUMP':
            retracement = (event['peak_price'] - current_price) / move_size if move_size != 0 else 0
            if retracement > 0.382:  # 38.2% Fib
                return {'action': 'BUY', 'level': '38.2%'}
            elif retracement > 0.5:   # 50% Fib
                return {'action': 'BUY', 'level': '50%'}
            elif retracement > 0.618: # 61.8% Fib
                return {'action': 'BUY', 'level': '61.8%'}
        else:  # DUMP
            retracement = (current_price - event['peak_price']) / move_size if move_size != 0 else 0
            if retracement > 0.382:
                return {'action': 'SELL', 'level': '38.2%'}
            elif retracement > 0.5:
                return {'action': 'SELL', 'level': '50%'}
            elif retracement > 0.618:
                return {'action': 'SELL', 'level': '61.8%'}
                
        return None
        
    def _calculate_fib_levels(self, peak_price, initial_move, event_type):
        """Рассчитывает уровни Фибоначчи"""
        if event_type == 'PUMP':
            return {
                '23.6%': peak_price - initial_move * 0.236,
                '38.2%': peak_price - initial_move * 0.382,
                '50%': peak_price - initial_move * 0.5,
                '61.8%': peak_price - initial_move * 0.618
            }
        else:  # DUMP
            return {
                '23.6%': peak_price + initial_move * 0.236,
                '38.2%': peak_price + initial_move * 0.382,
                '50%': peak_price + initial_move * 0.5,
                '61.8%': peak_price + initial_move * 0.618
            }

# Глобальные экземпляры новых классов
risk_management = RiskManagement()
pump_dump_strategy = PumpDumpStrategy()
post_event_monitor = PostEventMonitor()

# --- ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ---

def calculate_exit_strategy(signal, multi_tf_data):
    """Рассчитывает динамические уровни выхода на основе текущего рынка"""
    data_15m = multi_tf_data['15']
    atr = data_15m['atr'][-1] if data_15m['atr'].size > 0 else signal['current_price'] * 0.01
    current_price = signal['current_price']
    
    # Стратегия выхода на основе ATR и уровней поддержки/сопротивления
    if signal['direction'] == 'BUY':
        # 3 уровня тейк-профита
        tp1 = current_price + atr * 0.5
        tp2 = current_price + atr * 1.0
        tp3 = current_price + atr * 1.5
        
        # Динамический стоп-лосс
        sl = min(
            current_price - atr * 1.5,
            signal['support']['price'] * 0.99 if signal['support']['price'] > 0 else current_price * 0.98
        )
    else:  # SELL
        # 3 уровня тейк-профита
        tp1 = current_price - atr * 0.5
        tp2 = current_price - atr * 1.0
        tp3 = current_price - atr * 1.5
        
        # Динамический стоп-лосс
        sl = max(
            current_price + atr * 1.5,
            signal['resistance']['price'] * 1.01 if signal['resistance']['price'] < float('inf') else current_price * 1.02
        )
    
    return {
        'take_profit_levels': [tp1, tp2, tp3],
        'stop_loss': sl,
        'trailing_stop': atr * 0.5  # для трейлинг-стопа
    }

def validate_with_cluster_volume(symbol, direction, current_price):
    """Проверяет сигнал по кластерным объемам"""
    volume_profile = bybit.get_volume_profile_with_poc(symbol)
    if not volume_profile:
        return True  # если данные недоступны, пропускаем проверку
    
    poc = volume_profile['poc']
    levels = volume_profile['levels']
    
    if direction == 'BUY':
        # Для покупки проверяем объемы ниже цены
        below_price = {p: v for p, v in levels.items() if p < current_price}
        if not below_price:
            return False
        
        # Должны быть значительные объемы поддержки
        max_vol = max(below_price.values())
        return max_vol > np.mean(list(levels.values())) * 1.5
    else:  # SELL
        # Для продажи проверяем объемы выше цены
        above_price = {p: v for p, v in levels.items() if p > current_price}
        if not above_price:
            return False
            
        # Должны быть значительные объемы сопротивления
        max_vol = max(above_price.values())
        return max_vol > np.mean(list(levels.values())) * 1.5

def get_market_regime(data):
    """Всегда возвращает определенный режим рынка"""
    current_params = dynamic_params.current_params
    min_required_candles = max(current_params['ema_trend'], 26 + 9, 14)
    
    if not data or 'closes' not in data or not isinstance(data['closes'], np.ndarray) or data['closes'].size < min_required_candles:
        logger.warning(f"Not enough data for market regime analysis. Needed: {min_required_candles}, Got: {data['closes'].size if data and 'closes' in data and isinstance(data['closes'], np.ndarray) else 0}")
        return 'neutral'
    
    try:
        closes = np.array(data['closes'][-min_required_candles:])
        highs = np.array(data['highs'][-min_required_candles:])
        lows = np.array(data['lows'][-min_required_candles:])
        
        if closes.size == 0 or highs.size == 0 or lows.size == 0:
            logger.warning("Empty closes/highs/lows arrays for market regime calculation.")
            return 'neutral'

        if closes.size < current_params['ema_trend'] or closes.size < 26 + 9:
            logger.warning("Not enough closes data for full EMA/MACD calculation in market regime.")
            return 'neutral'

        ema_fast = talib.EMA(closes, timeperiod=current_params['ema_fast'])
        ema_slow = talib.EMA(closes, timeperiod=current_params['ema_slow'])
        ema_trend = talib.EMA(closes, timeperiod=current_params['ema_trend'])
        
        if np.isnan(ema_fast[-1]) or np.isnan(ema_slow[-1]) or np.isnan(ema_trend[-1]):
            logger.warning("EMA values are NaN, defaulting to neutral market regime.")
            return 'neutral'
            
        if (ema_fast[-1] > ema_slow[-1] and ema_slow[-1] > ema_trend[-1] and closes[-1] > ema_slow[-1]):
            return 'trend_up'
        elif (ema_fast[-1] < ema_slow[-1] and ema_slow[-1] < ema_trend[-1] and closes[-1] < ema_slow[-1]):
            return 'trend_down'
        
        if highs.size > 0 and lows.size > 0:
            min_low_val = np.min(lows)
            price_range = (np.max(highs) - min_low_val) / min_low_val * 100 if min_low_val > 0 else 0
            if price_range <= current_params['consolidation_threshold'] * 100:
                return 'consolidation'
        
        macd, signal, _ = talib.MACD(closes)
        if np.isnan(macd[-1]) or np.isnan(signal[-1]):
            logger.warning("MACD values are NaN, defaulting to neutral market regime.")
            return 'neutral'

        if macd[-1] > signal[-1]:
            return 'trend_up'
        else:
            return 'trend_down'
            
    except Exception as e:
        logger.error(f"Error in get_market_regime: {str(e)}")
        return 'neutral'

def analyze_btc_market():
    try:
        current_params = dynamic_params.current_params
        btc_data = {
            '15m': bybit.get_klines('BTCUSDT', '15', 100),
            '1h': bybit.get_klines('BTCUSDT', '60', 100),
            '4h': bybit.get_klines('BTCUSDT', '240', 100)
        }
        
        if not all(btc_data.values()):
            logger.warning("Not all BTC klines data available for analysis.")
            return None
        
        result = {
            'trend': 'neutral',
            'strength': 0,
            'momentum': 'none',
            'volume_spike': False,
            'key_levels': {},
            'price_change': {},
            'volatility': 0,
            'total_volume': 0,
            'sentiment': 50
        }
        
        for tf, data in btc_data.items():
            if not data or len(data) < 50:
                logger.warning(f"Not enough BTC klines data for {tf} timeframe. Got: {len(data) if data else 0}")
                continue
                
            filtered_data = []
            for item in data:
                if isinstance(item, list) and len(item) >= 6:
                    try:
                        [float(x) for x in item[1:6]]
                        filtered_data.append(item)
                    except (ValueError, TypeError):
                        continue
            
            if not filtered_data:
                logger.warning(f"No valid klines data for BTC on {tf} timeframe.")
                continue

            closes = np.array([float(x[4]) for x in filtered_data])
            highs = np.array([float(x[2]) for x in filtered_data])
            lows = np.array([float(x[3]) for x in filtered_data])
            volumes = np.array([float(x[5]) for x in filtered_data])
            
            if closes.size < 50:
                logger.warning(f"Filtered BTC closes data too short for {tf} trend analysis.")
                continue

            if closes.size < 50:
                logger.warning(f"Not enough closes data for EMA calculation on BTC {tf}.")
                continue

            ema_fast = talib.EMA(closes, timeperiod=8)
            ema_slow = talib.EMA(closes, timeperiod=21)
            ema_trend = talib.EMA(closes, timeperiod=50)
            
            if np.isnan(ema_fast[-1]) or np.isnan(ema_slow[-1]) or np.isnan(ema_trend[-1]):
                logger.warning(f"NaN EMA values for BTC on {tf} timeframe, skipping trend analysis for this TF.")
                continue

            if ema_fast[-1] > ema_slow[-1] and ema_slow[-1] > ema_trend[-1]:
                result['trend'] = 'up'
                result['strength'] += 1
            elif ema_fast[-1] < ema_slow[-1] and ema_slow[-1] < ema_trend[-1]:
                result['trend'] = 'down'
                result['strength'] -= 1
            
            if volumes.size >= 20:
                current_volume = volumes[-1]
                avg_volume = np.mean(volumes[-20:])
                if avg_volume > 0 and current_volume > avg_volume * current_params['btc_volume_multiplier']:
                    result['volume_spike'] = True
            
            if lows.size >= 20 and highs.size >= 20:
                support = np.min(lows[-20:])
                resistance = np.max(highs[-20:])
                result['key_levels'][tf] = {
                    'support': support,
                    'resistance': resistance,
                    'current': closes[-1]
                }
            
            if closes.size >= 20:
                price_change = (closes[-1] - closes[-20]) / closes[-20] * 100 if closes[-20] != 0 else 0
                result['price_change'][tf] = price_change
        
        if result['strength'] >= current_params['btc_trend_confirmation']:
            result['trend'] = 'up'
        elif result['strength'] <= -current_params['btc_trend_confirmation']:
            result['trend'] = 'down'
        
        if '15m' in btc_data and btc_data['15m'] and len(btc_data['15m']) >= 2:
            last_close = float(btc_data['15m'][-1][4])
            prev_close = float(btc_data['15m'][-2][4])
            result['momentum'] = 'up' if last_close > prev_close else 'down'
        
        result['volatility'] = calculate_volatility(btc_data['15m']) if '15m' in btc_data else 1.0
        
        major_symbols = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT']
        tickers_data = bybit.parallel_get_tickers(major_symbols)
        total_market_volume = sum(t.get('volume', 0) for t in tickers_data.values() if t)
        result['total_volume'] = total_market_volume
        
        sentiment_str = get_market_sentiment()
        try:
            result['sentiment'] = int(sentiment_str.split('/')[0])
        except (ValueError, IndexError):
            result['sentiment'] = 50
            
        return result
    
    except Exception as e:
        logger.error(f"Error in analyze_btc_market: {str(e)}")
        return None

def is_near_high(symbol, current_price, lookback_period=24):
    current_params = dynamic_params.current_params
    try:
        klines = bybit.get_klines(symbol, interval='60', limit=lookback_period)
        if not klines or len(klines) < lookback_period:
            logger.warning(f"Not enough klines data for is_near_high for {symbol}. Got {len(klines) if klines else 0}, needed {lookback_period}.")
            return False
            
        highs = [float(candle[2]) for candle in klines if len(candle) > 2 and candle[2] is not None]
        if not highs:
            logger.warning(f"No valid high prices found for is_near_high for {symbol}.")
            return False

        max_high = max(highs)
        
        return current_price >= max_high * current_params['high_price_threshold'] if max_high > 0 else False
    except Exception as e:
        logger.error(f"Error checking high price for {symbol}: {str(e)}")
        return False

def send_guaranteed_signal(bot):
    logger.info("🔍 Searching for the best signal among ALL pairs (parallel workers)...")
    
    try:
        all_symbols_info = bybit.get_symbols()
        time.sleep(0.1)
        if not all_symbols_info:
            logger.error("❌ Failed to retrieve symbol list from Bybit API.")
            for chat_id in TELEGRAM_CHAT_IDS:
                send_telegram_message(bot, chat_id, "❌ Не удалось получить список торговых пар")
            return
            
        good_pairs = [
            s['symbol'] for s in all_symbols_info 
            if s.get('quoteCoin') == 'USDT' 
            and s.get('status') == 'Trading'
            and not any(char.isdigit() for char in s['symbol'])
            and s['symbol'] not in dynamic_params.current_params['symbol_blacklist']
        ]
        
        logger.info(f"📊 Total pairs for analysis: {len(good_pairs)}")
        
        best_reliable_signal = None
        best_any_signal = None
        
        group_size = 15
        total_groups = (len(good_pairs) + group_size - 1) // group_size
        
        for group_num in range(total_groups):
            start_idx = group_num * group_size
            end_idx = min((group_num + 1) * group_size, len(good_pairs))
            current_group = good_pairs[start_idx:end_idx]
            
            logger.info(f"🔍 Analyzing group {group_num + 1}/{total_groups}: {len(current_group)} pairs")
            
            multi_tf_data_batch = analyze_multitimeframe_parallel(current_group)
            tickers_batch = bybit.parallel_get_tickers(current_group)

            with ThreadPoolExecutor(max_workers=MAX_API_WORKERS) as executor:
                futures = {}
                for symbol in current_group:
                    futures[executor.submit(
                        analyze_coin_with_data, 
                        symbol, 
                        multi_tf_data_batch.get(symbol), 
                        tickers_batch.get(symbol)
                    )] = symbol
                
                for future in concurrent.futures.as_completed(futures):
                    symbol = futures[future]
                    try:
                        signal, patterns, reason = future.result()
                        
                        if signal:
                            if not best_any_signal or signal['potential_profit'] > best_any_signal[0]['potential_profit']:
                                best_any_signal = (signal, patterns)
                                
                            if signal['reliability_score'] >= dynamic_params.current_params['min_reliability_score']:
                                if not best_reliable_signal or signal['potential_profit'] > best_reliable_signal[0]['potential_profit']:
                                    best_reliable_signal = (signal, patterns)
                                    logger.info(f"⭐ Found reliable signal: {symbol} profit {signal['potential_profit']}% (score: {signal['reliability_score']})")
                        elif reason:
                            logger.debug(f"Signal not found for {symbol}: {reason}")
                        
                    except Exception as e:
                        logger.error(f"⚠️ Error processing pair {symbol} in guaranteed signal search: {e}")
                        continue
            
            time.sleep(1)
        
        signal_to_send = None
        is_guaranteed = False
        
        if best_reliable_signal:
            signal_to_send = best_reliable_signal
            logger.info(f"✅ Sending best reliable signal: {best_reliable_signal[0]['symbol']}")
        else:
            signal_to_send = best_any_signal
            if not signal_to_send:
                logger.warning("🤷 No data for analysis or no signals found.")
                for chat_id in TELEGRAM_CHAT_IDS:
                    send_telegram_message(bot, chat_id, "❌ Не удалось получить данные для анализа или найти сигналы.")
                return
            
            current_params = dynamic_params.current_params
            if best_any_signal:
                signal = best_any_signal[0]
                if (signal['potential_profit'] < current_params['min_profit'] or
                    signal['reliability_score'] < 50 or
                    signal['volume'] < current_params['min_volume'] or
                    (signal['poc_distance'] is not None and abs(signal['poc_distance']) > 5.0)):
                    logger.warning("Guaranteed signal does not meet minimum standards. Skipping.")
                    for chat_id in TELEGRAM_CHAT_IDS:
                        send_telegram_message(bot, chat_id, "🤷 Гарантированный сигнал не соответствует минимальным стандартам. Пропуск.")
                    return

            is_guaranteed = True
            logger.warning(f"⚠️ Sending guaranteed signal (best available): {best_any_signal[0]['symbol']}")
        
        if signal_to_send:
            signal, patterns = signal_to_send
            
            if is_guaranteed:
                signal['warnings'] = signal.get('warnings', [])
                if "ГАРАНТИРОВАННЫЙ СИГНАЛ - ниже стандартов надежности" not in signal['warnings']:
                    signal['warnings'].append("ГАРАНТИРОВАННЫЙ СИГНАЛ - ниже стандартов надежности")
                message = "⚠️ ГАРАНТИРОВАННЫЙ СИГНАЛ (автоматический выбор) ⚠️\n" + format_signal(signal, patterns, bot)
            else:
                message = "🔥 НАЙДЕН СИГНАЛ 🔥\n" + format_signal(signal, patterns, bot)
            
            if not signal.get('chart_path'):
                for chat_id in TELEGRAM_CHAT_IDS:
                    try:
                        send_telegram_message(bot, chat_id, message)
                        logger.info(f"✅ Sent signal to chat {chat_id}")
                    except Exception as e:
                        logger.error(f"❌ Error sending signal to {chat_id}: {e}")
        else:
            logger.error("🤷 No suitable signal found (unexpected situation)")
            for chat_id in TELEGRAM_CHAT_IDS:
                send_telegram_message(bot, chat_id, "Не удалось найти ни одного сигнала (непредвиденная ситуация)")
                
    except Exception as e:
        logger.critical(f"💥 CRITICAL ERROR in send_guaranteed_signal: {e}")
        for chat_id in TELEGRAM_CHAT_IDS:
            send_telegram_message(bot, chat_id, f"Ошибка в гарантированном сигнале: {str(e)}")

def safe_request(func, *args, **kwargs):
    for attempt in range(MAX_RETRIES):
        try:
            result = func(*args, **kwargs)
            if result is not None:
                return result
        except Exception as e:
            logger.error(f"Safe request failed (attempt {attempt + 1}): {str(e)}")
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return None

def send_telegram_message(bot, chat_id, text):
    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            logger.info(f"Attempting to send message to {chat_id}")
            if len(text) > MAX_MESSAGE_LENGTH:
                for i in range(0, len(text), MAX_MESSAGE_LENGTH):
                    chunk = text[i:i+MAX_MESSAGE_LENGTH]
                    bot.send_message(chat_id, chunk, parse_mode='Markdown', timeout=30)
                    time.sleep(0.1)
            else:
                bot.send_message(chat_id, text, parse_mode='Markdown', timeout=30)
            break
        except telebot.apihelper.ApiTelegramException as e:
            logger.error(f"Telegram API error (attempt {attempt + 1}) for chat {chat_id}: {e}")
            if "Too Many Requests" in str(e):
                retry_after = int(e.result_json.get('parameters', {}).get('retry_after', 5))
                logger.warning(f"Rate limit hit for Telegram. Retrying in {retry_after} seconds.")
                time.sleep(retry_after + 1)
            elif attempt == max_attempts - 1:
                logger.critical(f"Failed to send message to {chat_id} after {max_attempts} attempts: {e}")
                raise
            else:
                time.sleep(5 * (attempt + 1))
        except Exception as e:
            logger.error(f"Failed to send message (attempt {attempt + 1}) for chat {chat_id}: {str(e)}")
            if attempt == max_attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))

def format_price(price):
    if price is None:
        return "N/A"
    try:
        price = float(price)
    except (ValueError, TypeError):
        return "N/A"

    if price >= 1000:
        return f"{price:,.2f}"
    elif price >= 1:
        return f"{price:.2f}"
    elif price >= 0.1:
        return f"{price:.4f}"
    elif price >= 0.01:
        return f"{price:.5f}"
    else:
        return f"{price:.8f}".rstrip('0').rstrip('.') if '.' in f"{price:.8f}" else f"{price}"

def calculate_volatility(data):
    if not data or len(data) < 50:
        return 0
    try:
        highs = [float(item[2]) for item in data[-50:] if len(item) > 2 and item[2] is not None]
        lows = [float(item[3]) for item in data[-50:] if len(item) > 3 and item[3] is not None]
        
        if not highs or not lows:
            logger.warning(f"Error calculating volatility: No valid high/low data.")
            return 0

        min_low = min(lows)
        max_high = max(highs)

        return ((max_high - min_low) / min_low) * 100 if min_low > 0 else 0
    except (ValueError, IndexError, TypeError) as e:
        logger.warning(f"Error calculating volatility: Invalid data format or calculation error: {e}")
        return 0

def calculate_dynamic_rr(volatility):
    current_params = dynamic_params.current_params
    if volatility < 1.5:
        return current_params['base_risk_reward'] * 0.8
    elif volatility > 3:
        return current_params['base_risk_reward'] * 1.2
    return current_params['base_risk_reward']

def identify_strong_levels(multi_tf_data):
    current_params = dynamic_params.current_params
    levels = {'support': [], 'resistance': []}
    level_confirmation = {'support': {}, 'resistance': {}}
    
    if not multi_tf_data:
        return {'price': 0, 'strength': 0}, {'price': float('inf'), 'strength': 0}

    current_price = 0
    for tf_data in multi_tf_data.values():
        if tf_data and 'closes' in tf_data and isinstance(tf_data['closes'], np.ndarray) and tf_data['closes'].size > 0:
            current_price = tf_data['closes'][-1]
            break
    
    if current_price == 0:
        logger.warning("Could not determine current_price for strong level identification. Returning default levels.")
        return {'price': 0, 'strength': 0}, {'price': float('inf'), 'strength': 0}

    for tf in multi_tf_data:
        try:
            if not multi_tf_data[tf] or \
               not isinstance(multi_tf_data[tf].get('highs'), np.ndarray) or \
               not isinstance(multi_tf_data[tf].get('lows'), np.ndarray) or \
               not isinstance(multi_tf_data[tf].get('volumes'), np.ndarray):
                continue

            highs = multi_tf_data[tf]['highs']
            lows = multi_tf_data[tf]['lows']
            volumes = multi_tf_data[tf]['volumes']
            
            if lows.size < 7 or highs.size < 7 or volumes.size < 7:
                continue

            for i in range(3, lows.size - 3):
                if (lows[i] < lows[i-1] and lows[i] < lows[i+1] and
                    lows[i+1] < lows[i+2] and lows[i-1] < lows[i-2]):
                    
                    volume_slice = volumes[max(0, i-3):min(volumes.size, i+4)]
                    avg_volume = np.mean(volume_slice) if volume_slice.size > 0 else 0
                    
                    if avg_volume > 0 and volumes[i] > avg_volume * 0.8:
                        level = round(lows[i], 4)
                        levels['support'].append(level)
                        level_confirmation['support'][level] = level_confirmation['support'].get(level, 0) + 1
            
            for i in range(3, highs.size - 3):
                if (highs[i] > highs[i-1] and highs[i] > highs[i+1] and
                    highs[i+1] > highs[i+2] and highs[i-1] > highs[i-2]):
                    
                    volume_slice = volumes[max(0, i-3):min(volumes.size, i+4)]
                    avg_volume = np.mean(volume_slice) if volume_slice.size > 0 else 0
                    if avg_volume > 0 and volumes[i] > avg_volume * 0.8:
                        level = round(highs[i], 4)
                        levels['resistance'].append(level)
                        level_confirmation['resistance'][level] = level_confirmation['resistance'].get(level, 0) + 1
        except (IndexError, ValueError, KeyError, TypeError) as e:
            logger.warning(f"Error in identify_strong_levels for TF {tf}: {e}")
            continue
    
    min_strength = max(1, current_params['min_level_strength'])
    
    strong_support = {'price': 0, 'strength': 0}
    for price, strength in level_confirmation['support'].items():
        if strength >= min_strength and price < current_price and (price > strong_support['price'] or strong_support['strength'] < min_strength):
            strong_support = {'price': price, 'strength': strength}
    
    strong_resistance = {'price': float('inf'), 'strength': 0}
    for price, strength in level_confirmation['resistance'].items():
        if strength >= min_strength and price > current_price and (price < strong_resistance['price'] or strong_resistance['strength'] < min_strength):
            strong_resistance = {'price': price, 'strength': strength}
    
    for tf_data in multi_tf_data.values():
        if tf_data and 'lows' in tf_data and isinstance(tf_data['lows'], np.ndarray) and tf_data['lows'].size > 20:
            recent_low = np.min(tf_data['lows'][-20:])
            if recent_low < current_price:
                strong_support = {'price': recent_low, 'strength': 1}
                break
    
    for tf_data in multi_tf_data.values():
        if tf_data and 'highs' in tf_data and isinstance(tf_data['highs'], np.ndarray) and tf_data['highs'].size > 20:
            recent_high = np.max(tf_data['highs'][-20:])
            if recent_high > current_price:
                strong_resistance = {'price': recent_high, 'strength': 1}
                break
    
    return strong_support, strong_resistance

def check_positive_trend(data, min_candles=4):
    if not data or len(data) < min_candles:
        return False
    try:
        closes = [float(item[4]) for item in data[-min_candles:] if len(item) > 4 and item[4] is not None]
        opens = [float(item[1]) for item in data[-min_candles:] if len(item) > 1 and item[1] is not None]
        
        if not closes or not opens or len(closes) != len(opens):
            logger.warning("Invalid or incomplete closes/opens data for check_positive_trend.")
            return False
        
        positive_candles_count = sum(1 for c, o in zip(closes, opens) if c > o)
        return positive_candles_count >= min_candles * 0.8
    except (ValueError, IndexError, TypeError) as e:
        logger.warning(f"Error in check_positive_trend: {e}")
        return False

def check_signal_frequency(symbol):
    current_params = dynamic_params.current_params
    now = datetime.now()
    if symbol not in signal_history:
        signal_history[symbol] = []
    signal_history[symbol] = [t for t in signal_history[symbol] if now - t < timedelta(hours=1)]
    return len(signal_history[symbol]) < current_params['max_signals_per_hour']

def analyze_multitimeframe(symbol):
    timeframes = {
        '15': {'limit': 200, 'min_candles': 50},
        '30': {'limit': 200, 'min_candles': 50},
        '60': {'limit': 100, 'min_candles': 30}
    }
    
    data = {}
    current_params = dynamic_params.current_params
    
    all_symbols_info = bybit.get_symbols()
    if not any(s['symbol'] == symbol and s.get('status') == 'Trading' for s in all_symbols_info):
        logger.warning(f"Symbol {symbol} not found or not trading in available symbols.")
        return None

    for tf_key, tf_params in timeframes.items():
        try:
            klines = bybit.get_klines(symbol, tf_key, tf_params['limit'])
            if not klines:
                logger.warning(f"No klines data for {symbol} on {tf_key} timeframe.")
                continue
            
            filtered_klines = []
            for item in klines:
                if isinstance(item, list) and len(item) >= 6:
                    try:
                        float(item[1])
                        float(item[2])
                        float(item[3])
                        float(item[4])
                        float(item[5])
                        filtered_klines.append(item)
                    except (ValueError, TypeError):
                        logger.debug(f"Skipping invalid kline data point for {symbol} on {tf_key}: {item}")
                        continue
            
            if not filtered_klines or len(filtered_klines) < tf_params['min_candles']:
                logger.warning(f"Not enough valid klines data for {symbol} on {tf_key} timeframe. Needed: {tf_params['min_candles']}, Got: {len(filtered_klines)}")
                continue
                
            closes = np.array([float(item[4]) for item in filtered_klines])
            highs = np.array([float(item[2]) for item in filtered_klines])
            lows = np.array([float(item[3]) for item in filtered_klines])
            volumes = np.array([float(item[5]) for item in filtered_klines])

            if closes.size == 0 or highs.size == 0 or lows.size == 0 or volumes.size == 0:
                logger.warning(f"Filtered klines data for {symbol} on {tf_key} timeframe resulted in empty arrays.")
                continue

            min_required_for_ema = max(current_params['ema_fast'], current_params['ema_slow'], current_params['ema_trend'])
            min_required_for_macd = 26 + 9
            min_required_for_rsi = current_params['rsi_period']
            min_required_for_atr = 14

            required_for_indicators = max(min_required_for_ema, min_required_for_macd, min_required_for_rsi, min_required_for_atr)

            if closes.size < required_for_indicators:
                logger.warning(f"Not enough data for indicators on {symbol} {tf_key}. Closes: {closes.size}, Needed: {required_for_indicators}")
                continue

            ema_fast_val = talib.EMA(closes, timeperiod=current_params['ema_fast'])
            ema_slow_val = talib.EMA(closes, timeperiod=current_params['ema_slow'])
            ema_trend_val = talib.EMA(closes, timeperiod=current_params['ema_trend'])
            macd_val, macdsignal_val, _ = talib.MACD(closes, fastperiod=12, slowperiod=26, signalperiod=9)
            rsi_val = talib.RSI(closes, timeperiod=current_params['rsi_period'])
            atr_val = talib.ATR(highs, lows, closes, timeperiod=14)

            if np.isnan(ema_fast_val[-1]) or np.isnan(ema_slow_val[-1]) or np.isnan(ema_trend_val[-1]) or \
               np.isnan(macd_val[-1]) or np.isnan(macdsignal_val[-1]) or np.isnan(rsi_val[-1]) or np.isnan(atr_val[-1]):
                logger.warning(f"Some indicator values are NaN for {symbol} on {tf_key} timeframe. Skipping this TF.")
                continue

            data[tf_key] = {
                'klines': filtered_klines,
                'closes': closes,
                'highs': highs,
                'lows': lows,
                'volumes': volumes,
                'ema_fast': ema_fast_val,
                'ema_slow': ema_slow_val,
                'ema_trend': ema_trend_val,
                'macd': macd_val,
                'macdsignal': macdsignal_val,
                'rsi': rsi_val,
                'atr': atr_val
            }
        except Exception as e:
            logger.error(f"Error processing {symbol} on {tf_key} timeframe: {str(e)}")
            continue
    
    return data if '15' in data and '30' in data else None

def analyze_multitimeframe_parallel(symbols):
    results = {}
    with ThreadPoolExecutor(max_workers=3) as executor:
        future_15m = executor.submit(bybit.parallel_get_klines, symbols, '15', 200)
        future_30m = executor.submit(bybit.parallel_get_klines, symbols, '30', 200)
        future_1h = executor.submit(bybit.parallel_get_klines, symbols, '60', 100)
        
        klines_15m_all = future_15m.result()
        klines_30m_all = future_30m.result()
        klines_1h_all = future_1h.result()
    
    with ThreadPoolExecutor(max_workers=MAX_API_WORKERS) as executor:
        futures = {}
        for symbol in symbols:
            futures[executor.submit(
                process_single_symbol,
                symbol,
                klines_15m_all.get(symbol),
                klines_30m_all.get(symbol),
                klines_1h_all.get(symbol)
            )] = symbol
        
        for future in concurrent.futures.as_completed(futures):
            symbol = futures[future]
            try:
                results[symbol] = future.result()
            except Exception as e:
                logger.error(f"Error processing {symbol} in parallel_multitimeframe: {str(e)}")
                results[symbol] = None
    
    return {k: v for k, v in results.items() if v is not None}

def process_single_symbol(symbol, klines_15m, klines_30m, klines_1h):
    data = {}
    current_params = dynamic_params.current_params
    
    try:
        for tf_key, klines in [('15', klines_15m), ('30', klines_30m), ('60', klines_1h)]:
            if not klines:
                logger.warning(f"No klines data for {symbol} on {tf_key} timeframe in parallel processing.")
                if tf_key in ['15', '30']:
                    return None
                continue
            
            filtered_klines = []
            for item in klines:
                if isinstance(item, list) and len(item) >= 6:
                    try:
                        float(item[1])
                        float(item[2])
                        float(item[3])
                        float(item[4])
                        float(item[5])
                        filtered_klines.append(item)
                    except (ValueError, TypeError):
                        logger.debug(f"Skipping invalid kline data point for {symbol} on {tf_key} in parallel processing: {item}")
                        continue

            if not filtered_klines or len(filtered_klines) < 50:
                logger.warning(f"Not enough valid klines data for {symbol} on {tf_key} timeframe in parallel processing. Got: {len(filtered_klines)}")
                if tf_key in ['15', '30']:
                    return None
                continue
                
            closes = np.array([float(item[4]) for item in filtered_klines])
            highs = np.array([float(item[2]) for item in filtered_klines])
            lows = np.array([float(item[3]) for item in filtered_klines])
            volumes = np.array([float(item[5]) for item in filtered_klines])

            if closes.size == 0 or highs.size == 0 or lows.size == 0 or volumes.size == 0:
                logger.warning(f"Filtered klines data for {symbol} on {tf_key} timeframe resulted in empty arrays in parallel processing.")
                if tf_key in ['15', '30']:
                    return None
                continue

            min_required_for_ema = max(current_params['ema_fast'], current_params['ema_slow'], current_params['ema_trend'])
            min_required_for_macd = 26 + 9
            min_required_for_rsi = current_params['rsi_period']
            min_required_for_atr = 14
            required_for_indicators = max(min_required_for_ema, min_required_for_macd, min_required_for_rsi, min_required_for_atr)

            if closes.size < required_for_indicators:
                logger.warning(f"Not enough data for indicators on {symbol} {tf_key} in parallel processing. Closes: {closes.size}, Needed: {required_for_indicators}")
                if tf_key in ['15', '30']:
                    return None
                continue

            ema_fast_val = talib.EMA(closes, timeperiod=current_params['ema_fast'])
            ema_slow_val = talib.EMA(closes, timeperiod=current_params['ema_slow'])
            ema_trend_val = talib.EMA(closes, timeperiod=current_params['ema_trend'])
            macd_val, macdsignal_val, _ = talib.MACD(closes, fastperiod=12, slowperiod=26, signalperiod=9)
            rsi_val = talib.RSI(closes, timeperiod=current_params['rsi_period'])
            atr_val = talib.ATR(highs, lows, closes, timeperiod=14)

            if np.isnan(ema_fast_val[-1]) or np.isnan(ema_slow_val[-1]) or np.isnan(ema_trend_val[-1]) or \
               np.isnan(macd_val[-1]) or np.isnan(macdsignal_val[-1]) or np.isnan(rsi_val[-1]) or np.isnan(atr_val[-1]):
                logger.warning(f"Some indicator values are NaN for {symbol} on {tf_key} timeframe in parallel processing. Skipping this TF.")
                if tf_key in ['15', '30']:
                    return None
                continue

            data[tf_key] = {
                'klines': filtered_klines,
                'closes': closes,
                'highs': highs,
                'lows': lows,
                'volumes': volumes,
                'ema_fast': ema_fast_val,
                'ema_slow': ema_slow_val,
                'ema_trend': ema_trend_val,
                'macd': macd_val,
                'macdsignal': macdsignal_val,
                'rsi': rsi_val,
                'atr': atr_val
            }
    except Exception as e:
        logger.error(f"Error processing {symbol} in process_single_symbol: {str(e)}")
        return None
    
    return data if '15' in data and '30' in data else None

def is_strong_breakout(symbol, direction, data):
    current_params = dynamic_params.current_params
    try:
        if not data or \
           not isinstance(data.get('volumes'), np.ndarray) or \
           not isinstance(data.get('macd'), np.ndarray) or \
           not isinstance(data.get('macdsignal'), np.ndarray) or \
           not isinstance(data.get('rsi'), np.ndarray):
            logger.warning(f"Missing required data for strong breakout check for {symbol}.")
            return False
        
        if data['volumes'].size < 20 or data['macd'].size < 1 or data['macdsignal'].size < 1 or data['rsi'].size < 1:
            logger.warning(f"Not enough data for strong breakout check for {symbol}.")
            return False

        last_volume = data['volumes'][-1]
        avg_volume = np.mean(data['volumes'][-20:])
        
        if avg_volume == 0 or last_volume < avg_volume * current_params['volume_spike_multiplier']:
            return False
        
        macd = data['macd'][-1]
        macdsignal = data['macdsignal'][-1]
        rsi = data['rsi'][-1]
        
        if np.isnan(macd) or np.isnan(macdsignal) or np.isnan(rsi):
            logger.warning(f"NaN indicator values for {symbol} in strong breakout check.")
            return False

        if direction == 'BUY':
            return (macd > macdsignal and rsi < current_params['rsi_limits'][1] and macd > 0)
        else:
            return (macd < macdsignal and rsi > current_params['rsi_limits'][0] and macd < 0 and rsi > 55)
    except (IndexError, ValueError, KeyError, TypeError) as e:
        logger.error(f"Error in is_strong_breakout for {symbol}: {str(e)}")
        return False

def check_confirmation_candles(data, direction):
    confirm_candles = dynamic_params.current_params['confirm_candles']
    if len(data['closes']) < confirm_candles:
        return False
    
    confirm_count = 0
    for i in range(1, confirm_candles + 1):
        candle = data['klines'][-i]
        open_price = float(candle[1])
        close_price = float(candle[4])
        
        if direction == 'BUY' and close_price > open_price:
            confirm_count += 1
        elif direction == 'SELL' and close_price < open_price:
            confirm_count += 1
            
    return confirm_count >= confirm_candles * 0.7

def is_volume_spike(volumes, lookback=20, multiplier=1.5):
    if len(volumes) < lookback:
        return False
    current_volume = volumes[-1]
    avg_volume = np.mean(volumes[-lookback:-1])
    return current_volume > avg_volume * multiplier

def get_trend_strength(multi_tf_data):
    current_params = dynamic_params.current_params
    strength = 0
    if not multi_tf_data:
        return 0
    
    valid_tfs = 0
    for tf_key, tf_data in multi_tf_data.items():
        try:
            if not tf_data or \
               not isinstance(tf_data.get('closes'), np.ndarray) or \
               not isinstance(tf_data.get('ema_fast'), np.ndarray) or \
               not isinstance(tf_data.get('ema_slow'), np.ndarray) or \
               not isinstance(tf_data.get('ema_trend'), np.ndarray):
                continue

            if tf_data['closes'].size == 0 or tf_data['ema_fast'].size == 0 or \
               tf_data['ema_slow'].size == 0 or tf_data['ema_trend'].size == 0:
                continue

            current_close = tf_data['closes'][-1]
            ema_fast = tf_data['ema_fast'][-1]
            ema_slow = tf_data['ema_slow'][-1]
            ema_trend = tf_data['ema_trend'][-1]
            
            if np.isnan(ema_fast) or np.isnan(ema_slow) or np.isnan(ema_trend):
                logger.warning(f"NaN EMA values for {tf_key} in get_trend_strength.")
                continue

            if current_close > ema_trend and ema_fast > ema_slow and ema_slow > ema_trend:
                strength += 1
            elif current_close < ema_trend and ema_fast < ema_slow and ema_slow < ema_trend:
                strength -= 1
            valid_tfs += 1
        except (IndexError, ValueError, KeyError, TypeError) as e:
            logger.warning(f"Error in get_trend_strength for TF {tf_key}: {e}")
            continue
    
    return strength / valid_tfs if valid_tfs > 0 else 0

def get_market_context():
    current_params = dynamic_params.current_params
    try:
        btc_data = bybit.get_klines('BTCUSDT', '60', 100)
        if not btc_data:
            logger.warning("No BTC data for market context.")
            return 'neutral'
        
        filtered_btc_data = []
        for item in btc_data:
            if isinstance(item, list) and len(item) >= 5:
                try:
                    float(item[4])
                    filtered_btc_data.append(item)
                except (ValueError, TypeError):
                    continue

        if not filtered_btc_data or len(filtered_btc_data) < 50:
            logger.warning("Not enough valid BTC data for market context.")
            return 'neutral'
        
        closes = np.array([float(item[4]) for item in filtered_btc_data])
        if closes.size < 50:
            logger.warning("Filtered BTC closes data too short for market context.")
            return 'neutral'

        ema50 = talib.EMA(closes, timeperiod=50)
        if np.isnan(ema50[-1]):
            logger.warning("EMA50 for BTC is NaN, defaulting market context to neutral.")
            return 'neutral'

        ema50_val = ema50[-1]
        current_price = closes[-1]
        
        if ema50_val == 0:
            return 'neutral'

        if current_price > ema50_val * 1.03:
            return 'bullish'
        elif current_price < ema50_val * 0.97:
            return 'bearish'
        return 'neutral'
    except Exception as e:
        logger.error(f"Error in get_market_context: {str(e)}")
        return 'neutral'

def check_funding_rate(symbol):
    rate = bybit.get_funding_rate(symbol)
    return rate is None or abs(rate) < 0.0005

def check_liquidity(symbol, min_liquidity):
    ticker = bybit.get_ticker_price(symbol)
    if not ticker:
        logger.warning(f"No ticker data for liquidity check for {symbol}.")
        return False
    return ticker.get('volume', 0) >= min_liquidity

def check_market_momentum(data):
    try:
        if not data or \
           not isinstance(data.get('closes'), np.ndarray) or \
           not isinstance(data.get('highs'), np.ndarray) or \
           not isinstance(data.get('lows'), np.ndarray) or \
           not isinstance(data.get('rsi'), np.ndarray):
            logger.warning("Missing required data for market momentum check.")
            return False

        if data['closes'].size < 30 or data['highs'].size < 14 or data['lows'].size < 14 or data['rsi'].size < 1:
            logger.warning("Not enough data for market momentum check.")
            return False
        
        closes = data['closes'][-30:]
        if closes.size < 30:
            return False
        
        derivative = np.gradient(closes)
        acceleration = np.gradient(derivative)
        
        if derivative.size < 5 or acceleration.size < 5:
            logger.warning("Not enough derivative/acceleration data for SMA in market momentum check.")
            return False

        derivative_smooth = talib.SMA(derivative, timeperiod=5)
        acceleration_smooth = talib.SMA(acceleration, timeperiod=5)
        
        if np.isnan(derivative_smooth[-1]) or np.isnan(acceleration_smooth[-1]):
            logger.warning("NaN values in derivative/acceleration for market momentum check.")
            return False

        last_deriv = derivative_smooth[-1]
        last_accel = acceleration_smooth[-1]
        
        rsi = data['rsi'][-1]
        if data['highs'].size < 14 or data['lows'].size < 14 or data['closes'].size < 14:
            logger.warning("Not enough data for ADX calculation in market momentum check.")
            return False
        adx = talib.ADX(data['highs'], data['lows'], data['closes'], 14)
        if np.isnan(rsi) or np.isnan(adx[-1]):
            logger.warning("NaN values in RSI/ADX for market momentum check.")
            return False
        adx_val = adx[-1]
        
        return (last_deriv > 0 and last_accel > 0 and rsi < 65 and adx_val > 25) or \
               (last_deriv < 0 and last_accel < 0 and rsi > 35 and adx_val > 25)
    except Exception as e:
        logger.error(f"Error in check_market_momentum: {str(e)}")
        return False

def get_market_sentiment():
    try:
        response = requests.get('https://api.alternative.me/fng/', timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if 'data' not in data or not data['data']:
            logger.warning("No 'data' field in sentiment API response.")
            return "N/A"

        value = int(data['data'][0]['value'])
        
        response_history = requests.get('https://api.alternative.me/fng/?limit=30', timeout=10)
        response_history.raise_for_status()
        history_data = response_history.json()
        history = [int(d['value']) for d in history_data['data']] if 'data' in history_data else []
        
        trend = '→'
        if len(history) >= 7:
            if value > history[-7]:
                trend = '↑'
            elif value < history[-7]:
                trend = '↓'
        
        return f"{value}/100 {trend}"
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to get sentiment (HTTP/Network error): {e}")
        return "N/A"
    except (KeyError, ValueError, IndexError, TypeError) as e:
        logger.error(f"Failed to parse sentiment data: {e}")
        return "N/A"
    except Exception as e:
        logger.error(f"Unexpected error in get_market_sentiment: {e}")
        return "N/A"

def detect_candle_patterns(data):
    patterns = {
        'bullish_engulfing': 0, 'bearish_engulfing': 0, 'doji': 0, 'hammer': 0,
        'hanging_man': 0, 'bullish_harami': 0, 'bearish_harami': 0, 'dark_cloud': 0,
        'piercing': 0, 'morning_star': 0, 'evening_star': 0
    }
    
    if not data or len(data) < 3:
        return patterns

    for i in range(1, len(data)):
        prev = data[i-1]
        current = data[i]
        
        if len(prev) < 5 or len(current) < 5 or \
           any(x is None or x == '' for x in prev[1:5]) or \
           any(x is None or x == '' for x in current[1:5]):
            continue

        try:
            prev_open, prev_high, prev_low, prev_close = float(prev[1]), float(prev[2]), float(prev[3]), float(prev[4])
            current_open, current_high, current_low, current_close = float(current[1]), float(current[2]), float(current[3]), float(current[4])
            
            # Bullish Engulfing
            if (prev_close < prev_open and current_close > current_open and current_open < prev_close and current_close > prev_open):
                patterns['bullish_engulfing'] += 1
            
            # Bearish Engulfing
            if (prev_close > prev_open and current_close < current_open and current_open > prev_close and current_close < prev_open):
                patterns['bearish_engulfing'] += 1
            
            # Doji
            body_size = abs(current_close - current_open)
            total_range = current_high - current_low
            if total_range > 0 and body_size <= total_range * 0.1:
                patterns['doji'] += 1
            
            # Hammer
            lower_shadow = min(current_open, current_close) - current_low
            upper_shadow = current_high - max(current_open, current_close)
            if body_size > 0 and lower_shadow >= 2 * body_size and upper_shadow <= body_size * 0.5:
                patterns['hammer'] += 1
            
            # Hanging Man (similar to hammer but at top of uptrend)
            if body_size > 0 and lower_shadow >= 2 * body_size and upper_shadow <= body_size * 0.5 and \
               total_range > 0 and body_size <= total_range * 0.3:
                patterns['hanging_man'] += 1
            
            # Bullish Harami
            if (prev_open > prev_close and current_open < current_close and current_open > prev_close and current_close < prev_open):
                patterns['bullish_harami'] += 1
            
            # Bearish Harami
            if (prev_open < prev_close and current_open > current_close and current_open < prev_close and current_close > prev_open):
                patterns['bearish_harami'] += 1
            
            # Dark Cloud Cover
            prev_mid = (prev_open + prev_close) / 2
            if (prev_open < prev_close and current_open > prev_close and current_close < prev_mid and current_close < current_open):
                patterns['dark_cloud'] += 1
            
            # Piercing Pattern
            prev_mid = (prev_open + prev_close) / 2
            if (prev_open > prev_close and current_open < prev_close and current_close > prev_mid and current_close > current_open):
                patterns['piercing'] += 1

        except (ValueError, IndexError, TypeError) as e:
            logger.warning(f"Error processing 2-candle pattern at index {i}: {e}")
            continue
    
    for i in range(2, len(data)):
        candles = data[i-2:i+1]
        if len(candles) < 3:
            continue

        try:
            first = candles[0]
            second = candles[1]
            third = candles[2]
            
            if any(x is None or x == '' for x in first[1:5]) or \
               any(x is None or x == '' for x in second[1:5]) or \
               any(x is None or x == '' for x in third[1:5]):
                continue

            first_open, first_close = float(first[1]), float(first[4])
            second_open, second_high, second_low, second_close = float(second[1]), float(second[2]), float(second[3]), float(second[4])
            third_open, third_close = float(third[1]), float(third[4])
            
            first_body = first_close - first_open
            second_body = second_close - second_open
            third_body = third_close - third_open
            
            # Morning Star
            if (first_body < 0 and abs(second_body) / (second_high - second_low) < 0.3 and (second_high - second_low) > 0 and third_body > 0 and third_close > first_open):
                patterns['morning_star'] += 1
            
            # Evening Star
            if (first_body > 0 and abs(second_body) / (second_high - second_low) < 0.3 and (second_high - second_low) > 0 and third_body < 0 and third_close < first_open):
                patterns['evening_star'] += 1
        except (ValueError, IndexError, TypeError) as e:
            logger.warning(f"Error processing 3-candle pattern at index {i}: {e}")
            continue
    
    return patterns

def calculate_pattern_score(patterns, direction):
    current_params = dynamic_params.current_params
    score = 0
    weights = current_params['pattern_weights']
    
    for key in weights:
        if key not in patterns:
            patterns[key] = 0

    if direction == 'BUY':
        score += patterns['bullish_engulfing'] * weights['engulfing']
        score += patterns['hammer'] * weights['hammer']
        score += patterns['bullish_harami'] * weights['harami']
        score += patterns['piercing'] * weights['piercing']
        score += patterns['morning_star'] * weights['star']
        score -= patterns['bearish_engulfing'] * weights['engulfing'] * 2.0
        score -= patterns['hanging_man'] * weights['hanging_man'] * 2.0
        score -= patterns['bearish_harami'] * weights['harami'] * 2.0
        score -= patterns['dark_cloud'] * weights['dark_cloud'] * 2.0
        score -= patterns['evening_star'] * weights['star'] * 2.0
    else:
        score += patterns['bearish_engulfing'] * weights['engulfing']
        score += patterns['hanging_man'] * weights['hanging_man']
        score += patterns['bearish_harami'] * weights['harami']
        score += patterns['dark_cloud'] * weights['dark_cloud']
        score += patterns['evening_star'] * weights['star']
        score -= patterns['bullish_engulfing'] * weights['engulfing'] * 2.0
        score -= patterns['hammer'] * weights['hammer'] * 2.0
        score -= patterns['bullish_harami'] * weights['harami'] * 2.0
        score -= patterns['piercing'] * weights['piercing'] * 2.0
        score -= patterns['morning_star'] * weights['star'] * 2.0
    
    score -= patterns['doji'] * weights['doji'] * 0.3
    
    return score

def determine_trade_direction(multi_tf_data, candle_patterns):
    current_params = dynamic_params.current_params
    
    try:
        if not multi_tf_data or '15' not in multi_tf_data:
            logger.warning("Not enough multi timeframe data to determine trade direction. Defaulting to NEUTRAL.")
            return 'NEUTRAL'
            
        data_15m = multi_tf_data['15']
        
        required_keys = ['closes', 'rsi', 'macd', 'macdsignal']
        if not all(key in data_15m and isinstance(data_15m.get(key), np.ndarray) and data_15m[key].size > 0 for key in required_keys):
            logger.warning("Missing required technical indicators in 15m data for direction determination.")
            return 'NEUTRAL'
            
        try:
            macd = float(data_15m['macd'][-1])
            macdsignal = float(data_15m['macdsignal'][-1])
            rsi = float(data_15m['rsi'][-1])
            current_price = float(data_15m['closes'][-1])
        except (IndexError, ValueError, TypeError) as e:
            logger.warning(f"Invalid indicator or close price values in 15m data for direction determination: {e}")
            return 'NEUTRAL'
            
        regime = get_market_regime(data_15m)
        
        if regime == 'trend_up':
            return 'BUY'
        elif regime == 'trend_down':
            return 'SELL'
        elif regime == 'consolidation':
            if not isinstance(data_15m.get('highs'), np.ndarray) or \
               not isinstance(data_15m.get('lows'), np.ndarray):
                logger.warning("Missing highs/lows data for consolidation regime. Defaulting to MACD/RSI.")
                if macd > macdsignal and rsi < current_params['consolidation_rsi_range'][1]: 
                    return 'BUY'
                elif macd < macdsignal and rsi > current_params['consolidation_rsi_range'][0]: 
                    return 'SELL'
                return 'NEUTRAL'

            highs = data_15m['highs'][-20:]
            lows = data_15m['lows'][-20:]
            
            if highs.size == 0 or lows.size == 0:
                logger.warning("Not enough highs/lows data for consolidation regime. Defaulting to MACD/RSI.")
                if macd > macdsignal and rsi < current_params['consolidation_rsi_range'][1]: 
                    return 'BUY'
                elif macd < macdsignal and rsi > current_params['consolidation_rsi_range'][0]: 
                    return 'SELL'
                return 'NEUTRAL'

            upper = np.max(highs)
            lower = np.min(lows)
            
            if current_price >= upper * (1 - current_params['consolidation_entry_range']):
                return 'SELL'
            elif current_price <= lower * (1 + current_params['consolidation_entry_range']):
                return 'BUY'
        
        if macd > macdsignal and rsi < current_params['rsi_limits'][1]:
            return 'BUY'
        elif macd < macdsignal and rsi > current_params['rsi_limits'][0]:
            return 'SELL'
        
        patterns_15m = candle_patterns.get('15', {})
        pattern_score = calculate_pattern_score(patterns_15m, 'BUY') - \
                       calculate_pattern_score(patterns_15m, 'SELL')
        
        if pattern_score > current_params['min_pattern_confirmation']:
            return 'BUY'
        elif pattern_score < -current_params['min_pattern_confirmation']:
            return 'SELL'
        
        return 'NEUTRAL'
            
    except Exception as e:
        logger.error(f"Error in determine_trade_direction: {str(e)}")
        return 'NEUTRAL'

def calculate_trade_params(symbol, direction, multi_tf_data):
    try:
        current_params = dynamic_params.current_params
        
        ticker = bybit.get_ticker_price(symbol)
        if not ticker or 'lastPrice' not in ticker:
            logger.warning(f"No valid ticker data for {symbol}")
            return None
            
        current_price = float(ticker['lastPrice'])
        if current_price <= 0 or not math.isfinite(current_price):
            logger.error(f"Invalid current price for {symbol}: {current_price}")
            return None

        data_15m = multi_tf_data.get('15')
        if not data_15m:
            logger.warning(f"No 15m data for {symbol}")
            return None
            
        required_keys = ['closes', 'highs', 'lows', 'atr', 'rsi']
        for key in required_keys:
            if key not in data_15m or not isinstance(data_15m.get(key), np.ndarray) or data_15m[key].size == 0:
                logger.warning(f"Missing or empty {key} in 15m data for {symbol}")
                return None

        regime = get_market_regime(data_15m)
        if regime not in ['trend_up', 'trend_down', 'consolidation', 'neutral']:
            logger.warning(f"Invalid market regime for {symbol}: {regime}")
            return None

        atr = 0.0
        try:
            atr_val = data_15m['atr'][-1]
            if isinstance(atr_val, (np.ndarray, list)):
                atr_val = atr_val[-1] if len(atr_val) > 0 else 0.0
            atr = float(atr_val) if not np.isnan(atr_val) and atr_val > 0 else current_price * 0.01
        except (IndexError, ValueError, TypeError) as e:
            logger.warning(f"Error getting ATR for {symbol}: {str(e)}")
            atr = current_price * 0.01

        strong_support, strong_resistance = identify_strong_levels(multi_tf_data)
        
        for level in [strong_support, strong_resistance]:
            if 'price' in level:
                try:
                    level['price'] = float(level['price']) if level['price'] is not None else 0.0
                except (TypeError, ValueError):
                    level['price'] = 0.0

        stop_loss = 0.0
        try:
            if direction == 'BUY':
                if strong_support['price'] > 0 and strong_support['price'] < current_price:
                    stop_loss = float(strong_support['price']) * 0.995
                else:
                    sl_option1 = current_price - (float(atr) * 1.5 if atr > 0 else current_price * 0.02)
                    sl_option2 = current_price * 0.95
                    stop_loss = max(float(sl_option1), float(sl_option2))
            else:
                if strong_resistance['price'] > 0 and strong_resistance['price'] > current_price:
                    stop_loss = float(strong_resistance['price']) * 1.005
                else:
                    sl_option1 = current_price + (float(atr) * 1.5 if atr > 0 else current_price * 0.02)
                    sl_option2 = current_price * 1.05
                    stop_loss = min(float(sl_option1), float(sl_option2))
        except (TypeError, ValueError) as e:
            logger.error(f"Error calculating SL for {symbol}: {str(e)}")
            return None

        risk_reward = float(current_params['base_risk_reward'])
        if regime == 'trend_up' or regime == 'trend_down':
            risk_reward = float(current_params['trend_min_rr'])
        elif regime == 'consolidation':
            risk_reward = float(current_params['consolidation_min_rr'])

        try:
            if direction == 'BUY':
                take_profit = float(current_price) + (float(current_price) - float(stop_loss)) * float(risk_reward)
            else:
                take_profit = float(current_price) - (float(stop_loss) - float(current_price)) * float(risk_reward)
        except (TypeError, ValueError) as e:
            logger.error(f"Error calculating TP for {symbol}: {str(e)}")
            return None

        leverage = float(current_params['leverage'])
        if regime == 'trend_up' or regime == 'trend_down':
            leverage = float(current_params['trend_leverage'])
        elif regime == 'consolidation':
            leverage = float(current_params['consolidation_leverage'])

        potential_profit = 0.0
        try:
            if direction == 'BUY':
                potential_profit = (float(take_profit) - float(current_price)) / float(current_price) * 100 * float(leverage)
            else:
                potential_profit = (float(current_price) - float(take_profit)) / float(current_price) * 100 * float(leverage)
        except (TypeError, ValueError, ZeroDivisionError) as e:
            logger.error(f"Error calculating profit for {symbol}: {str(e)}")
            return None

        position_size = 0.0
        try:
            position_size = (float(current_params['fixed_position_size']) / float(current_price)) * (
                float(current_params['consolidation_trade_size']) if regime == 'consolidation' else 1.0
            )
        except (TypeError, ValueError, ZeroDivisionError) as e:
            logger.error(f"Error calculating position size for {symbol}: {str(e)}")
            return None

        try:
            if direction == 'BUY':
                if not (float(take_profit) > float(current_price) > float(stop_loss) > 0):
                    logger.warning(f"Invalid BUY params for {symbol}: TP={take_profit}, Current={current_price}, SL={stop_loss}")
                    return None
            else:
                if not (float(take_profit) < float(current_price) < float(stop_loss)):
                    logger.warning(f"Invalid SELL params for {symbol}: TP={take_profit}, Current={current_price}, SL={stop_loss}")
                    return None
        except (TypeError, ValueError) as e:
            logger.error(f"Validation error for {symbol}: {str(e)}")
            return None

        min_tp_distance = float(current_params['min_tp_distance'])
        try:
            if direction == 'BUY' and (float(take_profit) - float(current_price))/float(current_price) < min_tp_distance:
                logger.warning(f"TP too close for BUY on {symbol}")
                return None
            elif direction == 'SELL' and (float(current_price) - float(take_profit))/float(current_price) < min_tp_distance:
                logger.warning(f"TP too close for SELL on {symbol}")
                return None
        except (TypeError, ValueError, ZeroDivisionError) as e:
            logger.error(f"Error checking TP distance for {symbol}: {str(e)}")
            return None

        rsi_value = 0.0
        try:
            if isinstance(data_15m.get('rsi'), np.ndarray) and data_15m['rsi'].size > 0 and not np.isnan(data_15m['rsi'][-1]):
                rsi_value = float(data_15m['rsi'][-1])
            else:
                logger.warning(f"RSI data for {symbol} is invalid or empty.")
        except (IndexError, ValueError, TypeError) as e:
            logger.warning(f"Error getting RSI for {symbol}: {str(e)}")

        result = {
            'current_price': current_price,
            'entry_min': float(current_price) * (1 - float(current_params['entry_range'])),
            'entry_max': float(current_price) * (1 + float(current_params['entry_range'])),
            'take_profit': take_profit,
            'stop_loss': stop_loss,
            'potential_profit': round(potential_profit, 2),
            'volatility': calculate_volatility(data_15m['klines'][-100:]),
            'risk_reward': risk_reward,
            'support': {
                'price': float(strong_support['price']),
                'strength': int(strong_support['strength'])
            },
            'resistance': {
                'price': float(strong_resistance['price']),
                'strength': int(strong_resistance['strength'])
            },
            'leverage': leverage,
            'funding_rate': float(ticker.get('fundingRate', 0.0)),
            'volume': float(ticker.get('volume', 0.0)),
            'trend_strength': float(get_trend_strength(multi_tf_data)),
            'atr': atr,
            'rsi': rsi_value,
            'position_size': position_size,
            'regime': regime
        }

        return result
        
    except Exception as e:
        logger.error(f"Critical error in calculate_trade_params for {symbol}: {str(e)}", exc_info=True)
        return None

def save_chart(symbol, data, support_levels=None, resistance_levels=None, volume_profile_levels=None, pump_dump_signals=None):
    logger.info(f"Attempting to save chart for {symbol}")
    try:
        if not data or 'closes' not in data or not isinstance(data['closes'], np.ndarray) or data['closes'].size < 2:
            logger.warning(f"Insufficient data for chart plotting for {symbol}.")
            return None

        df = pd.DataFrame({
            'closes': data['closes'],
            'volumes': data['volumes'],
            'ema_fast': data['ema_fast'],
            'ema_slow': data['ema_slow'],
            'ema_trend': data['ema_trend']
        })
        
        df = df.tail(100).reset_index(drop=True)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, 
                                       gridspec_kw={'height_ratios': [3, 1]})
        
        ax1.plot(df.index, df['closes'], label='Price', color='blue')
        ax1.plot(df.index, df['ema_fast'], label='EMA 8', color='green', linestyle='--')
        ax1.plot(df.index, df['ema_slow'], label='EMA 21', color='orange', linestyle='--')
        ax1.plot(df.index, df['ema_trend'], label='EMA 50', color='red', linestyle='--')
        
        if support_levels:
            for level in support_levels:
                ax1.axhline(y=level, color='purple', linestyle=':', linewidth=1, label='Support' if level == support_levels[0] else "")
        if resistance_levels:
            for level in resistance_levels:
                ax1.axhline(y=level, color='brown', linestyle=':', linewidth=1, label='Resistance' if level == resistance_levels[0] else "")

        if volume_profile_levels:
            if isinstance(volume_profile_levels, dict):
                for level_price, level_volume in volume_profile_levels.items():
                    ax1.axhline(y=level_price, color='gray', linestyle='--', linewidth=0.8, alpha=0.7, label='Volume Level' if level_price == list(volume_profile_levels.keys())[0] else "")
            else:
                logger.warning(f"volume_profile_levels for {symbol} is not a dictionary: {type(volume_profile_levels)}")

        if pump_dump_signals:
            for signal in pump_dump_signals:
                idx = df.index[-1]
                price = df['closes'].iloc[-1]
                
                if signal['type'] == 'PUMP_TRADE' or signal['type'] == 'PUMP':
                    ax1.annotate('PUMP', xy=(idx, price), 
                               xytext=(idx, price + price * 0.01), textcoords='data',
                               arrowprops=dict(facecolor='green', shrink=0.05),
                               bbox=dict(boxstyle="round,pad=0.3", fc="green", ec="k", lw=0.5, alpha=0.7),
                               ha='center', va='bottom')
                elif signal['type'] == 'DUMP_TRADE' or signal['type'] == 'DUMP':
                    ax1.annotate('DUMP', xy=(idx, price), 
                               xytext=(idx, price - price * 0.01), textcoords='data',
                               arrowprops=dict(facecolor='red', shrink=0.05),
                               bbox=dict(boxstyle="round,pad=0.3", fc="red", ec="k", lw=0.5, alpha=0.7),
                               ha='center', va='top')

        ax1.set_title(f'{symbol} Price Chart (15m)', fontsize=16)
        ax1.set_ylabel('Price', fontsize=12)
        ax1.legend()
        ax1.grid(True)
        
        ax2.bar(df.index, df['volumes'], color='gray', alpha=0.7)
        ax2.set_xlabel('Candle Index', fontsize=12)
        ax2.set_ylabel('Volume', fontsize=12)
        ax2.grid(True)
        
        plt.tight_layout()
        chart_path = f'charts/{symbol}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
        plt.savefig(chart_path)
        plt.close()
        logger.info(f"Chart for {symbol} saved to {chart_path}")
        return chart_path
    except Exception as e:
        logger.error(f"Error saving chart for {symbol}: {str(e)}")
        return None

def is_high_quality_signal(signal):
    current_params = dynamic_params.current_params

    if signal['reliability_score'] < 50:
        return False
        
    if signal['volume'] < 20000:
        return False
        
    if signal['potential_profit'] < 0.6:
        return False
        
    if signal['risk_reward'] < 1.0:
        return False
    
    if signal.get('poc_distance') is not None and abs(signal['poc_distance']) > 2.0:
        return False

    if signal['direction'] == 'BUY':
        if signal['support']['strength'] < current_params['min_support_strength']:
            return False
        if signal['trend_strength'] < 0.5:
            return False
    else:
        if signal['resistance']['strength'] < current_params['min_level_strength']:
            return False
        if signal['trend_strength'] > -0.5:
            return False
            
    if signal.get('forced_signal', False):
        return False
        
    return True

def analyze_coin_with_data(symbol, multi_tf_data, ticker, manual_request=False):
    try:
        if not multi_tf_data or '15' not in multi_tf_data:
            return None, None, 'No timeframe data'
            
        data_15m = multi_tf_data['15']
        if not data_15m or 'closes' not in data_15m:
            return None, None, 'Invalid 15m data'
            
        current_price = ticker['lastPrice'] if ticker and 'lastPrice' in ticker else None
        if not current_price or current_price <= 0:
            return None, None, 'Invalid price'

        if manual_request:
            macd = data_15m.get('macd', [0])[-1]
            macdsignal = data_15m.get('macdsignal', [0])[-1]
            direction = 'BUY' if macd > macdsignal else 'SELL'
            
            atr = data_15m.get('atr', [current_price * 0.01])[-1]
            take_profit = current_price * (1.02 if direction == 'BUY' else 0.98)
            stop_loss = current_price * (0.98 if direction == 'BUY' else 1.02)
            
            signal = {
                'symbol': symbol,
                'direction': direction,
                'current_price': current_price,
                'entry_min': current_price * 0.995,
                'entry_max': current_price * 1.005,
                'take_profit': take_profit,
                'stop_loss': stop_loss,
                'potential_profit': 2.0,
                'volatility': 1.0,
                'risk_reward': 2.0,
                'support': {'price': current_price * 0.98, 'strength': 3},
                'resistance': {'price': current_price * 1.02, 'strength': 3},
                'leverage': 10,
                'volume': ticker.get('volume', 0),
                'trend_strength': 0,
                'atr': atr,
                'rsi': data_15m.get('rsi', [50])[-1],
                'position_size': 0.1,
                'regime': 'neutral',
                'reliability_score': 80,
                'warnings': ["Ручной запрос - проверки отключены"],
                'type': 'MANUAL_TRADE',
                'time': datetime.now().strftime('%H:%M:%S'),
                'funding_rate': ticker.get('fundingRate'),
                'poc': None,
                'poc_distance': None,
                'sentiment': get_market_sentiment(),
                'big_orders': None,
                'btc_trend': 'neutral',
                'btc_strength': 0,
                'btc_momentum': 'none',
                'btc_volume_spike': False,
                'btc_impact': 0,
                'reliability_factors': {
                    'Сильные стороны': ['Ручной запрос'],
                    'Слабые стороны': [],
                    'Нейтральные факторы': []
                },
                'forced_signal': True
            }
            
            signal['chart_path'] = save_chart(symbol, data_15m)
            return signal, {}, None

        # Анализ пампов/дампов
        klines_15m_raw = multi_tf_data['15']['klines']
        
        # Проверяем обнаружение пампа/дампа с новыми классами
        pump_dump_detection = pump_dump_strategy.detect_pump_dump(symbol, klines_15m_raw, ticker)
        
        if pump_dump_detection:
            # Генерируем сигнал для пампа/дампа
            pd_signal = pump_dump_strategy.generate_signal(symbol, pump_dump_detection)
            if pd_signal:
                # Начинаем отслеживание события
                post_event_monitor.track_event(
                    symbol,
                    pump_dump_detection['type'],
                    pump_dump_detection['peak_price'],
                    pump_dump_detection['initial_move']
                )
                logger.info(f"Generated PUMP/DUMP trade signal for {symbol}: {pd_signal['type']}")
                
                # Добавляем дополнительные поля для совместимости
                pd_signal.update({
                    'potential_profit': abs(pump_dump_detection['initial_move']) * 100 * dynamic_params.current_params['leverage'],
                    'volatility': calculate_volatility(klines_15m_raw),
                    'risk_reward': 2.0,
                    'support': {'price': current_price * 0.98, 'strength': 2},
                    'resistance': {'price': current_price * 1.02, 'strength': 2},
                    'leverage': dynamic_params.current_params['leverage'],
                    'volume': ticker.get('volume', 0),
                    'trend_strength': 0,
                    'atr': current_price * 0.01,
                    'rsi': 50,
                    'position_size': 0.05,
                    'regime': 'pump_dump',
                    'reliability_score': min(90, 70 + pump_dump_detection['volume_ratio'] * 5),
                    'warnings': [],
                    'time': datetime.now().strftime('%H:%M:%S'),
                    'funding_rate': ticker.get('fundingRate'),
                    'poc': None,
                    'poc_distance': None,
                    'sentiment': get_market_sentiment(),
                    'big_orders': None,
                    'btc_trend': 'neutral',
                    'btc_strength': 0,
                    'btc_momentum': 'none',
                    'btc_volume_spike': False,
                    'btc_impact': 0,
                    'reliability_factors': {
                        'Сильные стороны': [f'Сильный {pump_dump_detection["type"]}', f'Объем x{pump_dump_detection["volume_ratio"]:.1f}'],
                        'Слабые стороны': [],
                        'Нейтральные факторы': []
                    },
                    'forced_signal': False
                })
                
                pd_signal['chart_path'] = save_chart(symbol, data_15m, pump_dump_signals=[pd_signal])
                return pd_signal, {}, None

        # Проверяем возможность торговли на коррекции
        retracement_signal = post_event_monitor.check_retracement(symbol, current_price)
        if retracement_signal:
            logger.info(f"Generated RETRACEMENT signal for {symbol}: {retracement_signal['action']}")
            
            # Создаем полноценный сигнал из данных коррекции
            ret_signal = {
                'symbol': symbol,
                'direction': retracement_signal['action'],
                'current_price': current_price,
                'entry_min': current_price * 0.995,
                'entry_max': current_price * 1.005,
                'take_profit': current_price * (1.03 if retracement_signal['action'] == 'BUY' else 0.97),
                'stop_loss': current_price * (0.98 if retracement_signal['action'] == 'BUY' else 1.02),
                'potential_profit': 3.0,
                'volatility': calculate_volatility(klines_15m_raw),
                'risk_reward': 2.5,
                'support': {'price': current_price * 0.98, 'strength': 2},
                'resistance': {'price': current_price * 1.02, 'strength': 2},
                'leverage': dynamic_params.current_params['leverage'],
                'volume': ticker.get('volume', 0),
                'trend_strength': 0,
                'atr': current_price * 0.01,
                'rsi': 50,
                'position_size': 0.03,  # Меньшая позиция для коррекции
                'regime': 'retracement',
                'reliability_score': 75,
                'warnings': [],
                'type': 'RETRACEMENT_TRADE',
                'reason': f"Коррекция {retracement_signal['level']} после события",
                'time': datetime.now().strftime('%H:%M:%S'),
                'funding_rate': ticker.get('fundingRate'),
                'poc': None,
                'poc_distance': None,
                'sentiment': get_market_sentiment(),
                'big_orders': None,
                'btc_trend': 'neutral',
                'btc_strength': 0,
                'btc_momentum': 'none',
                'btc_volume_spike': False,
                'btc_impact': 0,
                'reliability_factors': {
                    'Сильные стороны': [f'Коррекция {retracement_signal["level"]}'],
                    'Слабые стороны': [],
                    'Нейтральные факторы': []
                },
                'forced_signal': False
            }
            
            ret_signal['chart_path'] = save_chart(symbol, data_15m, pump_dump_signals=[ret_signal])
            return ret_signal, {}, None

        # Обычный анализ (существующая логика)
        btc_analysis = analyze_btc_market()
        if not btc_analysis:
            return None, None, 'BTC analysis error'
            
        market_context = {
            'volatility': btc_analysis.get('volatility', 1.0),
            'btc_trend': btc_analysis.get('trend', 'neutral'),
            'btc_strength': btc_analysis.get('strength', 0),
            'sentiment': btc_analysis.get('sentiment', 50),
            'total_volume': btc_analysis.get('total_volume', 0)
        }
        dynamic_params.update_params(market_context)
        current_params = dynamic_params.current_params
        
        if current_params['exclude_futures'] and any(char.isdigit() for char in symbol):
            return None, None, 'Futures contract excluded'
        
        if symbol in current_params['symbol_blacklist']:
            return None, None, 'In blacklist'
        
        if not check_signal_frequency(symbol):
            return None, None, 'Too many signals (limit)'
        
        current_price = ticker['lastPrice']
        if current_price <= 0:
            return None, None, 'Invalid price'
        
        regime = get_market_regime(multi_tf_data.get('15', {}))
        warnings = []
        
        btc_direction = None
        btc_impact = 0
        btc_trend = btc_analysis.get('trend', 'neutral')
        btc_momentum = btc_analysis.get('momentum', 'none')
        btc_strength = btc_analysis.get('strength', 0)

        if current_params['follow_btc_trend'] and abs(btc_strength) >= 2:
            btc_direction = 'BUY' if btc_trend == 'up' else 'SELL' if btc_trend == 'down' else None
            
            price_change_15m = btc_analysis['price_change'].get('15m', 0)
            price_change_1h = btc_analysis['price_change'].get('1h', 0)
            
            btc_impact = (abs(btc_strength) * 0.5 + 
                         (1 if btc_momentum == btc_trend else -0.5) + 
                         min(abs(price_change_15m)/2, 1.5) + 
                         min(abs(price_change_1h)/3, 1.0))

        candle_patterns = {}
        for tf in multi_tf_data:
            if multi_tf_data[tf].get('klines'):
                candle_patterns[tf] = detect_candle_patterns(multi_tf_data[tf]['klines'][-10:])
            else:
                candle_patterns[tf] = {}

        direction = determine_trade_direction(multi_tf_data, candle_patterns)
        
        if direction == 'NEUTRAL':
            if 'macd' in data_15m and isinstance(data_15m.get('macd'), np.ndarray) and data_15m['macd'].size > 0 and not np.isnan(data_15m['macd'][-1]):
                macd = data_15m['macd'][-1]
                direction = 'BUY' if macd > 0 else 'SELL'
                warnings.append("Направление определено принудительно (нейтральный режим)")
            else:
                return None, None, 'Insufficient data for forced direction determination'
        
        if symbol != 'BTCUSDT':
            if current_params['follow_btc_trend'] and btc_direction:
                if direction != btc_direction:
                    penalty = min(6, max(3, btc_impact * 1.5))
                    warnings.append(f"СЕРЬЕЗНЫЙ конфликт с BTC ({btc_direction}, сила: {btc_strength})")

        # Улучшенная проверка для LONG сигналов
        if direction == 'BUY':
            if data_15m['rsi'][-1] > current_params['max_rsi_for_long']:
                return None, None, 'RSI too high for long'
                
            if not is_volume_spike(data_15m['volumes'], multiplier=current_params['long_volume_multiplier']):
                return None, None, 'No volume confirmation for long'
                
            if (btc_analysis.get('trend') == 'down' and 
                btc_analysis.get('strength') >= 2 and 
                current_params['follow_btc_trend']):
                return None, None, 'Strong BTC downtrend conflict'
                
            bullish_patterns = ['bullish_engulfing', 'hammer', 'morning_star']
            if not any(candle_patterns['15'].get(p, 0) > 0 for p in bullish_patterns):
                return None, None, 'No bullish candle patterns confirmation'
                
            volatility_val = calculate_volatility(data_15m['klines'])
            if volatility_val < current_params['min_volatility'] * 0.7:
                return None, None, 'Low volatility for long'

        elif direction == 'SELL':
            if data_15m['rsi'][-1] < current_params['min_rsi_for_sell']:
                return None, None, 'Sell signal rejected due to low RSI'
            if btc_analysis.get('momentum') == 'up' and current_params['follow_btc_trend']:
                return None, None, 'Sell signal rejected due to BTC bullish momentum'
            if calculate_volatility(data_15m['klines']) > current_params['max_volatility_for_sell']:
                return None, None, 'Sell signal rejected due to high volatility'

        trade_params = calculate_trade_params(symbol, direction, multi_tf_data)
        if not trade_params:
            return None, None, 'Invalid trade parameters'
        
        if not math.isfinite(trade_params['potential_profit']):
            logger.warning(f"Calculated potential_profit is not finite for {symbol}: {trade_params['potential_profit']}")
            return None, None, 'Invalid potential profit (inf/NaN)'

        # Новая система оценки надежности
        reliability_score = 50
        
        bullish_patterns_for_score = ['bullish_engulfing', 'hammer', 'morning_star', 'bullish_harami', 'piercing']
        bearish_patterns_for_score = ['bearish_engulfing', 'hanging_man', 'evening_star', 'bearish_harami', 'dark_cloud']

        reliability_factors = {
            'btc_alignment': 0, 'key_levels': 0, 'volume_confirmation': 0, 'rsi_position': 0,
            'candle_patterns': 0, 'poc_alignment': 0, 'funding': 0, 'trend_strength': 0,
            'market_regime': 0, 'volatility': 0, 'big_orders': 0, 'price_action': 0,
            'macd_cross': 0, 'sentiment': 0
        }
        
        # 1. Совпадение с трендом BTC (макс. вес 8)
        if symbol != 'BTCUSDT':
            if btc_analysis['trend'] == direction.lower():
                reliability_factors['btc_alignment'] = 8 if direction == 'BUY' and btc_analysis['trend'] == 'up' else \
                                                      5 if direction == 'SELL' and btc_analysis['trend'] == 'down' else 0
            else:
                reliability_factors['btc_alignment'] = -8 if direction == 'BUY' and btc_analysis['trend'] == 'down' else \
                                                      -5 if direction == 'SELL' and btc_analysis['trend'] == 'up' else 0
        
        # 2. Ключевые уровни (макс. вес 5)
        if direction == 'BUY':
            if trade_params['support']['strength'] >= current_params['min_support_strength']:
                reliability_factors['key_levels'] = 5
            else:
                reliability_factors['key_levels'] = -3
        else:
            if trade_params['resistance']['strength'] >= current_params['min_level_strength']:
                reliability_factors['key_levels'] = 5
            else:
                reliability_factors['key_levels'] = -3
            
        # 3. Подтверждение объема (макс. вес 4)
        if is_volume_spike(data_15m['volumes'], multiplier=current_params['long_volume_multiplier'] if direction == 'BUY' else current_params['volume_spike_multiplier']):
            reliability_factors['volume_confirmation'] = 4
        else:
            reliability_factors['volume_confirmation'] = -2
            
        # 4. Положение RSI (макс. вес 3)
        rsi = data_15m['rsi'][-1]
        if direction == 'BUY':
            if current_params['min_rsi_for_long'] <= rsi <= current_params['max_rsi_for_long']:
                reliability_factors['rsi_position'] = 3
            else:
                reliability_factors['rsi_position'] = -3
        else:
            if current_params['rsi_limits'][0] <= rsi <= current_params['rsi_limits'][1]:
                reliability_factors['rsi_position'] = 3
            else:
                reliability_factors['rsi_position'] = -3
            
        # 5. Подтверждение свечными паттернами (макс. вес 3)
        if direction == 'BUY':
            if any(candle_patterns['15'].get(p, 0) > 0 for p in bullish_patterns_for_score):
                reliability_factors['candle_patterns'] = 3
            else:
                reliability_factors['candle_patterns'] = 0
        else:
            if any(candle_patterns['15'].get(p, 0) > 0 for p in bearish_patterns_for_score):
                reliability_factors['candle_patterns'] = 3
            else:
                reliability_factors['candle_patterns'] = 0

        # 6. Положение относительно POC (макс. вес 3)
        poc_distance = trade_params.get('poc_distance')
        if poc_distance is not None:
            if direction == 'BUY':
                if poc_distance < -current_params['poc_distance_threshold']:
                    reliability_factors['poc_alignment'] = 3
                elif poc_distance > current_params['poc_distance_threshold']:
                    reliability_factors['poc_alignment'] = -2
            else:
                if poc_distance > current_params['poc_distance_threshold']:
                    reliability_factors['poc_alignment'] = 3
                elif poc_distance < -current_params['poc_distance_threshold']:
                    reliability_factors['poc_alignment'] = -2

        # 7. Коэффициент финансирования (макс. вес 3)
        funding_rate = trade_params.get('funding_rate')
        if funding_rate is not None:
            if direction == 'BUY':
                if funding_rate < -0.0003:
                    reliability_factors['funding'] = -3
                elif funding_rate > 0.0001:
                    reliability_factors['funding'] = 2
            else:
                if funding_rate > 0.0003:
                    reliability_factors['funding'] = -3
                elif funding_rate < -0.0001:
                    reliability_factors['funding'] = 2

        # 8. Сила тренда (макс. вес 3)
        trend_strength_val = get_trend_strength(multi_tf_data)
        reliability_factors['trend_strength'] = min(3, int(abs(trend_strength_val) * 2))
        
        # 9. Соответствие рыночному режиму (макс. вес 3)
        if regime == 'trend_up' and direction == 'BUY':
            reliability_factors['market_regime'] = 3
        elif regime == 'trend_down' and direction == 'SELL':
            reliability_factors['market_regime'] = 3
        elif regime == 'consolidation':
            reliability_factors['market_regime'] = 1
        else:
            reliability_factors['market_regime'] = -2
            
        # 10. Волатильность (макс. вес 2)
        volatility = trade_params['volatility']
        if 0.5 <= volatility <= 3.0:
            reliability_factors['volatility'] = 2
        elif volatility > 5.0:
            reliability_factors['volatility'] = -1
            
        # 11. Крупные ордера (макс. вес 2)
        big_orders = bybit.detect_big_orders(symbol, current_params['big_order_multiplier'])
        if big_orders == direction:
            reliability_factors['big_orders'] = 2
        elif big_orders is not None:
            reliability_factors['big_orders'] = -1
            
        # 12. Подтверждение Price Action (макс. вес 2)
        if check_confirmation_candles(data_15m, direction):
            reliability_factors['price_action'] = 2
            
        # 13. Пересечение MACD (макс. вес 1)
        macd = data_15m['macd'][-1]
        macd_signal = data_15m['macdsignal'][-1]
        if (direction == 'BUY' and macd > macd_signal) or (direction == 'SELL' and macd < macd_signal):
            reliability_factors['macd_cross'] = 1
            
        # 14. Рыночное настроение (макс. вес 1)
        sentiment_val = get_market_sentiment()
        if '↑' in sentiment_val and direction == 'BUY':
            reliability_factors['sentiment'] = 1
        elif '↓' in sentiment_val and direction == 'SELL':
            reliability_factors['sentiment'] = 1
        elif ('↑' in sentiment_val and direction == 'SELL') or ('↓' in sentiment_val and direction == 'BUY'):
            reliability_factors['sentiment'] = -1
            
        # Расчет итогового score (0-100)
        max_positive_sum = sum([8, 5, 4, 3, 3, 3, 2, 3, 3, 2, 2, 2, 1, 1])
        max_negative_sum = sum([8, 3, 2, 3, 0, 2, 3, 2, 2, 1, 1, 1, 0, 1])
        
        current_score_sum = sum(reliability_factors.values())
        
        normalized_score = (current_score_sum + max_negative_sum) / (max_positive_sum + max_negative_sum)
        reliability_score = max(0, min(100, int(normalized_score * 100)))
        
        # Группировка факторов для отчета
        factors_groups = {
            'Сильные стороны': [],
            'Слабые стороны': [],
            'Нейтральные факторы': []
        }
        
        for factor, value in reliability_factors.items():
            if value > 0:
                factors_groups['Сильные стороны'].append(f"{escape_markdown(factor)}: +{value}")
            elif value < 0:
                factors_groups['Слабые стороны'].append(f"{escape_markdown(factor)}: {value}")
            else:
                factors_groups['Нейтральные факторы'].append(f"{escape_markdown(factor)}: 0")

        # Финальные проверки
        if direction == 'BUY':
            if trade_params['support']['strength'] < current_params['min_support_strength']:
                return None, None, 'Weak support level for long'
        elif direction == 'SELL':
            if trade_params['resistance']['strength'] < current_params['min_level_strength']:
                return None, None, 'Weak resistance level for short'

        if trade_params['potential_profit'] < current_params['min_profit'] * 1.2:
            warnings.append(f"Низкий потенциал прибыли ({trade_params['potential_profit']}%)")
        
        if trade_params['risk_reward'] < current_params['base_risk_reward'] * 0.9:
            warnings.append(f"Низкое соотношение риск/прибыль ({trade_params['risk_reward']:.1f})")
        
        if trade_params['volatility'] < current_params['min_volatility']:
            warnings.append(f"Низкая волатильность ({trade_params['volatility']:.1f}%)")
        elif trade_params['volatility'] > 5:
            warnings.append(f"Высокая волатильность ({trade_params['volatility']:.1f}%)")
        
        volume_data = bybit.get_volume_profile_with_poc(symbol)

        signal = {
            'symbol': symbol,
            'direction': direction,
            'current_price': trade_params['current_price'],
            'entry_min': trade_params['entry_min'],
            'entry_max': trade_params['entry_max'],
            'take_profit': trade_params['take_profit'],
            'stop_loss': trade_params['stop_loss'],
            'potential_profit': round(trade_params['potential_profit'], 2),
            'volatility': trade_params['volatility'],
            'risk_reward': trade_params['risk_reward'],
            'support': trade_params['support'],
            'resistance': trade_params['resistance'],
            'leverage': trade_params['leverage'],
            'funding_rate': ticker.get('fundingRate'),
            'volume': ticker.get('volume'),
            'trend_strength': trade_params['trend_strength'],
            'atr': trade_params['atr'],
            'rsi': trade_params['rsi'],
            'context': get_market_context(),
            'time': datetime.now().strftime('%H:%M:%S'),
            'volume_profile': volume_data['levels'] if volume_data else {},
            'poc': volume_data['poc'] if volume_data else None,
            'poc_distance': volume_data['current_poc_distance'] if volume_data else None,
            'sentiment': sentiment_val,
            'chart_path': None,
            'big_orders': big_orders,
            'warnings': warnings,
            'btc_trend': btc_analysis.get('trend', 'neutral'),
            'btc_strength': btc_analysis.get('strength', 0),
            'btc_momentum': btc_analysis.get('momentum', 'none'),
            'btc_volume_spike': btc_analysis.get('volume_spike', False),
            'btc_impact': btc_impact, 
            'reliability_score': reliability_score,
            'reliability_factors': factors_groups,
            'position_size': trade_params['position_size'],
            'regime': regime,
            'forced_signal': "Направление определено принудительно (нейтральный режим)" in warnings,
            'type': 'CONVENTIONAL_TRADE'
        }
        
        # Проверка качества сигнала перед сохранением графика
        if not is_high_quality_signal(signal):
            return None, None, 'Signal does not meet high quality standards'

        # Сохранение графика (только для качественных сигналов)
        if '15' in multi_tf_data:
            signal['chart_path'] = save_chart(
                symbol, 
                multi_tf_data['15'], 
                support_levels=[signal['support']['price']] if signal['support']['price'] > 0 else None,
                resistance_levels=[signal['resistance']['price']] if signal['resistance']['price'] < float('inf') else None,
                volume_profile_levels=signal['volume_profile'],
                pump_dump_signals=[]
            )

        return signal, candle_patterns, None
    except Exception as e:
        logger.error(f"Error in analyze_coin_with_data for {symbol}: {str(e)}")
        return None, None, f'Analysis error: {str(e)}'

def analyze_coin(symbol, manual_request=False):
    try:
        if not manual_request and symbol in problematic_pairs:
            logger.info(f"Skipping {symbol} as it's in the problematic_pairs list.")
            return None, None, 'Problematic pair (previously caused error)'

        symbols_info = bybit.get_symbols()
        if not symbols_info:
            logger.error("Failed to get symbols info from Bybit API.")
            if not manual_request: 
                problematic_pairs.add(symbol)
            return None, None, 'No symbols info'
        
        symbol_info = next((s for s in symbols_info if s.get('symbol') == symbol), None)
        if not symbol_info or symbol_info.get('status') != 'Trading':
            logger.warning(f"Symbol {symbol} not found or not trading.")
            if not manual_request: 
                problematic_pairs.add(symbol)
            return None, None, 'Not trading'
        
        multi_tf_data = analyze_multitimeframe(symbol)
        if not multi_tf_data:
            if not manual_request: 
                problematic_pairs.add(symbol)
            return None, None, 'No timeframe data'
            
        ticker = bybit.get_ticker_price(symbol)
        if not ticker:
            if not manual_request: 
                problematic_pairs.add(symbol)
            return None, None, 'No ticker data'
            
        return analyze_coin_with_data(symbol, multi_tf_data, ticker, manual_request)
        
    except Exception as e:
        logger.error(f"Error analyzing {symbol}: {str(e)}")
        if not manual_request: 
            problematic_pairs.add(symbol)
        return None, None, f'Analysis error: {str(e)}'

def _format_pump_dump_signal(signal):
    """Форматирует сигнал памп/дамп для Telegram"""
    emoji = {
        'PUMP_DUMP_TRADE': '🚨',
        'RETRACEMENT_TRADE': '🟢',
    }.get(signal['type'], '📊')
    
    lines = [
        f"{emoji} \\*{escape_markdown(signal['symbol'])} {escape_markdown(signal['type'].replace('_', ' '))}\\* {emoji}",
        f"▪ \\*Направление:\\* {escape_markdown(signal['direction'])}",
        f"▪ \\*Цена входа:\\* `{format_price(signal['entry_price'])}`",
        f"▪ \\*TP:\\* `{format_price(signal['take_profit'])}`",
        f"▪ \\*SL:\\* `{format_price(signal['stop_loss'])}`",
        f"▪ \\*Размер позиции:\\* `{signal['position_size']*100:.0f}%`",
        "",
        f"\\*Причина:\\* {escape_markdown(signal['reason'])}",
        f"\\*Уверенность:\\* `{signal.get('confidence', signal.get('reliability_score', 80))}%`"
    ]
    
    return "\n".join(lines)

def format_signal(signal, candle_patterns, bot_instance):
    current_params = dynamic_params.current_params
    
    # Проверяем, является ли сигнал памп/дамп сигналом
    if signal.get('type') in ['PUMP_DUMP_TRADE', 'RETRACEMENT_TRADE']:
        return _format_pump_dump_signal(signal)
    
    # Handle MANUAL_TRADE type
    if signal.get('type') == 'MANUAL_TRADE':
        direction_emoji = '🟡'
        reliability_emoji = '⭐'
        signal_text_prefix = "⚙️ РУЧНОЙ ЗАПРОС (проверки отключены)\n"
        
        message = (
            f"{signal_text_prefix}"
            f"{direction_emoji} \\*{escape_markdown(signal['symbol'])} {escape_markdown('ПОКУПКА' if signal['direction'] == 'BUY' else 'ПРОДАЖА')} СИГНАЛ\\* {direction_emoji}\n"
            f"📊 \\*Рыночный режим:\\* {escape_markdown(signal['regime'].capitalize())}\n"
            f"══════════════════════\n"
            f"🔝 \\*Надежность сигнала:\\* {reliability_emoji} {signal['reliability_score']}/100\n"
            f"⚠️ \\*Предупреждения:\\*\n- {escape_markdown(signal['warnings'][0])}\n"
            f"══════════════════════\n"
            f"▪️ \\*Текущая цена:\\* `{format_price(signal['current_price'])}`\n"
            f"▪️ \\*Диапазон входа:\\* `{format_price(signal['entry_min'])} - {format_price(signal['entry_max'])}`\n"
            f"▪️ \\*Тейк-профит:\\* `{format_price(signal['take_profit'])}` (🟢 {signal['potential_profit']}%)"
        )
        if signal['stop_loss'] is not None and math.isfinite(signal['stop_loss']):
            message += f"\n▪️ \\*Стоп-лосс:\\* `{format_price(signal['stop_loss'])}`"
        else:
            message += f"\n▪️ \\*Стоп-лосс:\\* `N/A`"

        message += (
            f"\n▪️ \\*Риск-реворд:\\* `1:{signal['risk_reward']:.1f}`\n"
            f"══════════════════════\n"
            f"📈 \\*Тех\\. показатели (базовые):\\*\n"
            f"- RSI: `{signal['rsi']:.1f}`\n"
            f"- ATR: `{format_price(signal['atr'])}`\n"
            f"- Объем (24ч): `{signal['volume']:,.0f}`\n"
            f"══════════════════════\n"
            f"🔗 \\*Торговая пара:\\* [Bybit {escape_markdown(signal['symbol'])}](https://www.bybit.com/trade/usdt/{signal['symbol']})\n"
            f"🕒 \\*Время сигнала:\\* `{signal['time']}`"
        )
        
        if signal.get('chart_path'):
            try:
                caption_text = message
                if len(caption_text) > 1024:
                    caption_text = caption_text[:1000] + "..."
                
                for chat_id in TELEGRAM_CHAT_IDS:
                    with open(signal['chart_path'], 'rb') as chart:
                        bot_instance.send_photo(
                            chat_id,
                            chart,
                            caption=caption_text,
                            parse_mode='Markdown'
                        )
                    if len(message) > 1024:
                        send_telegram_message(bot_instance, chat_id, "Продолжение сигнала:\n" + message[1000:])
                return ""
            except Exception as e:
                logger.error(f"Failed to send chart for {signal['symbol']}: {e}")
                return message
        return message

    # Оригинальная логика форматирования для обычных сигналов
    if "ГАРАНТИРОВАННЫЙ СИГНАЛ - ниже стандартов надежности" in signal.get('warnings', []):
        direction_emoji = '🟡'
        reliability_emoji = '⚠️'
    else:
        if signal['reliability_score'] >= 80:
            reliability_emoji = '🟢'
        elif signal['reliability_score'] >= 60:
            reliability_emoji = '🟡'
        elif signal['reliability_score'] >= 40:
            reliability_emoji = '🟠'
        else:
            reliability_emoji = '🔴'
        direction_emoji = '🟢' if signal['direction'] == 'BUY' else '🔴'
    
    signal_text_prefix = ""
    if signal.get('forced_signal'):
        signal_text_prefix = "🟡 ГАРАНТИРОВАННЫЙ СИГНАЛ (автоопределение)\n"
    else:
        signal_text_prefix = "🔍 ОБЫЧНЫЙ СИГНАЛ\n"

    profit_color = '🟢' if signal['potential_profit'] > 1.5 else '🟡'
    trade_pair = escape_markdown(signal['symbol'])
    bybit_link = f"https://www.bybit.com/trade/usdt/{signal['symbol']}"

    # Упрощенные кластерные объемы (2 сверху, 2 снизу)
    vol_levels = ""
    if signal.get('volume_profile'):
        current_price = signal['current_price']
        above = sorted([p for p in signal['volume_profile'].items() if p[0] > current_price], key=lambda x: x[1], reverse=True)[:2]
        below = sorted([p for p in signal['volume_profile'].items() if p[0] < current_price], key=lambda x: x[1], reverse=True)[:2]
        
        if above:
            vol_levels += "🔝 Над ценой:\n" + "\n".join(
                f"▪ {format_price(p)}: {int(v/1000)}k" for p, v in above
            )
        if below:
            if above: 
                vol_levels += "\n\n"
            vol_levels += "🔻 Под ценой:\n" + "\n".join(
                f"▪ {format_price(p)}: {int(v/1000)}k" for p, v in below
            )
        if not above and not below:
            vol_levels = "Нет данных"
    else:
        vol_levels = "Нет данных"
    
    big_orders_info = (
        f"\n📊 Крупные ордера: {escape_markdown(signal['big_orders'] or 'нет данных')}"
        if 'big_orders' in signal else ""
    )
    
    warnings_section = ""
    if signal.get('warnings'):
        translated_warnings = []
        for w in signal['warnings']:
            translated_warnings.append(f"- {escape_markdown(w)}")
        
        warnings_section = (
            f"\n⚠️ \\*Предупреждения:\\*\n" +
            "\n".join(translated_warnings) +
            "\n══════════════════════\n"
        )
    
    btc_section = (
        f"₿ \\*Анализ Bitcoin:\\*\n"
        f"- Тренд: {escape_markdown('ВОСХОДЯЩИЙ' if signal.get('btc_trend') == 'up' else 'НИСХОДЯЩИЙ' if signal.get('btc_trend') == 'down' else 'НЕЙТРАЛЬНЫЙ')}\n"
        f"- Сила: {escape_markdown(str(signal.get('btc_strength', 'N/A')))}\n"
        f"- Импульс: {escape_markdown('ВВЕРХ' if signal.get('btc_momentum') == 'up' else 'ВНИЗ' if signal.get('btc_momentum') == 'down' else 'НЕТ')}\n"
        f"- Спайк объема: {'Да' if signal.get('btc_volume_spike', False) else 'Нет'}\n"
        f"- Влияние на рынок: {signal.get('btc_impact', 0):.2f}%\n"
        f"══════════════════════\n"
    )
    
    message = (
        f"{signal_text_prefix}"
        f"{direction_emoji} \\*{escape_markdown(signal['symbol'])} {escape_markdown('ПОКУПКА' if signal['direction'] == 'BUY' else 'ПРОДАЖА')} СИГНАЛ\\* {direction_emoji}\n"
        f"📊 \\*Рыночный режим:\\* {'Тренд 📈' if signal['regime'] != 'consolidation' else 'Консолидация ➖'}\n"
        f"▫️ \\*Тип сделки:\\* {'Трендовая' if signal['regime'] != 'consolidation' else 'Канальная'}\n"
        f"══════════════════════\n"
        f"🔝 \\*Надежность сигнала:\\* {reliability_emoji} {signal['reliability_score']}/100\n"
        f"{warnings_section}"
        f"{btc_section}"
        f"▪️ \\*Текущая цена:\\* `{format_price(signal['current_price'])}`\n"
        f"▪️ \\*Диапазон входа:\\* `{format_price(signal['entry_min'])} - {format_price(signal['entry_max'])}`\n"
        f"▪️ \\*Тейк-профит:\\* `{format_price(signal['take_profit'])}` ({profit_color} {signal['potential_profit']}%)"
    )
    
    if signal['stop_loss'] is not None and math.isfinite(signal['stop_loss']):
        message += f"\n▪️ \\*Стоп-лосс:\\* `{format_price(signal['stop_loss'])}`"
    else:
        message += f"\n▪️ \\*Стоп-лосс:\\* `N/A`"

    message += (
        f"\n▪️ \\*Риск-реворд:\\* `1:{signal['risk_reward']:.1f}`\n"
        f"══════════════════════\n"
        f"📊 Кластерные объемы:\n{vol_levels}"
    )
    
    if signal.get('poc') is not None and math.isfinite(signal['poc']):
        message += f"\n▪️ POC: `{format_price(signal['poc'])}` (отклонение: `{signal['poc_distance']:.2f}%`)"
    
    message += (
        f"{big_orders_info}\n"
        f"🌐 Настроение рынка: {escape_markdown(signal.get('sentiment', 'N/A'))}\n"
        f"══════════════════════\n"
        f"📈 \\*Тех\\. показатели:\\*\n"
        f"- RSI({current_params['rsi_period']}): `{signal['rsi']:.1f}` → {escape_markdown('перекуплен' if signal['rsi'] > 70 else 'перепродан' if signal['rsi'] < 30 else 'нейтральный')}\n"
        f"- ATR (Волатильность): `{format_price(signal['atr'])}`\n"
        f"- Объем (24ч): `{signal['volume']:,.0f}`\n"
        f"- Поддержка: `{format_price(signal['support']['price'])}` (сила: {signal['support']['strength']})\n"
        f"- Сопротивление: `{format_price(signal['resistance']['price'])}` (сила: {signal['resistance']['strength']})\n"
        f"══════════════════════\n"
        f"🌐 \\*Рыночный контекст:\\* `{escape_markdown(signal['context'])}`\n"
        f"🔗 \\*Торговая пара:\\* [Bybit {trade_pair}]({bybit_link})\n"
        f"🕒 \\*Время сигнала:\\* `{signal['time']}`"
    )

    # Форматирование факторов надежности
    factors_text = "\n══════════════════════\n📊 \\*Факторы надежности:\\*\n"
    factors_text += f"🔹 Общий показатель: {signal['reliability_score']}/100\n\n"
    
    # Mapping for reliability factors to Russian
    factor_name_map = {
        'btc_alignment': 'Совпадение с трендом BTC',
        'key_levels': 'Ключевые уровни',
        'volume_confirmation': 'Подтверждение объема',
        'rsi_position': 'Позиция RSI',
        'candle_patterns': 'Свечные паттерны',
        'poc_alignment': 'Положение относительно POC',
        'funding': 'Коэф. финансирования',
        'trend_strength': 'Сила тренда',
        'market_regime': 'Рыночный режим',
        'volatility': 'Волатильность',
        'big_orders': 'Крупные ордера',
        'price_action': 'Подтверждение Price Action',
        'macd_cross': 'Пересечение MACD',
        'sentiment': 'Рыночное настроение'
    }

    if signal['reliability_factors']['Сильные стороны']:
        factors_text += "✅ \\*Сильные стороны:\\*\n" + "\n".join(
            f"▫️ {factor_name_map.get(f.split(':')[0].strip(), f.split(':')[0].strip())}: {f.split(':')[1].strip()}" 
            for f in signal['reliability_factors']['Сильные стороны']
        ) + "\n\n"
        
    if signal['reliability_factors']['Слабые стороны']:
        factors_text += "⚠️ \\*Слабые стороны:\\*\n" + "\n".join(
            f"▫️ {factor_name_map.get(f.split(':')[0].strip(), f.split(':')[0].strip())}: {f.split(':')[1].strip()}"
            for f in signal['reliability_factors']['Слабые стороны']
        ) + "\n\n"
        
    if signal['reliability_factors']['Нейтральные факторы']:
        factors_text += "➖ \\*Нейтральные факторы:\\*\n" + "\n".join(
            f"▫️ {factor_name_map.get(f.split(':')[0].strip(), f.split(':')[0].strip())}: {f.split(':')[1].strip()}"
            for f in signal['reliability_factors']['Нейтральные факторы']
        )
    
    message = f"{message}{factors_text}"
    
    if signal.get('chart_path'):
        try:
            caption_text = message
            if len(caption_text) > 1024:
                caption_text = caption_text[:1000] + "..."
            
            for chat_id in TELEGRAM_CHAT_IDS:
                with open(signal['chart_path'], 'rb') as chart:
                    bot_instance.send_photo(
                        chat_id,
                        chart,
                        caption=caption_text,
                        parse_mode='Markdown'
                    )
                if len(message) > 1024:
                    send_telegram_message(bot_instance, chat_id, "Продолжение сигнала:\n" + message[1000:])
            return ""
        except Exception as e:
            logger.error(f"Failed to send chart for {signal['symbol']}: {e}")
            return message
    
    return message

def format_rejected_pairs(rejected_pairs_info):
    if not rejected_pairs_info:
        return ["ℹ️ Нет отклоненных пар в последнем сканировании"]
    
    reasons = {}
    for pair, reason in rejected_pairs_info.items():
        if reason not in reasons:
            reasons[reason] = []
        reasons[reason].append(pair)
    
    sorted_reasons = sorted(reasons.items(), key=lambda x: len(x[1]), reverse=True)
    
    message_lines = ["❌ Отклоненные пары (топ причин):"]
    
    for reason, pairs in sorted_reasons:
        line = f"🔹 {escape_markdown(reason)} ({len(pairs)}): {', '.join(escape_markdown(p) for p in pairs[:5])}"
        if len(pairs) > 5:
            line += f" + еще {len(pairs)-5}"
        message_lines.append(line)
    
    return ["\n".join(message_lines)]

def log_rejected_pairs(rejected_pairs_info):
    if rejected_pairs_info:
        with open('rejected_pairs.log', 'a') as f:
            f.write(f"\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            for pair, reason in rejected_pairs_info.items():
                f.write(f"{pair}: {reason}\n")

def track_position_outcome(position, outcome):
    try:
        symbol = position['symbol']
        logger.info(f"Position {symbol} closed with outcome: {outcome}")
        return True
    except Exception as e:
        logger.error(f"Error tracking position outcome for {position.get('symbol', 'N/A')}: {str(e)}")
        return False

def check_active_positions(bot):
    global active_positions, symbol_multi_tf_data_cache

    bybit_positions_raw = bybit._make_request('GET', '/v5/position/list', {'category': 'linear'}, signed=True)
    bybit_open_positions = {}
    if bybit_positions_raw and bybit_positions_raw.get('list'):
        for p in bybit_positions_raw['list']:
            try:
                if float(p['size']) > 0:
                    bybit_open_positions[p['symbol']] = {
                        'symbol': p['symbol'],
                        'side': p['side'],
                        'size': float(p['size']),
                        'entryPrice': float(p['avgPrice']),
                        'liqPrice': float(p['liqPrice']),
                        'takeProfit': float(p['takeProfit']) if p['takeProfit'] else None,
                        'stopLoss': float(p['stopLoss']) if p['stopLoss'] else None,
                        'unrealisedPnl': float(p['unrealisedPnl']),
                        'leverage': float(p['leverage']),
                        'markPrice': float(p['markPrice'])
                    }
            except (ValueError, TypeError, KeyError) as e:
                logger.warning(f"Skipping invalid position data from Bybit: {p} - {e}")
                continue

    current_monitored_symbols = set(active_positions.keys())
    bybit_symbols = set(bybit_open_positions.keys())

    # Process closed positions
    for symbol in current_monitored_symbols - bybit_symbols:
        closed_position = active_positions.pop(symbol)
        
        pnl_at_close = closed_position.get('unrealisedPnl', 0) 
        outcome = 'win' if pnl_at_close > 0 else 'loss'
        
        track_position_outcome(closed_position, outcome)

        position_history[symbol] = closed_position
        position_history[symbol]['exit_time'] = datetime.now()
        position_history[symbol]['exit_reason'] = 'auto_close'
        position_history[symbol]['exit_price'] = closed_position.get('markPrice', closed_position['entry_price']) 
        position_history[symbol]['pnl_at_close'] = pnl_at_close 
        
        message = f"ℹ️ Позиция {escape_markdown(symbol)} закрыта (автоматически). Исход: {escape_markdown(outcome.upper())}"
        for chat_id in TELEGRAM_CHAT_IDS:
            send_telegram_message(bot, chat_id, message)
        
        if symbol in symbol_multi_tf_data_cache:
            del symbol_multi_tf_data_cache[symbol]

    # Process new and existing positions
    for symbol, data in bybit_open_positions.items():
        if symbol not in active_positions:
            active_positions[symbol] = {
                'symbol': data['symbol'],
                'direction': data['side'],
                'entry_price': data['entryPrice'],
                'size': data['size'],
                'take_profit': data['takeProfit'],
                'stop_loss': data['stopLoss'],
                'entry_time': datetime.now(),
                'pnl_history': [],
                'add_position_count': 0,
                'unrealisedPnl': data['unrealisedPnl'], 
                'markPrice': data['markPrice'] 
            }
            message = f"✅ Обнаружена новая позиция: {escape_markdown(symbol)} {escape_markdown(data['side'])} по цене {format_price(data['entryPrice'])}"
            for chat_id in TELEGRAM_CHAT_IDS:
                send_telegram_message(bot, chat_id, message)
        else:
            active_positions[symbol]['take_profit'] = data['takeProfit']
            active_positions[symbol]['stop_loss'] = data['stopLoss']
            active_positions[symbol]['size'] = data['size']
            active_positions[symbol]['unrealisedPnl'] = data['unrealisedPnl']
            active_positions[symbol]['markPrice'] = data['markPrice']

        pnl_pct = 0
        if data['entryPrice'] != 0:
            if data['side'] == 'Buy':
                pnl_pct = (data['markPrice'] - data['entryPrice']) / data['entryPrice'] * 100 * data['leverage']
            else:
                pnl_pct = (data['entryPrice'] - data['markPrice']) / data['entryPrice'] * 100 * data['leverage']
        active_positions[symbol]['pnl_history'].append({'time': datetime.now(), 'pnl_pct': pnl_pct})

def monitor_positions_and_report(bot):
    global last_position_report_time
    while True:
        try:
            if active_scanning:
                check_active_positions(bot)
                
                current_time = time.time()
                if (current_time - last_position_report_time >= 3600):
                    last_position_report_time = current_time
                    report_active_positions(bot)
            time.sleep(60)
        except Exception as e:
            logger.error(f"Error in position monitoring: {str(e)}")
            time.sleep(60)

def report_active_positions(bot):
    current_params = dynamic_params.current_params
    if not active_positions:
        for chat_id in TELEGRAM_CHAT_IDS:
            send_telegram_message(bot, chat_id, "ℹ️ Нет активных позиций для отчета.")
        return

    balance = bybit.get_balance()
    balance_msg = ""
    if balance:
        balance_msg = (
            f"💰 \\*Баланс:\\*\n"
            f"▫️ Общий: `{balance['total']:.2f} USDT`\n"
            f"▫️ Доступно: `{balance['available']:.2f} USDT`\n"
            f"▫️ Использовано: `{balance['used']:.2f} USDT`\n"
            f"══════════════════════\n"
        )
    
    message_text = balance_msg + "📊 \\*ЕЖЕЧАСНЫЙ ОТЧЕТ ПО ПОЗИЦИЯМ:\\*\n"
    
    for symbol, pos_data in active_positions.items():
        current_position_data = bybit.get_position(symbol)
        if not current_position_data or current_position_data['size'] == 0:
            if symbol in active_positions:
                closed_pos = active_positions.pop(symbol)
                position_history[symbol] = closed_pos
                position_history[symbol]['exit_time'] = datetime.now()
                position_history[symbol]['exit_reason'] = 'closed_during_report'
                position_history[symbol]['exit_price'] = closed_pos.get('markPrice', closed_pos['entry_price'])
                position_history[symbol]['pnl_at_close'] = closed_pos.get('unrealisedPnl', 0)
                
                outcome = 'win' if position_history[symbol]['pnl_at_close'] > 0 else 'loss'
                track_position_outcome(closed_pos, outcome)

                logger.info(f"Position {symbol} was closed, removed from active monitoring.")
            continue

        pos_data['take_profit'] = current_position_data['takeProfit']
        pos_data['stop_loss'] = current_position_data['stopLoss']
        pos_data['size'] = current_position_data['size']
        pos_data['unrealisedPnl'] = current_position_data['unrealisedPnl']
        pos_data['markPrice'] = current_position_data['markPrice']
        
        current_price = pos_data['markPrice']
        entry_price = pos_data['entry_price']
        direction = pos_data['direction']
        leverage = current_position_data['leverage']
        
        pnl_pct = 0
        if entry_price != 0:
            if direction == 'Buy':
                pnl_pct = (current_price - entry_price) / entry_price * 100 * leverage
            else:
                pnl_pct = (entry_price - current_price) / entry_price * 100 * leverage
        
        pnl_emoji = '🟢' if pnl_pct >= 0 else '🔴'
        
        message_text += (
            f"▫️ \\*{escape_markdown(symbol)} {escape_markdown(direction)}\\*\n"
            f"- Вход: `{format_price(entry_price)}`\n"
            f"- Текущая: `{format_price(current_price)}`\n"
            f"- Размер: `{pos_data['size']:.4f}`\n"
            f"- PnL: {pnl_emoji} `{pos_data['unrealisedPnl']:.2f} USDT ({pnl_pct:.2f}%)`\n"
            f"- TP: `{format_price(pos_data['take_profit'])}`\n"
            f"- SL: `{format_price(pos_data['stop_loss'])}`\n"
            f"- Время в сделке: `{(datetime.now() - pos_data['entry_time']).total_seconds() / 3600:.1f} ч`\n"
        )
        
        recommendations = []
        
        multi_tf_data = analyze_multitimeframe(symbol)
        if multi_tf_data and '15' in multi_tf_data:
            data_15m = multi_tf_data['15']
            atr = data_15m['atr'][-1] if 'atr' in data_15m and isinstance(data_15m.get('atr'), np.ndarray) and data_15m['atr'].size > 0 and not np.isnan(data_15m['atr'][-1]) else 0
            
            if pnl_pct >= current_params['breakeven_profit_pct'] and pos_data['stop_loss'] != entry_price:
                if (direction == 'Buy' and pos_data['stop_loss'] < entry_price) or \
                   (direction == 'Sell' and pos_data['stop_loss'] > entry_price):
                    recommendations.append(f"Перевести SL в безубыток (`{format_price(entry_price)}`)")
            
            if pnl_pct <= current_params['add_position_loss_pct'] and pos_data['add_position_count'] < current_params['add_position_max_times']:
                trend_strength = get_trend_strength(multi_tf_data)
                if (direction == 'Buy' and trend_strength > -0.5) or (direction == 'Sell' and trend_strength < 0.5):
                    recommendations.append(f"Рассмотреть докупку (усреднение)\\. Текущий PnL: {pnl_pct:.2f}%\\. Докупок: {pos_data['add_position_count']}/{current_params['add_position_max_times']}")
                    pos_data['add_position_count'] += 1
            
            if pnl_pct >= current_params['partial_close_profit_pct']:
                recommendations.append(f"Рассмотреть частичное закрытие позиции ({current_params['partial_close_profit_pct']}% прибыли)")
            
            if atr > 0:
                sl_distance_from_current = abs(current_price - pos_data['stop_loss']) if pos_data['stop_loss'] is not None and math.isfinite(pos_data['stop_loss']) else float('inf')
                
                if (direction == 'Buy' and pos_data['stop_loss'] is not None and pos_data['stop_loss'] >= current_price) or \
                   (direction == 'Sell' and pos_data['stop_loss'] is not None and pos_data['stop_loss'] <= current_price):
                    recommendations.append(f"SL расположен некорректно (на неправильной стороне)\\. Рекомендуется переставить\\.")
                elif sl_distance_from_current < atr * current_params['tp_sl_reposition_threshold_pct']:
                    recommendations.append(f"SL слишком близко к текущей цене\\. Рекомендуется переставить дальше (на {atr * 1.5:.4f} от текущей)\\.")
                
                tp_distance_from_current = abs(current_price - pos_data['take_profit']) if pos_data['take_profit'] is not None and math.isfinite(pos_data['take_profit']) else float('inf')
                
                if (direction == 'Buy' and pos_data['take_profit'] is not None and current_price >= pos_data['take_profit']) or \
                   (direction == 'Sell' and pos_data['take_profit'] is not None and current_price <= pos_data['take_profit']):
                    recommendations.append(f"TP уже достигнут\\. Рассмотреть закрытие\\.")
                elif tp_distance_from_current < atr * current_params['tp_sl_reposition_threshold_pct'] * 2:
                    recommendations.append(f"TP слишком близко к текущей цене\\. Рекомендуется переставить дальше (на {atr * 3:.4f} от текущей)\\.")
            
            if pnl_pct <= current_params['full_close_unprofitable_pct']:
                trend_strength = get_trend_strength(multi_tf_data)
                if (direction == 'Buy' and trend_strength < -0.7) or (direction == 'Sell' and trend_strength > 0.7):
                    recommendations.append(f"⚠️ \\*Срочно закрыть позицию\\!\\* Сильный убыток ({pnl_pct:.2f}%\\) и тренд против\\.")
            
            if direction == 'Buy' and pos_data['take_profit'] is not None and current_price >= pos_data['take_profit'] * 0.95:
                if pnl_pct < current_params['min_profit'] * 0.5:
                    recommendations.append("Рассмотреть закрытие: TP близко, но прибыль мала\\. Потенциал исчерпан\\.")
            elif direction == 'Sell' and pos_data['take_profit'] is not None and current_price <= pos_data['take_profit'] * 1.05:
                if pnl_pct < current_params['min_profit'] * 0.5:
                    recommendations.append("Рассмотреть закрытие: TP близко, но прибыль мала\\. Потенциал исчерпан\\.")

        if recommendations:
            message_text += "💡 \\*Рекомендации:\\*\n" + "\n".join([f"- {escape_markdown(r)}" for r in recommendations]) + "\n"
        else:
            message_text += "👍 \\*Рекомендаций нет\\. Позиция в порядке\\.\\*\n"
        
        message_text += "══════════════════════\n"
    
    for chat_id in TELEGRAM_CHAT_IDS:
        send_telegram_message(bot, chat_id, message_text)

def monitor_btc(bot):
    last_alert = 0
    alert_cooldown = 1800
    
    while True:
        try:
            if not active_scanning:
                time.sleep(60)
                continue
                
            btc_analysis = analyze_btc_market()
            if not btc_analysis:
                time.sleep(60)
                continue
                
            current_time = time.time()
            price_change_1h = btc_analysis['price_change'].get('1h', 0)
            
            if abs(price_change_1h) > dynamic_params.current_params['btc_impact_threshold'] and (current_time - last_alert) > alert_cooldown:
                direction = 'UP' if price_change_1h > 0 else 'DOWN'
                message = (
                    f"🚨 \\*BTC Significant Move\\* 🚨\n"
                    f"Direction: {escape_markdown(direction)}\n"
                    f"1h Change: {price_change_1h:.2f}%\n"
                    f"Trend: {escape_markdown(btc_analysis.get('trend', 'N/A').upper())}\n"
                    f"Strength: {escape_markdown(str(btc_analysis.get('strength', 'N/A')))}\n"
                    f"Volume Spike: {'Yes' if btc_analysis.get('volume_spike', False) else 'No'}\n"
                    f"Time: {datetime.now().strftime('%H:%M:%S')}"
                )
                
                for chat_id in TELEGRAM_CHAT_IDS:
                    send_telegram_message(bot, chat_id, message)
                
                last_alert = current_time
            
            time.sleep(60)
            
        except Exception as e:
            logger.error(f"Error in BTC monitoring: {str(e)}")
            time.sleep(60)

def init_scan_functions():
    global scan_market, scan_market_parallel

    def scan_market_parallel(bot):
        global active_scanning, rejected_pairs, last_hourly_signal_time, problematic_pairs, signal_history

        while active_scanning:
            try:
                current_time = time.time()
                if not active_positions and (current_time - last_hourly_signal_time >= 360):
                    last_hourly_signal_time = current_time
                    logger.info("No active positions and time for guaranteed signal. Attempting to send.")
                    send_guaranteed_signal(bot)
                
                symbols_info = bybit.get_symbols()
                if not symbols_info:
                    logger.warning("Failed to retrieve symbol list")
                    time.sleep(60)
                    continue
                    
                active_symbols_list = [
                    s['symbol'] for s in symbols_info 
                    if s.get('quoteCoin') == 'USDT' 
                    and s.get('status') == 'Trading'
                    and not any(char.isdigit() for char in s['symbol'])
                    and s['symbol'] not in dynamic_params.current_params['symbol_blacklist']
                ]
                
                logger.info(f"Starting scan of {len(active_symbols_list)} pairs")
                
                priority_symbols = [s for s in active_symbols_list if s in PRIORITY_SYMBOLS]
                other_symbols = [s for s in active_symbols_list if s not in PRIORITY_SYMBOLS]
                
                all_symbols_to_process = priority_symbols + other_symbols
                
                current_rejected = {}
                signals_found = 0
                processed_pairs = 0
                
                start_time = time.time()
                
                chunk_size = 15
                
                for i in range(0, len(all_symbols_to_process), chunk_size):
                    symbol_group = all_symbols_to_process[i:i+chunk_size]
                    if not active_scanning:
                        logger.info("Scanning stopped by user.")
                        break
                    
                    logger.info(f"Analyzing group of {len(symbol_group)} pairs: {', '.join(symbol_group)}")
                    
                    multi_tf_data_batch = analyze_multitimeframe_parallel(symbol_group)
                    tickers_batch = bybit.parallel_get_tickers(symbol_group)
                    
                    for symbol in symbol_group:
                        processed_pairs += 1
                        if symbol in problematic_pairs:
                            current_rejected[symbol] = 'Problematic pair (skipped)'
                            continue

                        try:
                            multi_tf_data = multi_tf_data_batch.get(symbol)
                            ticker = tickers_batch.get(symbol)

                            if not multi_tf_data:
                                current_rejected[symbol] = 'No timeframe data'
                                problematic_pairs.add(symbol)
                                continue
                                
                            if not ticker:
                                current_rejected[symbol] = 'No ticker data'
                                problematic_pairs.add(symbol)
                                continue
                                
                            signal, candle_patterns, reason = analyze_coin_with_data(
                                symbol, 
                                multi_tf_data,
                                ticker,
                                manual_request=False
                            )
                            
                            if signal:
                                signal_history.setdefault(symbol, []).append(datetime.now())

                                if is_near_high(signal['symbol'], signal['current_price']):
                                    current_rejected[symbol] = "Price near high"
                                    continue
                                    
                                message = format_signal(signal, candle_patterns, bot)
                                if message:
                                    for chat_id in TELEGRAM_CHAT_IDS:
                                        send_telegram_message(bot, chat_id, message)
                                signals_found += 1
                                time.sleep(0.1)
                            elif reason:
                                current_rejected[symbol] = reason
                                if 'No timeframe data' in reason or 'No ticker data' in reason or 'Analysis error' in reason or 'Signal does not meet high quality standards' in reason:
                                    problematic_pairs.add(symbol)
                                    logger.warning(f"Adding {symbol} to problematic pairs list due to: {reason}")
                                
                        except Exception as e:
                            logger.error(f"Error analyzing {symbol} in scan_market_parallel: {str(e)}")
                            current_rejected[symbol] = f"Error: {str(e)}"
                            problematic_pairs.add(symbol)
                    
                    time.sleep(0.1)
                
                rejected_pairs.update(current_rejected)
                log_rejected_pairs(current_rejected)
                
                scan_time = time.time() - start_time
                logger.info(f"Scan completed: {processed_pairs} pairs processed, {signals_found} signals found, time: {scan_time:.2f} sec")
                
                summary_message = (
                    f"🔍 Сканирование завершено\n"
                    f"• Обработано пар: {processed_pairs}\n"
                    f"• Найдено сигналов: {signals_found}\n"
                    f"• Время выполнения: {scan_time:.2f} сек\n"
                    f"• Отклонено пар: {len(current_rejected)}"
                )

                for chat_id in TELEGRAM_CHAT_IDS:
                    send_telegram_message(bot, chat_id, summary_message)
                    
                    if current_rejected:
                        rejected_messages = format_rejected_pairs(current_rejected)
                        for msg in rejected_messages:
                            send_telegram_message(bot, chat_id, msg)
                            time.sleep(0.5)
                    else:
                        send_telegram_message(bot, chat_id, "ℹ️ Нет отклоненных пар в этом сканировании")
                
                time.sleep(30)
                
            except Exception as e:
                logger.error(f"Critical error in parallel scanning: {str(e)}")
                time.sleep(60)

    def scan_market(bot):
        scan_market_parallel(bot)

    return scan_market, scan_market_parallel

scan_market, scan_market_parallel = init_scan_functions()

detailed_analysis_cache = {}
CACHE_DURATION = timedelta(minutes=1)

def get_cached_analysis(symbol):
    if symbol in detailed_analysis_cache:
        cached_entry = detailed_analysis_cache[symbol]
        if datetime.now() - cached_entry['timestamp'] < CACHE_DURATION:
            logger.info(f"Returning cached analysis for {symbol}")
            return cached_entry['data']
    return None

def set_cached_analysis(symbol, data):
    detailed_analysis_cache[symbol] = {'data': data, 'timestamp': datetime.now()}

def analyze_and_report_detailed(bot, chat_id, symbol, timeframe='15'):
    cached_data = get_cached_analysis(symbol)
    if cached_data:
        send_telegram_message(bot, chat_id, cached_data['message'])
        if cached_data['chart_path']:
            try:
                with open(cached_data['chart_path'], 'rb') as chart:
                    bot.send_photo(chat_id, chart)
            except Exception as e:
                logger.error(f"Failed to send cached chart for {symbol}: {e}")
        return

    try:
        send_telegram_message(bot, chat_id, f"🔍 Запрашиваю детальный анализ для {escape_markdown(symbol)}...")

        multi_tf_data = analyze_multitimeframe(symbol)
        if not multi_tf_data or timeframe not in multi_tf_data:
            send_telegram_message(bot, chat_id, f"❌ Не удалось получить данные для {escape_markdown(symbol)} на таймфрейме {timeframe}m.")
            return

        data_tf = multi_tf_data[timeframe]
        ticker = bybit.get_ticker_price(symbol)
        if not ticker:
            send_telegram_message(bot, chat_id, f"❌ Не удалось получить тикер для {escape_markdown(symbol)}.")
            return

        current_price = ticker['lastPrice']
        
        price_change_1h = 0
        price_change_4h = 0
        price_change_24h = 0

        klines_1h = bybit.get_klines(symbol, '60', 24)
        if klines_1h and len(klines_1h) >= 1:
            closes_1h = np.array([float(k[4]) for k in klines_1h])
            if closes_1h.size >= 1:
                price_change_1h = (current_price - closes_1h[-1]) / closes_1h[-1] * 100 if closes_1h[-1] != 0 else 0
            if closes_1h.size >= 4:
                price_change_4h = (current_price - closes_1h[-4]) / closes_1h[-4] * 100 if closes_1h[-4] != 0 else 0
            if closes_1h.size >= 24:
                price_change_24h = (current_price - closes_1h[-24]) / closes_1h[-24] * 100 if closes_1h[-24] != 0 else 0

        rsi = data_tf['rsi'][-1] if 'rsi' in data_tf and isinstance(data_tf.get('rsi'), np.ndarray) and data_tf['rsi'].size > 0 and not np.isnan(data_tf['rsi'][-1]) else 'N/A'
        macd_val = data_tf['macd'][-1] if 'macd' in data_tf and isinstance(data_tf.get('macd'), np.ndarray) and data_tf['macd'].size > 0 and not np.isnan(data_tf['macd'][-1]) else 'N/A'
        macdsignal_val = data_tf['macdsignal'][-1] if 'macdsignal' in data_tf and isinstance(data_tf.get('macdsignal'), np.ndarray) and data_tf['macdsignal'].size > 0 and not np.isnan(data_tf['macdsignal'][-1]) else 'N/A'
        atr = data_tf['atr'][-1] if 'atr' in data_tf and isinstance(data_tf.get('atr'), np.ndarray) and data_tf['atr'].size > 0 and not np.isnan(data_tf['atr'][-1]) else 'N/A'
        
        macd_status = "нейтрально"
        if macd_val != 'N/A' and macdsignal_val != 'N/A':
            if macd_val > macdsignal_val:
                macd_status = "бычье расхождение"
            elif macd_val < macdsignal_val:
                macd_status = "медвежье расхождение"

        rsi_status = "нейтральный"
        if rsi != 'N/A':
            if rsi > 70: 
                rsi_status = "перекуплен"
            elif rsi < 30: 
                rsi_status = "перепродан"

        volume_24h = ticker['volume']
        volume_change_24h = 0
        if klines_1h and len(klines_1h) >= 24:
            past_24h_volume = sum(float(k[5]) for k in klines_1h[-24:])
            if past_24h_volume > 0:
                volume_change_24h = (volume_24h - past_24h_volume) / past_24h_volume * 100
        
        volatility_pct = calculate_volatility(data_tf['klines'])

        strong_support, strong_resistance = identify_strong_levels(multi_tf_data)
        
        volume_profile_data = bybit.get_volume_profile_with_poc(symbol)
        poc_price = volume_profile_data['poc'] if volume_profile_data else None
        poc_distance = volume_profile_data['current_poc_distance'] if volume_profile_data else None
        top_volume_clusters = volume_profile_data['levels'] if volume_profile_data else {}

        funding_rate = bybit.get_funding_rate(symbol)

        big_orders_signal = bybit.detect_big_orders(symbol, dynamic_params.current_params['big_order_multiplier'])

        market_sentiment = get_market_sentiment()

        btc_analysis = analyze_btc_market()
        btc_trend_info = "N/A"
        if btc_analysis:
            btc_trend_info = f"{btc_analysis.get('trend', 'neutral').upper()} (сила: {btc_analysis.get('strength', 0)})"

        candle_patterns_15m = detect_candle_patterns(data_tf['klines'][-10:])
        
        recommended_direction = determine_trade_direction(multi_tf_data, {timeframe: candle_patterns_15m})
        
        long_tp1, long_tp2, long_sl = "N/A", "N/A", "N/A"
        short_tp1, short_tp2, short_sl = "N/A", "N/A", "N/A"
        
        if strong_support['price'] > 0 and current_price > strong_support['price']:
            long_sl_price = strong_support['price'] * 0.995
            if long_sl_price > 0:
                risk_long = (current_price - long_sl_price) / current_price
                if risk_long > 0:
                    long_tp1 = current_price + risk_long * current_price * 2
                    long_tp2 = current_price + risk_long * current_price * 3
                    long_sl = long_sl_price
        
        if strong_resistance['price'] < float('inf') and current_price < strong_resistance['price']:
            short_sl_price = strong_resistance['price'] * 1.005
            if short_sl_price > 0:
                risk_short = (short_sl_price - current_price) / current_price
                if risk_short > 0:
                    short_tp1 = current_price - risk_short * current_price * 2
                    short_tp2 = current_price - risk_short * current_price * 3
                    short_sl = short_sl_price

        risk_score = 1
        risk_factors = []

        if volatility_pct > 5:
            risk_score += 1
            risk_factors.append("Высокая волатильность")
        if volume_24h < dynamic_params.current_params['min_liquidity']:
            risk_score += 1
            risk_factors.append("Низкая ликвидность")
        if funding_rate is not None and abs(funding_rate) > 0.0005:
            risk_score += 1
            risk_factors.append(f"Высокий коэф\\. финансирования ({funding_rate*100:.4f}%\\)")
        if big_orders_signal and big_orders_signal != recommended_direction:
            risk_score += 1
            risk_factors.append(f"Крупные ордера противоречат ({escape_markdown(big_orders_signal)})")
        if btc_analysis and btc_analysis.get('trend') != 'neutral' and btc_analysis.get('trend') != recommended_direction.lower():
            risk_score += 1
            risk_factors.append(f"Конфликт с трендом BTC ({escape_markdown(btc_analysis.get('trend'))})")
        
        risk_score = min(5, risk_score)
        if not risk_factors:
            risk_factors.append("Нет явных факторов риска")

        hypothetical_deposit = 1000
        recommended_position_value = hypothetical_deposit * 0.01
        recommended_position_size = recommended_position_value / current_price if current_price > 0 else 0

        chart_path = save_chart(
            symbol, 
            data_tf, 
            support_levels=[strong_support['price']] if strong_support['price'] > 0 else None,
            resistance_levels=[strong_resistance['price']] if strong_resistance['price'] < float('inf') else None,
            volume_profile_levels=top_volume_clusters
        )

        message = (
            f"🚀 \\*{escape_markdown(symbol)}\\* Анализ | {timeframe}m таймфрейм\n\n"
            f"📊 \\*Ценовые уровни:\\*\n"
            f"▫️ Текущая: `${format_price(current_price)}` ({price_change_1h:+.2f}% за 1ч, {price_change_4h:+.2f}% за 4ч, {price_change_24h:+.2f}% за 24ч)\n"
            f"▫️ Поддержка: `${format_price(strong_support['price'])}` (сила: {strong_support['strength']})\n"
            f"▫️ Сопротивление: `${format_price(strong_resistance['price'])}` (сила: {strong_resistance['strength']})\n"
            f"▫️ POC: `${format_price(poc_price)}` ({poc_distance:+.2f}% от цены)" if poc_price else ""
            f"\n\n⚡ \\*Индикаторы:\\*\n"
            f"• RSI({dynamic_params.current_params['rsi_period']}): `{rsi:.0f}` → {escape_markdown(rsi_status)}\n"
            f"• MACD: {escape_markdown(macd_status)}\n"
            f"• Объемы (24ч): `${volume_24h:,.0f}` ({volume_change_24h:+.2f}%)\n"
            f"• ATR (14): `${format_price(atr)}` (волатильность {volatility_pct:.1f}%)\n"
            f"• Совместимость с BTC: {escape_markdown(btc_trend_info)}\n"
            f"• Коэф\\. финансирования: `{funding_rate*100:.4f}%`\n"
            f"• Крупные ордера: {escape_markdown(big_orders_signal or 'нет данных')}\n"
            f"• Настроение рынка: {escape_markdown(market_sentiment)}\n"
            f"\n🎯 \\*Торговые уровни:\\*\n"
        )

        if recommended_direction == 'BUY' or recommended_direction == 'NEUTRAL':
            message += (
                f"LONG: `${format_price(current_price * (1 - dynamic_params.current_params['entry_range']))}`-`${format_price(current_price * (1 + dynamic_params.current_params['entry_range']))}`\n"
                f"TP1: `${format_price(long_tp1)}` (1:2 RR)\n"
                f"TP2: `${format_price(long_tp2)}` (1:3 RR)\n"
                f"SL: `${format_price(long_sl)}`\n"
            )
        if recommended_direction == 'SELL' or recommended_direction == 'NEUTRAL':
            message += (
                f"SHORT: `${format_price(current_price * (1 - dynamic_params.current_params['entry_range']))}`-`${format_price(current_price * (1 + dynamic_params.current_params['entry_range']))}`\n"
                f"TP1: `${format_price(short_tp1)}` (1:2 RR)\n"
                f"TP2: `${format_price(short_tp2)}` (1:3 RR)\n"
                f"SL: `${format_price(short_sl)}`\n"
            )
        
        message += (
            f"• Рекомендуемый размер позиции: `{recommended_position_size:.4f}` ({recommended_position_value:.2f} USDT)\n"
            f"\n⚠️ \\*Риски ({risk_score}/5):\\*\n" +
            "\n".join([f"1. {escape_markdown(f)}" for f in risk_factors]) + "\n"
            f"\n💎 \\*Топ-5 кластеров:\\*\n"
        )
        
        if top_volume_clusters:
            sorted_clusters = sorted(top_volume_clusters.items(), key=lambda item: item[1], reverse=True)[:5]
            for price, volume in sorted_clusters:
                message += f"`${format_price(price)}` - `{int(volume):,} {escape_markdown(symbol.replace('USDT', ''))}`\n"
        else:
            message += "Нет данных по кластерам.\n"

        message += f"\n📌 \\*Рекомендация:\\* {escape_markdown(recommended_direction)}"
        
        set_cached_analysis(symbol, {'message': message, 'chart_path': chart_path})

        send_telegram_message(bot, chat_id, message)
        if chart_path:
            try:
                with open(chart_path, 'rb') as chart_file:
                    bot.send_photo(chat_id, chart_file)
            except Exception as e:
                logger.error(f"Failed to send chart for {symbol}: {e}")
                send_telegram_message(bot, chat_id, f"❌ Не удалось отправить график для {escape_markdown(symbol)}.")

    except Exception as e:
        logger.error(f"Error in detailed analysis for {symbol}: {str(e)}")
        send_telegram_message(bot, chat_id, f"❌ Произошла ошибка при выполнении детального анализа для {escape_markdown(symbol)}: {escape_markdown(str(e))}")

# Initialize bot
def init_bot():
    max_attempts = 5
    for attempt in range(max_attempts):
        try:
            bot = telebot.TeleBot(TELEGRAM_TOKEN, threaded=False)
            
            @bot.message_handler(commands=['start'])
            def start_scanning(message):
                global active_scanning
                if not active_scanning:
                    active_scanning = True
                    threading.Thread(target=scan_market, args=(bot,), daemon=True).start()
                    threading.Thread(target=monitor_positions_and_report, args=(bot,), daemon=True).start()
                    threading.Thread(target=monitor_btc, args=(bot,), daemon=True).start()
                    send_telegram_message(bot, message.chat.id, "🔍 Сканирование фьючерсов Bybit начато с улучшенной логикой пампов/дампов.")
                else:
                    send_telegram_message(bot, message.chat.id, "ℹ️ Сканирование уже запущено")

            @bot.message_handler(commands=['stop'])
            def stop_scanning(message):
                global active_scanning
                active_scanning = False
                send_telegram_message(bot, message.chat.id, "⏸️ Сканирование остановлено")

            @bot.message_handler(commands=['stats'])
            def show_stats(message):
                stats = "📊 Статистика сигналов за последний час:\n"
                now = datetime.now()
                filtered_signal_history = {
                    symbol: [t for t  in signal_history.get(symbol, []) if now - t < timedelta(hours=1)]
                    for symbol in signal_history
                }
                filtered_signal_history = {k: v for k, v in filtered_signal_history.items() if v}

                if not filtered_signal_history:
                    stats += "ℹ️ Нет данных о сигналах за последний час.\n"
                else:
                    for symbol, times in filtered_signal_history.items():
                        last_signal = max(times).strftime('%H:%M:%S')
                        stats += f"- {escape_markdown(symbol)}: {len(times)} сигналов (последний в {last_signal})\n"
                
                stats += "\n📊 Активные позиции (мониторинг):\n"
                if not active_positions:
                    stats += "ℹ️ Нет активных позиций в мониторинге.\n"
                else:
                    for symbol, pos in active_positions.items():
                        stats += (
                            f"- {escape_markdown(symbol)} {escape_markdown(pos['direction'])} | "
                            f"Вход: {format_price(pos['entry_price'])} | "
                            f"Размер: {pos['size']:.4f} | "
                            f"TP: {format_price(pos['take_profit'])} | "
                            f"SL: {format_price(pos['stop_loss'])}\n"
                        )
                
                send_telegram_message(bot, message.chat.id, stats)

            @bot.message_handler(commands=['settings'])
            def show_settings(message):
                settings = "⚙️ Текущие динамические настройки:\n"
                for key, value in dynamic_params.current_params.items():
                    settings += f"- {escape_markdown(str(key))}: {escape_markdown(str(value))}\n"
                send_telegram_message(bot, message.chat.id, settings)

            @bot.message_handler(commands=['rejected'])
            def show_rejected(message):
                if rejected_pairs:
                    recent_rejected = dict(list(rejected_pairs.items())[-50:])
                    for msg in format_rejected_pairs(recent_rejected):
                        send_telegram_message(bot, message.chat.id, msg)
                        time.sleep(0.3)
                else:
                    send_telegram_message(bot, message.chat.id, "ℹ️ Нет данных об отклоненных парах")

            @bot.message_handler(commands=['positions'])
            def show_positions_command(message):
                report_active_positions(bot)

            @bot.message_handler(commands=['history'])
            def show_history(message):
                if not position_history:
                    send_telegram_message(bot, message.chat.id, "ℹ️ Нет данных о закрытых позициях")
                    return
                
                message_text = "📝 \\*История закрытых позиций:\\*\n"
                for symbol, pos in list(position_history.items())[-10:]:
                    pos_exit_price = pos.get('exit_price', pos['entry_price'])
                    pos_exit_time = pos.get('exit_time', datetime.now())
                    
                    try:
                        pnl = pos.get('pnl_at_close')
                        if pnl is None:
                            if pos['size'] > 0 and pos['entry_price'] > 0:
                                pnl = (pos_exit_price - pos['entry_price']) * pos['size'] * (1 if pos['direction'] == 'Buy' else -1)
                            else:
                                pnl = 0 
                        
                        pnl_pct = 0
                        if pos['size'] > 0 and pos['entry_price'] > 0:
                            pnl_pct = (pnl / (pos['size'] * pos['entry_price'])) * 100
                        
                        pnl_emoji = '🟢' if pnl >= 0 else '🔴'
                        
                        message_text += (
                            f"▫️ \\*{escape_markdown(symbol)} {escape_markdown(pos['direction'])}\\*\n"
                            f"- Вход: `{format_price(pos['entry_price'])}`\n"
                            f"- Выход: `{format_price(pos_exit_price)}`\n"
                            f"- Размер: `{pos['size']:.4f}`\n"
                            f"- PnL: {pnl_emoji} `{pnl:.2f} USDT ({pnl_pct:.2f}%)`\n"
                            f"- Причина: `{escape_markdown(pos.get('exit_reason', 'Неизвестно'))}`\n"
                            f"- Время: `{pos['entry_time'].strftime('%H:%M:%S')} - {pos_exit_time.strftime('%H:%M:%S')}`\n"
                            f"══════════════════════\n"
                        )
                    except (ValueError, ZeroDivisionError, KeyError, TypeError) as e:
                        logger.error(f"Error calculating history for {symbol}: {str(e)}")
                        message_text += f"▫️ \\*{escape_markdown(symbol)}\\*: Ошибка получения данных истории: {escape_markdown(str(e))}\n══════════════════════\n"
                        continue
                
                send_telegram_message(bot, message.chat.id, message_text)

            @bot.message_handler(commands=['analyze'])
            def handle_analyze_command(message):
                args = message.text.split()
                if len(args) < 2:
                    send_telegram_message(bot, message.chat.id, "Пожалуйста, укажите торговую пару. Пример: `/analyze BTCUSDT`")
                    return
                symbol_to_analyze = args[1].upper()
                symbols_info = bybit.get_symbols()
                if not any(s['symbol'] == symbol_to_analyze and s.get('status') == 'Trading' for s in symbols_info):
                    send_telegram_message(bot, message.chat.id, f"❌ Торговая пара {escape_markdown(symbol_to_analyze)} не найдена или не торгуется на Bybit.")
                    return
                
                threading.Thread(target=analyze_and_report_detailed, args=(bot, message.chat.id, symbol_to_analyze)).start()

            @bot.message_handler(func=lambda message: True)
            def handle_all_messages(message):
                if (message.text.upper() == message.text and 
                    len(message.text) >= 6 and 
                    message.text.endswith('USDT') and 
                    not message.text.startswith('/')):
                    
                    symbol = message.text.upper()
                    
                    symbols_info = bybit.get_symbols()
                    if not any(s['symbol'] == symbol and s.get('status') == 'Trading' for s in symbols_info):
                        send_telegram_message(bot, message.chat.id, f"❌ Торговая пара {escape_markdown(symbol)} не найдена или не торгуется на Bybit.")
                        return
                    
                    send_telegram_message(bot, message.chat.id, f"🔍 Запускаю мгновенный анализ {escape_markdown(symbol)}...")
                    
                    try:
                        with ThreadPoolExecutor(max_workers=3) as executor:
                            future_multi_tf = executor.submit(analyze_multitimeframe, symbol)
                            future_ticker = executor.submit(bybit.get_ticker_price, symbol)
                            
                            multi_tf_data = future_multi_tf.result()
                            ticker = future_ticker.result()
                        
                        if not multi_tf_data:
                            send_telegram_message(bot, message.chat.id, f"❌ Не удалось получить данные для {escape_markdown(symbol)}")
                            return
                            
                        if not ticker:
                            send_telegram_message(bot, message.chat.id, f"❌ Не удалось получить тикер для {escape_markdown(symbol)}")
                            return
                        
                        signal, candle_patterns, reason = analyze_coin_with_data(symbol, multi_tf_data, ticker, manual_request=True)
                        
                        if signal:
                            message_text = format_signal(signal, candle_patterns, bot)
                            if message_text:
                                send_telegram_message(bot, message.chat.id, message_text)
                            
                        else:
                            error_msg = f"❌ Не удалось сгенерировать сигнал для {escape_markdown(symbol)}.\n"
                            error_msg += f"Причина: {escape_markdown(reason)}"
                            
                            send_telegram_message(bot, message.chat.id, error_msg)
                            
                    except Exception as e:
                        logger.error(f"Error processing instant signal for {symbol}: {str(e)}")
                        send_telegram_message(bot, message.chat.id, 
                            f"❌ Произошла ошибка при анализе {escape_markdown(symbol)}:\n"
                            f"{escape_markdown(str(e))}\n"
                            f"Попробуйте позже или проверьте пару вручную командой /analyze {escape_markdown(symbol)}")

            if bybit.get_klines('BTCUSDT', '15', 10):
                logger.info("API connection test successful")
                return bot
            else:
                logger.error("API test failed! Check connection and API keys.")
                if attempt == max_attempts - 1:
                    logger.critical("Exiting due to persistent API connection failure.")
                    exit(1) 
                time.sleep(10 * (attempt + 1)) 
                
        except Exception as e:
            logger.error(f"Bot initialization failed (attempt {attempt + 1}): {str(e)}")
            if attempt == max_attempts - 1:
                logger.critical("Exiting due to persistent bot initialization failure.")
                exit(1) 
            time.sleep(10 * (attempt + 1)) 

bot = init_bot()

if bot:
    for chat_id in TELEGRAM_CHAT_IDS:
        send_telegram_message(bot, chat_id, "🤖 Бот успешно запущен с расширенной логикой пампов/дампов и управления капиталом! 🚀")

if __name__ == '__main__':
    logger.info("Starting Enhanced Bybit Trading Bot with Pump/Dump Strategy")
    
    while True:
        try:
            bot.polling(non_stop=True, interval=1, timeout=30)
        except Exception as e:
            logger.error(f"Bot error: {str(e)}. Restarting in 10 sec...")
            time.sleep(10)
            bot = init_bot()
            if bot:
                for chat_id in TELEGRAM_CHAT_IDS:
                    send_telegram_message(bot, chat_id, "🤖 Бот перезапущен после ошибки. Возобновляем работу...")
