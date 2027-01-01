import os
import pickle
import re
import fcntl
import threading
import pandas as pd
import numpy as np
import json
import uuid
from pathlib import Path
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
try:
    import torch
except ImportError:
    torch = None
from flask import Flask, render_template, request, jsonify, send_from_directory, session
from flask_cors import CORS
import sys
import warnings
import datetime
import subprocess
import urllib.error
import urllib.request
from urllib.parse import urlencode
warnings.filterwarnings('ignore')

try:
    import baostock as bs
    BAOSTOCK_AVAILABLE = True
except ImportError:
    bs = None
    BAOSTOCK_AVAILABLE = False

# Add project root directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_WEBUI_DIR = os.path.dirname(os.path.abspath(__file__))
if _WEBUI_DIR not in sys.path:
    sys.path.insert(0, _WEBUI_DIR)
KRONOS_REMOTE_ONLY = os.getenv('KRONOS_REMOTE_ONLY', '0').lower() in ('1', 'true', 'yes')

try:
    if KRONOS_REMOTE_ONLY:
        raise ImportError('local model disabled by KRONOS_REMOTE_ONLY')
    from model import Kronos, KronosTokenizer, KronosPredictor
    MODEL_AVAILABLE = True
except ImportError:
    MODEL_AVAILABLE = False
    print("Warning: Kronos model cannot be imported, will use simulated data for demonstration")

app = Flask(__name__)
CORS(app)

# Bump this when brand icons change so HTML hrefs skip stale CDN copies.
BRAND_ICON_VERSION = '20260920b'


@app.context_processor
def inject_brand_icon_version():
    return {'kronos_icon_v': BRAND_ICON_VERSION}

try:
    from webui.auth import SESSION_USER_KEY, configure_auth, init_auth
except ImportError:
    from auth import SESSION_USER_KEY, configure_auth, init_auth

try:
    from webui.pwa import init_pwa
except ImportError:
    from pwa import init_pwa

init_auth(app)
init_pwa(app)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A_SHARE_DATASET_DIR = os.path.join(
    PROJECT_ROOT, 'data', 'a_share_full_market_v1_beta', 'processed_datasets'
)
A_SHARE_RAW_DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'a_share', 'a_share_daily.csv')
A_SHARE_SIZE_REFERENCE_PATH = os.path.join(PROJECT_ROOT, 'webui', 'size_reference.json')
A_SHARE_SECTOR_VOCABULARY_PATH = os.getenv(
    'KRONOS_SECTOR_VOCABULARY_PATH',
    os.path.join(PROJECT_ROOT, 'webui', 'sector_vocabulary.json'),
)
A_SHARE_SYMBOL_SECTOR_MAP_PATH = os.getenv(
    'KRONOS_SYMBOL_SECTOR_MAP_PATH',
    os.path.join(PROJECT_ROOT, 'webui', 'symbol_sector_map.json'),
)
MAX_MARKET_DATA_AGE_DAYS = 10
A_SHARE_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    'models',
    'a_share_v1_beta',
    'releases',
    'beta_v1.2',
    'best_model',
)
A_SHARE_TOKENIZER_PATH = os.path.join(
    PROJECT_ROOT,
    'models',
    'a_share_v1_beta',
    'releases',
    'beta_v1.2',
    'tokenizer',
)
KRONOS_INFERENCE_URL = os.getenv(
    'KRONOS_INFERENCE_URL',
    'https://luckfu--kronos-beta-v1-2-inference-web.modal.run',
).rstrip('/')
KRONOS_API_KEY = os.getenv('KRONOS_API_KEY')
KRONOS_INFERENCE_TIMEOUT = float(os.getenv('KRONOS_INFERENCE_TIMEOUT', '210'))
KRONOS_MODEL_ID = 'luckfu/Kronos-small-0.1-Cosine-C2-Best'
KRONOS_MODEL_KEY = 'small-0.1-cosine-c2'
KRONOS_RELEASE_ID = 'small-0.1-cosine-c2'
KRONOS_CHECKPOINT = 'Segment@179'
KRONOS_NUM_SECTORS = 86
PREDICTION_RESULTS_DIR = os.getenv(
    'KRONOS_HISTORY_DIR',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prediction_results'),
)
MARKET_DATA_CACHE_DIR = os.getenv(
    'KRONOS_MARKET_DATA_CACHE_DIR',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'market_data_cache'),
)
STOCK_NAME_CACHE_PATH = os.getenv(
    'KRONOS_STOCK_NAME_CACHE_PATH',
    os.path.join(os.path.dirname(MARKET_DATA_CACHE_DIR), 'stock_name_cache.json'),
)
CUSTOM_POOLS_PATH = os.getenv(
    'KRONOS_CUSTOM_POOLS_PATH',
    os.path.join(os.path.dirname(STOCK_NAME_CACHE_PATH), 'custom_pools.json'),
)
STOCK_NAME_CACHE_MAX_AGE = datetime.timedelta(hours=24)
STOCK_NAME_REFRESH_RETRY = datetime.timedelta(minutes=5)
DAILY_PREDICTION_ROOT = Path(os.getenv(
    'KRONOS_DAILY_PREDICTION_ROOT',
    str(Path(PREDICTION_RESULTS_DIR).parent / 'prediction_shadow'),
))
_DEFAULT_READINESS_CANDIDATES = (
    os.path.join(PROJECT_ROOT, 'finetune', 'reports', '20261203_sealed_readiness_status.json'),
    '/data/Kronos/finetune/reports/20261203_sealed_readiness_status.json',
)
_DEFAULT_READINESS_PATH = next(
    (p for p in _DEFAULT_READINESS_CANDIDATES if os.path.isfile(p)),
    _DEFAULT_READINESS_CANDIDATES[0],
)
WEBUI_READINESS_JSON_PATH = Path(os.getenv(
    'KRONOS_SEALED_READINESS_PATH',
    _DEFAULT_READINESS_PATH,
))
KRONOS_INFERENCE_BACKEND = (
    'remote' if KRONOS_REMOTE_ONLY
    else os.getenv('KRONOS_INFERENCE_BACKEND', 'local').lower()
)
KRONOS_INFERENCE_SEED = int(os.getenv('KRONOS_INFERENCE_SEED', '20260817'))

def selected_backend(value=None):
    """Return the configured inference backend, enforcing server policy."""
    backend = str(value or KRONOS_INFERENCE_BACKEND).lower()
    if KRONOS_REMOTE_ONLY:
        return 'remote'
    return backend


def _seed_inference(seed):
    """Pin the sampling RNG so predictions are reproducible across calls."""
    if torch is None:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


# Global variables to store models
tokenizer = None
model = None
predictor = None
current_model_key = None
current_model_config = None
a_share_splits = None
model_load_lock = threading.Lock()
baostock_lock = threading.Lock()
inference_lock = threading.Lock()
size_reference_cache = None
size_reference_lock = threading.Lock()
sector_reference_cache = None
sector_reference_lock = threading.Lock()
market_data_cache_lock = threading.Lock()
stock_name_lock = threading.Lock()
stock_name_refresh_lock = threading.Lock()

# Available model configurations
AVAILABLE_MODELS = {
    KRONOS_MODEL_KEY: {
        'name': 'Kronos Small 0.1 Cosine C2',
        'model_id': A_SHARE_MODEL_PATH,
        'tokenizer_id': A_SHARE_TOKENIZER_PATH,
        'context_length': 512,
        'params': '24.8M',
        'release_id': KRONOS_RELEASE_ID,
        'checkpoint': KRONOS_CHECKPOINT,
        'description': 'Kronos Small 0.1 Cosine C2 with sector and continuous size-percentile conditioning',
        'num_sectors': KRONOS_NUM_SECTORS,
        'num_size_buckets': 0,
        'use_size_percentile': True,
        'default_lookback': 120,
        'default_pred_len': 10,
        'default_temperature': 0.60,
        'default_top_p': 0.90,
        'default_top_k': 0,
        'default_sample_count': 16,
        'model_kwargs': {
            'num_sectors': KRONOS_NUM_SECTORS,
            'num_size_buckets': 0,
            'context_layer': 6,
            'use_size_percentile': True,
            'size_mlp_hidden_dim': 64,
        },
        'local': True,
    }
}


def automatic_device():
    """Choose the accelerator without exposing device selection in the UI."""
    if torch is not None and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return 'mps'
    if torch is not None and torch.cuda.is_available():
        return 'cuda:0'
    return 'cpu'


def ensure_model_loaded():
    """Load the only production model once, on the best available device."""
    global tokenizer, model, predictor, current_model_key, current_model_config
    if predictor is not None:
        return automatic_device()

    with model_load_lock:
        if predictor is not None:
            return automatic_device()
        if not MODEL_AVAILABLE:
            raise RuntimeError('Kronos model library is not available')

        model_key = KRONOS_MODEL_KEY
        model_config = AVAILABLE_MODELS[model_key]
        if not os.path.exists(model_config['model_id']):
            raise FileNotFoundError(f'Local checkpoint not found: {model_config["model_id"]}')

        device = automatic_device()
        tokenizer = KronosTokenizer.from_pretrained(model_config['tokenizer_id']).eval()
        model = Kronos.from_pretrained(
            model_config['model_id'],
            **model_config.get('model_kwargs', {}),
        ).eval()
        predictor = KronosPredictor(
            model,
            tokenizer,
            device=device,
            max_context=model_config['context_length'],
        )
        current_model_key = model_key
        current_model_config = model_config
        return device


def read_baostock_result(result):
    rows = []
    while result.next():
        rows.append(result.get_row_data())
    if result.error_code != '0':
        raise RuntimeError(f'BaoStock query failed: {result.error_code} {result.error_msg}')
    return rows


stock_name_cache = {}
stock_name_cache_loaded = False
stock_name_cache_loaded_path = None
stock_name_cache_updated_at = None
stock_name_cache_mtime = None
stock_name_refresh_thread = None
stock_name_refresh_last_attempt = None
stock_name_reference_loaded = False

MARKET_DATA_COLUMNS = [
    'timestamps', 'open', 'high', 'low', 'close', 'volume', 'amount',
    'turn', 'pctChg',
]
RANKING_CHART_LOOKBACK = 90
RANKING_CHART_MIN_CACHE_ROWS = 60
RANKING_HISTORY_FETCH_TIMEOUT = 8


def _market_cache_path(symbol):
    """Return a safe per-symbol path for the incremental market cache."""
    normalized = normalize_a_share_symbol(symbol)
    if not re.fullmatch(r'(sh|sz|bj)\.\d{6}', normalized):
        raise ValueError(f'Invalid A-share symbol for market cache: {symbol}')
    return os.path.join(MARKET_DATA_CACHE_DIR, f'{normalized.replace(".", "_")}.csv')


def _read_market_data_cache(symbol):
    path = _market_cache_path(symbol)
    if not os.path.exists(path):
        return pd.DataFrame(columns=MARKET_DATA_COLUMNS)
    try:
        frame = pd.read_csv(path, parse_dates=['timestamps'])
        if not set(MARKET_DATA_COLUMNS).issubset(frame.columns):
            return pd.DataFrame(columns=MARKET_DATA_COLUMNS)
        frame = frame[MARKET_DATA_COLUMNS].copy()
        for column in MARKET_DATA_COLUMNS[1:]:
            frame[column] = pd.to_numeric(frame[column], errors='coerce')
        frame = frame.dropna(subset=MARKET_DATA_COLUMNS)
        return frame.sort_values('timestamps').drop_duplicates(
            'timestamps', keep='last'
        ).reset_index(drop=True)
    except (OSError, ValueError, pd.errors.ParserError):
        return pd.DataFrame(columns=MARKET_DATA_COLUMNS)


def _merge_market_data_cache(symbol, frame):
    """Merge fresh rows into the per-symbol cache atomically."""
    with market_data_cache_lock:
        if frame is None or frame.empty:
            return _read_market_data_cache(symbol)
        merged = pd.concat([_read_market_data_cache(symbol), frame], ignore_index=True)
        merged['timestamps'] = pd.to_datetime(merged['timestamps'], errors='coerce')
        for column in MARKET_DATA_COLUMNS[1:]:
            merged[column] = pd.to_numeric(merged[column], errors='coerce')
        merged = merged.dropna(subset=MARKET_DATA_COLUMNS)
        merged = merged.sort_values('timestamps').drop_duplicates(
            'timestamps', keep='last'
        ).reset_index(drop=True)
        path = _market_cache_path(symbol)
        os.makedirs(MARKET_DATA_CACHE_DIR, exist_ok=True)
        temporary_path = f'{path}.tmp.{os.getpid()}'
        merged.to_csv(temporary_path, index=False, date_format='%Y-%m-%d')
        os.replace(temporary_path, path)
        return merged


def _json_number(value):
    number = pd.to_numeric(value, errors='coerce')
    if pd.isna(number) or not np.isfinite(number):
        return None
    return float(number)


def _clip_history_to_asof(frame, asof, lookback=RANKING_CHART_LOOKBACK):
    """Keep lookback trading days ending on the ranking signal date."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=MARKET_DATA_COLUMNS)
    clipped = frame.copy()
    clipped['timestamps'] = pd.to_datetime(clipped['timestamps'], errors='coerce')
    for column in ('open', 'high', 'low', 'close'):
        if column in clipped.columns:
            clipped[column] = pd.to_numeric(clipped[column], errors='coerce')
    clipped = clipped.dropna(subset=['timestamps', 'open', 'high', 'low', 'close'])
    clipped = clipped[clipped['close'] > 0]
    asof_ts = pd.Timestamp(asof).normalize()
    clipped = clipped[clipped['timestamps'].dt.normalize() <= asof_ts]
    if clipped.empty:
        return pd.DataFrame(columns=MARKET_DATA_COLUMNS)
    return clipped.sort_values('timestamps').drop_duplicates(
        'timestamps', keep='last'
    ).tail(int(lookback)).reset_index(drop=True)


def _history_covers_asof(frame, asof):
    if frame is None or frame.empty:
        return False
    last = pd.Timestamp(frame['timestamps'].iloc[-1]).normalize()
    return last == pd.Timestamp(asof).normalize()


def _history_records(frame):
    rows = []
    for record in frame.to_dict('records'):
        timestamp = pd.Timestamp(record['timestamps'])
        open_price = _json_number(record.get('open'))
        high_price = _json_number(record.get('high'))
        low_price = _json_number(record.get('low'))
        close_price = _json_number(record.get('close'))
        if None in (open_price, high_price, low_price, close_price):
            continue
        rows.append({
            'timestamp': timestamp.strftime('%Y-%m-%d'),
            'open': open_price,
            'high': high_price,
            'low': low_price,
            'close': close_price,
            'volume': _json_number(record.get('volume')),
        })
    return rows


def _normalize_ohlc_frame(frame):
    if frame is None or frame.empty:
        return pd.DataFrame(columns=MARKET_DATA_COLUMNS)
    normalized = frame.copy()
    if 'timestamps' not in normalized.columns and 'date' in normalized.columns:
        normalized = normalized.rename(columns={'date': 'timestamps'})
    normalized['timestamps'] = pd.to_datetime(normalized['timestamps'], errors='coerce')
    for column in MARKET_DATA_COLUMNS[1:]:
        if column not in normalized.columns:
            normalized[column] = np.nan
        normalized[column] = pd.to_numeric(normalized[column], errors='coerce')
    normalized = normalized.dropna(subset=['timestamps', 'open', 'high', 'low', 'close'])
    for column in ('volume', 'amount', 'turn', 'pctChg'):
        normalized[column] = normalized[column].fillna(0)
    normalized = normalized[(normalized['close'] > 0) & (normalized['volume'] >= 0)]
    return normalized.sort_values('timestamps').drop_duplicates(
        'timestamps', keep='last'
    ).reset_index(drop=True)


def _query_eastmoney_ohlc_range(symbol, start, end):
    """Fetch adjusted daily bars through an inclusive end date from Eastmoney."""
    market, code = str(symbol).lower().split('.', 1)
    secid = f'1.{code}' if market == 'sh' else f'0.{code}'
    query = urlencode({
        'secid': secid,
        'klt': '101',
        'fqt': '1',
        'beg': pd.Timestamp(start).strftime('%Y%m%d'),
        'end': pd.Timestamp(end).strftime('%Y%m%d'),
        'fields1': 'f1',
        'fields2': 'f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61',
    })
    url = f'https://push2his.eastmoney.com/api/qt/stock/kline/get?{query}'
    timeout = str(RANKING_HISTORY_FETCH_TIMEOUT)
    response = subprocess.run(
        [
            'curl', '--fail', '--silent', '--show-error', '--compressed',
            '--max-time', timeout, '-A', 'Mozilla/5.0', url,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=RANKING_HISTORY_FETCH_TIMEOUT + 4,
    )
    payload = json.loads(response.stdout)
    klines = (payload.get('data') or {}).get('klines') or []
    columns = [
        'timestamps', 'open', 'close', 'high', 'low', 'volume', 'amount',
        'amplitude', 'pctChg', 'change', 'turn',
    ]
    history = pd.DataFrame([row.split(',') for row in klines], columns=columns)
    return _normalize_ohlc_frame(history)


def _query_baostock_ohlc_range(symbol, start, end):
    """Fetch adjusted daily bars through an inclusive end date from BaoStock."""
    if not BAOSTOCK_AVAILABLE:
        raise RuntimeError('BaoStock is not installed')
    fields = 'date,code,open,high,low,close,volume,amount,turn,pctChg'
    with baostock_lock:
        login = bs.login()
        if login.error_code != '0':
            raise RuntimeError(
                f'BaoStock login failed: {login.error_code} {login.error_msg}'
            )
        try:
            history_result = bs.query_history_k_data_plus(
                symbol,
                fields,
                start_date=pd.Timestamp(start).strftime('%Y-%m-%d'),
                end_date=pd.Timestamp(end).strftime('%Y-%m-%d'),
                frequency='d',
                adjustflag='2',
            )
            history_rows = read_baostock_result(history_result)
            history = pd.DataFrame(history_rows, columns=fields.split(','))
            return _normalize_ohlc_frame(history)
        finally:
            bs.logout()


def _fetch_ranking_history_remote(symbol, asof, lookback=RANKING_CHART_LOOKBACK):
    """Best-effort OHLC through asof. Never calls Modal inference."""
    asof_ts = pd.Timestamp(asof).normalize()
    start = asof_ts - pd.Timedelta(days=max(365, int(lookback) * 4))
    errors = []
    try:
        frame = _query_eastmoney_ohlc_range(symbol, start, asof_ts)
        if frame is not None and not frame.empty:
            try:
                _merge_market_data_cache(symbol, frame)
            except (OSError, ValueError, TypeError):
                pass
            return _clip_history_to_asof(frame, asof_ts, lookback), 'eastmoney'
    except (
        OSError, ValueError, RuntimeError, TypeError, json.JSONDecodeError,
        subprocess.SubprocessError, TimeoutError, KeyError,
    ) as exc:
        errors.append(f'Eastmoney: {exc}')
    try:
        frame = _query_baostock_ohlc_range(symbol, start, asof_ts)
        if frame is not None and not frame.empty:
            try:
                _merge_market_data_cache(symbol, frame)
            except (OSError, ValueError, TypeError):
                pass
            return _clip_history_to_asof(frame, asof_ts, lookback), 'baostock'
    except (
        OSError, ValueError, RuntimeError, TypeError, json.JSONDecodeError,
    ) as exc:
        errors.append(f'BaoStock: {exc}')
    if errors:
        raise RuntimeError('; '.join(errors))
    return pd.DataFrame(columns=MARKET_DATA_COLUMNS), None


def ranking_chart_history(symbol, asof, lookback=RANKING_CHART_LOOKBACK):
    """Return recent OHLC through asof for the rankings detail chart."""
    asof_ts = pd.Timestamp(asof).normalize()
    cached = _clip_history_to_asof(_read_market_data_cache(symbol), asof_ts, lookback)
    if (
        _history_covers_asof(cached, asof_ts)
        and len(cached) >= min(int(lookback), RANKING_CHART_MIN_CACHE_ROWS)
    ):
        return {
            'history': _history_records(cached),
            'history_source': 'market_data_cache',
            'history_note': None,
        }

    remote = pd.DataFrame(columns=MARKET_DATA_COLUMNS)
    remote_source = None
    try:
        remote, remote_source = _fetch_ranking_history_remote(symbol, asof_ts, lookback)
    except (OSError, ValueError, RuntimeError, TypeError, json.JSONDecodeError):
        remote = pd.DataFrame(columns=MARKET_DATA_COLUMNS)
        remote_source = None
    remote = _clip_history_to_asof(remote, asof_ts, lookback)
    if _history_covers_asof(remote, asof_ts) and len(remote) >= 1:
        return {
            'history': _history_records(remote),
            'history_source': remote_source,
            'history_note': None,
        }

    if len(cached) >= 1:
        last = pd.Timestamp(cached['timestamps'].iloc[-1]).normalize()
        note = None
        if last < asof_ts:
            note = f'历史行情仅到 {last:%Y-%m-%d}，未覆盖信号日，预测路径仍从信号日收盘起算'
        return {
            'history': _history_records(cached),
            'history_source': 'market_data_cache',
            'history_note': note,
        }

    return {
        'history': [],
        'history_source': None,
        'history_note': '缺少截至信号日的历史行情，仅展示预测路径',
    }


def query_baostock_stock_name(symbol):
    """Resolve a stock name through the same market-data service as quotes."""
    if not BAOSTOCK_AVAILABLE:
        return None
    try:
        with baostock_lock:
            login = bs.login()
            if getattr(login, 'error_code', '1') != '0':
                return None
            try:
                result = bs.query_stock_basic(code=str(symbol).strip().lower())
                if getattr(result, 'error_code', '1') != '0' or not result.next():
                    return None
                row = result.get_row_data()
                return str(row[1]).strip() if len(row) > 1 and row[1] else None
            finally:
                bs.logout()
    except Exception:
        return None


def fetch_baostock_stock_names():
    """Download the full BaoStock name table. Never call this on a ranking request."""
    if not BAOSTOCK_AVAILABLE:
        return {}
    names = {}
    with baostock_lock:
        login = bs.login()
        if getattr(login, 'error_code', '1') != '0':
            return {}
        try:
            result = bs.query_stock_basic()
            while result.next():
                row = result.get_row_data()
                if len(row) > 1 and row[0] and row[1]:
                    names[str(row[0]).strip().lower()] = str(row[1]).strip()
        finally:
            bs.logout()
    return names


def _parse_stock_name_cache_timestamp(value):
    if not value:
        return None
    try:
        parsed = datetime.datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.timezone.utc)
    return parsed.astimezone(datetime.timezone.utc)


def _normalize_stock_name_map(raw_names):
    names = {}
    for key, value in (raw_names or {}).items():
        symbol = str(key).strip().lower()
        text = '' if value is None else str(value).strip()
        if symbol and text:
            names[symbol] = text
    return names


def _stock_name_cache_is_stale():
    if not stock_name_cache:
        return True
    if stock_name_cache_updated_at is None:
        return True
    age = datetime.datetime.now(datetime.timezone.utc) - stock_name_cache_updated_at
    return age > STOCK_NAME_CACHE_MAX_AGE


def _persist_stock_name_cache(names, updated_at):
    path = STOCK_NAME_CACHE_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    payload = {
        'updated_at': (
            updated_at.isoformat()
            if updated_at is not None
            else datetime.datetime.now(datetime.timezone.utc).isoformat()
        ),
        'names': names,
    }
    temporary_path = f'{path}.tmp.{os.getpid()}'
    with open(temporary_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(',', ':'))
    os.replace(temporary_path, path)


def _load_stock_name_cache_from_disk(force=False):
    """Load the durable name table, skipping unchanged files."""
    global stock_name_cache_loaded, stock_name_cache_loaded_path
    global stock_name_cache_updated_at, stock_name_cache_mtime
    global stock_name_reference_loaded
    path = STOCK_NAME_CACHE_PATH
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = None
        if (
            stock_name_cache_loaded
            and not force
            and stock_name_cache_loaded_path == path
        ):
            return
    else:
        if (
            stock_name_cache_loaded
            and not force
            and mtime == stock_name_cache_mtime
            and stock_name_cache_loaded_path == path
        ):
            return

    names = {}
    updated_at = None
    try:
        with open(path, encoding='utf-8') as handle:
            payload = json.load(handle)
        if isinstance(payload, dict) and isinstance(payload.get('names'), dict):
            names = _normalize_stock_name_map(payload.get('names'))
            updated_at = _parse_stock_name_cache_timestamp(payload.get('updated_at'))
        elif isinstance(payload, dict):
            names = _normalize_stock_name_map(payload)
    except FileNotFoundError:
        names = {}
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        names = {}

    if updated_at is None and mtime is not None and names:
        updated_at = datetime.datetime.fromtimestamp(mtime, datetime.timezone.utc)

    with stock_name_lock:
        if names:
            stock_name_cache.update(names)
        if updated_at is not None:
            stock_name_cache_updated_at = updated_at
        stock_name_cache_mtime = mtime
        stock_name_cache_loaded = True
        stock_name_cache_loaded_path = path
        stock_name_reference_loaded = True


def _remember_stock_name(symbol, name):
    if not symbol or not name:
        return
    with stock_name_lock:
        stock_name_cache[symbol] = name


def _should_auto_refresh_stock_names():
    configured = os.getenv('KRONOS_STOCK_NAME_AUTO_REFRESH')
    if configured is None:
        return 'pytest' not in sys.modules
    return configured.lower() not in ('0', 'false', 'no')


def _schedule_stock_name_refresh_if_stale():
    """Kick a background BaoStock refresh; never block the caller."""
    global stock_name_refresh_thread, stock_name_refresh_last_attempt
    if not _should_auto_refresh_stock_names():
        return
    if not _stock_name_cache_is_stale():
        return
    now = datetime.datetime.now(datetime.timezone.utc)
    if (
        stock_name_refresh_last_attempt is not None
        and now - stock_name_refresh_last_attempt < STOCK_NAME_REFRESH_RETRY
    ):
        return
    with stock_name_refresh_lock:
        if stock_name_refresh_thread is not None and stock_name_refresh_thread.is_alive():
            return
        stock_name_refresh_last_attempt = now
        stock_name_refresh_thread = threading.Thread(
            target=_refresh_stock_name_cache_worker,
            name='kronos-stock-name-refresh',
            daemon=True,
        )
        stock_name_refresh_thread.start()


def _refresh_stock_name_cache_worker():
    try:
        refresh_stock_name_cache()
    except Exception:
        # Rankings keep serving codes or previously cached names.
        return


def refresh_stock_name_cache():
    """Refresh names from BaoStock if the on-disk cache is missing or stale."""
    global stock_name_cache_updated_at, stock_name_cache_mtime, stock_name_cache_loaded
    global stock_name_cache_loaded_path, stock_name_reference_loaded
    global stock_name_refresh_last_attempt
    path = STOCK_NAME_CACHE_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    lock_path = f'{path}.lock'
    with open(lock_path, 'a', encoding='utf-8') as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            _load_stock_name_cache_from_disk(force=True)
            if not _stock_name_cache_is_stale():
                return dict(stock_name_cache)
            names = fetch_baostock_stock_names() or {}
            stock_name_refresh_last_attempt = datetime.datetime.now(datetime.timezone.utc)
            if not names:
                return dict(stock_name_cache)
            updated_at = datetime.datetime.now(datetime.timezone.utc)
            with stock_name_lock:
                stock_name_cache.update(names)
                stock_name_cache_updated_at = updated_at
                snapshot = dict(stock_name_cache)
                stock_name_cache_loaded = True
                stock_name_cache_loaded_path = path
                stock_name_reference_loaded = True
            _persist_stock_name_cache(snapshot, updated_at)
            try:
                stock_name_cache_mtime = os.path.getmtime(path)
            except OSError:
                stock_name_cache_mtime = None
            return snapshot
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def preload_stock_name_cache():
    """Worker-start hook: load disk names before the first ranking request."""
    _load_stock_name_cache_from_disk()
    _schedule_stock_name_refresh_if_stale()


def load_stock_name_reference():
    """Load persisted names; refresh BaoStock in the background if stale."""
    preload_stock_name_cache()


def query_eastmoney_stock_name(symbol):
    """Resolve a display name through the Eastmoney quote endpoint."""
    normalized_symbol = str(symbol).strip().lower()
    if '.' not in normalized_symbol:
        return None
    market, code = normalized_symbol.split('.', 1)
    secid = f"1.{code}" if market == 'sh' else f"0.{code}"
    query = urlencode({'secid': secid, 'fields': 'f57,f58'})
    url = f'https://push2.eastmoney.com/api/qt/stock/get?{query}'
    try:
        response = subprocess.run(
            ['curl', '--fail', '--silent', '--show-error', '--compressed',
             '--max-time', '10', '-A', 'Mozilla/5.0', url],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        payload = json.loads(response.stdout)
        name = ((payload.get('data') or {}).get('f58') or '').strip()
        return name or None
    except Exception:
        return None


def csv_record_stock_name(record):
    """Use a ranking.csv name column when present; ignore symbol-as-name placeholders."""
    if not record:
        return None
    code = str(record.get('code') or '').strip().lower()
    for key in ('name', 'stock_name'):
        value = record.get(key)
        if value is None:
            continue
        if isinstance(value, float) and not np.isfinite(value):
            continue
        text = str(value).strip()
        if text and text.lower() != code:
            return text
    return None


def ranking_row_stock_name(record):
    """Resolve a ranking row name without blocking on live BaoStock."""
    csv_name = csv_record_stock_name(record)
    if csv_name:
        _remember_stock_name(str(record.get('code') or '').strip().lower(), csv_name)
        return csv_name
    return query_remote_stock_name(record.get('code'), allow_remote=False)


def query_remote_stock_name(symbol, allow_remote=True):
    """Resolve a Chinese display name from disk, then optional remote fallbacks."""
    if symbol is None:
        return None
    normalized_symbol = str(symbol).strip().lower()
    if not normalized_symbol:
        return None
    _load_stock_name_cache_from_disk()
    with stock_name_lock:
        cached = stock_name_cache.get(normalized_symbol)
    if cached:
        return cached
    _schedule_stock_name_refresh_if_stale()
    if not allow_remote or '.' not in normalized_symbol:
        return None
    name = query_baostock_stock_name(normalized_symbol)
    if name:
        _remember_stock_name(normalized_symbol, name)
        return name
    name = query_eastmoney_stock_name(normalized_symbol)
    if name:
        _remember_stock_name(normalized_symbol, name)
    return name or None


def require_fresh_market_data(history, source):
    """Reject suspended, delisted, or stale histories in production prediction."""
    if history.empty:
        raise RuntimeError(f'{source} returned no usable daily data')
    latest_date = pd.Timestamp(history['timestamps'].iloc[-1]).normalize()
    age_days = (pd.Timestamp.now().normalize() - latest_date).days
    if age_days > MAX_MARKET_DATA_AGE_DAYS:
        raise RuntimeError(
            f'{source} latest trading date is {latest_date:%Y-%m-%d}; '
            'the stock may be delisted or long-term suspended'
        )


def query_latest_daily_data(symbol, lookback, pred_len, history_rows=None):
    """Incrementally refresh the cached adjusted context via BaoStock."""
    if not BAOSTOCK_AVAILABLE:
        raise RuntimeError('BaoStock is not installed')

    retained_rows = max(lookback, int(history_rows or lookback))
    today = pd.Timestamp.now().normalize()
    cached = _read_market_data_cache(symbol)
    history_start = (
        pd.Timestamp(cached['timestamps'].iloc[-1]) - pd.Timedelta(days=7)
        if not cached.empty else today - pd.Timedelta(days=max(365, retained_rows * 4))
    )
    fields = 'date,code,open,high,low,close,volume,amount,turn,pctChg'

    with baostock_lock:
        login = bs.login()
        if login.error_code != '0':
            raise RuntimeError(f'BaoStock login failed: {login.error_code} {login.error_msg}')
        try:
            history_result = bs.query_history_k_data_plus(
                symbol,
                fields,
                start_date=history_start.strftime('%Y-%m-%d'),
                end_date=today.strftime('%Y-%m-%d'),
                frequency='d',
                adjustflag='2',
            )
            history_rows = read_baostock_result(history_result)
            history = pd.DataFrame(history_rows, columns=fields.split(','))
            history = history.rename(columns={'date': 'timestamps'})
            history['timestamps'] = pd.to_datetime(history['timestamps'], errors='coerce')
            numeric_columns = [
                'open', 'high', 'low', 'close', 'volume', 'amount', 'turn', 'pctChg'
            ]
            for column in numeric_columns:
                history[column] = pd.to_numeric(history[column], errors='coerce')
            history = history.dropna(subset=['timestamps', *numeric_columns])
            history = history[(history['close'] > 0) & (history['volume'] >= 0)]
            history = history.sort_values('timestamps').drop_duplicates('timestamps', keep='last')
            history = _merge_market_data_cache(symbol, history)
            history = history.tail(retained_rows).reset_index(drop=True)
            require_fresh_market_data(history, 'BaoStock')

            last_date = history['timestamps'].iloc[-1]
            calendar_end = last_date + pd.Timedelta(days=max(45, pred_len * 6))
            calendar_result = bs.query_trade_dates(
                start_date=(last_date + pd.Timedelta(days=1)).strftime('%Y-%m-%d'),
                end_date=calendar_end.strftime('%Y-%m-%d'),
            )
            calendar_rows = read_baostock_result(calendar_result)
            future_dates = [
                pd.Timestamp(row[0]) for row in calendar_rows
                if len(row) > 1 and row[1] == '1'
            ][:pred_len]
            if len(future_dates) < pred_len:
                raise RuntimeError(
                    f'BaoStock returned only {len(future_dates)} future trading dates'
                )
            return history, pd.Series(future_dates, name='timestamps')
        finally:
            bs.logout()


def query_eastmoney_daily_data(symbol, lookback, pred_len, history_rows=None):
    """Incrementally refresh the cached adjusted daily context from Eastmoney."""
    retained_rows = max(lookback, int(history_rows or lookback))
    today = pd.Timestamp.now().normalize()
    cached = _read_market_data_cache(symbol)
    history_start = (
        pd.Timestamp(cached['timestamps'].iloc[-1]) - pd.Timedelta(days=7)
        if not cached.empty else today - pd.Timedelta(days=max(365, retained_rows * 4))
    )
    market, code = str(symbol).lower().split('.', 1)
    secid = f"1.{code}" if market == 'sh' else f"0.{code}"
    query = urlencode({
        'secid': secid,
        'klt': '101',
        'fqt': '1',
        'beg': history_start.strftime('%Y%m%d'),
        'end': today.strftime('%Y%m%d'),
        'fields1': 'f1',
        'fields2': 'f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61',
    })
    url = f'https://push2his.eastmoney.com/api/qt/stock/kline/get?{query}'
    response = subprocess.run(
        [
            'curl', '--fail', '--silent', '--show-error', '--compressed',
            '--max-time', '20', '-A', 'Mozilla/5.0', url,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=25,
    )
    payload = json.loads(response.stdout)
    data = payload.get('data') or {}
    klines = data.get('klines') or []
    columns = [
        'timestamps', 'open', 'close', 'high', 'low', 'volume', 'amount',
        'amplitude', 'pctChg', 'change', 'turn',
    ]
    history = pd.DataFrame(
        [row.split(',') for row in klines], columns=columns
    )
    history['timestamps'] = pd.to_datetime(history['timestamps'], errors='coerce')
    numeric_columns = [
        'open', 'close', 'high', 'low', 'volume', 'amount', 'turn', 'pctChg',
    ]
    for column in numeric_columns:
        history[column] = pd.to_numeric(history[column], errors='coerce')
    history = history.dropna(subset=['timestamps', *numeric_columns])
    history = history[(history['close'] > 0) & (history['volume'] >= 0)]
    history = _merge_market_data_cache(symbol, history)
    history = history.tail(retained_rows).reset_index(drop=True)
    history = _merge_market_data_cache(symbol, history)
    history = history.tail(retained_rows).reset_index(drop=True)
    if len(history) < lookback:
        raise RuntimeError(
            f'Eastmoney returned only {len(history)} usable rows; {lookback} are required'
        )
    require_fresh_market_data(history, 'Eastmoney')
    last_date = pd.Timestamp(history['timestamps'].iloc[-1])
    future_dates = pd.Series(
        pd.bdate_range(
            last_date + pd.Timedelta(days=1),
            periods=pred_len,
        ),
        name='timestamps',
    )
    return history, future_dates


def load_latest_size_reference():
    """Load the full-market cross-section used for continuous size ranks."""
    global size_reference_cache
    if size_reference_cache is not None:
        return size_reference_cache

    with size_reference_lock:
        if size_reference_cache is not None:
            return size_reference_cache
        if os.path.exists(A_SHARE_SIZE_REFERENCE_PATH):
            with open(A_SHARE_SIZE_REFERENCE_PATH, encoding='utf-8') as handle:
                payload = json.load(handle)
            reference_date = pd.Timestamp(payload['reference_date'])
            market_caps = np.sort(np.asarray(payload['market_caps'], dtype=np.float64))
        elif os.path.exists(A_SHARE_RAW_DATA_PATH):
            frame = pd.read_csv(
                A_SHARE_RAW_DATA_PATH,
                usecols=['date', 'market_cap'],
                parse_dates=['date'],
            )
            frame['market_cap'] = pd.to_numeric(frame['market_cap'], errors='coerce')
            frame = frame.dropna(subset=['date', 'market_cap'])
            frame = frame[frame['market_cap'] > 0]
            if frame.empty:
                raise ValueError('A-share market-cap reference panel is empty')
            reference_date = pd.Timestamp(frame['date'].max())
            market_caps = np.sort(
                frame.loc[frame['date'] == reference_date, 'market_cap'].to_numpy(dtype=np.float64)
            )
        else:
            raise FileNotFoundError(
                f'Market-cap reference not found: {A_SHARE_SIZE_REFERENCE_PATH}'
            )
        if len(market_caps) < 100:
            raise ValueError(
                f'Only {len(market_caps)} market-cap references are available on {reference_date:%Y-%m-%d}'
            )
        size_reference_cache = {
            'date': reference_date,
            'market_caps': market_caps,
            'count': int(len(market_caps)),
        }
        return size_reference_cache


def load_sector_reference():
    """Load the immutable model vocabulary and replaceable symbol mapping."""
    global sector_reference_cache
    if sector_reference_cache is not None:
        return sector_reference_cache

    with sector_reference_lock:
        if sector_reference_cache is not None:
            return sector_reference_cache
        with open(A_SHARE_SECTOR_VOCABULARY_PATH, encoding='utf-8') as handle:
            vocabulary = json.load(handle)
        with open(A_SHARE_SYMBOL_SECTOR_MAP_PATH, encoding='utf-8') as handle:
            mapping = json.load(handle)
        labels = vocabulary.get('sector_labels') or []
        if len(labels) != KRONOS_NUM_SECTORS:
            raise ValueError(
                f'Sector reference has {len(labels)} labels; {KRONOS_NUM_SECTORS} are required'
            )
        if len(set(labels)) != len(labels):
            raise ValueError('Sector vocabulary contains duplicate labels')
        unknown_sector_id = int(
            vocabulary.get('unknown_sector_id', KRONOS_NUM_SECTORS)
        )
        if unknown_sector_id != KRONOS_NUM_SECTORS:
            raise ValueError('Sector reference unknown ID does not match the model contract')
        vocabulary_id = str(vocabulary.get('vocabulary_id') or '')
        if not vocabulary_id or mapping.get('vocabulary_id') != vocabulary_id:
            raise ValueError('Symbol-sector mapping does not match the model vocabulary')
        label_to_id = {str(value): index for index, value in enumerate(labels)}
        symbols = {}
        for symbol, raw_record in (mapping.get('symbols') or {}).items():
            sector_label = str(raw_record.get('sector_label') or 'unknown')
            sector_id = int(raw_record['sector_id'])
            expected_id = label_to_id.get(sector_label, unknown_sector_id)
            if sector_id != expected_id:
                raise ValueError(
                    f'Symbol-sector mapping has an invalid ID for {symbol}: '
                    f'{sector_id} != {expected_id}'
                )
            reference_date = pd.Timestamp(raw_record['reference_date'])
            if pd.isna(reference_date):
                raise ValueError(f'Symbol-sector mapping has an invalid date for {symbol}')
            symbols[str(symbol)] = {
                'sector_id': sector_id,
                'sector_label': sector_label,
                'reference_date': reference_date.date().isoformat(),
            }
        sector_reference_cache = {
            'date': pd.Timestamp(mapping['reference_date']),
            'vocabulary_id': vocabulary_id,
            'labels': tuple(str(value) for value in labels),
            'label_to_id': label_to_id,
            'unknown_sector_id': unknown_sector_id,
            'symbols': symbols,
        }
        return sector_reference_cache


def sector_condition_from_local_frame(local_frame, asof=None):
    """Resolve a point-in-time sector from a prepared local symbol frame."""
    if local_frame is None or 'sector' not in local_frame.columns:
        return None
    rows = local_frame.dropna(subset=['sector']).copy()
    if asof is not None:
        rows = rows[rows['timestamps'] <= pd.Timestamp(asof)]
    if rows.empty:
        return None
    latest = rows.iloc[-1]
    label = str(latest['sector'])
    reference = load_sector_reference()
    sector_id = int(reference['label_to_id'].get(label, reference['unknown_sector_id']))
    return {
        'sector_id': sector_id,
        'sector_label': label,
        'sector_reference_date': pd.Timestamp(latest['timestamps']),
        'sector_source': 'local_point_in_time_panel',
    }


def sector_condition_for_symbol(symbol, asof, local_frame=None):
    """Resolve the latest non-future sector, falling back to the unknown ID."""
    local = sector_condition_from_local_frame(local_frame, asof=asof)
    if local is not None:
        return local

    reference = load_sector_reference()
    record = reference['symbols'].get(normalize_a_share_symbol(symbol))
    if record is not None:
        reference_date = pd.Timestamp(record['reference_date'])
        if reference_date <= pd.Timestamp(asof):
            sector_id = int(record['sector_id'])
            if not 0 <= sector_id < KRONOS_NUM_SECTORS:
                sector_id = reference['unknown_sector_id']
            return {
                'sector_id': sector_id,
                'sector_label': str(record['sector_label']),
                'sector_reference_date': reference_date,
                'sector_source': 'portable_sector_snapshot',
            }
    return {
        'sector_id': reference['unknown_sector_id'],
        'sector_label': 'unknown',
        'sector_reference_date': None,
        'sector_source': 'unknown_sector_fallback',
    }


def size_condition_from_remote_context(context):
    """Map amount/turnover market-cap proxy to the training cross-section."""
    ordered = context.sort_values('timestamps').copy()
    for column in ('amount', 'turn'):
        ordered[column] = pd.to_numeric(ordered[column], errors='coerce')
    usable = ordered[
        np.isfinite(ordered['amount'])
        & np.isfinite(ordered['turn'])
        & (ordered['amount'] > 0)
        & (ordered['turn'] > 0)
    ]
    if usable.empty:
        raise ValueError('Market history has no usable amount/turnover row for size conditioning')
    latest = usable.iloc[-1]
    amount = float(latest['amount'])
    turnover = float(latest['turn'])
    market_cap = amount / (turnover / 100.0)
    if not np.isfinite(market_cap) or market_cap <= 0:
        raise ValueError('Unable to estimate a positive float market cap from BaoStock')

    reference = load_latest_size_reference()
    percentile = float(
        np.searchsorted(reference['market_caps'], market_cap, side='right')
        / reference['count']
    )
    percentile = float(np.clip(percentile, 0.0, 1.0))
    return {
        'size_percentile': percentile,
        'size_percentile_asof': pd.Timestamp(latest['timestamps']),
        'size_reference_date': reference['date'],
        'size_source': 'amount_turnover_proxy_vs_full_market_cross_section',
        'estimated_market_cap': float(market_cap),
    }


def size_condition_from_local_frame(local_frame, asof=None):
    if local_frame is None or 'size_percentile' not in local_frame.columns:
        return None
    rows = local_frame.dropna(subset=['size_percentile']).copy()
    if asof is not None:
        rows = rows[rows['timestamps'] <= pd.Timestamp(asof)]
    if rows.empty:
        return None
    latest = rows.iloc[-1]
    percentile = float(latest['size_percentile'])
    asof = pd.Timestamp(latest['timestamps'])
    return {
        'size_percentile': float(np.clip(percentile, 0.0, 1.0)),
        'size_percentile_asof': asof,
        'size_reference_date': asof,
        'size_source': 'local_point_in_time_panel',
        'estimated_market_cap': None,
    }


def latest_prediction_inputs(symbol, lookback, pred_len, history_rows=None):
    """Refresh a stock and derive the two Beta V1.2 conditions."""
    symbol = normalize_a_share_symbol(symbol)
    retained_rows = max(lookback, int(history_rows or lookback))
    local_frame, local_error = get_a_share_symbol_frame(symbol)
    local_size = size_condition_from_local_frame(local_frame)

    refresh_errors = []
    try:
        context, future_dates = query_eastmoney_daily_data(
            symbol,
            lookback,
            pred_len,
            history_rows=retained_rows,
        )
        try:
            size_context = size_condition_from_remote_context(context)
        except Exception:
            if local_size is None:
                raise
            size_context = local_size
        data_source = 'eastmoney'
        calendar_source = 'business_day_fallback'
        refresh_error = None
    except Exception as exc:
        refresh_errors.append(f'Eastmoney: {exc}')
        try:
            context, future_dates = query_latest_daily_data(
                symbol,
                lookback,
                pred_len,
                history_rows=retained_rows,
            )
            try:
                size_context = size_condition_from_remote_context(context)
            except Exception:
                if local_size is None:
                    raise
                size_context = local_size
            data_source = 'baostock'
            calendar_source = 'baostock'
            refresh_error = '; '.join(refresh_errors)
        except Exception as baostock_exc:
            refresh_errors.append(f'BaoStock: {baostock_exc}')
            local_date = None
            if local_frame is not None and not local_frame.empty:
                local_date = pd.Timestamp(local_frame['timestamps'].iloc[-1])
            cache_note = (
                f'；本地缓存仅到 {local_date:%Y-%m-%d}，生产预测已禁止使用旧缓存'
                if local_date is not None else ''
            )
            raise ValueError(
                f'{symbol} 无法获取最新行情，可能已退市、长期停牌或数据源暂不可用'
                f'{cache_note}。详情：{"; ".join(refresh_errors)}'
            ) from baostock_exc

    if len(context) < lookback:
        raise ValueError(f'{symbol} has only {len(context)} rows; {lookback} are required')
    signal_date = pd.Timestamp(context['timestamps'].iloc[-1])
    sector_context = sector_condition_for_symbol(
        symbol,
        asof=signal_date,
        local_frame=local_frame,
    )
    return {
        'context': context.tail(retained_rows).reset_index(drop=True),
        'future_dates': future_dates,
        'stock_name': query_remote_stock_name(symbol),
        **size_context,
        **sector_context,
        'in_local_panel': local_frame is not None,
        'local_panel_error': local_error,
        'data_source': data_source,
        'calendar_source': calendar_source,
        'refresh_error': refresh_error,
    }


def load_a_share_splits():
    """Load the prepared A-share panel once and keep it indexed by symbol."""
    global a_share_splits
    if a_share_splits is not None:
        return a_share_splits

    splits = {}
    for split in ('train', 'val'):
        path = os.path.join(A_SHARE_DATASET_DIR, f'{split}_data.pkl')
        if not os.path.exists(path):
            raise FileNotFoundError(f'A-share dataset not found: {path}')
        with open(path, 'rb') as handle:
            splits[split] = pickle.load(handle)
    a_share_splits = splits
    return a_share_splits


def normalize_a_share_symbol(symbol):
    """Accept both Qlib symbols (sz.300395) and six-digit A-share codes."""
    value = str(symbol or '').strip().lower()
    if '.' in value or not value.isdigit() or len(value) != 6:
        return value
    if value.startswith(('600', '601', '603', '605', '688', '689')):
        return f'sh.{value}'
    if value.startswith(('000', '001', '002', '003', '300', '301')):
        return f'sz.{value}'
    if value.startswith(('400', '430', '830', '831', '832', '833', '834', '835', '836', '837', '838', '839', '870', '871', '872', '873')):
        return f'bj.{value}'
    return value


def get_a_share_symbol_frame(symbol):
    """Return one symbol's train and validation history as a normal DataFrame."""
    symbol = normalize_a_share_symbol(symbol)
    try:
        splits = load_a_share_splits()
    except FileNotFoundError as exc:
        return None, str(exc)
    frames = [
        split[symbol]
        for split in (splits['train'], splits['val'])
        if symbol in split
    ]
    if not frames:
        return None, f'Unknown A-share symbol: {symbol}'

    frame = pd.concat(frames).sort_index()
    frame = frame[~frame.index.duplicated(keep='last')].reset_index()
    date_column = 'datetime' if 'datetime' in frame.columns else frame.columns[0]
    frame = frame.rename(columns={date_column: 'timestamps'})
    frame['timestamps'] = pd.to_datetime(frame['timestamps'])
    return frame, None


def forecast_return_summary(close_samples, latest_close):
    """Summarize the forecast and classify its 10-day timing direction."""
    close_samples = np.asarray(close_samples, dtype=np.float64)
    if close_samples.ndim != 2 or close_samples.shape[1] == 0:
        raise ValueError('Forecast close samples must have shape [samples, horizon]')
    if not np.isfinite(latest_close) or latest_close <= 0:
        raise ValueError('Latest close must be positive')
    average_closes = close_samples.mean(axis=1)
    returns = average_closes / latest_close - 1
    predicted_return_p50 = float(np.median(returns))
    if predicted_return_p50 >= 0.01:
        timing_signal = {'key': 'bullish', 'label': '偏多'}
    elif predicted_return_p50 <= -0.01:
        timing_signal = {'key': 'bearish', 'label': '偏空'}
    else:
        timing_signal = {'key': 'neutral', 'label': '观望'}
    return {
        'predicted_average_close_p50': float(np.median(average_closes)),
        'predicted_return_p50': predicted_return_p50,
        'positive_path_rate': float(np.mean(returns > 0)),
        'timing_signal': timing_signal,
    }


def call_remote_inference(payload, endpoint='predict', expected_key='predictions'):
    """Call the model-only Modal service without moving market collection there."""
    body = json.dumps(payload).encode('utf-8')
    headers = {'Content-Type': 'application/json'}
    if KRONOS_API_KEY:
        headers['Authorization'] = f'Bearer {KRONOS_API_KEY}'
    request_obj = urllib.request.Request(
        f'{KRONOS_INFERENCE_URL}/{endpoint}', data=body, headers=headers, method='POST'
    )
    try:
        with urllib.request.urlopen(request_obj, timeout=KRONOS_INFERENCE_TIMEOUT) as response:
            response_body = response.read().decode('utf-8')
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'Modal inference HTTP {exc.code}: {detail}') from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f'Modal inference request failed: {exc}') from exc
    try:
        result = json.loads(response_body)
    except json.JSONDecodeError as exc:
        raise RuntimeError('Modal inference returned invalid JSON') from exc
    if not isinstance(result, dict) or expected_key not in result:
        raise RuntimeError(f'Modal inference returned an invalid response: {result}')
    return result


def portfolio_ranking_batch(symbols, lookback, pred_len):
    """Collect and align several stocks locally for comparable batch inference."""
    collected = [
        (symbol, latest_prediction_inputs(symbol, lookback, pred_len, history_rows=lookback + 20))
        for symbol in symbols
    ]
    as_of_date = min(pd.Timestamp(item['context']['timestamps'].iloc[-1]) for _, item in collected)
    records = []
    x_rows = []
    y_stamps = []
    for symbol, item in collected:
        context = item['context'].loc[item['context']['timestamps'] <= as_of_date].tail(lookback).reset_index(drop=True)
        if len(context) != lookback:
            raise ValueError(f'{symbol} 在共同截止日之前不足 {lookback} 个交易日')
        future_dates = pd.Series(pd.bdate_range(as_of_date + pd.Timedelta(days=1), periods=pred_len), name='timestamps')
        size_context = size_condition_from_remote_context(context)
        sector_context = sector_condition_for_symbol(symbol, asof=as_of_date)
        record = {
            **item,
            **size_context,
            **sector_context,
            'symbol': symbol,
            'context': context,
            'future_dates': future_dates,
        }
        records.append(record)
        x_rows.append(context[['open', 'high', 'low', 'close', 'volume', 'amount']].to_numpy(dtype=np.float32))
        y_stamps.append(pd.DataFrame({
            'minute': future_dates.dt.minute, 'hour': future_dates.dt.hour,
            'weekday': future_dates.dt.weekday, 'day': future_dates.dt.day, 'month': future_dates.dt.month,
        }).to_numpy(dtype=np.float32))
    return {'as_of_date': as_of_date, 'x': np.stack(x_rows), 'y_stamp': np.stack(y_stamps), 'records': records}


def local_inference(
    context, future_dates, pred_len, temperature, top_p, top_k, sample_count,
    sector_id, size_percentile,
):
    """Run Beta V1.2 locally with both required conditioning inputs."""
    ensure_model_loaded()
    feature_columns = ['open', 'high', 'low', 'close', 'volume', 'amount']
    x_df = context[feature_columns]
    x_timestamp = pd.Series(pd.to_datetime(context['timestamps']).to_numpy(), name='timestamps')
    y_timestamp = pd.Series(pd.to_datetime(future_dates).to_numpy(), name='timestamps')
    with inference_lock:
        _seed_inference(KRONOS_INFERENCE_SEED)
        prediction_samples = predictor.predict(
            df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
            pred_len=pred_len, T=temperature, top_k=top_k, top_p=top_p,
            sample_count=sample_count,
            verbose=False, sector_id=sector_id, size_bucket=None,
            size_percentile=size_percentile, return_samples=True,
        )
    expected_shape = (sample_count, pred_len, len(feature_columns))
    if prediction_samples.shape != expected_shape:
        raise RuntimeError(f'Unexpected prediction sample shape: {prediction_samples.shape}')
    mean_prediction = prediction_samples.mean(axis=0)
    pred_df = pd.DataFrame(mean_prediction, columns=feature_columns, index=pd.DatetimeIndex(y_timestamp))
    pred_df['high'] = pred_df[['open', 'high', 'low', 'close']].max(axis=1)
    pred_df['low'] = pred_df[['open', 'high', 'low', 'close']].min(axis=1)
    pred_df['volume'] = pred_df['volume'].clip(lower=0)
    pred_df['amount'] = pred_df['amount'].clip(lower=0)
    close_samples = prediction_samples[:, :, feature_columns.index('close')]
    close_quantiles = np.quantile(close_samples, [0.1, 0.5, 0.9], axis=0)
    prediction_results = []
    for index, timestamp in enumerate(y_timestamp):
        row = pred_df.iloc[index]
        prediction_results.append({
            'timestamp': pd.Timestamp(timestamp).isoformat(),
            **{column: float(row[column]) for column in feature_columns},
            'close_p10': float(close_quantiles[0, index]),
            'close_p50': float(close_quantiles[1, index]),
            'close_p90': float(close_quantiles[2, index]),
        })
    return prediction_results, pred_df, pd.DataFrame({
        'close_p10': close_quantiles[0], 'close_p50': close_quantiles[1], 'close_p90': close_quantiles[2]
    }, index=pd.DatetimeIndex(y_timestamp)), close_samples, str(next(predictor.model.parameters()).device)


def resolve_request_data(data):
    """Resolve either a built-in A-share symbol or a user-selected data file."""
    symbol = normalize_a_share_symbol(data.get('symbol'))
    if symbol:
        frame, error = get_a_share_symbol_frame(symbol)
        return frame, error, f'a-share:{symbol}', symbol

    file_path = data.get('file_path')
    if not file_path:
        return None, 'Select an A-share symbol or a data file', None, None
    frame, error = load_data_file(file_path)
    return frame, error, file_path, None

def load_data_files():
    """Scan data directory and return available data files"""
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
    data_files = []
    
    if os.path.exists(data_dir):
        for file in os.listdir(data_dir):
            if file.endswith(('.csv', '.feather')):
                file_path = os.path.join(data_dir, file)
                file_size = os.path.getsize(file_path)
                data_files.append({
                    'name': file,
                    'path': file_path,
                    'size': f"{file_size / 1024:.1f} KB" if file_size < 1024*1024 else f"{file_size / (1024*1024):.1f} MB"
                })
    
    return data_files

def load_data_file(file_path):
    """Load data file"""
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith('.feather'):
            df = pd.read_feather(file_path)
        else:
            return None, "Unsupported file format"
        
        # Check required columns
        required_cols = ['open', 'high', 'low', 'close']
        if not all(col in df.columns for col in required_cols):
            return None, f"Missing required columns: {required_cols}"
        
        # Process timestamp column
        if 'timestamps' in df.columns:
            df['timestamps'] = pd.to_datetime(df['timestamps'])
        elif 'timestamp' in df.columns:
            df['timestamps'] = pd.to_datetime(df['timestamp'])
        elif 'date' in df.columns:
            # If column name is 'date', rename it to 'timestamps'
            df['timestamps'] = pd.to_datetime(df['date'])
        else:
            # If no timestamp column exists, create one
            df['timestamps'] = pd.date_range(start='2024-01-01', periods=len(df), freq='1H')
        
        # Ensure numeric columns are numeric type
        for col in ['open', 'high', 'low', 'close']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Process volume column (optional)
        if 'volume' in df.columns:
            df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
        
        # Process amount column (optional, but not used for prediction)
        if 'amount' in df.columns:
            df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        
        # Remove rows containing NaN values
        df = df.dropna()
        
        return df, None
        
    except Exception as e:
        return None, f"Failed to load file: {str(e)}"

def save_prediction_results(file_path, prediction_type, prediction_results, actual_data, input_data, prediction_params):
    """Save prediction results to file"""
    try:
        # Create prediction results directory
        results_dir = PREDICTION_RESULTS_DIR
        os.makedirs(results_dir, exist_ok=True)
        
        # Generate filename
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        filename = f'prediction_{timestamp}_{uuid.uuid4().hex[:8]}.json'
        filepath = os.path.join(results_dir, filename)
        
        # Prepare data for saving
        save_data = {
            'timestamp': datetime.datetime.now().isoformat(),
            'file_path': file_path,
            'prediction_type': prediction_type,
            'prediction_params': prediction_params,
            'input_data_summary': {
                'rows': len(input_data),
                'columns': list(input_data.columns),
                'price_range': {
                    'open': {'min': float(input_data['open'].min()), 'max': float(input_data['open'].max())},
                    'high': {'min': float(input_data['high'].min()), 'max': float(input_data['high'].max())},
                    'low': {'min': float(input_data['low'].min()), 'max': float(input_data['low'].max())},
                    'close': {'min': float(input_data['close'].min()), 'max': float(input_data['close'].max())}
                },
                'last_values': {
                    'open': float(input_data['open'].iloc[-1]),
                    'high': float(input_data['high'].iloc[-1]),
                    'low': float(input_data['low'].iloc[-1]),
                    'close': float(input_data['close'].iloc[-1])
                }
            },
            'prediction_results': prediction_results,
            'actual_data': actual_data,
            'analysis': {}
        }
        
        # If actual data exists, perform comparison analysis
        if actual_data and len(actual_data) > 0:
            # Calculate continuity analysis
            if len(prediction_results) > 0 and len(actual_data) > 0:
                last_pred = prediction_results[0]  # First prediction point
            first_actual = actual_data[0]      # First actual point
                
            save_data['analysis']['continuity'] = {
                    'last_prediction': {
                        'open': last_pred['open'],
                        'high': last_pred['high'],
                        'low': last_pred['low'],
                        'close': last_pred['close']
                    },
                    'first_actual': {
                        'open': first_actual['open'],
                        'high': first_actual['high'],
                        'low': first_actual['low'],
                        'close': first_actual['close']
                    },
                    'gaps': {
                        'open_gap': abs(last_pred['open'] - first_actual['open']),
                        'high_gap': abs(last_pred['high'] - first_actual['high']),
                        'low_gap': abs(last_pred['low'] - first_actual['low']),
                        'close_gap': abs(last_pred['close'] - first_actual['close'])
                    },
                    'gap_percentages': {
                        'open_gap_pct': (abs(last_pred['open'] - first_actual['open']) / first_actual['open']) * 100,
                        'high_gap_pct': (abs(last_pred['high'] - first_actual['high']) / first_actual['high']) * 100,
                        'low_gap_pct': (abs(last_pred['low'] - first_actual['low']) / first_actual['low']) * 100,
                        'close_gap_pct': (abs(last_pred['close'] - first_actual['close']) / first_actual['close']) * 100
                    }
                }
        
        # Save to file
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)
        
        print(f"Prediction results saved to: {filepath}")
        return filepath
        
    except Exception as e:
        print(f"Failed to save prediction results: {e}")
        return None


def save_prediction_record(record):
    """Persist the complete response needed to reopen a prediction later."""
    results_dir = Path(PREDICTION_RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    record_id = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid.uuid4().hex[:8]}"
    payload = {**record, 'record_id': record_id, 'created_at': created_at}
    path = results_dir / f'{record_id}.json'
    with path.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(',', ':'), default=str)
    return payload


def prediction_signal_date(payload):
    """Return the market-data cutoff used to group a cross-section."""
    params = payload.get('prediction_params') or {}
    value = (
        payload.get('latest_data_date')
        or params.get('latest_data_date')
        or payload.get('created_at')
        or payload.get('timestamp')
    )
    try:
        parsed = pd.Timestamp(value)
        return None if pd.isna(parsed) else parsed.date().isoformat()
    except (TypeError, ValueError):
        return None


def prediction_record_summary(payload):
    predictions = payload.get('prediction_results') or []
    params = payload.get('prediction_params') or {}
    symbol = payload.get('symbol') or params.get('symbol')
    name = payload.get('name')
    # Older records could persist the normalized symbol as the name when the
    # quote endpoint was unavailable. Re-query those records so the history
    # view can recover the real Chinese name without rewriting old files.
    if name and symbol and str(name).strip().lower() == str(symbol).strip().lower():
        name = None
    if not name and symbol:
        name = query_remote_stock_name(symbol, allow_remote=False)
    return {
        'record_id': payload.get('record_id'),
        'created_at': payload.get('created_at') or payload.get('timestamp'),
        'signal_date': prediction_signal_date(payload),
        'latest_data_date': payload.get('latest_data_date'),
        'symbol': symbol,
        'name': name,
        'prediction_type': payload.get('prediction_type'),
        'latest_close': payload.get('latest_close'),
        'predicted_return_p50': payload.get('predicted_return_p50'),
        'positive_path_rate': payload.get('positive_path_rate'),
        'timing_signal': payload.get('timing_signal') or {'key': 'neutral', 'label': '观望'},
        'final_close_p50': payload.get('final_close_p50'),
        'pred_len': payload.get('pred_len') or len(predictions),
        'backend': payload.get('backend', 'remote'),
        'sector_id': payload.get('sector_id'),
        'sector_label': payload.get('sector_label'),
        'size_percentile': payload.get('size_percentile'),
        'interval': payload.get('interval'),
    }


@app.route('/api/prediction-history')
def prediction_history():
    """List saved prediction summaries; Nginx protects this endpoint in production."""
    date_from = request.args.get('date_from', '').strip()
    date_to = request.args.get('date_to', '').strip()
    symbol_filter = request.args.get('symbol', '').strip().lower()
    direction = request.args.get('direction', '').strip().lower()
    backend = request.args.get('backend', '').strip().lower()
    for value, label in ((date_from, '开始日期'), (date_to, '结束日期')):
        if value:
            try:
                datetime.date.fromisoformat(value)
            except ValueError:
                return jsonify({'error': f'{label}格式无效，应为 YYYY-MM-DD'}), 400
    if date_from and date_to and date_from > date_to:
        return jsonify({'error': '开始日期不能晚于结束日期'}), 400
    if direction not in ('', 'positive', 'negative'):
        return jsonify({'error': '无效的涨跌方向筛选'}), 400
    if backend not in ('', 'remote', 'local'):
        return jsonify({'error': '无效的推理来源筛选'}), 400
    results_dir = Path(PREDICTION_RESULTS_DIR)
    if not results_dir.exists():
        return jsonify({'records': [], 'total': 0})
    records = []
    for path in sorted(results_dir.glob('*.json'), reverse=True):
        try:
            with path.open(encoding='utf-8') as handle:
                payload = json.load(handle)
                if payload.get('record_id') and payload.get('chart'):
                    summary = prediction_record_summary(payload)
                    if summary.get('name') and payload.get('name') != summary['name']:
                        payload['name'] = summary['name']
                        try:
                            with path.open('w', encoding='utf-8') as handle:
                                json.dump(payload, handle, ensure_ascii=False, separators=(',', ':'), default=str)
                        except OSError:
                            pass
                    signal_date = summary.get('signal_date') or ''
                    record_symbol = str(summary.get('symbol') or '').lower()
                    record_return = summary.get('predicted_return_p50')
                    if date_from and signal_date < date_from:
                        continue
                    if date_to and signal_date > date_to:
                        continue
                    if symbol_filter and symbol_filter not in record_symbol:
                        continue
                    if direction == 'positive' and (record_return is None or record_return < 0):
                        continue
                    if direction == 'negative' and (record_return is None or record_return >= 0):
                        continue
                    if backend and summary.get('backend', 'remote') != backend:
                        continue
                    records.append(summary)
        except (OSError, ValueError, TypeError):
            continue
    latest_by_cross_section_symbol = {}
    for summary in records:
        key = (summary.get('signal_date') or '', str(summary.get('symbol') or '').lower())
        previous = latest_by_cross_section_symbol.get(key)
        if previous is None or str(summary.get('created_at') or '') > str(previous.get('created_at') or ''):
            latest_by_cross_section_symbol[key] = summary
    records = sorted(
        latest_by_cross_section_symbol.values(),
        key=lambda summary: str(summary.get('created_at') or ''),
        reverse=True,
    )
    return jsonify({'records': records[:100], 'total': len(records)})


@app.route('/api/prediction-history/<record_id>')
def prediction_history_detail(record_id):
    """Return one saved prediction, including its chart and forecast rows."""
    if not re.fullmatch(r'[A-Za-z0-9_-]{8,80}', record_id):
        return jsonify({'error': '无效的记录编号'}), 400
    path = Path(PREDICTION_RESULTS_DIR) / f'{record_id}.json'
    if not path.is_file():
        return jsonify({'error': '预测记录不存在'}), 404
    try:
        with path.open(encoding='utf-8') as handle:
            return jsonify(json.load(handle))
    except (OSError, ValueError) as exc:
        return jsonify({'error': f'读取预测记录失败: {exc}'}), 500


@app.route('/api/prediction-history/<record_id>', methods=['DELETE'])
def delete_prediction_history(record_id):
    """Delete one saved prediction record by its generated identifier."""
    if not re.fullmatch(r'[A-Za-z0-9_-]{8,80}', record_id):
        return jsonify({'error': '无效的记录编号'}), 400
    path = Path(PREDICTION_RESULTS_DIR) / f'{record_id}.json'
    if not path.is_file():
        return jsonify({'error': '预测记录不存在'}), 404
    try:
        path.unlink()
    except OSError as exc:
        return jsonify({'error': f'删除预测记录失败: {exc}'}), 500
    return jsonify({'deleted': True, 'record_id': record_id})


@app.route('/api/prediction-history/dates/<signal_date>', methods=['DELETE'])
def delete_prediction_history_date(signal_date):
    """Delete every saved prediction belonging to one signal-date cross-section."""
    try:
        signal_date = datetime.date.fromisoformat(signal_date).isoformat()
    except ValueError:
        return jsonify({'error': '无效的信号日期'}), 400
    results_dir = Path(PREDICTION_RESULTS_DIR)
    if not results_dir.exists():
        return jsonify({'error': '预测截面不存在'}), 404

    paths = []
    for path in results_dir.glob('*.json'):
        try:
            with path.open(encoding='utf-8') as handle:
                if prediction_signal_date(json.load(handle)) == signal_date:
                    paths.append(path)
        except (OSError, ValueError, TypeError):
            continue
    if not paths:
        return jsonify({'error': '预测截面不存在'}), 404

    try:
        for path in paths:
            path.unlink()
    except OSError as exc:
        return jsonify({'error': f'删除预测截面失败: {exc}'}), 500
    return jsonify({
        'deleted': True,
        'signal_date': signal_date,
        'records_deleted': len(paths),
    })


@app.route('/api/prediction-history/dates/<signal_date>/symbols/<symbol>', methods=['DELETE'])
def delete_prediction_history_symbol(signal_date, symbol):
    """Delete one stock, including duplicates, from a signal-date cross-section."""
    try:
        signal_date = datetime.date.fromisoformat(signal_date).isoformat()
    except ValueError:
        return jsonify({'error': '无效的信号日期'}), 400
    symbol = normalize_a_share_symbol(symbol)
    if not re.fullmatch(r'(?:sh|sz|bj)\.\d{6}', symbol):
        return jsonify({'error': '无效的股票代码'}), 400

    results_dir = Path(PREDICTION_RESULTS_DIR)
    if not results_dir.exists():
        return jsonify({'error': '截面中不存在该股票'}), 404
    paths = []
    for path in results_dir.glob('*.json'):
        try:
            with path.open(encoding='utf-8') as handle:
                payload = json.load(handle)
            if (
                prediction_signal_date(payload) == signal_date
                and normalize_a_share_symbol(payload.get('symbol')) == symbol
            ):
                paths.append(path)
        except (OSError, ValueError, TypeError):
            continue
    if not paths:
        return jsonify({'error': '截面中不存在该股票'}), 404

    try:
        for path in paths:
            path.unlink()
    except OSError as exc:
        return jsonify({'error': f'删除个股预测失败: {exc}'}), 500
    return jsonify({
        'deleted': True,
        'signal_date': signal_date,
        'symbol': symbol,
        'records_deleted': len(paths),
    })

def create_prediction_chart(df, pred_df, lookback, pred_len, actual_df=None, historical_start_idx=0):
    """Create prediction chart"""
    # Use specified historical data start position, not always from the beginning of df
    if historical_start_idx + lookback + pred_len <= len(df):
        # Display lookback historical points + pred_len prediction points starting from specified position
        historical_df = df.iloc[historical_start_idx:historical_start_idx+lookback]
        prediction_range = range(historical_start_idx+lookback, historical_start_idx+lookback+pred_len)
    else:
        # If data is insufficient, adjust to maximum available range
        available_lookback = min(lookback, len(df) - historical_start_idx)
        available_pred_len = min(pred_len, max(0, len(df) - historical_start_idx - available_lookback))
        historical_df = df.iloc[historical_start_idx:historical_start_idx+available_lookback]
        prediction_range = range(historical_start_idx+available_lookback, historical_start_idx+available_lookback+available_pred_len)
    
    # Create chart
    fig = go.Figure()
    
    # Add historical data (candlestick chart)
    fig.add_trace(go.Candlestick(
        x=historical_df['timestamps'] if 'timestamps' in historical_df.columns else historical_df.index,
        open=historical_df['open'],
        high=historical_df['high'],
        low=historical_df['low'],
        close=historical_df['close'],
        name=f'历史行情（{len(historical_df)}日）',
        increasing_line_color='#26A69A',
        decreasing_line_color='#EF5350'
    ))
    
    # Add prediction data (candlestick chart)
    if pred_df is not None and len(pred_df) > 0:
        # Calculate prediction data timestamps - ensure continuity with historical data
        if isinstance(pred_df.index, pd.DatetimeIndex):
            pred_timestamps = pred_df.index
        elif 'timestamps' in df.columns and len(historical_df) > 0:
            # Start from the last timestamp of historical data, create prediction timestamps with the same time interval
            last_timestamp = historical_df['timestamps'].iloc[-1]
            time_diff = df['timestamps'].iloc[1] - df['timestamps'].iloc[0] if len(df) > 1 else pd.Timedelta(hours=1)
            
            pred_timestamps = pd.date_range(
                start=last_timestamp + time_diff,
                periods=len(pred_df),
                freq=time_diff
            )
        else:
            # If no timestamps, use index
            pred_timestamps = range(len(historical_df), len(historical_df) + len(pred_df))
        
        fig.add_trace(go.Candlestick(
            x=pred_timestamps,
            open=pred_df['open'],
            high=pred_df['high'],
            low=pred_df['low'],
            close=pred_df['close'],
            name=f'预测行情（{len(pred_df)}日）',
            increasing_line_color='#66BB6A',
            decreasing_line_color='#FF7043'
        ))
    
    # Add actual data for comparison (if exists)
    if actual_df is not None and len(actual_df) > 0:
        # Actual data should be in the same time period as prediction data
        if 'timestamps' in df.columns:
            # Actual data should use the same timestamps as prediction data to ensure time alignment
            if 'timestamps' in actual_df.columns:
                actual_timestamps = pd.DatetimeIndex(actual_df['timestamps'])
            elif 'pred_timestamps' in locals():
                actual_timestamps = pred_timestamps
            else:
                # If no prediction timestamps, calculate from the last timestamp of historical data
                if len(historical_df) > 0:
                    last_timestamp = historical_df['timestamps'].iloc[-1]
                    time_diff = df['timestamps'].iloc[1] - df['timestamps'].iloc[0] if len(df) > 1 else pd.Timedelta(hours=1)
                    actual_timestamps = pd.date_range(
                        start=last_timestamp + time_diff,
                        periods=len(actual_df),
                        freq=time_diff
                    )
                else:
                    actual_timestamps = range(len(historical_df), len(historical_df) + len(actual_df))
        else:
            actual_timestamps = range(len(historical_df), len(historical_df) + len(actual_df))
        
        fig.add_trace(go.Candlestick(
            x=actual_timestamps,
            open=actual_df['open'],
            high=actual_df['high'],
            low=actual_df['low'],
            close=actual_df['close'],
            name=f'真实行情（{len(actual_df)}日）',
            increasing_line_color='#FF9800',
            decreasing_line_color='#F44336'
        ))
    
    # Update layout
    fig.update_layout(
        title=f'Kronos 预测结果：{len(historical_df)} 日历史 + {len(pred_df) if pred_df is not None else 0} 日预测',
        xaxis_title='交易日',
        yaxis_title='价格',
        template='plotly_white',
        height=600,
        showlegend=True
    )
    
    # Ensure x-axis time continuity
    if 'timestamps' in historical_df.columns:
        # Get all timestamps and sort them
        all_timestamps = []
        if len(historical_df) > 0:
            all_timestamps.extend(historical_df['timestamps'])
        if 'pred_timestamps' in locals():
            all_timestamps.extend(pred_timestamps)
        if 'actual_timestamps' in locals():
            all_timestamps.extend(actual_timestamps)
        
        if all_timestamps:
            all_timestamps = sorted(all_timestamps)
            fig.update_xaxes(
                range=[all_timestamps[0], all_timestamps[-1]],
                rangeslider_visible=False,
                type='date'
            )
    
    return pio.to_json(fig, pretty=False)


def create_operational_chart(context, pred_df, interval_df):
    """Create an A-share candlestick chart with uncertainty and volume."""
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=[0.74, 0.26],
    )
    history_dates = pd.DatetimeIndex(context['timestamps'])
    forecast_dates = pd.DatetimeIndex(pred_df.index)
    plotted_dates = history_dates.union(forecast_dates).normalize()
    calendar_weekdays = pd.date_range(
        plotted_dates.min(),
        plotted_dates.max(),
        freq='B',
    )
    market_holidays = [
        timestamp.strftime('%Y-%m-%d')
        for timestamp in calendar_weekdays.difference(plotted_dates)
    ]

    figure.add_trace(
        go.Candlestick(
            x=history_dates,
            open=context['open'],
            high=context['high'],
            low=context['low'],
            close=context['close'],
            name=f'历史行情（{len(context)}日）',
            increasing_line_color='#d85858',
            decreasing_line_color='#2f9d75',
            increasing_fillcolor='#d85858',
            decreasing_fillcolor='#2f9d75',
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=interval_df['close_p10'],
            mode='lines',
            line={'width': 0},
            hoverinfo='skip',
            showlegend=False,
            name='P10',
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=interval_df['close_p90'],
            mode='lines',
            line={'width': 0},
            fill='tonexty',
            fillcolor='rgba(202, 69, 69, 0.16)',
            name='80%预测区间（P10–P90）',
            hovertemplate='P90 %{y:.2f}<extra></extra>',
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=interval_df['close_p50'],
            mode='lines+markers',
            line={'color': '#bd3f3f', 'width': 2, 'dash': 'dot'},
            marker={'size': 5, 'color': '#bd3f3f'},
            name='预测中位数（P50）',
            hovertemplate='%{x|%Y-%m-%d}<br>P50 %{y:.2f}<extra></extra>',
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Candlestick(
            x=forecast_dates,
            open=pred_df['open'],
            high=pred_df['high'],
            low=pred_df['low'],
            close=pred_df['close'],
            name=f'预测均值K线（{len(pred_df)}日）',
            increasing_line_color='#e27b45',
            decreasing_line_color='#3f78a8',
            increasing_fillcolor='#e27b45',
            decreasing_fillcolor='#3f78a8',
        ),
        row=1,
        col=1,
    )

    history_volume_colors = np.where(
        context['close'].to_numpy() >= context['open'].to_numpy(),
        'rgba(216, 88, 88, 0.62)',
        'rgba(47, 157, 117, 0.62)',
    )
    forecast_volume_colors = np.where(
        pred_df['close'].to_numpy() >= pred_df['open'].to_numpy(),
        'rgba(226, 123, 69, 0.72)',
        'rgba(63, 120, 168, 0.72)',
    )
    figure.add_trace(
        go.Bar(
            x=history_dates,
            y=context['volume'],
            marker_color=history_volume_colors,
            name='历史成交量',
            hovertemplate='%{x|%Y-%m-%d}<br>成交量 %{y:,.0f}<extra></extra>',
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=forecast_dates,
            y=pred_df['volume'],
            marker_color=forecast_volume_colors,
            name='预测成交量',
            hovertemplate='%{x|%Y-%m-%d}<br>预测量 %{y:,.0f}<extra></extra>',
        ),
        row=2,
        col=1,
    )

    figure.update_layout(
        template='plotly_white',
        height=640,
        showlegend=True,
        hovermode='x unified',
        margin={'l': 62, 'r': 26, 't': 50, 'b': 48},
        legend={'orientation': 'h', 'x': 0, 'y': 1.08},
        paper_bgcolor='#ffffff',
        plot_bgcolor='#ffffff',
        bargap=0.18,
    )
    figure.update_xaxes(
        type='date',
        rangeslider_visible=False,
        rangebreaks=[
            {'bounds': ['sat', 'mon']},
            {'values': market_holidays},
        ],
    )
    figure.update_xaxes(title_text='交易日', row=2, col=1)
    figure.update_yaxes(title_text='价格', row=1, col=1)
    figure.update_yaxes(title_text='成交量', rangemode='tozero', row=2, col=1)
    return pio.to_json(figure, pretty=False)

@app.route('/')
def index():
    """Home page"""
    return render_template('daily_rankings.html')


@app.route('/favicon.ico')
def favicon():
    """Browser default icon path after nginx strips /kronos/."""
    return send_from_directory(
        app.static_folder,
        'favicon.ico',
        mimetype='image/vnd.microsoft.icon',
        max_age=3600,
    )


def _daily_prediction_dir(asof):
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(asof or '')):
        raise ValueError('asof 必须是 YYYY-MM-DD')
    path = DAILY_PREDICTION_ROOT / str(asof) / 'full_market'
    summary_path = path / 'summary.json'
    if not summary_path.is_file():
        raise FileNotFoundError(f'{asof} 没有已发布的全市场预测')
    summary = json.loads(summary_path.read_text())
    if summary.get('status') != 'complete':
        raise RuntimeError(f'{asof} 的全市场预测尚未完成')
    return path, summary


def _available_daily_prediction_dates():
    if not DAILY_PREDICTION_ROOT.is_dir():
        return []
    dates = []
    for child in DAILY_PREDICTION_ROOT.iterdir():
        if not child.is_dir() or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', child.name):
            continue
        try:
            _, summary = _daily_prediction_dir(child.name)
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError):
            continue
        dates.append({
            'asof': child.name,
            'prediction_count': int(summary.get('prediction_count', 0)),
            'batch_count': int(summary.get('batch_count', 0)),
            'model': summary.get('model') or {},
            'fusion': summary.get('fusion'),
            'regime': summary.get('regime'),
        })
    return sorted(dates, key=lambda item: item['asof'], reverse=True)


def _available_v3_delivery_dates():
    items = []
    if not DAILY_PREDICTION_ROOT.is_dir():
        return items
    for child in DAILY_PREDICTION_ROOT.iterdir():
        if not child.is_dir() or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', child.name):
            continue
        v3_dir = child / 'v3_delivery'
        sum_path = v3_dir / 'summary.json'
        if not (sum_path.is_file() and (v3_dir / 'ranking_v3.csv').is_file()):
            continue
        try:
            payload = json.loads(sum_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get('status') != 'complete':
            continue
        pit_st = payload.get('pit_veto_status') or {}
        shield_st = payload.get('shield_status') or {}
        items.append({
            'asof': child.name,
            'status': payload.get('status'),
            'eligible_count': int(payload.get('eligible_count', 0)),
            'primary_signal': payload.get('primary_signal') or 'G62_FULL_G44_VETO10',
            'active_backbone': payload.get('active_backbone') or 'G62_FULL',
            'hot_backup_signal': payload.get('hot_backup_signal') or 'G62_GBDT_TRI_G44_VETO10',
            'inference_backend': payload.get('inference_backend') or 'modal_gpu',
            'shield_tier': shield_st.get('G_BREADTH', shield_st.get('G_HYBRID_MIN')),
            'breadth_ma20': shield_st.get('breadth_ma20'),
            'target_exposure_ratio': shield_st.get('target_exposure_ratio'),
            'pit_veto_enabled': bool(pit_st.get('enabled')),
            'pit_veto_rate_pct': pit_st.get('veto_rate_pct'),
            'pit_veto_count': pit_st.get('veto_count'),
        })
    items.sort(key=lambda item: item['asof'], reverse=True)
    return items


def _v3_delivery_dir(asof):
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(asof or '')):
        raise ValueError('日期格式必须为 YYYY-MM-DD')
    path = DAILY_PREDICTION_ROOT / str(asof) / 'v3_delivery'
    sum_path = path / 'summary.json'
    rank_path = path / 'ranking_v3.csv'
    if not (sum_path.is_file() and rank_path.is_file()):
        raise FileNotFoundError(f'没有找到 {asof} 的 V3 正式交付版落盘结果')
    summary = json.loads(sum_path.read_text(encoding='utf-8'))
    if summary.get('status') != 'complete':
        raise RuntimeError(f'{asof} 的 V3 正式交付版任务尚未完成')
    return path, summary


@app.route('/api/daily-rankings/dates')
def daily_ranking_dates():
    c2_dates = _available_daily_prediction_dates()
    v3_dates = _available_v3_delivery_dates()
    c2_map = {item['asof']: item for item in c2_dates}
    v3_map = {item['asof']: item for item in v3_dates}
    all_asofs = sorted(set(c2_map.keys()) | set(v3_map.keys()), reverse=True)
    merged = []
    for asof in all_asofs:
        c2_item = c2_map.get(asof)
        v3_item = v3_map.get(asof)
        if c2_item:
            row = dict(c2_item)
        else:
            b20 = v3_item.get('breadth_ma20') if v3_item else None
            tier = v3_item.get('shield_tier') if v3_item else None
            row = {
                'asof': asof,
                'prediction_count': int(v3_item.get('eligible_count', 0)) if v3_item else 0,
                'batch_count': 1,
                'model': {'model_release': 'v3-g62-g44-modal-gpu'},
                'fusion': {'enabled': True, 'method': 'G62_FULL_G44_VETO10'},
                'regime': (
                    {'available': True, 'breadth_ma20': b20, 'level': tier}
                    if b20 is not None else {'available': False}
                ),
            }
        row['has_c2'] = bool(c2_item)
        row['has_v3'] = bool(v3_item)
        if v3_item:
            row['v3_eligible_count'] = v3_item['eligible_count']
            row['v3_primary_signal'] = v3_item['primary_signal']
            row['v3_shield_tier'] = v3_item['shield_tier']
        merged.append(row)
    return jsonify({'dates': merged, 'latest': merged[0]['asof'] if merged else None})


def _zero_peek_fallback_readiness(dates_meta):
    """Build strictly zero-peek fallback readiness metrics from summary.json dates/breadths."""
    cum_dates = [d for d in dates_meta if d['asof'] >= '2026-10-26']
    strict_dates = [d for d in dates_meta if d['asof'] >= '2026-11-09']
    n_cum = max(0, len(cum_dates) - 10)
    n_strict = max(0, len(strict_dates) - 10)
    pending = cum_dates[-10:] if len(cum_dates) >= 10 else cum_dates
    pending_active = [
        d['asof'] for d in pending
        if float(((d.get('regime') or {}).get('breadth_ma20')) or 0.0) >= 0.30
    ]
    latest_asof = dates_meta[-1]['asof'] if dates_meta else None
    latest_b = (dates_meta[-1].get('regime') or {}).get('breadth_ma20') if dates_meta else None
    return {
        'zero_peek_enforced': True,
        'source': 'summary_fallback',
        'latest_market_date': latest_asof,
        'latest_market_breadth_ma20': round(float(latest_b), 4) if latest_b is not None else None,
        'prerequisites_ready': False,
        'thresholds': {
            'min_cum_d10_dates': 20,
            'min_strict_d10_dates': 10,
            'min_normal_active_d10_dates': 8,
        },
        'progress': {
            'cum_matured_d10': n_cum,
            'strict_matured_d10': n_strict,
            'cum_normal_active_d10': 0,
            'true_min_extra_trading_days_needed': max(0, 20 - n_cum, 10 - n_strict, 10),
            'earliest_possible_adjudication_date': None,
        },
        'projection': {
            'pending_active_candidates': pending_active,
            'additional_active_signal_days_needed': max(0, 8 - len(pending_active)),
            'earliest_possible_adjudication_date': None,
        },
    }


@app.route('/api/system/shield-and-readiness')
def system_shield_and_readiness():
    """Return zero-peek CausalRegimeShield state, V3 formal delivery status, and C2-Enhanced batch status."""
    dates_meta = sorted(_available_daily_prediction_dates(), key=lambda item: item['asof'])
    breadth_by_date = {
        item['asof']: float(item['regime']['breadth_ma20'])
        for item in dates_meta
        if isinstance(item.get('regime'), dict)
        and item['regime'].get('breadth_ma20') is not None
    }
    v3_meta = _available_v3_delivery_dates()
    for item in v3_meta:
        if item['asof'] not in breadth_by_date and item.get('breadth_ma20') is not None:
            breadth_by_date[item['asof']] = float(item['breadth_ma20'])
    breadth_pairs = sorted(breadth_by_date.items(), key=lambda kv: kv[0])

    shield = {'available': False}
    if breadth_pairs:
        try:
            from finetune.gpu_alpha.causal_shield_ledger import CausalRegimeShield
        except ImportError:
            _gpu_alpha_dir = '/data/Kronos/finetune/gpu_alpha'
            if os.path.isdir(_gpu_alpha_dir) and _gpu_alpha_dir not in sys.path:
                sys.path.insert(0, _gpu_alpha_dir)
            import causal_shield_ledger
            CausalRegimeShield = causal_shield_ledger.CausalRegimeShield
        b_series = pd.Series(
            [val for _, val in breadth_pairs],
            index=[dt for dt, _ in breadth_pairs],
            dtype=float,
        )
        shield = {'available': True, **CausalRegimeShield.decide_asof_tier(b_series)}
        shield['active_rule'] = 'G_BREADTH'
        shield['target_exposure_ratio'] = {0: 0.0, 1: 0.5, 2: 1.0}[int(shield['G_BREADTH'])]

    readiness = None
    if WEBUI_READINESS_JSON_PATH.is_file():
        try:
            cached = json.loads(WEBUI_READINESS_JSON_PATH.read_text(encoding='utf-8'))
            readiness = {
                'zero_peek_enforced': bool(cached.get('zero_peek_enforced', True)),
                'source': 'cached_gatekeeper',
                'latest_market_date': cached.get('latest_market_date'),
                'latest_market_breadth_ma20': cached.get('latest_market_breadth_ma20'),
                'prerequisites_ready': bool(cached.get('prerequisites_ready', False)),
                'checks': cached.get('checks') or {},
                'thresholds': cached.get('thresholds') or {},
                'progress': cached.get('progress') or {},
                'projection': cached.get('projection') or {},
            }
        except (OSError, json.JSONDecodeError):
            readiness = None
    if readiness is None:
        readiness = _zero_peek_fallback_readiness(dates_meta)

    v2_runs = []
    if DAILY_PREDICTION_ROOT.is_dir():
        for child in DAILY_PREDICTION_ROOT.iterdir():
            if not child.is_dir() or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', child.name):
                continue
            v2_sum = child / 'v2_dual_core' / 'summary.json'
            if not v2_sum.is_file():
                continue
            try:
                payload = json.loads(v2_sum.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError):
                continue
            if payload.get('status') == 'complete':
                pit_st = payload.get('pit_veto_status') or {}
                v2_runs.append({
                    'asof': child.name,
                    'status': payload.get('status'),
                    'eligible_count': int(payload.get('eligible_count', 0)),
                    'primary_signal': payload.get('primary_signal'),
                    'profiles': payload.get('profiles') or payload.get('pillars') or [],
                    'ensembles': payload.get('ensembles') or [],
                    'shield_tier': (payload.get('shield_status') or payload.get('shield') or {}).get('G_HYBRID_MIN'),
                    'pit_veto_enabled': bool(pit_st.get('enabled')),
                    'pit_veto_rate_pct': pit_st.get('veto_rate_pct'),
                })
    v2_runs.sort(key=lambda item: item['asof'], reverse=True)
    return jsonify({
        'zero_peek_enforced': True,
        'shield': shield,
        'readiness': readiness,
        'v3_delivery': {
            'available': bool(v3_meta),
            'completed_count': len(v3_meta),
            'completed_dates': [item['asof'] for item in v3_meta],
            'latest': v3_meta[0] if v3_meta else None,
        },
        'c2_enhanced': {
            'available': bool(dates_meta),
            'completed_count': len(dates_meta),
            'latest_asof': dates_meta[-1]['asof'] if dates_meta else None,
        },
        'v2_canary': {
            'available': bool(v2_runs),
            'completed_count': len(v2_runs),
            'completed_dates': [item['asof'] for item in v2_runs],
            'latest': v2_runs[0] if v2_runs else None,
        },
    })


def _available_v2_shadow_dates():
    items = []
    if not DAILY_PREDICTION_ROOT.is_dir():
        return items
    for child in DAILY_PREDICTION_ROOT.iterdir():
        if not child.is_dir() or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', child.name):
            continue
        v2_dir = child / 'v2_dual_core'
        sum_path = v2_dir / 'summary.json'
        if not (sum_path.is_file() and (v2_dir / 'ranking_v2.csv').is_file()):
            continue
        try:
            payload = json.loads(sum_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get('status') != 'complete':
            continue
        pit_st = payload.get('pit_veto_status') or {}
        shield_st = payload.get('shield_status') or payload.get('shield') or {}
        items.append({
            'asof': child.name,
            'status': payload.get('status'),
            'eligible_count': int(payload.get('eligible_count', 0)),
            'primary_signal': payload.get('primary_signal'),
            'shield_tier': shield_st.get('G_HYBRID_MIN'),
            'target_exposure_ratio': shield_st.get('target_exposure_ratio'),
            'pit_veto_enabled': bool(pit_st.get('enabled')),
            'pit_veto_rate_pct': pit_st.get('veto_rate_pct'),
        })
    items.sort(key=lambda item: item['asof'], reverse=True)
    return items


def _v2_shadow_dir(asof):
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(asof or '')):
        raise ValueError('日期格式必须为 YYYY-MM-DD')
    path = DAILY_PREDICTION_ROOT / str(asof) / 'v2_dual_core'
    sum_path = path / 'summary.json'
    rank_path = path / 'ranking_v2.csv'
    if not (sum_path.is_file() and rank_path.is_file()):
        raise FileNotFoundError(f'没有找到 {asof} 的 V2 双核影子落盘结果')
    summary = json.loads(sum_path.read_text(encoding='utf-8'))
    if summary.get('status') != 'complete':
        raise RuntimeError(f'{asof} 的 V2 影子任务尚未完成')
    return path, summary


@app.route('/api/v2-shadow/dates')
def v2_shadow_dates():
    items = _available_v2_shadow_dates()
    return jsonify({
        'dates': items,
        'latest': items[0]['asof'] if items else None,
    })


@app.route('/api/v2-shadow')
def v2_shadow_rankings():
    """Read-only view of Dual-Core V2 / G44 PIT Veto10 shadow picks & CAP2_INVVOL Top-10 basket."""
    try:
        dates = _available_v2_shadow_dates()
        asof = request.args.get('asof') or (dates[0]['asof'] if dates else None)
        if not asof:
            return jsonify({'error': '暂无已完成的 V2 双核影子落盘结果'}), 404
        path, summary = _v2_shadow_dir(asof)

        top10_doc = {}
        top10_path = path / 'top10_cap2_invvol.json'
        if top10_path.is_file():
            top10_doc = json.loads(top10_path.read_text(encoding='utf-8'))
        top10_items = []
        for item in top10_doc.get('top10') or []:
            row = dict(item)
            row['name'] = ranking_row_stock_name(row)
            top10_items.append(row)

        frame = pd.read_csv(path / 'ranking_v2.csv')
        all_sectors = sorted(
            value for value in frame['sector_label'].dropna().unique()
            if value and str(value).lower() != 'unknown'
        ) if 'sector_label' in frame.columns else []

        query = request.args.get('query', '').strip().lower()
        sector = request.args.get('sector', '').strip()
        size_group = request.args.get('size_group', '').strip()
        top_raw = request.args.get('top', '').strip()
        pool_raw = request.args.get('pool', '').strip()
        exclude_veto = request.args.get('exclude_veto', '').strip().lower() in ('1', 'true', 'yes')

        pool_symbols = []
        if pool_raw:
            for value in pool_raw.split(','):
                normalized = normalize_a_share_symbol(value.strip())
                if re.fullmatch(r'(sh|sz|bj)\.\d{6}', normalized):
                    pool_symbols.append(normalized)
            pool_symbols = list(dict.fromkeys(pool_symbols))
            if not pool_symbols:
                raise ValueError('自定义股池没有有效的 A 股代码')
            frame = frame[frame['code'].astype(str).str.lower().isin(pool_symbols)]

        if exclude_veto and 'p_g44_pit_veto_mask' in frame.columns:
            frame = frame[pd.to_numeric(frame['p_g44_pit_veto_mask'], errors='coerce').fillna(0.0) <= 0.5]
        if sector and 'sector_label' in frame.columns:
            frame = frame[frame['sector_label'].astype(str) == sector]
        if size_group and 'size_percentile' in frame.columns:
            sz_vals = pd.to_numeric(frame['size_percentile'], errors='coerce')
            if size_group == 'large':
                frame = frame[sz_vals >= 0.8]
            elif size_group == 'mid':
                frame = frame[(sz_vals >= 0.2) & (sz_vals < 0.8)]
            elif size_group == 'small':
                frame = frame[sz_vals < 0.2]
        if query:
            normalized = normalize_a_share_symbol(query)
            code_match = frame['code'].astype(str).str.lower().str.contains(
                re.escape(normalized if '.' in normalized else query), regex=True
            )
            names_series = frame['code'].astype(str).map(lambda c: str(ranking_row_stock_name({'code': c}) or '').lower())
            name_match = names_series.str.contains(re.escape(query), regex=True)
            frame = frame[code_match | name_match]

        if 'rank_primary' in frame.columns:
            frame = frame.sort_values(['rank_primary', 'code'], ascending=[True, True], kind='stable')
            if top_raw and not query and not pool_raw:
                top_n = int(top_raw)
                if top_n not in (10, 20, 50, 100):
                    raise ValueError('top 只支持 10、20、50、100')
                frame = frame[pd.to_numeric(frame['rank_primary'], errors='coerce') <= top_n]

        # Optional same-day V1 enrichment (close, predicted_return_d10, v1 rank) for unified comparison
        v1_lookup = {}
        v1_csv = DAILY_PREDICTION_ROOT / str(asof) / 'full_market' / 'ranking.csv'
        if v1_csv.is_file():
            try:
                v1_header = pd.read_csv(v1_csv, nrows=0).columns.tolist()
                v1_use = [c for c in ('code', 'close_asof', 'close', 'predicted_return_d10', 'rank_fused', 'rank_d10') if c in v1_header]
                if 'code' in v1_use:
                    v1_df = pd.read_csv(v1_csv, usecols=v1_use)
                    for rec in v1_df.to_dict('records'):
                        c_key = str(rec.get('code') or '')
                        if not c_key:
                            continue
                        r_val = rec.get('rank_fused') if pd.notna(rec.get('rank_fused')) else rec.get('rank_d10')
                        c_val = rec.get('close_asof') if 'close_asof' in rec and pd.notna(rec.get('close_asof')) else rec.get('close')
                        v1_lookup[c_key] = {
                            'close': float(c_val) if c_val is not None and pd.notna(c_val) else None,
                            'v1_d10': float(rec['predicted_return_d10']) if 'predicted_return_d10' in rec and pd.notna(rec['predicted_return_d10']) else None,
                            'v1_rank': int(r_val) if r_val is not None and pd.notna(r_val) else None,
                        }
            except (OSError, ValueError, KeyError):
                v1_lookup = {}

        for item in top10_items:
            v1_info = v1_lookup.get(str(item.get('code') or ''))
            if v1_info:
                item.update(v1_info)

        page = max(1, int(request.args.get('page', 1)))
        page_size = min(100, max(10, int(request.args.get('page_size', 50))))
        total = len(frame)
        start = (page - 1) * page_size
        page_frame = frame.iloc[start:start + page_size]

        keep_cols = [
            col for col in (
                'rank_primary',
                'code',
                'sector_label',
                'size_percentile',
                'vol20',
                'med_amt_20d',
                'primary_score',
                'rank_percentile_primary',
                'p_g44_pit_neut_ridge',
                'p_g44_pit_veto_mask',
                'W7_G40_G44_VETO10',
                'W5_LIGHT_NOG32_G40_FTMINI',
                'V21_G40_FTMINI_PLUS_MICRO36_10PCT',
            )
            if col in page_frame.columns
        ]
        page_frame = page_frame[keep_cols].replace({np.nan: None})
        rows = []
        for record in page_frame.to_dict('records'):
            clean = {
                key: (
                    None if value is None or (isinstance(value, float) and not np.isfinite(value))
                    else value.item() if isinstance(value, np.generic) else value
                )
                for key, value in record.items()
            }
            clean['name'] = ranking_row_stock_name(clean)
            veto_val = clean.get('p_g44_pit_veto_mask')
            clean['pit_vetoed'] = bool(veto_val is not None and float(veto_val) > 0.5)
            v1_info = v1_lookup.get(str(clean.get('code') or ''))
            if v1_info:
                clean.update(v1_info)
            rows.append(clean)

        return jsonify({
            'asof': asof,
            'status': summary.get('status'),
            'eligible_count': int(summary.get('eligible_count', 0)),
            'v1_c2_matched': int(summary.get('v1_c2_matched', 0)),
            'primary_signal': summary.get('primary_signal'),
            'profiles': summary.get('profiles') or [],
            'ensembles': summary.get('ensembles') or [],
            'shield_status': summary.get('shield_status') or {},
            'pit_veto_status': summary.get('pit_veto_status') or {'enabled': False},
            'exec_rule': top10_doc.get('exec_rule') or 'CAP2_INVVOL_STEP5_K10',
            'max_per_sector': top10_doc.get('max_per_sector', 2),
            'sizing_mode': top10_doc.get('sizing_mode') or 'inv_vol20',
            'top10': top10_items,
            'rows': rows,
            'sectors': all_sectors,
            'dates': dates,
            'page': page,
            'page_size': page_size,
            'total': total,
            'pages': max(1, (total + page_size - 1) // page_size),
        })
    except FileNotFoundError as exc:
        return jsonify({'error': str(exc)}), 404
    except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
        return jsonify({'error': str(exc)}), 400


@app.route('/api/v3-delivery/dates')
def v3_delivery_dates():
    items = _available_v3_delivery_dates()
    return jsonify({
        'dates': items,
        'latest': items[0]['asof'] if items else None,
    })


@app.route('/api/v3-delivery')
def v3_delivery_rankings():
    """Read-only view of 2027-01 V3 Formal Delivery (`G62_FULL + G44_PIT_Veto10`) rankings & Top-10 basket."""
    try:
        dates = _available_v3_delivery_dates()
        asof = request.args.get('asof') or (dates[0]['asof'] if dates else None)
        if not asof:
            return jsonify({'error': '暂无已完成的 V3 正式交付版数据'}), 404
        path, summary = _v3_delivery_dir(asof)

        top10_doc = {}
        top10_path = path / 'top10_cap2_invvol.json'
        if top10_path.is_file():
            top10_doc = json.loads(top10_path.read_text(encoding='utf-8'))
        top10_items = []
        for item in top10_doc.get('top10') or []:
            row = dict(item)
            row['name'] = ranking_row_stock_name(row)
            top10_items.append(row)

        frame = pd.read_csv(path / 'ranking_v3.csv')
        all_sectors = sorted(
            value for value in frame['sector_label'].dropna().unique()
            if value and str(value).lower() != 'unknown'
        ) if 'sector_label' in frame.columns else []

        query = request.args.get('query', '').strip().lower()
        sector = request.args.get('sector', '').strip()
        size_group = request.args.get('size_group', '').strip()
        top_raw = request.args.get('top', '').strip()
        pool_raw = request.args.get('pool', '').strip()
        exclude_veto = request.args.get('exclude_veto', '').strip().lower() in ('1', 'true', 'yes')

        pool_symbols = []
        if pool_raw:
            for value in pool_raw.split(','):
                normalized = normalize_a_share_symbol(value.strip())
                if re.fullmatch(r'(sh|sz|bj)\.\d{6}', normalized):
                    pool_symbols.append(normalized)
            pool_symbols = list(dict.fromkeys(pool_symbols))
            if not pool_symbols:
                raise ValueError('自定义股池没有有效的 A 股代码')
            frame = frame[frame['code'].astype(str).str.lower().isin(pool_symbols)].copy()
            if 'primary_score' in frame.columns:
                frame['primary_score'] = pd.to_numeric(frame['primary_score'], errors='coerce')
                frame = frame.sort_values(['primary_score', 'code'], ascending=[False, True], kind='stable').copy()
                frame['rank_full_market'] = frame.get('rank_primary')
                frame['rank_primary'] = np.arange(1, len(frame) + 1)

        if exclude_veto and 'p_g44_pit_veto_mask' in frame.columns:
            frame = frame[pd.to_numeric(frame['p_g44_pit_veto_mask'], errors='coerce').fillna(0.0) <= 0.5]
        if sector and 'sector_label' in frame.columns:
            frame = frame[frame['sector_label'].astype(str) == sector]
        if size_group and 'size_percentile' in frame.columns:
            sz_vals = pd.to_numeric(frame['size_percentile'], errors='coerce')
            if size_group == 'large':
                frame = frame[sz_vals >= 0.8]
            elif size_group == 'mid':
                frame = frame[(sz_vals >= 0.2) & (sz_vals < 0.8)]
            elif size_group == 'small':
                frame = frame[sz_vals < 0.2]
        if query:
            normalized = normalize_a_share_symbol(query)
            code_match = frame['code'].astype(str).str.lower().str.contains(
                re.escape(normalized if '.' in normalized else query), regex=True
            )
            names_series = frame['code'].astype(str).map(
                lambda c: str(ranking_row_stock_name({'code': c}) or '').lower()
            )
            name_match = names_series.str.contains(re.escape(query), regex=True)
            frame = frame[code_match | name_match]

        if 'rank_primary' in frame.columns:
            frame = frame.sort_values(['rank_primary', 'code'], ascending=[True, True], kind='stable')
            if top_raw and not query and not pool_raw:
                top_n = int(top_raw)
                if top_n not in (10, 20, 50, 100):
                    raise ValueError('top 只支持 10、20、50、100')
                frame = frame[pd.to_numeric(frame['rank_primary'], errors='coerce') <= top_n]

        c2_lookup = {}
        c2_csv = DAILY_PREDICTION_ROOT / str(asof) / 'full_market' / 'ranking.csv'
        if c2_csv.is_file():
            try:
                c2_hdr = pd.read_csv(c2_csv, nrows=0).columns.tolist()
                c2_use = [
                    c for c in (
                        'code', 'close_asof', 'close',
                        'predicted_return_d1', 'predicted_return_d10',
                        'rank_fused', 'rank_d10',
                    )
                    if c in c2_hdr
                ]
                if 'code' in c2_use:
                    c2_df = pd.read_csv(c2_csv, usecols=c2_use)
                    for rec in c2_df.to_dict('records'):
                        c_key = str(rec.get('code') or '')
                        if not c_key:
                            continue
                        r_val = rec.get('rank_fused') if pd.notna(rec.get('rank_fused')) else rec.get('rank_d10')
                        c_val = rec.get('close_asof') if 'close_asof' in rec and pd.notna(rec.get('close_asof')) else rec.get('close')
                        c2_lookup[c_key] = {
                            'c2_close': float(c_val) if c_val is not None and pd.notna(c_val) else None,
                            'c2_d1': float(rec['predicted_return_d1']) if 'predicted_return_d1' in rec and pd.notna(rec['predicted_return_d1']) else None,
                            'c2_d10': float(rec['predicted_return_d10']) if 'predicted_return_d10' in rec and pd.notna(rec['predicted_return_d10']) else None,
                            'c2_rank': int(r_val) if r_val is not None and pd.notna(r_val) else None,
                        }
            except (OSError, ValueError, KeyError):
                c2_lookup = {}

        for item in top10_items:
            c2_info = c2_lookup.get(str(item.get('code') or ''))
            if c2_info:
                if item.get('close') is None and c2_info.get('c2_close') is not None:
                    item['close'] = c2_info['c2_close']
                item['c2_d1'] = c2_info['c2_d1']
                item['c2_d10'] = c2_info['c2_d10']
                item['c2_rank'] = c2_info['c2_rank']

        page = max(1, int(request.args.get('page', 1)))
        page_size = min(100, max(10, int(request.args.get('page_size', 50))))
        total = len(frame)
        start = (page - 1) * page_size
        page_frame = frame.iloc[start:start + page_size]

        keep_cols = [
            col for col in (
                'rank_primary',
                'rank_full_market',
                'rank_backup',
                'code',
                'sector_label',
                'size_percentile',
                'close',
                'vol20',
                'med_amt_20d',
                'primary_score',
                'rank_percentile_primary',
                'p_g62_inst_full_ens',
                'p_g62_inst_gbdt_tri_ens',
                'p_g44_pit_neut_ridge',
                'p_g44_pit_veto_mask',
            )
            if col in page_frame.columns
        ]
        page_frame = page_frame[keep_cols].replace({np.nan: None})
        rows = []
        for record in page_frame.to_dict('records'):
            clean = {
                key: (
                    None if value is None or (isinstance(value, float) and not np.isfinite(value))
                    else value.item() if isinstance(value, np.generic) else value
                )
                for key, value in record.items()
            }
            clean['name'] = ranking_row_stock_name(clean)
            veto_val = clean.get('p_g44_pit_veto_mask')
            clean['pit_vetoed'] = bool(veto_val is not None and float(veto_val) > 0.5)
            c2_info = c2_lookup.get(str(clean.get('code') or ''))
            if c2_info:
                if clean.get('close') is None and c2_info.get('c2_close') is not None:
                    clean['close'] = c2_info['c2_close']
                clean['c2_d1'] = c2_info['c2_d1']
                clean['c2_d10'] = c2_info['c2_d10']
                clean['c2_rank'] = c2_info['c2_rank']
            rows.append(clean)

        return jsonify({
            'asof': asof,
            'status': summary.get('status'),
            'method': 'v3_delivery',
            'inference_backend': summary.get('inference_backend') or 'modal_gpu',
            'eligible_count': int(summary.get('eligible_count', 0)),
            'primary_signal': summary.get('primary_signal') or 'G62_FULL_G44_VETO10',
            'active_backbone': summary.get('active_backbone') or 'G62_FULL',
            'hot_backup_signal': summary.get('hot_backup_signal') or 'G62_GBDT_TRI_G44_VETO10',
            'shield_status': summary.get('shield_status') or {},
            'pit_veto_status': summary.get('pit_veto_status') or {'enabled': False},
            'exec_rule': top10_doc.get('exec_rule') or 'CAP2_INVVOL_STEP10_K10',
            'max_per_sector': top10_doc.get('max_per_sector', 2),
            'sizing_mode': top10_doc.get('sizing_mode') or 'inv_vol20',
            'pool_count': len(pool_symbols) if pool_raw else None,
            'top10': top10_items,
            'rows': rows,
            'sectors': all_sectors,
            'dates': dates,
            'page': page,
            'page_size': page_size,
            'total': total,
            'pages': max(1, (total + page_size - 1) // page_size),
        })
    except FileNotFoundError as exc:
        return jsonify({'error': str(exc)}), 404
    except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
        return jsonify({'error': str(exc)}), 400


def _clean_json_scalar(value):
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if not isinstance(value, (list, dict, tuple, set, str, bytes, bool)) and pd.isna(value):
        return None
    return value


def _annotate_c2_ranking(frame, fusion, has_fused):
    """Explain the published market ranks before applying pool, page or V3 health joins."""
    # Keep this separate: rank_d10 is reassigned inside custom pools.
    frame['rank_d10_market'] = frame['rank_d10']
    if 'score_hidden' in frame:
        hidden = pd.to_numeric(frame['score_hidden'], errors='coerce').replace([np.inf, -np.inf], np.nan)
        frame['rank_hidden'] = hidden.rank(ascending=False, method='average')
    else:
        frame['rank_hidden'] = None

    method = fusion.get('method')
    pit = fusion.get('pit_veto_status') or {}
    native_mask = 'p_g44_pit_veto_mask' in frame
    veto = pd.to_numeric(frame['p_g44_pit_veto_mask'], errors='coerce').gt(0.5) if native_mask else None
    applied = None
    if not has_fused:
        applied = False
    elif native_mask and 'score_val1e4' in frame and veto.any():
        # Historical enrichment updates the CSV, not the original FUSE_RIDGE_C2 summary.
        # A veto shifts the percentile down by 1; a health badge alone isn't proof.
        scores = pd.to_numeric(frame['score_fused'], errors='coerce')
        if scores[veto].le(0).all() and scores[~veto].gt(0).all():
            applied = True
        elif scores[veto].gt(0).all():
            applied = False
    elif isinstance(pit.get('enabled'), bool):
        applied = pit['enabled']
    elif method == 'FUSE_VAL_1E4_G44_VETO10':
        applied = True
    elif method in ('FUSE_RIDGE_C2', 'FUSE_VAL_1E4'):
        applied = False

    # score_fused can be a post-veto percentile (including negative values).
    # Only the unpenalized 50/50 score belongs in the 0–100 display column.
    if has_fused and 'score_val1e4' in frame:
        frame['score_composite'] = frame['score_val1e4']
    elif has_fused and applied is False:
        frame['score_composite'] = frame['score_fused']
    else:
        frame['score_composite'] = None
    return {
        'g44_applied': applied,
        'veto_count': (int(veto.sum()) if native_mask else pit.get('veto_count')) if applied else None,
        'health_source': 'c2' if native_mask else None,
    }


@app.route('/api/daily-rankings')
def daily_rankings():
    try:
        dates = _available_daily_prediction_dates()
        asof = request.args.get('asof') or (dates[0]['asof'] if dates else None)
        if not asof:
            return jsonify({'error': '暂无已完成的全市场预测'}), 404
        path, summary = _daily_prediction_dir(asof)
        frame = pd.read_csv(path / 'ranking.csv')
        frame = frame.replace({np.nan: None})
        query = request.args.get('query', '').strip().lower()
        sector = request.args.get('sector', '').strip()
        size_group = request.args.get('size_group', '').strip()
        top = request.args.get('top', '').strip()
        sort_mode = request.args.get('sort', 'fused').strip().lower()
        if sort_mode not in ('fused', 'c2'):
            raise ValueError('sort 只支持 fused 或 c2')
        has_fused = (
            {'rank_fused', 'score_fused'}.issubset(frame.columns)
            and pd.to_numeric(frame['score_fused'], errors='coerce').notna().any()
        )
        active_sort = 'fused' if (has_fused and sort_mode == 'fused') else 'c2'
        c2_ranking = _annotate_c2_ranking(frame, summary.get('fusion') or {}, has_fused)
        pool_raw = request.args.get('pool', '').strip()
        pool_symbols = []
        if pool_raw:
            for value in pool_raw.split(','):
                normalized = normalize_a_share_symbol(value.strip())
                if re.fullmatch(r'(sh|sz|bj)\.\d{6}', normalized):
                    pool_symbols.append(normalized)
            pool_symbols = list(dict.fromkeys(pool_symbols))
            if not pool_symbols:
                raise ValueError('自定义股池没有有效的 A 股代码')
        exclude_veto = request.args.get('exclude_veto', '').strip().lower() in ('1', 'true', 'yes')
        # Cross-reference PIT health from same-day V3 delivery if ranking.csv predates G44 columns
        if 'p_g44_pit_veto_mask' not in frame.columns:
            v3_csv = DAILY_PREDICTION_ROOT / str(asof) / 'v3_delivery' / 'ranking_v3.csv'
            if v3_csv.is_file():
                try:
                    v3_hdr = pd.read_csv(v3_csv, nrows=0).columns.tolist()
                    pit_cols = [c for c in ('code', 'p_g44_pit_veto_mask', 'p_g44_pit_neut_ridge') if c in v3_hdr]
                    if len(pit_cols) > 1:
                        pit_df = pd.read_csv(v3_csv, usecols=pit_cols)
                        frame = frame.merge(pit_df, on='code', how='left')
                        c2_ranking['health_source'] = 'v3'
                except (OSError, ValueError):
                    pass
        # The sector-constrained basket can contain stocks outside the first page.
        market_frame = frame
        if pool_raw:
            frame = frame[frame['code'].astype(str).str.lower().isin(pool_symbols)]
        if exclude_veto and 'p_g44_pit_veto_mask' in frame.columns:
            frame = frame[pd.to_numeric(frame['p_g44_pit_veto_mask'], errors='coerce').fillna(0.0) <= 0.5]
        if query:
            normalized = normalize_a_share_symbol(query)
            code_match = frame['code'].astype(str).str.lower().str.contains(
                re.escape(normalized if '.' in normalized else query), regex=True
            )
            names_series = frame['code'].astype(str).map(
                lambda c: str(ranking_row_stock_name({'code': c}) or '').lower()
            )
            name_match = names_series.str.contains(re.escape(query), regex=True)
            frame = frame[code_match | name_match]
        if sector:
            frame = frame[frame['sector_label'].astype(str) == sector]
        if size_group == 'large':
            frame = frame[pd.to_numeric(frame['size_percentile']) >= 0.8]
        elif size_group == 'mid':
            values = pd.to_numeric(frame['size_percentile'])
            frame = frame[(values >= 0.2) & (values < 0.8)]
        elif size_group == 'small':
            frame = frame[pd.to_numeric(frame['size_percentile']) < 0.2]
        top_n = None
        if top:
            top_n = int(top)
            if top_n not in (10, 20, 50, 100):
                raise ValueError('top 只支持 10、20、50、100')
        if pool_raw:
            # A pool is a new comparison universe, so its displayed rank is
            # relative to the selected stocks rather than the full market.
            frame = frame.sort_values(
                ['predicted_return_d10', 'code'], ascending=[False, True], kind='stable'
            ).copy()
            frame['rank_d10'] = np.arange(1, len(frame) + 1)
            if has_fused:
                frame['score_fused'] = pd.to_numeric(frame['score_fused'], errors='coerce')
                frame = frame.sort_values(
                    ['score_fused', 'code'], ascending=[False, True], kind='stable'
                ).copy()
                frame['rank_fused'] = np.arange(1, len(frame) + 1)
        if active_sort == 'fused':
            frame = frame.sort_values(
                ['score_fused', 'code'], ascending=[False, True], kind='stable'
            ).copy()
        else:
            frame = frame.sort_values(
                ['predicted_return_d10', 'code'], ascending=[False, True], kind='stable'
            ).copy()
        # Stock search should still find a match outside the selected Top N.
        rank_column = 'rank_fused' if active_sort == 'fused' else 'rank_d10'
        if top_n is not None and not query:
            frame = frame[pd.to_numeric(frame[rank_column]) <= top_n]
        page = max(1, int(request.args.get('page', 1)))
        page_size = min(100, max(10, int(request.args.get('page_size', 50))))
        total = len(frame)
        start = (page - 1) * page_size
        page_frame = frame.iloc[start:start + page_size]
        rows = []
        for record in page_frame.to_dict('records'):
            record['name'] = ranking_row_stock_name(record)
            veto_val = record.get('p_g44_pit_veto_mask')
            record['pit_vetoed'] = (
                bool(float(veto_val) > 0.5)
                if veto_val is not None and not (isinstance(veto_val, float) and not np.isfinite(veto_val))
                else False
            )
            rows.append({key: (
                None if value is None or (isinstance(value, float) and not np.isfinite(value))
                else value.item() if isinstance(value, np.generic) else value
            ) for key, value in record.items()})
        top10_c2 = []
        top10_c2_path = path / 'top10_c2_enhanced.json'
        if top10_c2_path.is_file():
            try:
                t10_doc = json.loads(top10_c2_path.read_text(encoding='utf-8'))
                items = t10_doc.get('top10') or []
                if t10_doc.get('asof', asof) != asof:
                    items = []
                fields = ['rank_d10_market', 'rank_hidden', 'score_composite', 'rank_fused',
                          'rank_percentile_fused', 'p_g44_pit_veto_mask', 'p_g44_pit_neut_ridge']
                item_codes = [item.get('code') for item in items if item.get('code')]
                matched = market_frame[market_frame['code'].isin(item_codes)]
                market = {row['code']: row for row in matched.to_dict('records')}
                for item in items:
                    it = {k: _clean_json_scalar(v) for k, v in item.items()}
                    source = market.get(it.get('code'), {})
                    for key in fields:
                        num_val = _json_number(source.get(key))
                        if num_val is not None:
                            it[key] = int(num_val) if key in ('rank_d10_market', 'rank_fused') else num_val
                    veto_num = _json_number(it.get('p_g44_pit_veto_mask'))
                    if veto_num is not None:
                        it['pit_vetoed'] = bool(veto_num > 0.5)
                    it['name'] = ranking_row_stock_name(it)
                    top10_c2.append(it)
            except (OSError, json.JSONDecodeError):
                top10_c2 = []
        sectors = sorted(
            value for value in market_frame['sector_label'].dropna().unique()
            if value and str(value).lower() != 'unknown'
        ) if 'sector_label' in market_frame.columns else []
        return jsonify({
            'asof': asof,
            'status': summary.get('status'),
            'method': 'c2_enhanced',
            'model': summary.get('model') or {},
            'fusion': summary.get('fusion'),
            'c2_ranking': c2_ranking,
            'regime': summary.get('regime'),
            'fusion_available': bool(has_fused),
            'sort': active_sort,
            'prediction_count': int(summary.get('prediction_count', 0)),
            'batch_count': int(summary.get('batch_count', 0)),
            'pool_count': len(pool_symbols) if pool_raw else None,
            'top10': top10_c2,
            'rows': rows,
            'sectors': sectors,
            'page': page,
            'page_size': page_size,
            'total': total,
            'pages': max(1, (total + page_size - 1) // page_size),
        })
    except FileNotFoundError as exc:
        return jsonify({'error': str(exc)}), 404
    except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
        return jsonify({'error': str(exc)}), 400


@app.route('/api/daily-rankings/consensus')
def daily_ranking_consensus():
    try:
        try:
            days = int(request.args.get('days', 3))
            top_n = int(request.args.get('top', 10))
        except (TypeError, ValueError):
            raise ValueError('days 和 top 必须是整数')
        if days not in (2, 3):
            raise ValueError('days 只支持 2 或 3')
        if top_n not in (10, 20, 50, 100):
            raise ValueError('top 只支持 10、20、50、100')

        method_mode = request.args.get('method', 'c2').strip().lower()
        if method_mode not in ('v3', 'c2', 'c2_enhanced'):
            raise ValueError('method 只支持 v3 或 c2_enhanced')

        if method_mode == 'v3':
            published_v3 = _available_v3_delivery_dates()
            if len(published_v3) < days:
                return jsonify({
                    'error': f'目前只有 {len(published_v3)} 个 V3 正式交付版交易日，无法比较最近 {days} 天'
                }), 404
            selected = published_v3[:days]
            day_rows = {}
            for item in selected:
                asof = item['asof']
                path, _ = _v3_delivery_dir(asof)
                frame = pd.read_csv(path / 'ranking_v3.csv')
                if 'code' not in frame.columns or 'rank_primary' not in frame.columns:
                    raise ValueError(f'{asof} 的 V3 排名文件缺少 code 或 rank_primary')
                frame['code'] = frame['code'].astype(str).str.strip().str.lower()
                frame['rank_value'] = pd.to_numeric(frame['rank_primary'], errors='coerce')
                frame = frame.dropna(subset=['rank_value'])
                frame = frame.sort_values(
                    ['rank_value', 'code'], ascending=[True, True], kind='stable'
                ).drop_duplicates('code', keep='first')
                frame = frame[frame['rank_value'] <= top_n]
                day_rows[asof] = frame.set_index('code', drop=False)

            latest_asof = selected[0]['asof']
            c2_d10_map = {}
            c2_csv = DAILY_PREDICTION_ROOT / str(latest_asof) / 'full_market' / 'ranking.csv'
            if c2_csv.is_file():
                try:
                    c2_df = pd.read_csv(c2_csv, usecols=['code', 'predicted_return_d10'])
                    c2_d10_map = dict(zip(c2_df['code'].astype(str).str.lower(), c2_df['predicted_return_d10']))
                except (OSError, ValueError):
                    c2_d10_map = {}

            common_codes = set.intersection(*(set(day_rows[item['asof']].index) for item in selected))
            rows = []
            for code in common_codes:
                entries = [
                    {'asof': item['asof'], 'rank': int(day_rows[item['asof']].loc[code]['rank_value'])}
                    for item in selected
                ]
                latest = day_rows[latest_asof].loc[code].to_dict()
                average_rank = sum(entry['rank'] for entry in entries) / len(entries)
                veto_v = latest.get('p_g44_pit_veto_mask')
                rows.append({
                    'code': code,
                    'name': ranking_row_stock_name(latest),
                    'sector_label': None if pd.isna(latest.get('sector_label')) else latest.get('sector_label'),
                    'latest_asof': latest_asof,
                    'latest_rank': int(latest['rank_value']),
                    'average_rank': round(average_rank, 2),
                    'ranks': entries,
                    'close_asof': _json_number(latest.get('close')),
                    'vol20': _json_number(latest.get('vol20')),
                    'pit_vetoed': bool(veto_v is not None and pd.notna(veto_v) and float(veto_v) > 0.5),
                    'predicted_return_d10': _json_number(c2_d10_map.get(code)),
                })
            rows.sort(key=lambda row: (row['average_rank'], row['latest_rank'], row['code']))
            return jsonify({
                'days': days,
                'top': top_n,
                'method': 'v3',
                'sort': 'v3_primary',
                'fusion_available': True,
                'dates': [item['asof'] for item in selected],
                'latest': latest_asof,
                'total': len(rows),
                'rows': rows,
            })

        sort_mode = request.args.get('sort', 'fused').strip().lower()
        if sort_mode not in ('fused', 'c2'):
            raise ValueError('sort 只支持 fused 或 c2')
        published = _available_daily_prediction_dates()
        if len(published) < days:
            return jsonify({
                'error': f'目前只有 {len(published)} 个已发布交易日，无法比较最近 {days} 天'
            }), 404
        selected = published[:days]

        day_frames = {}
        all_have_fused = True
        for item in selected:
            asof = item['asof']
            path, _ = _daily_prediction_dir(asof)
            frame = pd.read_csv(path / 'ranking.csv')
            if 'code' not in frame.columns or 'rank_d10' not in frame.columns:
                raise ValueError(f'{asof} 的排名文件缺少 code 或 rank_d10')
            if 'rank_fused' not in frame.columns:
                all_have_fused = False
            day_frames[asof] = frame

        active_sort = 'fused' if (all_have_fused and sort_mode == 'fused') else 'c2'
        rank_col = 'rank_fused' if active_sort == 'fused' else 'rank_d10'
        day_rows = {}
        for item in selected:
            asof = item['asof']
            frame = day_frames[asof].copy()
            frame['code'] = frame['code'].astype(str).str.strip().str.lower()
            frame['rank_value'] = pd.to_numeric(frame[rank_col], errors='coerce')
            frame = frame.dropna(subset=['rank_value'])
            frame = frame.sort_values(
                ['rank_value', 'code'], ascending=[True, True], kind='stable'
            ).drop_duplicates('code', keep='first')
            frame = frame[frame['rank_value'] <= top_n]
            day_rows[asof] = frame.set_index('code', drop=False)

        common_codes = set.intersection(*(
            set(day_rows[item['asof']].index) for item in selected
        ))
        rows = []
        for code in common_codes:
            entries = []
            for item in selected:
                record = day_rows[item['asof']].loc[code]
                entries.append({
                    'asof': item['asof'],
                    'rank': int(record['rank_value']),
                })
            latest = day_rows[selected[0]['asof']].loc[code].to_dict()
            average_rank = sum(entry['rank'] for entry in entries) / len(entries)
            rows.append({
                'code': code,
                'name': ranking_row_stock_name(latest),
                'sector_label': (
                    None if pd.isna(latest.get('sector_label')) else latest.get('sector_label')
                ),
                'latest_asof': selected[0]['asof'],
                'latest_rank': int(latest['rank_value']),
                'average_rank': round(average_rank, 2),
                'ranks': entries,
                'close_asof': _json_number(latest.get('close_asof')),
                'predicted_return_d10': _json_number(latest.get('predicted_return_d10')),
            })
        rows.sort(key=lambda row: (
            row['average_rank'], row['latest_rank'], row['code']
        ))
        return jsonify({
            'days': days,
            'top': top_n,
            'sort': active_sort,
            'fusion_available': bool(all_have_fused),
            'dates': [item['asof'] for item in selected],
            'latest': selected[0]['asof'],
            'total': len(rows),
            'rows': rows,
        })
    except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        return jsonify({'error': str(exc)}), 400


def _build_v3_only_detail(asof, normalized, v3_rec_raw, v3_info):
    chart_history = ranking_chart_history(normalized, asof)
    close_val = _json_number(v3_rec_raw.get('close')) if 'close' in v3_rec_raw else None
    if (close_val is None or close_val <= 0) and chart_history['history']:
        close_val = _json_number(chart_history['history'][-1].get('close'))
    sec_id = _json_number(v3_rec_raw.get('sector_id')) if 'sector_id' in v3_rec_raw else None
    return {
        'asof': asof,
        'code': normalized,
        'name': ranking_row_stock_name({'code': normalized}),
        'sector_id': int(sec_id) if sec_id is not None else None,
        'sector_label': str(v3_rec_raw.get('sector_label') or ''),
        'size_percentile': _json_number(v3_rec_raw.get('size_percentile')) if 'size_percentile' in v3_rec_raw else None,
        'close_asof': close_val,
        'has_c2_forecast': False,
        'predictions': [],
        'ranking': {},
        'model': {'model_release': 'v3-g62-g44-modal-gpu'},
        'history': chart_history['history'],
        'history_source': chart_history['history_source'],
        'history_note': chart_history['history_note'],
        'v3_delivery': v3_info,
    }


@app.route('/api/daily-rankings/<asof>/<symbol>')
def daily_ranking_detail(asof, symbol):
    try:
        normalized = normalize_a_share_symbol(symbol)
        if not re.fullmatch(r'(sh|sz|bj)\.\d{6}', normalized):
            raise ValueError('股票代码无效')

        v3_info = None
        v3_rec_raw = None
        v3_dir = DAILY_PREDICTION_ROOT / str(asof) / 'v3_delivery'
        v3_csv = v3_dir / 'ranking_v3.csv'
        v3_sum = v3_dir / 'summary.json'
        if v3_csv.is_file() and v3_sum.is_file():
            try:
                v3_meta = json.loads(v3_sum.read_text(encoding='utf-8'))
                if v3_meta.get('status') == 'complete':
                    v3_hdr = pd.read_csv(v3_csv, nrows=0).columns.tolist()
                    v3_cols = [
                        c for c in (
                            'code', 'sector_id', 'sector_label', 'size_percentile', 'close',
                            'rank_primary', 'rank_percentile_primary', 'primary_score',
                            'rank_backup', 'vol20', 'p_g44_pit_neut_ridge', 'p_g44_pit_veto_mask',
                        )
                        if c in v3_hdr
                    ]
                    v3_df = pd.read_csv(v3_csv, usecols=v3_cols)
                    v3_hit = v3_df[v3_df['code'].astype(str) == normalized]
                    if not v3_hit.empty:
                        v3_rec_raw = v3_hit.iloc[0].to_dict()
                        veto_v = _json_number(v3_rec_raw.get('p_g44_pit_veto_mask'))
                        rk_primary = _json_number(v3_rec_raw.get('rank_primary'))
                        rk_backup = _json_number(v3_rec_raw.get('rank_backup')) if 'rank_backup' in v3_rec_raw else None
                        v3_info = {
                            'primary_signal': v3_meta.get('primary_signal') or 'G62_FULL_G44_VETO10',
                            'active_backbone': v3_meta.get('active_backbone') or 'G62_FULL',
                            'eligible_count': int(v3_meta.get('eligible_count', 0)),
                            'rank_primary': int(rk_primary) if rk_primary is not None else None,
                            'rank_backup': int(rk_backup) if rk_backup is not None else None,
                            'rank_percentile_primary': _json_number(v3_rec_raw.get('rank_percentile_primary')),
                            'primary_score': _json_number(v3_rec_raw.get('primary_score')),
                            'vol20': _json_number(v3_rec_raw.get('vol20')) if 'vol20' in v3_rec_raw else None,
                            'pit_neut_ridge': _json_number(v3_rec_raw.get('p_g44_pit_neut_ridge')) if 'p_g44_pit_neut_ridge' in v3_rec_raw else None,
                            'pit_vetoed': bool(veto_v is not None and veto_v > 0.5),
                        }
            except (OSError, ValueError, json.JSONDecodeError):
                v3_info = None

        c2_available = True
        try:
            path, summary = _daily_prediction_dir(asof)
        except (FileNotFoundError, RuntimeError):
            c2_available = False
            if v3_info is None or v3_rec_raw is None:
                raise

        if not c2_available:
            return jsonify(_build_v3_only_detail(asof, normalized, v3_rec_raw, v3_info))

        ranking = pd.read_csv(path / 'ranking.csv')
        pool_raw = request.args.get('pool', '').strip()
        if pool_raw:
            pool_symbols = list(dict.fromkeys(
                normalize_a_share_symbol(value.strip())
                for value in pool_raw.split(',')
                if re.fullmatch(r'(sh|sz|bj)\.\d{6}', normalize_a_share_symbol(value.strip()))
            ))
            if not pool_symbols:
                raise ValueError('自定义股池没有有效的 A 股代码')
            ranking = ranking[ranking['code'].astype(str).str.lower().isin(pool_symbols)]
            ranking = ranking.sort_values(
                ['predicted_return_d10', 'code'], ascending=[False, True], kind='stable'
            ).copy()
            ranking['rank_d10'] = np.arange(1, len(ranking) + 1)
            if {'score_fused', 'rank_fused'}.issubset(ranking.columns):
                ranking['score_fused'] = pd.to_numeric(ranking['score_fused'], errors='coerce')
                ranking = ranking.sort_values(
                    ['score_fused', 'code'], ascending=[False, True], kind='stable'
                ).copy()
                ranking['rank_fused'] = np.arange(1, len(ranking) + 1)
        matches = ranking[ranking['code'] == normalized]
        if matches.empty:
            if v3_info is not None and v3_rec_raw is not None:
                return jsonify(_build_v3_only_detail(asof, normalized, v3_rec_raw, v3_info))
            return jsonify({'error': f'{normalized} 未进入 {asof} 预测截面'}), 404
        prediction = None
        with (path / 'predictions.jsonl').open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get('code') == normalized:
                    prediction = row
                    break
        if prediction is None:
            return jsonify({'error': f'{normalized} 缺少预测详情'}), 404
        rank = matches.iloc[0].to_dict()
        prediction['ranking'] = {
            key: _clean_json_scalar(value)
            for key, value in rank.items()
        }
        prediction['name'] = ranking_row_stock_name(rank)
        prediction['model'] = summary.get('model') or {}
        prediction['fusion'] = summary.get('fusion')
        prediction['regime'] = summary.get('regime')
        chart_history = ranking_chart_history(normalized, asof)
        prediction['history'] = chart_history['history']
        prediction['history_source'] = chart_history['history_source']
        prediction['history_note'] = chart_history['history_note']
        prediction['has_c2_forecast'] = True
        if v3_info is not None:
            prediction['v3_delivery'] = v3_info
        v2_dir = DAILY_PREDICTION_ROOT / str(asof) / 'v2_dual_core'
        v2_csv = v2_dir / 'ranking_v2.csv'
        v2_sum = v2_dir / 'summary.json'
        if v2_csv.is_file() and v2_sum.is_file():
            try:
                v2_meta = json.loads(v2_sum.read_text(encoding='utf-8'))
                if v2_meta.get('status') == 'complete':
                    v2_hdr = pd.read_csv(v2_csv, nrows=0).columns.tolist()
                    v2_cols = [c for c in ('code', 'rank_primary', 'rank_percentile_primary', 'primary_score', 'vol20', 'p_g44_pit_neut_ridge', 'p_g44_pit_veto_mask') if c in v2_hdr]
                    v2_df = pd.read_csv(v2_csv, usecols=v2_cols)
                    v2_hit = v2_df[v2_df['code'].astype(str) == normalized]
                    if not v2_hit.empty:
                        rec = v2_hit.iloc[0].to_dict()
                        veto_v = _json_number(rec.get('p_g44_pit_veto_mask'))
                        v2_rk = _json_number(rec.get('rank_primary'))
                        prediction['v2_shadow'] = {
                            'primary_signal': v2_meta.get('primary_signal'),
                            'eligible_count': int(v2_meta.get('eligible_count', 0)),
                            'rank_primary': int(v2_rk) if v2_rk is not None else None,
                            'rank_percentile_primary': _json_number(rec.get('rank_percentile_primary')),
                            'primary_score': _json_number(rec.get('primary_score')),
                            'vol20': _json_number(rec.get('vol20')),
                            'pit_neut_ridge': _json_number(rec.get('p_g44_pit_neut_ridge')) if 'p_g44_pit_neut_ridge' in rec else None,
                            'pit_vetoed': bool(veto_v is not None and veto_v > 0.5),
                        }
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        return jsonify(prediction)
    except FileNotFoundError as exc:
        return jsonify({'error': str(exc)}), 404
    except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
        return jsonify({'error': str(exc)}), 400


def _custom_pools_owner():
    user = session.get(SESSION_USER_KEY)
    cleaned = str(user).strip() if user else ''
    return f'user:{cleaned}' if cleaned else 'default'


def _normalize_pool_symbols(values):
    if isinstance(values, str):
        raw_items = re.split(r'[\s,，]+', values.strip())
    elif isinstance(values, list):
        raw_items = [str(item or '').strip() for item in values]
    else:
        raise ValueError('symbols 必须是股票代码数组')
    normalized = []
    for item in raw_items:
        code = normalize_a_share_symbol(item)
        if re.fullmatch(r'(sh|sz|bj)\.\d{6}', code):
            normalized.append(code)
    result = list(dict.fromkeys(normalized))
    if not result:
        raise ValueError('请至少填写一个有效的 A 股代码')
    return result


def _mutate_custom_pools(mutator=None):
    path = Path(CUSTOM_POOLS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + '.lock')
    owner = _custom_pools_owner()
    with lock_path.open('a+', encoding='utf-8') as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            data = {}
            if path.is_file():
                try:
                    loaded = json.loads(path.read_text(encoding='utf-8'))
                    if isinstance(loaded, dict) and isinstance(loaded.get('owners'), dict):
                        data = loaded
                except (OSError, json.JSONDecodeError):
                    data = {}
            owners = dict(data.get('owners') or {})
            pools = dict(owners.get(owner) or {})
            if mutator is None:
                return pools, owner
            updated = mutator(pools)
            owners[owner] = updated
            tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
            tmp.write_text(json.dumps({'owners': owners}, ensure_ascii=False, indent=2), encoding='utf-8')
            os.replace(tmp, path)
            return updated, owner
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@app.route('/api/custom-pools', methods=['GET', 'POST'])
def custom_pools():
    try:
        if request.method == 'GET':
            pools, owner = _mutate_custom_pools()
            return jsonify({'pools': pools, 'owner': owner})

        payload = request.get_json(silent=True) or {}
        if isinstance(payload.get('pools'), dict) and payload.get('merge'):
            incoming = payload['pools']

            def _merge(pools):
                merged = dict(pools)
                for raw_name, raw_symbols in incoming.items():
                    name = str(raw_name or '').strip()[:30]
                    if not name or name in merged:
                        continue
                    try:
                        merged[name] = _normalize_pool_symbols(raw_symbols)
                    except ValueError:
                        continue
                return merged

            pools, owner = _mutate_custom_pools(_merge)
            return jsonify({'pools': pools, 'owner': owner})

        name = str(payload.get('name') or '').strip()
        if not name:
            raise ValueError('请填写股池名称')
        if len(name) > 30:
            raise ValueError('股池名称不能超过 30 个字')
        original_name = str(payload.get('original_name') or '').strip()
        symbols = _normalize_pool_symbols(payload.get('symbols'))

        def _upsert(pools):
            next_pools = dict(pools)
            if original_name and original_name != name:
                next_pools.pop(original_name, None)
            next_pools[name] = symbols
            return next_pools

        pools, owner = _mutate_custom_pools(_upsert)
        return jsonify({'pools': pools, 'owner': owner})
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400


@app.route('/api/custom-pools/<path:name>', methods=['DELETE'])
def delete_custom_pool(name):
    target = str(name or '').strip()
    if not target:
        return jsonify({'error': '股池名称不能为空'}), 400

    def _remove(pools):
        next_pools = dict(pools)
        next_pools.pop(target, None)
        return next_pools

    pools, owner = _mutate_custom_pools(_remove)
    return jsonify({'pools': pools, 'owner': owner})


@app.route('/health')
def health():
    """Lightweight health endpoint for the reverse proxy and systemd checks."""
    return jsonify({
        'status': 'ok',
        'service': 'kronos-web',
        'backend': 'remote' if KRONOS_REMOTE_ONLY else KRONOS_INFERENCE_BACKEND,
        'model': KRONOS_MODEL_ID,
        'release': KRONOS_RELEASE_ID,
        'checkpoint': KRONOS_CHECKPOINT,
        'model_loaded': False if KRONOS_REMOTE_ONLY else predictor is not None,
    })


@app.route('/api/data-files')
def get_data_files():
    """Get available data file list"""
    data_files = load_data_files()
    return jsonify(data_files)


@app.route('/api/a-share/symbols')
def get_a_share_symbols():
    """Return the replaceable symbol-sector mapping used for autocomplete."""
    try:
        reference = load_sector_reference()
        result = [
            {
                'symbol': symbol,
                'latest_date': record['reference_date'],
                'sector_id': int(record['sector_id']),
                'sector_label': record['sector_label'],
            }
            for symbol, record in sorted(reference['symbols'].items())
        ]
        return jsonify({
            'symbols': result,
            'count': len(result),  # Backward compatibility for older web clients.
            'mapping_count': len(result),
            'mapping_reference_date': reference['date'].date().isoformat(),
            'sector_vocabulary_id': reference['vocabulary_id'],
            'training_panel_count': len(result),  # Backward compatibility.
            'market_scope': 'all-a-share',
        })
    except (FileNotFoundError, KeyError):
        # The production Oracle instance intentionally has no training dataset.
        return jsonify({
            'symbols': [], 'count': 0, 'mapping_count': 0,
            'mapping_reference_date': None, 'sector_vocabulary_id': None,
            'training_panel_count': 0,
            'market_scope': 'all-a-share',
            'message': '生产网关不保存训练面板，可直接输入股票代码',
        })
    except Exception as exc:
        return jsonify({'error': f'Failed to load A-share symbols: {exc}'}), 500


@app.route('/api/load-data', methods=['POST'])
def load_data():
    """Load data file"""
    try:
        data = request.get_json() or {}
        requested_symbol = normalize_a_share_symbol(data.get('symbol'))
        if requested_symbol and re.fullmatch(r'(sh|sz|bj)\.\d{6}', requested_symbol):
            config = AVAILABLE_MODELS[KRONOS_MODEL_KEY]
            try:
                latest = latest_prediction_inputs(
                    requested_symbol,
                    int(config['default_lookback']),
                    int(config['default_pred_len']),
                )
                frame = latest['context']
                return jsonify({
                    'success': True,
                    'data_info': {
                        'rows': len(frame),
                        'columns': list(frame.columns),
                        'start_date': pd.Timestamp(frame['timestamps'].min()).isoformat(),
                        'end_date': pd.Timestamp(frame['timestamps'].max()).isoformat(),
                        'symbol': requested_symbol,
                        'name': latest.get('stock_name'),
                        'size_percentile': float(latest['size_percentile']),
                        'size_reference_date': latest['size_reference_date'].isoformat(),
                        'sector_id': int(latest['sector_id']),
                        'sector_label': latest['sector_label'],
                        'sector_reference_date': (
                            latest['sector_reference_date'].isoformat()
                            if latest['sector_reference_date'] is not None else None
                        ),
                        'latest_close': float(frame['close'].iloc[-1]),
                        'latest_volume': float(frame['volume'].iloc[-1]),
                        'remote_only': not latest.get('in_local_panel', False),
                        'data_source': latest['data_source'],
                    },
                    'message': (
                        f'{requested_symbol} 已刷新至 '
                        f"{pd.Timestamp(frame['timestamps'].iloc[-1]):%Y-%m-%d}"
                    ),
                })
            except Exception:
                return jsonify({
                    'success': True,
                    'data_info': {
                        'rows': 0, 'columns': [], 'start_date': None, 'end_date': None,
                        'symbol': requested_symbol, 'name': None,
                        'size_percentile': None, 'sector_id': None, 'sector_label': None,
                        'latest_close': None, 'latest_volume': None,
                        'remote_only': True,
                    },
                    'message': f'{requested_symbol} 将在预测时刷新最新行情',
                })
        df, error, _, symbol = resolve_request_data(data)
        if error:
            if requested_symbol and re.fullmatch(r'(sh|sz|bj)\.\d{6}', requested_symbol):
                return jsonify({
                    'success': True,
                    'data_info': {
                        'rows': 0,
                        'columns': [],
                        'start_date': None,
                        'end_date': None,
                        'symbol': requested_symbol,
                        'size_percentile': None,
                        'sector_id': None,
                        'sector_label': None,
                        'latest_close': None,
                        'latest_volume': None,
                        'remote_only': True,
                    },
                    'message': f'{requested_symbol} 将在预测时通过 BaoStock 获取最新数据',
                })
            return jsonify({'error': error}), 400
        
        # Detect data time frequency
        def detect_timeframe(df):
            if len(df) < 2:
                return "Unknown"
            
            time_diffs = []
            for i in range(1, min(10, len(df))):  # Check first 10 time differences
                diff = df['timestamps'].iloc[i] - df['timestamps'].iloc[i-1]
                time_diffs.append(diff)
            
            if not time_diffs:
                return "Unknown"
            
            # Calculate average time difference
            avg_diff = sum(time_diffs, pd.Timedelta(0)) / len(time_diffs)
            
            # Convert to readable format
            if avg_diff < pd.Timedelta(minutes=1):
                return f"{avg_diff.total_seconds():.0f} seconds"
            elif avg_diff < pd.Timedelta(hours=1):
                return f"{avg_diff.total_seconds() / 60:.0f} minutes"
            elif avg_diff < pd.Timedelta(days=1):
                return f"{avg_diff.total_seconds() / 3600:.0f} hours"
            else:
                return f"{avg_diff.days} days"
        
        # Return data information
        asof = pd.Timestamp(df['timestamps'].iloc[-1])
        local_size = size_condition_from_local_frame(df, asof=asof)
        local_sector = sector_condition_from_local_frame(df, asof=asof)
        data_info = {
            'rows': len(df),
            'columns': list(df.columns),
            'start_date': df['timestamps'].min().isoformat() if 'timestamps' in df.columns else 'N/A',
            'end_date': df['timestamps'].max().isoformat() if 'timestamps' in df.columns else 'N/A',
            'price_range': {
                'min': float(df[['open', 'high', 'low', 'close']].min().min()),
                'max': float(df[['open', 'high', 'low', 'close']].max().max())
            },
            'prediction_columns': ['open', 'high', 'low', 'close'] + (['volume'] if 'volume' in df.columns else []),
            'timeframe': detect_timeframe(df),
            'symbol': symbol,
            'name': None,
            'size_percentile': local_size['size_percentile'] if local_size else None,
            'sector_id': local_sector['sector_id'] if local_sector else None,
            'sector_label': local_sector['sector_label'] if local_sector else None,
            'latest_close': float(df['close'].iloc[-1]),
            'latest_volume': float(df['volume'].iloc[-1]) if 'volume' in df.columns else None,
            'remote_only': False,
        }
        
        return jsonify({
            'success': True,
            'data_info': data_info,
            'message': f'{symbol} 历史数据已确认'
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to load data: {str(e)}'}), 500


@app.route('/api/a-share/rankings', methods=['POST'])
def a_share_rankings():
    """Collect a stock pool locally and forecast it with the selected backend."""
    try:
        data = request.get_json() or {}
        raw_symbols = data.get('symbols')
        if not isinstance(raw_symbols, list):
            return jsonify({'error': 'symbols 必须是股票代码数组'}), 400
        symbols = list(dict.fromkeys(normalize_a_share_symbol(value) for value in raw_symbols))
        if not 2 <= len(symbols) <= 12 or any(not value for value in symbols):
            return jsonify({'error': '批量预测需要 2 到 12 个有效股票代码'}), 400
        config = AVAILABLE_MODELS[KRONOS_MODEL_KEY]
        lookback = int(config['default_lookback'])
        pred_len = int(config['default_pred_len'])
        sample_count = int(data.get('sample_count', config['default_sample_count']))
        temperature = float(data.get('temperature', config['default_temperature']))
        top_p = float(data.get('top_p', config['default_top_p']))
        top_k = int(data.get('top_k', config['default_top_k']))
        backend = selected_backend(data.get('backend'))
        if backend not in ('local', 'remote'):
            return jsonify({'error': 'backend must be local or remote'}), 400
        batch = portfolio_ranking_batch(symbols, lookback, pred_len)
        feature_columns = ['open', 'high', 'low', 'close', 'volume', 'amount']
        inference_results = []
        if backend == 'remote':
            items = []
            for record in batch['records']:
                items.append({
                    'id': record['symbol'],
                    'data': [
                        {'timestamp': pd.Timestamp(row['timestamps']).isoformat(), **{
                            column: float(row[column]) for column in feature_columns
                        }} for _, row in record['context'].iterrows()
                    ],
                    'future_timestamps': [
                        pd.Timestamp(value).isoformat() for value in record['future_dates']
                    ],
                    'sector_id': int(record['sector_id']),
                    'size_percentile': float(record['size_percentile']),
                })
            remote = call_remote_inference({
                'items': items, 'pred_len': pred_len, 'sample_count': sample_count,
                'temperature': temperature, 'top_p': top_p, 'top_k': top_k,
            }, endpoint='predict-batch', expected_key='results')
            inference_results = remote['results']
            model_device = remote.get('meta', {}).get('model_device', 'remote')
        else:
            model_device = None
            for record in batch['records']:
                predictions, _, _, close_samples, model_device = local_inference(
                    record['context'], record['future_dates'], pred_len, temperature,
                    top_p, top_k, sample_count, record['sector_id'],
                    record['size_percentile'],
                )
                inference_results.append({
                    'id': record['symbol'],
                    'predictions': predictions,
                    'samples': {'close': close_samples.tolist()},
                })

        record_by_symbol = {record['symbol']: record for record in batch['records']}
        rankings = []
        for result in inference_results:
            record = record_by_symbol[result['id']]
            predictions = result['predictions']
            future_dates = pd.DatetimeIndex(record['future_dates'])
            pred_df = pd.DataFrame(predictions).set_index(future_dates)
            interval_df = pred_df[['close_p10', 'close_p50', 'close_p90']]
            latest_close = float(record['context']['close'].iloc[-1])
            close_samples = np.asarray(result['samples']['close'], dtype=np.float64)
            summary = forecast_return_summary(close_samples, latest_close)
            rankings.append({
                'symbol': result['id'],
                'name': (
                    None if record['stock_name'] and str(record['stock_name']).strip().lower() == result['id'].lower()
                    else record['stock_name']
                ),
                'latest_close': latest_close,
                'size_percentile': float(record['size_percentile']),
                'size_reference_date': record['size_reference_date'].isoformat(),
                'sector_id': int(record['sector_id']),
                'sector_label': record['sector_label'],
                'sector_reference_date': (
                    record['sector_reference_date'].isoformat()
                    if record['sector_reference_date'] is not None else None
                ),
                'data_source': record['data_source'], 'in_local_panel': record['in_local_panel'],
                'model_release': KRONOS_RELEASE_ID, 'model_checkpoint': KRONOS_CHECKPOINT,
                'latest_data_date': pd.Timestamp(record['context']['timestamps'].iloc[-1]).isoformat(),
                'forecast_start': future_dates[0].isoformat(),
                'forecast_end': future_dates[-1].isoformat(),
                'pred_len': pred_len, 'prediction_results': predictions,
                'chart': create_operational_chart(record['context'], pred_df, interval_df),
                'interval': {
                    'lower_quantile': 0.1, 'center_quantile': 0.5,
                    'upper_quantile': 0.9, 'sample_count': sample_count,
                },
                'final_close_p50': float(predictions[-1]['close_p50']),
                **summary,
            })
        rankings.sort(key=lambda row: row['predicted_return_p50'], reverse=True)
        batch_id = f"batch_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        for ranking in rankings:
            saved = save_prediction_record({
                **ranking,
                'backend': backend,
                'batch_id': batch_id,
                'prediction_type': f'批量排名 · 最新 {lookback} 个交易日 → 未来 {pred_len} 个交易日',
                'prediction_params': {
                    'lookback': lookback, 'pred_len': pred_len,
                    'temperature': temperature, 'top_p': top_p,
                    'sample_count': sample_count, 'symbol': ranking['symbol'],
                },
            })
            ranking['record_id'] = saved['record_id']
        return jsonify({
            'success': True, 'as_of_date': batch['as_of_date'].isoformat(),
            'rankings': rankings, 'sample_count': sample_count,
            'backend': backend, 'model_device': model_device, 'batch_id': batch_id,
            'message': f'已完成 {len(rankings)} 只股票的{"远端" if backend == "remote" else "本地"}批量预测',
        })
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception as exc:
        return jsonify({'error': f'批量预测失败: {exc}'}), 500

@app.route('/api/predict-history', methods=['POST'])
def predict_history():
    """Perform prediction"""
    try:
        if KRONOS_REMOTE_ONLY:
            return jsonify({'error': '生产网关仅支持 Modal 最新预测，不提供本地历史回测'}), 400
        data = request.get_json() or {}
        defaults = current_model_config or {}
        lookback = int(data.get('lookback', defaults.get('default_lookback', 400)))
        pred_len = int(data.get('pred_len', defaults.get('default_pred_len', 120)))
        
        # Get prediction quality parameters
        temperature = float(data.get('temperature', 1.0))
        top_p = float(data.get('top_p', 0.9))
        sample_count = int(data.get('sample_count', 1))
        
        df, error, source_path, symbol = resolve_request_data(data)
        if error:
            return jsonify({'error': error}), 400
        
        if len(df) < lookback + pred_len:
            return jsonify({'error': f'Insufficient data length, need at least {lookback + pred_len} rows'}), 400
        
        # Perform prediction
        if MODEL_AVAILABLE and predictor is not None:
            try:
                # Use real Kronos model
                # Keep the same six inputs used during training: OHLCV and amount.
                required_cols = ['open', 'high', 'low', 'close']
                if 'volume' in df.columns:
                    required_cols.append('volume')
                if 'amount' in df.columns:
                    required_cols.append('amount')
                
                # Process time period selection
                start_date = data.get('start_date')
                
                if start_date:
                    # Custom time period - fix logic: use data within selected window
                    start_dt = pd.to_datetime(start_date)
                    
                    # Find data after start time
                    mask = df['timestamps'] >= start_dt
                    time_range_df = df[mask]
                    
                    # Ensure sufficient data: lookback + pred_len
                    if len(time_range_df) < lookback + pred_len:
                        return jsonify({'error': f'Insufficient data from start time {start_dt.strftime("%Y-%m-%d %H:%M")}, need at least {lookback + pred_len} data points, currently only {len(time_range_df)} available'}), 400
                    
                    # Use first lookback data points within selected window for prediction
                    x_df = time_range_df.iloc[:lookback][required_cols]
                    x_timestamp = time_range_df.iloc[:lookback]['timestamps']
                    
                    # Use last pred_len data points within selected window as actual values
                    y_timestamp = time_range_df.iloc[lookback:lookback+pred_len]['timestamps']
                    
                    # Calculate actual time period length
                    start_timestamp = time_range_df['timestamps'].iloc[0]
                    end_timestamp = time_range_df['timestamps'].iloc[lookback+pred_len-1]
                    time_span = end_timestamp - start_timestamp
                    
                    prediction_type = f"Kronos model prediction (within selected window: first {lookback} data points for prediction, last {pred_len} data points for comparison, time span: {time_span})"
                else:
                    # Preserve the original comparison mode when no explicit date is selected.
                    x_df = df.iloc[:lookback][required_cols]
                    x_timestamp = df.iloc[:lookback]['timestamps']
                    y_timestamp = df.iloc[lookback:lookback+pred_len]['timestamps']
                    prediction_type = "Kronos model prediction (latest data)"

                context_frame = time_range_df if start_date else df
                signal_date = pd.Timestamp(context_frame.iloc[lookback - 1]['timestamps'])
                size_condition = size_condition_from_local_frame(context_frame, asof=signal_date)
                sector_condition = sector_condition_from_local_frame(context_frame, asof=signal_date)
                if size_condition is None:
                    return jsonify({'error': 'Beta V1.2 requires a point-in-time size_percentile'}), 400
                if sector_condition is None:
                    return jsonify({'error': 'Beta V1.2 requires a point-in-time sector label'}), 400
                size_percentile = size_condition['size_percentile']
                sector_id = sector_condition['sector_id']
                
                # Ensure timestamps are Series format, not DatetimeIndex, to avoid .dt attribute error in Kronos model
                if isinstance(x_timestamp, pd.DatetimeIndex):
                    x_timestamp = pd.Series(x_timestamp, name='timestamps')
                if isinstance(y_timestamp, pd.DatetimeIndex):
                    y_timestamp = pd.Series(y_timestamp, name='timestamps')
                
                _seed_inference(KRONOS_INFERENCE_SEED)
                pred_df = predictor.predict(
                    df=x_df,
                    x_timestamp=x_timestamp,
                    y_timestamp=y_timestamp,
                    pred_len=pred_len,
                    T=temperature,
                    top_p=top_p,
                    sample_count=sample_count,
                    sector_id=sector_id,
                    size_bucket=None,
                    size_percentile=size_percentile,
                )
                
            except Exception as e:
                return jsonify({'error': f'Kronos model prediction failed: {str(e)}'}), 500
        else:
            return jsonify({'error': 'Kronos model not loaded, please load model first'}), 400
        
        # Prepare actual data for comparison (if exists)
        actual_data = []
        actual_df = None
        
        if start_date:  # Custom time period
            # Fix logic: use data within selected window
            # Prediction uses first 400 data points within selected window
            # Actual data should be last 120 data points within selected window
            start_dt = pd.to_datetime(start_date)
            
            # Find data starting from start_date
            mask = df['timestamps'] >= start_dt
            time_range_df = df[mask]
            
            if len(time_range_df) >= lookback + pred_len:
                # Get last 120 data points within selected window as actual values
                actual_df = time_range_df.iloc[lookback:lookback+pred_len]
                
                for i, (_, row) in enumerate(actual_df.iterrows()):
                    actual_data.append({
                        'timestamp': row['timestamps'].isoformat(),
                        'open': float(row['open']),
                        'high': float(row['high']),
                        'low': float(row['low']),
                        'close': float(row['close']),
                        'volume': float(row['volume']) if 'volume' in row else 0,
                        'amount': float(row['amount']) if 'amount' in row else 0
                    })
        else:  # Latest data
            # Prediction uses first 400 data points
            # Actual data should be 120 data points after first 400 data points
            if len(df) >= lookback + pred_len:
                actual_df = df.iloc[lookback:lookback+pred_len]
                for i, (_, row) in enumerate(actual_df.iterrows()):
                    actual_data.append({
                        'timestamp': row['timestamps'].isoformat(),
                        'open': float(row['open']),
                        'high': float(row['high']),
                        'low': float(row['low']),
                        'close': float(row['close']),
                        'volume': float(row['volume']) if 'volume' in row else 0,
                        'amount': float(row['amount']) if 'amount' in row else 0
                    })
        
        # Create chart - pass historical data start position
        if start_date:
            # Custom time period: find starting position of historical data in original df
            start_dt = pd.to_datetime(start_date)
            mask = df['timestamps'] >= start_dt
            historical_start_idx = df[mask].index[0] if len(df[mask]) > 0 else 0
        else:
            # Latest data: start from beginning
            historical_start_idx = 0
        
        chart_json = create_prediction_chart(df, pred_df, lookback, pred_len, actual_df, historical_start_idx)
        
        # Backtest mode already has the exact future trading-day index.
        if len(y_timestamp) >= pred_len:
            future_timestamps = pd.DatetimeIndex(pd.to_datetime(y_timestamp.iloc[:pred_len]))
        else:
            future_timestamps = range(len(df), len(df) + pred_len)
        
        prediction_results = []
        for i, (_, row) in enumerate(pred_df.iterrows()):
            prediction_results.append({
                'timestamp': future_timestamps[i].isoformat() if i < len(future_timestamps) else f"T{i}",
                'open': float(row['open']),
                'high': float(row['high']),
                'low': float(row['low']),
                'close': float(row['close']),
                'volume': float(row['volume']) if 'volume' in row else 0,
                'amount': float(row['amount']) if 'amount' in row else 0
            })
        
        # Save prediction results to file
        try:
            save_prediction_results(
                file_path=source_path,
                prediction_type=prediction_type,
                prediction_results=prediction_results,
                actual_data=actual_data,
                input_data=x_df,
                prediction_params={
                    'lookback': lookback,
                    'pred_len': pred_len,
                    'temperature': temperature,
                    'top_p': top_p,
                    'sample_count': sample_count,
                    'start_date': start_date if start_date else 'latest',
                    'symbol': symbol,
                    'size_percentile': size_percentile,
                    'sector_id': sector_id,
                    'sector_label': sector_condition['sector_label'],
                    'model_key': current_model_key,
                }
            )
        except Exception as e:
            print(f"Failed to save prediction results: {e}")
        
        return jsonify({
            'success': True,
            'prediction_type': prediction_type,
            'chart': chart_json,
            'prediction_results': prediction_results,
            'actual_data': actual_data,
            'has_comparison': len(actual_data) > 0,
            'symbol': symbol,
            'size_percentile': size_percentile,
            'sector_id': sector_id,
            'sector_label': sector_condition['sector_label'],
            'model_key': current_model_key,
            'message': f'Prediction completed, generated {pred_len} prediction points' + (f', including {len(actual_data)} actual data points for comparison' if len(actual_data) > 0 else '')
        })
        
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/api/predict', methods=['POST'])
def predict_latest():
    """Refresh the selected stock and forecast the next trading days."""
    try:
        data = request.get_json() or {}
        backend = selected_backend(data.get('backend'))
        symbol = normalize_a_share_symbol(data.get('symbol'))
        if not symbol:
            return jsonify({'error': '请输入股票代码'}), 400

        config = AVAILABLE_MODELS[KRONOS_MODEL_KEY]
        lookback = int(config['default_lookback'])
        pred_len = int(config['default_pred_len'])
        temperature = float(data.get('temperature', config['default_temperature']))
        top_p = float(data.get('top_p', config['default_top_p']))
        top_k = int(data.get('top_k', config['default_top_k']))
        sample_count = int(data.get('sample_count', config['default_sample_count']))
        if not 5 <= sample_count <= 50:
            return jsonify({'error': 'sample_count 必须在 5 到 50 之间'}), 400

        inputs = latest_prediction_inputs(symbol, lookback, pred_len)
        context = inputs['context']
        future_dates = inputs['future_dates']
        size_percentile = inputs['size_percentile']
        sector_id = inputs['sector_id']

        feature_columns = ['open', 'high', 'low', 'close', 'volume', 'amount']
        x_df = context[feature_columns]
        y_timestamp = pd.Series(
            pd.to_datetime(future_dates).to_numpy(),
            name='timestamps',
        )
        remote_payload = {
            'data': [
                {'timestamp': pd.Timestamp(row['timestamps']).isoformat(), **{
                    column: float(row[column]) for column in feature_columns
                }}
                for _, row in context.iterrows()
            ],
            'future_timestamps': [pd.Timestamp(value).isoformat() for value in y_timestamp],
            'pred_len': pred_len,
            'temperature': temperature,
            'top_p': top_p,
            'top_k': top_k,
            'sample_count': sample_count,
            'sector_id': sector_id,
            'size_percentile': size_percentile,
        }
        if backend == 'remote':
            remote_result = call_remote_inference(remote_payload)
            prediction_results = remote_result['predictions']
            if len(prediction_results) != pred_len:
                raise RuntimeError(f'Unexpected prediction count from Modal: {len(prediction_results)}')
            pred_df = pd.DataFrame(prediction_results).set_index(pd.DatetimeIndex(y_timestamp))
            interval_df = pred_df[['close_p10', 'close_p50', 'close_p90']]
            close_samples = np.asarray(remote_result.get('samples', {}).get('close', []), dtype=np.float64)
            if close_samples.shape != (sample_count, pred_len):
                raise RuntimeError(f'Unexpected close sample shape from Modal: {close_samples.shape}')
            model_device = remote_result.get('meta', {}).get('model_device', 'remote')
        elif backend == 'local':
            prediction_results, pred_df, interval_df, close_samples, model_device = local_inference(
                context, future_dates, pred_len, temperature, top_p, top_k,
                sample_count, sector_id, size_percentile,
            )
        else:
            raise RuntimeError('backend must be local or remote')

        chart_json = create_operational_chart(
            context,
            pred_df,
            interval_df,
        )
        latest_date = pd.Timestamp(context['timestamps'].iloc[-1])
        latest_close = float(context['close'].iloc[-1])
        forecast_summary = forecast_return_summary(close_samples, latest_close)
        prediction_type = f'最新 {lookback} 个交易日 → 未来 {pred_len} 个交易日'
        return jsonify({
            'success': True,
            'symbol': symbol,
            'name': inputs['stock_name'],
            'model_key': current_model_key or KRONOS_MODEL_KEY,
            'model_release': KRONOS_RELEASE_ID,
            'model_checkpoint': KRONOS_CHECKPOINT,
            'model_device': model_device,
            'prediction_type': prediction_type,
            'lookback': lookback,
            'pred_len': pred_len,
            'latest_data_date': latest_date.isoformat(),
            'latest_close': latest_close,
            **forecast_summary,
            'forecast_start': pd.Timestamp(y_timestamp.iloc[0]).isoformat(),
            'forecast_end': pd.Timestamp(y_timestamp.iloc[-1]).isoformat(),
            'size_percentile': size_percentile,
            'size_percentile_asof': inputs['size_percentile_asof'].isoformat(),
            'size_reference_date': inputs['size_reference_date'].isoformat(),
            'size_source': inputs['size_source'],
            'estimated_market_cap': inputs['estimated_market_cap'],
            'sector_id': sector_id,
            'sector_label': inputs['sector_label'],
            'sector_reference_date': (
                inputs['sector_reference_date'].isoformat()
                if inputs['sector_reference_date'] is not None else None
            ),
            'sector_source': inputs['sector_source'],
            'in_local_panel': inputs['in_local_panel'],
            'data_source': inputs['data_source'],
            'calendar_source': inputs['calendar_source'],
            'refresh_error': inputs['refresh_error'],
            'chart': chart_json,
            'prediction_results': prediction_results,
            'interval': {
                'lower_quantile': 0.1,
                'center_quantile': 0.5,
                'upper_quantile': 0.9,
                'sample_count': sample_count,
            },
            'actual_data': [],
            'has_comparison': False,
            'record_id': save_prediction_record({
                'symbol': symbol,
                'name': inputs['stock_name'],
                'backend': backend,
                'prediction_type': prediction_type,
                'prediction_params': {
                    'lookback': lookback, 'pred_len': pred_len,
                    'temperature': temperature, 'top_p': top_p, 'top_k': top_k,
                    'sample_count': sample_count, 'symbol': symbol,
                },
                'latest_close': latest_close,
                'predicted_return_p50': forecast_summary['predicted_return_p50'],
                'chart': chart_json,
                'prediction_results': prediction_results,
                'actual_data': [],
                'lookback': lookback, 'pred_len': pred_len,
                'latest_data_date': latest_date.isoformat(),
                'forecast_start': pd.Timestamp(y_timestamp.iloc[0]).isoformat(),
                'forecast_end': pd.Timestamp(y_timestamp.iloc[-1]).isoformat(),
                'model_key': KRONOS_MODEL_KEY,
                'model_release': KRONOS_RELEASE_ID,
                'model_checkpoint': KRONOS_CHECKPOINT,
                'size_percentile': size_percentile,
                'size_percentile_asof': inputs['size_percentile_asof'].isoformat(),
                'size_reference_date': inputs['size_reference_date'].isoformat(),
                'sector_id': sector_id,
                'sector_label': inputs['sector_label'],
                'sector_reference_date': (
                    inputs['sector_reference_date'].isoformat()
                    if inputs['sector_reference_date'] is not None else None
                ),
                'data_source': inputs['data_source'],
                'in_local_panel': inputs['in_local_panel'],
                'interval': {'lower_quantile': 0.1, 'center_quantile': 0.5,
                             'upper_quantile': 0.9, 'sample_count': sample_count},
                'timing_signal': forecast_summary['timing_signal'],
            })['record_id'],
            'message': f'{symbol} 已使用截至 {latest_date:%Y-%m-%d} 的最新数据完成预测',
        })
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception as exc:
        return jsonify({'error': f'预测失败: {exc}'}), 500


@app.route('/api/load-model', methods=['POST'])
def load_model():
    """Load the Beta V1.2 candidate on the selected inference backend."""
    try:
        requested_backend = selected_backend((request.get_json(silent=True) or {}).get('backend'))
        if KRONOS_REMOTE_ONLY and requested_backend != 'remote':
            return jsonify({'error': '本部署仅支持 Modal 远端推理'}), 400
        if requested_backend == 'remote':
            return jsonify({
                'success': True,
                'message': 'Modal 远端模式已就绪，将在预测时按需启动',
                'model_info': {
                    'name': KRONOS_MODEL_ID,
                    'params': AVAILABLE_MODELS[KRONOS_MODEL_KEY]['params'],
                    'device': 'modal',
                    'backend': 'remote',
                    'release_id': KRONOS_RELEASE_ID,
                    'checkpoint': KRONOS_CHECKPOINT,
                    'num_sectors': KRONOS_NUM_SECTORS,
                    'use_size_percentile': True,
                },
            })
        device = ensure_model_loaded()
        model_config = AVAILABLE_MODELS[KRONOS_MODEL_KEY]
        return jsonify({
            'success': True,
            'message': f'模型已就绪，运行设备：{device}',
            'model_info': {
                'name': model_config['name'],
                'params': model_config['params'],
                'device': str(next(predictor.model.parameters()).device),
                'context_length': model_config['context_length'],
                'description': model_config['description'],
                'backend': 'local',
                'release_id': model_config['release_id'],
                'checkpoint': model_config['checkpoint'],
                'num_sectors': model_config['num_sectors'],
                'use_size_percentile': model_config['use_size_percentile'],
                'num_size_buckets': model_config.get('num_size_buckets', 0),
                'default_lookback': model_config.get('default_lookback', 400),
                'default_pred_len': model_config.get('default_pred_len', 120),
            }
        })
        
    except Exception as exc:
        return jsonify({'error': f'模型加载失败: {exc}'}), 500

@app.route('/api/available-models')
def get_available_models():
    """Get available model list"""
    return jsonify({
        'models': (
            {**AVAILABLE_MODELS, KRONOS_MODEL_KEY: {
                **AVAILABLE_MODELS[KRONOS_MODEL_KEY],
                'model_id': KRONOS_MODEL_ID,
                'tokenizer_id': f'{KRONOS_MODEL_ID}/tokenizer',
            }} if KRONOS_REMOTE_ONLY else AVAILABLE_MODELS
        ),
        'model_available': MODEL_AVAILABLE and not KRONOS_REMOTE_ONLY,
        'remote_only': KRONOS_REMOTE_ONLY,
        'recommended_model': KRONOS_MODEL_KEY,
        'recommended_device': 'modal' if KRONOS_REMOTE_ONLY else automatic_device(),
        'devices': {
            'cpu': True,
            'mps': bool(torch is not None and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()),
            'cuda': bool(torch is not None and torch.cuda.is_available()),
        },
    })

@app.route('/api/model-status')
def get_model_status():
    """Return the local or remote runtime status without loading a model."""
    if KRONOS_REMOTE_ONLY:
        return jsonify({
            'available': True,
            'loaded': True,
            'remote_only': True,
            'message': 'Modal 远端推理已就绪',
            'current_model': {
                'key': KRONOS_MODEL_ID,
                'device': 'modal',
                'release_id': KRONOS_RELEASE_ID,
                'checkpoint': KRONOS_CHECKPOINT,
            },
        })
    if MODEL_AVAILABLE:
        if predictor is not None:
            return jsonify({
                'available': True,
                'loaded': True,
                'message': '模型已就绪',
                'current_model': {
                    'key': current_model_key,
                    'name': (current_model_config or {}).get('name', predictor.model.__class__.__name__),
                    'device': str(next(predictor.model.parameters()).device),
                    'release_id': (current_model_config or {}).get('release_id'),
                    'checkpoint': (current_model_config or {}).get('checkpoint'),
                    'num_sectors': (current_model_config or {}).get('num_sectors', 0),
                    'use_size_percentile': (current_model_config or {}).get('use_size_percentile', False),
                    'num_size_buckets': (current_model_config or {}).get('num_size_buckets', 0),
                }
            })
        else:
            return jsonify({
                'available': True,
                'loaded': False,
                'message': '模型等待自动加载',
                'recommended_device': automatic_device(),
            })
    else:
        return jsonify({
            'available': False,
            'loaded': False,
            'message': 'Kronos model library not available, please install related dependencies'
        })

def _auto_preload_stock_name_cache():
    """Load on-disk names when a Gunicorn worker imports this module."""
    if os.getenv('KRONOS_STOCK_NAME_PRELOAD', '1').lower() in ('0', 'false', 'no'):
        return
    if 'pytest' in sys.modules:
        return
    try:
        preload_stock_name_cache()
    except Exception:
        return


_auto_preload_stock_name_cache()


if __name__ == '__main__':
    print("Starting Kronos Web UI...")
    print(f"Model availability: {MODEL_AVAILABLE}")
    if MODEL_AVAILABLE:
        print("Tip: You can load Kronos model through /api/load-model endpoint")
    else:
        print("Tip: Will use simulated data for demonstration")
    
    debug = os.getenv('FLASK_DEBUG', '0') == '1'
    app.run(debug=debug, host='0.0.0.0', port=7070)
