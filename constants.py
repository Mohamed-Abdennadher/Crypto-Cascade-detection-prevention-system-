"""CASCADE constants — single source of truth for all protocol parameters.

Source: Formulas doc v2.2, Section 6 (Constants & Parameters)
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# 6.1 Aave V3 Protocol Constants
# ---------------------------------------------------------------------------

LT_WETH = 0.80
LT_WBTC = 0.75
LT_USDC = 0.80
LT_DAI = 0.80
LT_USDT = 0.80
# NOTE: Aave V3 doesn't natively list SOL (it's not an Ethereum asset) -- this
# threshold/bonus pair is a modeling assumption for this simulation, chosen
# in line with WETH's volatile-asset treatment rather than WBTC's. Confirm
# against whatever real protocol/market this is meant to represent.
LT_SOL = 0.75

LTV_WETH = 0.80
LTV_WBTC = 0.73
LTV_STABLE = 0.80
LTV_SOL = 0.70

BONUS_WETH = 0.05
BONUS_WBTC = 0.10
BONUS_STABLE = 0.05
BONUS_SOL = 0.075

CLOSE_FACTOR_PARTIAL = 0.50
CLOSE_FACTOR_FULL = 1.00
MIN_POSITION_SIZE = 2000.0

HF_LIQUIDATION = 1.0
HF_FULL_LIQUIDATION = 0.95
HF_ALERT = 1.10

FLASH_LOAN_FEE = 0.0009


def get_bonus_rate(collateral_asset: str) -> float:
    asset = collateral_asset.upper()
    if asset == "WBTC":
        return BONUS_WBTC
    if asset in ("SOL", "WSOL"):
        return BONUS_SOL
    if asset in ("USDC", "DAI", "USDT"):
        return BONUS_STABLE
    return BONUS_WETH


def get_liquidation_threshold(collateral_asset: str) -> float:
    asset = collateral_asset.upper()
    if asset == "WBTC":
        return LT_WBTC
    if asset in ("SOL", "WSOL"):
        return LT_SOL
    if asset in ("USDC", "DAI", "USDT"):
        return LT_USDC
    return LT_WETH


get_lt_rate = get_liquidation_threshold


# ---------------------------------------------------------------------------
# Fix 5 — Asset symbol normalisation
# ---------------------------------------------------------------------------

SYMBOL_MAP = {
    "WBTC":    "BTC-USDT",
    "WETH":    "ETH-USDT",
    "BTC":     "BTC-USDT",
    "ETH":     "ETH-USDT",
    "SOL":     "SOL-USDT",
    "AAVE":    "AAVE-USDT",
    "USDC":    "USDC-USDT",
    "DAI":     "DAI-USDT",
}


def normalize_symbol(raw: str) -> str:
    """Normalise a raw asset symbol to its canonical trading-pair string."""
    return SYMBOL_MAP.get(raw.upper(), raw.upper())


def close_factor(
    health_factor: float,
    position_value: float,
    min_position_size: float = MIN_POSITION_SIZE,
) -> float:
    """
    Close Factor (Section 2.2):
    HF <= 0.95 or position <= $2,000 -> 100% (full liquidation)
    HF > 0.95 and position > $2,000 -> 50% (partial liquidation)
    """
    if health_factor <= HF_FULL_LIQUIDATION or position_value <= min_position_size:
        return CLOSE_FACTOR_FULL
    return CLOSE_FACTOR_PARTIAL


def seized_collateral_value(
    debt: float,
    health_factor: float,
    position_value: float,
    collateral_asset: str,
) -> float:
    """
    Seized Collateral (Section 2.5):
    Calculates what liquidators actually seize and dump onto the market,
    accounting for close factor and liquidation bonus (NOT raw posted collateral).
    """
    debt_repaid = debt * close_factor(health_factor, position_value)
    bonus_rate = get_bonus_rate(collateral_asset)
    return debt_repaid * (1.0 + bonus_rate)


# ---------------------------------------------------------------------------
# 6.2 Gas & Transaction Costs
# ---------------------------------------------------------------------------

GAS_UNITS_LIQUIDATION = 300_000

GAS_GWEI_LOW = 10
GAS_GWEI_NORMAL = 30
GAS_GWEI_HIGH = 100
GAS_GWEI_CRITICAL = 200


def gas_cost_usd(gas_units: int, gas_price_gwei: float, eth_price: float) -> float:
    return gas_units * (gas_price_gwei * 1e-9) * eth_price


def is_liquidation_profitable(
    debt: float, bonus_rate: float, gas_price_gwei: float, eth_price: float
) -> bool:
    gross = debt * bonus_rate
    gas = gas_cost_usd(GAS_UNITS_LIQUIDATION, gas_price_gwei, eth_price)
    flash_fee = debt * FLASH_LOAN_FEE
    return (gross - gas - flash_fee) > (gas * 2)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 6.3 Agent Parameters & Thresholds
# ---------------------------------------------------------------------------

import logging
_logger = logging.getLogger("cascade.constants")

VELOCITY_THRESHOLD = 0.02
VOLUME_SPIKE_THRESHOLD = 1.5
PATTERN_LOOKBACK = 20
PRICE_POLL_INTERVAL_SEC = 20

CLUSTER_RADIUS_USD = 500.0
WHALE_THRESHOLD_USD = 1_000_000.0
ALERT_THRESHOLD_HF = 1.15
LIQUIDATION_HF = 1.00
DEATH_QUEUE_BUFFER_PCT = 0.10
LOAN_SYNC_INTERVAL_SEC = 300

RE_ALERT_PRICE_DELTA_PCT = 0.03
ALERT_COOLDOWN_TICKS = 5

# Periodic heartbeat / routine-scan intervals (in ticks)
ORACLE_HEARTBEAT_INTERVAL = 3       # Oracle publishes status_update every 3 ticks even if regime is unchanged
UNDERTAKER_ROUTINE_INTERVAL = 20    # Undertaker scans loan book every 20 ticks proactively

POPULATION_SIZE = 200
AGGRESSION_MEAN = 50.0
AGGRESSION_STD = 20.0
MIN_PROFIT_MARGIN = 0.05

SAFETY_MULTIPLIER = 2.0
AIR_POCKET_THRESHOLD = 0.05
DEPTH_POLL_INTERVAL_SEC = 60

EMERGENCY_THRESHOLD = 50  # Fixed: spec says 70, but code checks < 50
TRUST_DECAY = 0.95


# ---------------------------------------------------------------------------
# Symbol Normalization
# ---------------------------------------------------------------------------

BASE_TO_CANONICAL = {
    "BTC": "WBTC",
    "WBTC": "WBTC",
    "ETH": "WETH",
    "WETH": "WETH",
    "SOL": "SOL",
    "USDC": "USDC",
    "USDT": "USDT",
    "DAI": "DAI",
}


def normalize_symbol(symbol: str) -> str:
    """
    Normalizes trading pair symbols (e.g. 'BTC-USDT', 'BTC/USDT', 'BTC_USDT')
    or raw asset names to canonical database collateral assets (e.g. 'WBTC', 'WETH').

    Raises ValueError on empty or invalid input.
    Logs warning if base asset is unmapped.
    """
    if not symbol or not isinstance(symbol, str) or not symbol.strip():
        raise ValueError(f"Invalid empty or non-string symbol provided: {symbol!r}")

    clean = symbol.strip().upper()

    # If it's already a recognized direct canonical asset
    if clean in BASE_TO_CANONICAL:
        return BASE_TO_CANONICAL[clean]

    # Split on standard pair delimiters: '-', '/', '_'
    for delimiter in ("-", "/", "_"):
        if delimiter in clean:
            base = clean.split(delimiter)[0]
            if base in BASE_TO_CANONICAL:
                return BASE_TO_CANONICAL[base]
            _logger.warning(
                f"Unmapped base asset '{base}' extracted from pair '{symbol}'. Passthrough as '{base}'."
            )
            return base

    _logger.warning(f"Unmapped asset symbol '{symbol}'. Passthrough as '{clean}'.")
    return clean


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

DB_POOL_MIN_CONN = 1
DB_POOL_MAX_CONN = 10


# ---------------------------------------------------------------------------
# HTTP / Ingestion
# ---------------------------------------------------------------------------

HTTP_TIMEOUT_SEC = 10
MAX_RETRIES = 5
BASE_BACKOFF_SEC = 2.0


# ---------------------------------------------------------------------------
# Synthetic Data / Test Seeding
# ---------------------------------------------------------------------------

SEED_ASSETS = ["WETH", "WBTC", "SOL", "USDC"]

SEED_PRICE_WETH = 3200.0
SEED_PRICE_WBTC = 98000.0
SEED_PRICE_SOL = 220.0   # matches the pre-crash range in oct2025_flash_crash_binance_1m.csv
SEED_PRICE_USDC = 1.0

SEED_VOLUME_WETH = 1_500_000_000.0
SEED_VOLUME_WBTC = 800_000_000.0
SEED_VOLUME_SOL = 400_000_000.0
SEED_VOLUME_USDC = 2_000_000_000.0

SEED_NUM_LOANS = 20
SEED_COLLATERAL_MIN = 1.0
SEED_COLLATERAL_MAX = 50.0
SEED_LTV_MIN = 0.65
SEED_LTV_MAX = 0.78
SEED_LTV_SAFETY_MARGIN = 0.95  # Ensures generated LTV stays below LT
SEED_DEBT_ASSET = "USDC"

DEATH_QUEUE_PRICE_BUFFER = 0.90  # Section 4.2 Tool 3

SEED_PRICES = {
    "WETH": SEED_PRICE_WETH,
    "WBTC": SEED_PRICE_WBTC,
    "SOL": SEED_PRICE_SOL,
    "USDC": SEED_PRICE_USDC,
}

SEED_VOLUMES = {
    "WETH": SEED_VOLUME_WETH,
    "WBTC": SEED_VOLUME_WBTC,
    "SOL": SEED_VOLUME_SOL,
    "USDC": SEED_VOLUME_USDC,
}


# ---------------------------------------------------------------------------
# CoinGecko Oracle Configuration
# ---------------------------------------------------------------------------


# CoinGecko identifies coins by slug, not ticker symbol.
ASSET_TO_COINGECKO_ID = {
    "WETH": "ethereum",
    "WBTC": "wrapped-bitcoin",
    "SOL": "solana",
    "USDC": "usd-coin",
    "DAI": "dai",
    "USDT": "tether",
}

# Seconds to sleep between assets in a batch poll loop.
# Keeps us well under the free-tier ~10-30 calls/min limit.
INTER_ASSET_SLEEP_SEC = 1.5

# Minimum price change (fractional) required to write a new tick.
# 0.001 = 0.1%. During flat markets this cuts DB writes by ~80%.
PRICE_CHANGE_THRESHOLD = 0.001

# ---------------------------------------------------------------------------
# Oracle Agent Constants
# ---------------------------------------------------------------------------

SYMBOL = "SOL"
COINGECKO_ID = "solana"

# Derived fallback used anywhere an agent needs *a* sane starting/default
# price before Oracle has synced real data (e.g. GeneralAgent.__init__,
# UndertakerAgent.__init__, VultureAgent.__init__, get_state_snapshot
# defaults). Previously these were hardcoded to 96000.0 (BTC-scale)
# independent of whatever SYMBOL actually is -- deriving it here means a
# future asset change only has to happen in one place instead of being
# re-discovered in every agent file again.
DEFAULT_PRICE_FALLBACK = SEED_PRICES.get(normalize_symbol(SYMBOL), 100.0)

KUCOIN_BASE = "https://api.kucoin.com"
COINGECKO_BASE = "https://api.coingecko.com/api/v3"

TICK_SECONDS = 3
KLINE_REFRESH_SECONDS = 300
COINGECKO_REFRESH_SECONDS = 300
KLINE_WINDOW = 24
TRADE_WINDOW = 100

VELOCITY_FLAT = 0.0005
VELOCITY_NOTABLE = 0.0020
VELOCITY_SHARP = 0.0075
VOLUME_RATIO_HIGH = 5.0
VOLUME_RATIO_LOW = 0.7
DIVERGENCE_MANIPULATION_PCT = 0.35

CONF_PRIOR_ALPHA = 1
CONF_PRIOR_BETA = 1
RESOLVE_AFTER_TICKS = 10

# --- Required by OracleCalculator (oracle_calculator_final.py) ---
#
# Velocity regression windows (in ticks). FAST_WINDOW drives the primary
# velocity/classification signal; SLOW_WINDOW is only used as an internal
# confirmation/debug signal (self.slow_velocity) and does not gate
# anything on its own.
FAST_WINDOW = 3
SLOW_WINDOW = 8

# Trailing window (in bars) used to compute the volume baseline via a
# robust median, so a couple of spikes can't permanently distort it.
BASELINE_WINDOW = 20

# While a crisis (panic/manipulation/slow_bleed) is active, freeze the
# volume baseline instead of letting it drift up on the crisis's own huge
# volume - prevents inflated "manipulation" false-positives right after a
# crisis resolves.
FREEZE_BASELINE_DURING_CRISIS = True

# Slow-bleed detection: short cumulative-return window, majority-down bars.
BLEED_WINDOW = 5
BLEED_CUM_RETURN_PCT = -0.012
BLEED_MIN_DOWN_BAR_RATIO = 0.6

# Crisis regime tracking (panic/manipulation -> recovery -> normal_volatility).
MIN_CRISIS_DRAWDOWN_PCT = 0.03   # ignore crises too small to bother tracking
RECOVERY_RETRACE_PCT = 0.15      # retrace fraction of the drawdown to call it a recovery
RECOVERY_CONFIRM_TICKS = 1       # consecutive opposite-direction ticks to confirm recovery
STABLE_CONFIRM_TICKS = 3         # consecutive calm ticks to exit recovery -> normal_volatility

# How far back (in ticks) to scan for the true pre-crisis local extreme when
# a fresh panic/manipulation/cascade regime is confirmed. Needs to be
# meaningfully larger than FAST_WINDOW/SLOW_WINDOW: by the time a crisis is
# confirmed (SHARP_CONFIRM_TICKS bars in), the crash is already a few ticks
# old, so a short lookback would anchor to an already-depressed price and
# understate the real drawdown. At TICK_SECONDS=3 this covers ~96s, which
# should comfortably span the runway of a typical crash in this dataset --
# tune against oct2025_flash_crash_binance_1m.csv if crashes run longer.
ANCHOR_LOOKBACK_WINDOW = 32

# How close price must get back to the pre-crisis anchor (as a fraction of
# the anchor price) before "recovery" is allowed to fully exit to
# normal_volatility. Velocity going flat alone isn't enough -- a price that
# crashed and then went flat *at the bottom* shouldn't count as "normal".
NORMAL_RESUME_PCT = 0.03

# Sharp-move confirmation, to kill single-bar noise before calling a fresh
# panic/manipulation regime, and before re-arming out of a recovery bounce
# back into the original crisis direction.
SHARP_CONFIRM_TICKS = 2
REARM_CONFIRM_TICKS = 3

# Flicker guard: how many consecutive ticks of a calmer reading are needed
# before the classifier actually commits to dropping OUT of slow_bleed back
# down to normal_volatility. Entering slow_bleed is still immediate/fast;
# only the exit needs this confirmation.
MIN_DWELL_TICKS = 3

# Intrabar "air pocket" wick detection: a bar whose high/low range is wide
# relative to its open, but whose open/close body is small relative to
# that range (price wicked hard and mostly came back).
WICK_RANGE_PCT = 0.01        # min intrabar (high-low)/open to consider
WICK_BODY_RATIO_MAX = 0.3    # max body/range ratio to still count as a wick


# ============================================================================
# 6.4 Market Classifications (Added for all agents)
# ============================================================================

# Complete list of valid market regimes
CLASSIFICATIONS = [
    "flat",              # No significant movement
    "normal_volatility", # Normal market activity
    "slow_bleed",        # Gradual decline
    "recovery",          # Bouncing back
    "panic",             # Rapid drop with volume
    "manipulation",      # Suspicious low-volume move
    "cascade"            # Self-reinforcing liquidation
]

# Classification severity levels (higher = more severe)
CLASSIFICATION_SEVERITY = {
    "flat": 0,
    "normal_volatility": 1,
    "slow_bleed": 2,
    "recovery": 2,
    "manipulation": 3,
    "panic": 4,
    "cascade": 5,
}

# Classification groups for different contexts
CRISIS_CLASSIFICATIONS = ["cascade", "panic", "manipulation"]
WARNING_CLASSIFICATIONS = ["slow_bleed"]
STABLE_CLASSIFICATIONS = ["flat", "normal_volatility", "recovery"]

# Human-readable descriptions
CLASSIFICATION_DESCRIPTIONS = {
    "flat": "Market is flat with no significant movement",
    "normal_volatility": "Market is moving normally within expected ranges",
    "slow_bleed": "Gradual price erosion over time - watch for acceleration",
    "recovery": "Price is recovering from a previous drop",
    "panic": "Rapid price drop on high volume - potential cascade trigger",
    "manipulation": "Suspicious price movement on thin volume - likely manipulation",
    "cascade": "⚠️ Self-reinforcing liquidation cascade in progress - CRITICAL"
}

# Default classification
DEFAULT_CLASSIFICATION = "normal_volatility"

# Map of classification aliases (for normalization)
CLASSIFICATION_ALIASES = {
    "flat": "flat",
    "normal": "normal_volatility",
    "normal_volatility": "normal_volatility",
    "slow_bleed": "slow_bleed",
    "bleed": "slow_bleed",
    "recovery": "recovery",
    "panic": "panic",
    "manipulation": "manipulation",
    "cascade": "cascade",
    "crash": "cascade",
}


def normalize_classification(raw: str) -> str:
    """
    Normalize a classification string to its canonical form.
    Returns DEFAULT_CLASSIFICATION if unknown.
    """
    if not raw or not isinstance(raw, str):
        return DEFAULT_CLASSIFICATION
    raw_lower = raw.lower().strip()
    
    # Direct match
    if raw_lower in CLASSIFICATION_ALIASES:
        return CLASSIFICATION_ALIASES[raw_lower]
    
    # Fuzzy match
    for alias, canonical in CLASSIFICATION_ALIASES.items():
        if alias in raw_lower or raw_lower in alias:
            return canonical
    
    # Check if it's a crisis variant
    crisis_indicators = ["cascade", "panic", "manipulation", "bleed"]
    for indicator in crisis_indicators:
        if indicator in raw_lower:
            if "cascade" in raw_lower or "crash" in raw_lower:
                return "cascade"
            elif "panic" in raw_lower:
                return "panic"
            elif "manipulation" in raw_lower:
                return "manipulation"
            elif "bleed" in raw_lower:
                return "slow_bleed"
    
    return DEFAULT_CLASSIFICATION


def is_crisis_classification(classification: str) -> bool:
    """Check if a classification is a crisis state."""
    return normalize_classification(classification) in CRISIS_CLASSIFICATIONS


def is_warning_classification(classification: str) -> bool:
    """Check if a classification is a warning state."""
    return normalize_classification(classification) in WARNING_CLASSIFICATIONS


def is_stable_classification(classification: str) -> bool:
    """Check if a classification is a stable state."""
    return normalize_classification(classification) in STABLE_CLASSIFICATIONS


def get_classification_severity(classification: str) -> int:
    """Get the severity level of a classification."""
    norm = normalize_classification(classification)
    return CLASSIFICATION_SEVERITY.get(norm, 1)


def get_classification_description(classification: str) -> str:
    """Get the human-readable description of a classification."""
    norm = normalize_classification(classification)
    return CLASSIFICATION_DESCRIPTIONS.get(norm, "Unknown classification")


