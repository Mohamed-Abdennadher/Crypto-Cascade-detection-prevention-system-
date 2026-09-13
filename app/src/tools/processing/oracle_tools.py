import logging
import numpy as np
from typing import Optional, List, Tuple, Dict, Any
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))
import constants

from dataclasses import dataclass

logger = logging.getLogger("oracle_tools")

@dataclass
class Prediction:
    id: int
    tick_issued: int
    direction: str
    classification: str
    price_at_call: float


# Severity ordering used by the stability filter below. Anything can jump
# UP in severity immediately (fast alerts). Dropping DOWN in severity
# requires the calmer reading to hold for constants.MIN_DWELL_TICKS
# consecutive ticks before it's trusted (prevents flicker on noise).
_SEVERITY = {
    "normal_volatility": 1,
    "slow_bleed": 2,
    "recovery": 2,
    "panic": 3,
    "manipulation": 3,
    "cascade": 4,
}
_CRISIS_CLASSES = ("cascade", "panic", "manipulation", "slow_bleed")   # acute shock states
_ANCHOR_STATES = ("cascade", "panic", "manipulation", "recovery")       # used for the recovery/rearm state machine
_TRACKED_STATES = _ANCHOR_STATES

# Fix: volume baseline used to unfreeze the instant classification flipped to
# "recovery", letting the bounce's own choppy volume dilute the baseline and
# make the next tick's vol_ratio look calmer than it should. Freeze now holds
# through recovery as well -- it only releases once we're fully back to
# normal_volatility.
_VOLUME_FREEZE_CLASSES = _CRISIS_CLASSES + ("recovery",)


class OracleCalculator:
    """
    Stateful calculator for Oracle metrics.
    Keeps track of historical data, regimes, predictions, and confidence calculations.
    
    IMPROVED: Extended price history window for better cascade detection.
    """
    def __init__(self):
        self.tick = 0
        self.regime_start_tick = 0
        self._previous_classification = None

        self.klines: list[dict] = []
        self.price_history: list[tuple[float, float]] = []

        self.kucoin_price: Optional[float] = None
        self.coingecko_price: Optional[float] = None
        self.divergence_pct: Optional[float] = None

        self.velocity = 0.0
        self.velocity_1m = 0.0      # 1-minute velocity (micro)
        self.velocity_5m = 0.0      # 5-minute velocity (short)
        self.velocity_15m = 0.0     # 15-minute velocity (medium)
        self.velocity_60m = 0.0     # 60-minute velocity (macro)
        self.acceleration = 0.0     # Change in velocity
        
        self.volume_ratio = 1.0
        self.volume_baseline = 0.0
        self.volume_history: List[float] = []  # Track volume over time

        self.classification = "normal_volatility"
        self.direction = "flat"

        # --- internal state for fast/slow-window velocity, bleed
        # detection, regime memory, and the flap-suppression filter.
        self.slow_velocity = 0.0
        self.bleed_cum_return = 0.0
        self.bleed_down_ratio = 0.0
        self.air_pocket = False

        self._sharp_streak = 0
        self._sharp_streak_dir: Optional[str] = None

        self._regime_anchor_price: Optional[float] = None
        self._regime_extreme_price: Optional[float] = None
        self._crisis_direction: Optional[str] = None
        self._recovery_confirm_count = 0
        self._stable_confirm_count = 0

        self._bleed_exit_pending_class: Optional[str] = None
        self._bleed_exit_pending_count = 0

        # Prediction & Confidence Tracking
        self.pending_predictions: list[Prediction] = []
        self.next_prediction_id = 1
        self.correct_count = 0
        self.total_count = 0
        self.streak = 0
        self.best_streak = 0
        self.confidence = 0.5

        # Fix 9C: Baseline freeze + Bayesian prior
        self._baseline_frozen: bool = False
        self._frozen_baseline: float = 0.0
        self._regime_prior: str = "normal_volatility"  # last committed classification for prior
        self._prior_tick: int = 0

        # Cascade-specific tracking
        self._down_streak = 0
        self._max_down_streak = 0
        self._consecutive_drops = 0
        self._cascade_risk_score = 0.0

    def update_state(self, tick: int, klines: list[dict], kucoin_price: float, price_history: list[tuple[float, float]]):
        self.tick = tick
        self.klines = klines
        self.kucoin_price = kucoin_price
        self.price_history = price_history

    def _regression_velocity(self, window: int) -> float:
        """Calculate velocity over a specific window of price history."""
        if len(self.price_history) < 2:
            return 0.0
        
        y = np.array([p[1] for p in self.price_history[-window:]]) if len(self.price_history) >= window else np.array([p[1] for p in self.price_history])
        if len(y) < 2:
            return 0.0
        x = np.arange(len(y), dtype=float)
        slope, _ = np.polyfit(x, y, 1)
        last_price = y[-1]
        return float(slope / last_price) if last_price else 0.0

    def calculate_velocity(self) -> tuple[float, float]:
        """
        Calculate multi-timeframe velocities and acceleration.
        Returns: (primary_velocity, volume_ratio)
        """
        if len(self.price_history) < 2:
            self.velocity = 0.0
            self.slow_velocity = 0.0
            self.velocity_1m = 0.0
            self.velocity_5m = 0.0
            self.velocity_15m = 0.0
            self.velocity_60m = 0.0
            self.acceleration = 0.0
            self.volume_ratio = 1.0
            return self.velocity, self.volume_ratio

        y_full = np.array([p[1] for p in self.price_history], dtype=float)

        # Multi-timeframe velocity calculation
        # Use constants for window sizes, or reasonable defaults
        fast_window = getattr(constants, 'FAST_WINDOW', 2)
        slow_window = getattr(constants, 'SLOW_WINDOW', 6)
        
        # Calculate velocities at different timeframes
        self.velocity = self._regression_velocity(fast_window)
        self.slow_velocity = self._regression_velocity(slow_window)
        self.velocity_1m = self._regression_velocity(2)      # ~2 ticks = ~2 minutes
        self.velocity_5m = self._regression_velocity(5)      # ~5 ticks = ~5 minutes
        self.velocity_15m = self._regression_velocity(15)    # ~15 ticks = ~15 minutes
        self.velocity_60m = self._regression_velocity(60)    # ~60 ticks = ~60 minutes (if available)

        # Calculate acceleration (change in velocity)
        if len(self.price_history) >= 4:
            vel_prev = self._regression_velocity(2)  # Current fast velocity
            vel_older = self._regression_velocity(4)  # Older velocity
            self.acceleration = vel_prev - vel_older
        else:
            self.acceleration = 0.0

        # Track consecutive down ticks for cascade detection
        if len(self.price_history) >= 2:
            current_price = self.price_history[-1][1]
            prev_price = self.price_history[-2][1]
            if current_price < prev_price:
                self._consecutive_drops += 1
                self._down_streak += 1
                self._max_down_streak = max(self._max_down_streak, self._down_streak)
            else:
                self._consecutive_drops = 0

        # Volume calculation
        if not self.klines:
            self.volume_ratio = 1.0
            return self.velocity, self.volume_ratio

        volumes = np.array([k["volume"] for k in self.klines], dtype=float)
        latest_vol = float(volumes[-1])
        
        # Track volume history
        self.volume_history.append(latest_vol)
        if len(self.volume_history) > 60:
            self.volume_history = self.volume_history[-60:]

        # Fix A + 9C: Volume baseline freeze
        sharp_building = (self._sharp_streak > 0 and abs(self.velocity) >= constants.VELOCITY_SHARP)
        in_crisis = self._previous_classification in _VOLUME_FREEZE_CLASSES

        if sharp_building or (constants.FREEZE_BASELINE_DURING_CRISIS and in_crisis):
            if not self._baseline_frozen:
                baseline_candidate = self.volume_baseline if (self.volume_baseline and self.volume_baseline > 0) else (latest_vol if latest_vol > 0 else 1.0)
                self._frozen_baseline = baseline_candidate
                self.volume_baseline = baseline_candidate
                self._baseline_frozen = True
            else:
                self.volume_baseline = self._frozen_baseline
        else:
            self._baseline_frozen = False
            history_klines = self.klines[:-1][-constants.BASELINE_WINDOW:] if len(self.klines) > 1 else []
            calm_vols = []
            for k in history_klines:
                o = float(k.get("open", 0))
                c = float(k.get("close", 0))
                h = float(k.get("high", c))
                l = float(k.get("low", c))
                bar_move = max(abs(c - o), h - l) / o if o > 0 else 0.0
                if bar_move <= constants.VELOCITY_NOTABLE:
                    calm_vols.append(float(k["volume"]))

            if calm_vols:
                median_vol = float(np.median(calm_vols))
                self.volume_baseline = median_vol if median_vol > 0 else (self.volume_baseline or 1.0)
            elif not self.volume_baseline or self.volume_baseline <= 0:
                self.volume_baseline = latest_vol if latest_vol > 0 else 1.0

        self.volume_ratio = latest_vol / self.volume_baseline if self.volume_baseline > 0 else 1.0
        
        logger.debug(
            f"[oracle] vol_debug: latest={latest_vol:.0f} baseline={self.volume_baseline:.0f} "
            f"ratio={self.volume_ratio:.2f} frozen={self._baseline_frozen} sharp_building={sharp_building} in_crisis={in_crisis}"
        )
        return self.velocity, self.volume_ratio

    def _detect_cascade_prerequisites(self, price: float) -> Dict[str, Any]:
        """
        Detect early signs of a potential cascade.
        Returns a risk assessment dict.
        """
        risk_factors = []
        risk_score = 0.0

        # 1. Check acceleration (velocity getting more negative)
        if self.acceleration < -0.001:
            risk_factors.append("accelerating_down")
            risk_score += 0.25

        # 2. Check consecutive down ticks
        if self._consecutive_drops >= 3:
            risk_factors.append(f"consecutive_drops_{self._consecutive_drops}")
            risk_score += min(0.3, self._consecutive_drops * 0.05)

        # 3. Check volume confirmation (high volume on down moves)
        if self.velocity < 0 and self.volume_ratio > 1.5:
            risk_factors.append("volume_confirms_down")
            risk_score += 0.2

        # 4. Check multi-timeframe alignment (all timeframes showing down)
        down_count = sum([
            self.velocity_1m < -constants.VELOCITY_FLAT,
            self.velocity_5m < -constants.VELOCITY_FLAT,
            self.velocity_15m < -constants.VELOCITY_FLAT,
            self.velocity_60m < -constants.VELOCITY_FLAT if self.velocity_60m != 0 else False,
        ])
        if down_count >= 3:
            risk_factors.append("multi_tf_alignment")
            risk_score += 0.25

        # 5. Check price relative to recent highs (drawdown from anchor)
        if self._regime_anchor_price and self._regime_anchor_price > 0:
            drawdown = (self._regime_anchor_price - price) / self._regime_anchor_price
            if drawdown > 0.05:
                risk_factors.append(f"drawdown_{drawdown:.2%}")
                risk_score += min(0.2, drawdown * 0.5)

        # 6. Check volatility expansion
        vol_regime = self.calculate_volatility_regime()
        if vol_regime.get("status") == "expanding":
            risk_factors.append("vol_expanding")
            risk_score += 0.15

        self._cascade_risk_score = min(1.0, risk_score)

        return {
            "cascade_risk_score": self._cascade_risk_score,
            "risk_factors": risk_factors,
            "cascade_risk_level": (
                "critical" if self._cascade_risk_score >= 0.7 else
                "high" if self._cascade_risk_score >= 0.4 else
                "medium" if self._cascade_risk_score >= 0.2 else
                "low"
            ),
            "consecutive_drops": self._consecutive_drops,
            "max_down_streak": self._max_down_streak,
            "acceleration": self.acceleration,
            "multi_tf_velocity": {
                "1m": round(self.velocity_1m, 5),
                "5m": round(self.velocity_5m, 5),
                "15m": round(self.velocity_15m, 5),
                "60m": round(self.velocity_60m, 5),
            }
        }

    def calculate_classification(self) -> tuple[str, str]:
        v = self.velocity
        magnitude = abs(v)
        vol_ratio = self.volume_ratio
        price = self.price_history[-1][1] if self.price_history else (self.kucoin_price or 0.0)

        # 1. Direction
        if v < -constants.VELOCITY_FLAT:
            self.direction = "down"
        elif v > constants.VELOCITY_FLAT:
            self.direction = "up"
        else:
            self.direction = "flat"

        # consecutive same-direction sharp bars, used to confirm entry into
        # a fresh crisis (kills single-bar noise) - constants.SHARP_CONFIRM_TICKS
        if magnitude >= constants.VELOCITY_SHARP and self.direction in ("down", "up"):
            if self._sharp_streak > 0 and self._sharp_streak_dir != self.direction:
                self._sharp_streak = 1
            else:
                self._sharp_streak += 1
            self._sharp_streak_dir = self.direction
        else:
            self._sharp_streak = 0
            self._sharp_streak_dir = None

        prev_class = self._previous_classification
        is_fresh_sharp_move = magnitude >= constants.VELOCITY_SHARP and self._sharp_streak >= constants.SHARP_CONFIRM_TICKS
        is_rearm_move = magnitude >= constants.VELOCITY_SHARP and self._sharp_streak >= constants.REARM_CONFIRM_TICKS

        in_tracked_crisis = (
            prev_class in _TRACKED_STATES
            and self._regime_extreme_price is not None
            and self._regime_anchor_price is not None
        )

        raw_class: Optional[str] = None

        # Cascade prerequisites check - used for early warning
        cascade_risk = self._detect_cascade_prerequisites(price)

        if prev_class == "recovery" and in_tracked_crisis and is_rearm_move and self.direction == self._crisis_direction:
            low_volume = vol_ratio < constants.VOLUME_RATIO_LOW
            raw_class = "manipulation" if low_volume else "panic"
            if self._crisis_direction == "down":
                self._regime_extreme_price = min(self._regime_extreme_price, price)
            else:
                self._regime_extreme_price = max(self._regime_extreme_price, price)
            self._recovery_confirm_count = 0
            self._stable_confirm_count = 0

        elif in_tracked_crisis:
            drawdown = abs(self._regime_anchor_price - self._regime_extreme_price)
            below_min_drawdown = (drawdown / self._regime_anchor_price) < constants.MIN_CRISIS_DRAWDOWN_PCT \
                if self._regime_anchor_price else True

            if below_min_drawdown and prev_class != "recovery":
                raw_class = None
            else:
                moving_opposite = (self._crisis_direction == "down" and self.direction != "down") or \
                                   (self._crisis_direction == "up" and self.direction != "up")
                retrace = abs(price - self._regime_extreme_price)
                retrace_frac = (retrace / drawdown) if drawdown else 0.0

                if moving_opposite:
                    self._recovery_confirm_count += 1
                else:
                    self._recovery_confirm_count = 0

                if prev_class == "recovery" or (
                    self._recovery_confirm_count >= constants.RECOVERY_CONFIRM_TICKS
                    and retrace_frac >= constants.RECOVERY_RETRACE_PCT
                ):
                    raw_class = "recovery"
                    if self._crisis_direction == "down":
                        self._regime_extreme_price = min(self._regime_extreme_price, price)
                    else:
                        self._regime_extreme_price = max(self._regime_extreme_price, price)
                else:
                    raw_class = prev_class

        if raw_class == "recovery":
            if magnitude < constants.VELOCITY_FLAT:
                self._stable_confirm_count += 1
            else:
                self._stable_confirm_count = 0

            price_near_anchor = True
            if self._regime_anchor_price:
                gap_to_anchor = abs(self._regime_anchor_price - price) / self._regime_anchor_price
                price_near_anchor = gap_to_anchor <= constants.NORMAL_RESUME_PCT

            if self._stable_confirm_count >= constants.STABLE_CONFIRM_TICKS and price_near_anchor:
                raw_class = "normal_volatility"
                self._regime_anchor_price = None
                self._regime_extreme_price = None
                self._crisis_direction = None
                self._stable_confirm_count = 0
                self._recovery_confirm_count = 0

        if raw_class is None:
            if is_fresh_sharp_move:
                low_volume = vol_ratio < constants.VOLUME_RATIO_LOW
                raw_class = "manipulation" if low_volume else "panic"
            else:
                # Slow-bleed: short cumulative-return window, majority-down bars
                y = np.array([p[1] for p in self.price_history[-constants.BLEED_WINDOW:]], dtype=float)
                if len(y) >= 3:
                    cum_ret = float((y[-1] - y[0]) / y[0]) if y[0] else 0.0
                    diffs = np.diff(y)
                    down_ratio = float(np.sum(diffs < 0)) / len(diffs) if len(diffs) else 0.0
                else:
                    cum_ret, down_ratio = 0.0, 0.0
                self.bleed_cum_return, self.bleed_down_ratio = cum_ret, down_ratio

                if cum_ret <= constants.BLEED_CUM_RETURN_PCT and down_ratio >= constants.BLEED_MIN_DOWN_BAR_RATIO:
                    raw_class = "slow_bleed"
                else:
                    raw_class = "normal_volatility"

            if raw_class in ("cascade", "panic", "manipulation") and prev_class not in _ANCHOR_STATES:
                crisis_dir = self.direction if self.direction in ("down", "up") else "down"
                lookback = min(constants.ANCHOR_LOOKBACK_WINDOW, len(self.price_history))
                window_prices = [p[1] for p in self.price_history[-lookback:]]
                self._regime_anchor_price = max(window_prices) if crisis_dir == "down" else min(window_prices)
                self._regime_extreme_price = price
                self._crisis_direction = crisis_dir
                self._recovery_confirm_count = 0
                self._stable_confirm_count = 0
            elif raw_class in ("cascade", "panic", "manipulation") and self._regime_extreme_price is not None:
                if self._crisis_direction == "down":
                    self._regime_extreme_price = min(self._regime_extreme_price, price)
                elif self._crisis_direction == "up":
                    self._regime_extreme_price = max(self._regime_extreme_price, price)

        # Escalate "panic" to "cascade" on high volume ratio OR cascade risk score
        if raw_class == "panic":
            if vol_ratio >= constants.VOLUME_RATIO_HIGH or cascade_risk["cascade_risk_score"] >= 0.6:
                raw_class = "cascade"

        # Stability filter for slow_bleed exits
        if raw_class in ("normal_volatility", "slow_bleed") and prev_class in (None, "normal_volatility", "slow_bleed"):
            cur_severity = _SEVERITY.get(prev_class, 0)
            raw_severity = _SEVERITY[raw_class]
            if raw_severity >= cur_severity or cur_severity < 2:
                final_class = raw_class
                self._bleed_exit_pending_class = None
                self._bleed_exit_pending_count = 0
            else:
                if self._bleed_exit_pending_class == raw_class:
                    self._bleed_exit_pending_count += 1
                else:
                    self._bleed_exit_pending_class = raw_class
                    self._bleed_exit_pending_count = 1
                if self._bleed_exit_pending_count >= constants.MIN_DWELL_TICKS:
                    final_class = raw_class
                    self._bleed_exit_pending_class = None
                    self._bleed_exit_pending_count = 0
                else:
                    final_class = prev_class if prev_class is not None else raw_class
        else:
            final_class = raw_class
            self._bleed_exit_pending_class = None
            self._bleed_exit_pending_count = 0

        self.classification = final_class
        self._update_air_pocket()

        if self._previous_classification != self.classification:
            self.regime_start_tick = self.tick
            self._previous_classification = self.classification

            self._regime_prior = self.classification
            self._prior_tick = self.tick
            if self.classification in ("normal_volatility", "slow_bleed", "recovery"):
                self._baseline_frozen = False
                self._frozen_baseline = 0.0

        return self.classification, self.direction

    def _update_air_pocket(self):
        """Same-bar intrabar wick check."""
        if not self.klines:
            self.air_pocket = False
            return
        k = self.klines[-1]
        o, h, l, c = float(k.get("open", 0)), float(k["high"]), float(k["low"]), float(k["close"])
        if o <= 0:
            self.air_pocket = False
            return
        rng_pct = (h - l) / o
        body_pct = abs(c - o) / o
        body_ratio = body_pct / rng_pct if rng_pct else 1.0
        self.air_pocket = bool(rng_pct >= constants.WICK_RANGE_PCT and body_ratio <= constants.WICK_BODY_RATIO_MAX)

    def calculate_acceleration(self) -> dict:
        if len(self.klines) < 7:
            return {"status": "insufficient_data", "value": 0.0}
        closes = np.array([k["close"] for k in self.klines])
        recent_vel = (closes[-1] - closes[-4]) / closes[-4] if closes[-4] != 0 else 0
        prev_vel = (closes[-4] - closes[-7]) / closes[-7] if closes[-7] != 0 else 0
        accel = recent_vel - prev_vel
        if abs(accel) < 0.001:
            status = "stable"
        elif accel > 0:
            status = "decelerating" if recent_vel < 0 else "accelerating_up"
        else:
            status = "accelerating_down" if recent_vel < 0 else "decelerating_up"
        return {"status": status, "value": round(accel, 6)}

    def calculate_reversal_probability(self) -> float:
        if self.classification != "manipulation":
            return 0.0

        vol_factor = max(0, 1 - (self.volume_ratio / constants.VOLUME_RATIO_LOW))
        return min(0.95, round(vol_factor, 2))

    def calculate_volatility_regime(self) -> dict:
        if len(self.klines) < 24:
            return {"status": "insufficient_data"}
        closes = np.array([k["close"] for k in self.klines])
        returns = np.diff(closes) / closes[:-1]
        baseline_std = np.std(returns[-24:])
        recent_std = np.std(returns[-3:]) if len(returns) >= 3 else baseline_std
        if baseline_std == 0:
            ratio = 1.0
        else:
            ratio = recent_std / baseline_std
        if ratio > 1.5:
            status = "expanding"
            interp = "volatility increasing — cascade risk rising"
        elif ratio < 0.7:
            status = "contracting"
            interp = "volatility decreasing — market settling"
        else:
            status = "stable"
            interp = "volatility stable"
        return {"status": status, "ratio": round(ratio, 2), "interpretation": interp}

    def get_cascade_risk_assessment(self) -> dict:
        """
        Get comprehensive cascade risk assessment.
        This combines all available data for cascade prediction.
        """
        price = self.kucoin_price or 0.0
        cascade_risk = self._detect_cascade_prerequisites(price)
        
        # Add volatility regime
        vol_regime = self.calculate_volatility_regime()
        
        # Add reversal probability
        reversal_prob = self.calculate_reversal_probability()
        
        # Calculate combined risk level
        risk_score = cascade_risk["cascade_risk_score"]
        
        # Boost risk if in panic/manipulation/cascade regime
        if self.classification in ("cascade", "panic"):
            risk_score = min(1.0, risk_score + 0.3)
        elif self.classification == "manipulation":
            risk_score = min(1.0, risk_score + 0.15)
        
        # Determine urgency based on risk score
        if risk_score >= 0.7:
            urgency = "critical"
            recommended_act = "alert"
        elif risk_score >= 0.4:
            urgency = "high"
            recommended_act = "alert"
        elif risk_score >= 0.2:
            urgency = "normal"
            recommended_act = "inform"
        else:
            urgency = "low"
            recommended_act = "inform"
        
        return {
            "cascade_risk_score": round(risk_score, 2),
            "urgency": urgency,
            "recommended_act": recommended_act,
            "risk_factors": cascade_risk["risk_factors"],
            "consecutive_drops": cascade_risk["consecutive_drops"],
            "max_down_streak": cascade_risk["max_down_streak"],
            "acceleration": round(cascade_risk["acceleration"], 6),
            "multi_tf_velocity": cascade_risk["multi_tf_velocity"],
            "volatility_regime": vol_regime,
            "reversal_probability": reversal_prob,
            "current_classification": self.classification,
            "direction": self.direction,
            "price": round(price, 2),
            "volume_ratio": round(self.volume_ratio, 2),
        }

    def calculate_forecast(self, confidence: float, lookahead_minutes: int = 10) -> dict:
        """Project price range over the next N minutes based on current velocity and confidence."""
        if self.kucoin_price is None or self.kucoin_price <= 0:
            return {"timeframe_minutes": lookahead_minutes, "target_price_low": None,
                    "target_price_high": None, "expected_price": None,
                    "confidence_interval": 0.0, "expected_change_percent": 0.0}

        # Use acceleration to adjust forecast
        acceleration_factor = 0.5  # How much weight to give acceleration
        velocity_effect = self.velocity * lookahead_minutes
        acceleration_effect = (self.acceleration or 0.0) * lookahead_minutes * acceleration_factor
        total_change = velocity_effect + acceleration_effect
        
        expected_price = max(0.0, self.kucoin_price * (1 + total_change))
        
        volatility_scaling = 1 + (1 - min(confidence, 0.95)) * 1.5
        velocity_uncertainty = abs(self.velocity) * lookahead_minutes * 0.3
        acceleration_uncertainty = abs(self.acceleration or 0.0) * lookahead_minutes * 0.2
        baseline_uncertainty = 0.002 * lookahead_minutes
        total_uncertainty = max(velocity_uncertainty + acceleration_uncertainty, baseline_uncertainty)
        half_range = expected_price * total_uncertainty * volatility_scaling * 0.5

        return {
            "timeframe_minutes": lookahead_minutes,
            "target_price_low": max(0.0, round(expected_price - half_range, 2)),
            "target_price_high": round(expected_price + half_range, 2),
            "expected_price": round(expected_price, 2),
            "confidence_interval": round(confidence * 0.75, 2),
            "expected_change_percent": round(total_change * 100, 2),
            "expected_price_direction": "down" if total_change < 0 else "up" if total_change > 0 else "flat",
            "acceleration_effect": round(acceleration_effect * 100, 4),
            "velocity_effect": round(velocity_effect * 100, 4),
        }

    def record_prediction(self):
        """Record a prediction deterministically while in an alert regime."""
        if self.classification in ("cascade", "panic", "manipulation"):
            self.pending_predictions.append(Prediction(
                id=self.next_prediction_id,
                tick_issued=self.tick,
                direction=self.direction,
                classification=self.classification,
                price_at_call=self.kucoin_price or 0.0,
            ))
            self.next_prediction_id += 1

    def calculate_confidence(self) -> tuple[float, list[dict]]:
        """Calculate Bayesian confidence score and evaluate pending predictions."""
        price = self.kucoin_price or 0.0
        still_pending: list[Prediction] = []
        outbox_entries = []

        for pred in self.pending_predictions:
            if self.tick - pred.tick_issued < constants.RESOLVE_AFTER_TICKS or price <= 0:
                still_pending.append(pred)
                continue

            moved_down = price < pred.price_at_call
            moved_up = price > pred.price_at_call

            if pred.classification in ("cascade", "panic"):
                correct = moved_down if pred.direction == "down" else moved_up
            else:  # manipulation
                correct = not (moved_down if pred.direction == "down" else moved_up)

            self.total_count += 1
            if correct:
                self.correct_count += 1
                self.streak += 1
                self.best_streak = max(self.best_streak, self.streak)
            else:
                self.streak = 0
                if pred.classification in ("cascade", "panic"):
                    outbox_entries.append({
                        "type": "fake_out_warning",
                        "urgency": "normal",
                        "content": {
                            "prediction_id": pred.id,
                            "original_direction": pred.direction,
                            "price_at_call": pred.price_at_call,
                            "price_now": price,
                            "note": f"prior {pred.classification} call did not continue",
                        },
                    })

        self.pending_predictions = still_pending
        self.confidence = (self.correct_count + constants.CONF_PRIOR_ALPHA) / (
            self.total_count + constants.CONF_PRIOR_ALPHA + constants.CONF_PRIOR_BETA
        )
        return self.confidence, outbox_entries

    def simulate_impact(self, sell_volume_usd: float,
                        market_depth_usd: float = 5_000_000.0,
                        impact_constant: float = 0.10) -> dict:
        """
        Simulate the impact of a hypothetical sell (dump) on the current market.
        """
        if not self.kucoin_price or self.kucoin_price <= 0:
            return {"error": "No current price available"}

        price_impact_pct = (sell_volume_usd / market_depth_usd) * impact_constant
        price_impact_pct = min(price_impact_pct, 0.50)  # Cap at 50% drop

        projected_price = self.kucoin_price * (1 - price_impact_pct)
        projected_velocity = -price_impact_pct / 3.0

        mag = abs(projected_velocity)
        if mag < constants.VELOCITY_SHARP:
            proj_class = "normal_volatility"
        elif price_impact_pct >= 0.10:
            proj_class = "cascade"
        else:
            proj_class = "panic"

        can_sustain = price_impact_pct < 0.02  # <2% is sustainable

        return {
            "sell_volume_usd": sell_volume_usd,
            "current_price": round(self.kucoin_price, 2),
            "projected_price": round(projected_price, 2),
            "price_drop_pct": round(price_impact_pct * 100, 2),
            "projected_velocity": round(projected_velocity, 5),
            "projected_classification": proj_class,
            "market_depth_usd": market_depth_usd,
            "can_sustain": can_sustain,
            "verdict": f"Market {'can sustain' if can_sustain else 'CANNOT sustain'} "
                       f"a ${sell_volume_usd:,.0f} dump. "
                       f"Projected drop: {price_impact_pct*100:.1f}% "
                       f"(${self.kucoin_price:,.0f} → ${projected_price:,.0f}), "
                       f"classification would shift to {proj_class}."
        }

    def get_multi_timeframe_summary(self) -> Dict[str, Any]:
        """
        Get a summary of multi-timeframe velocities for LLM context.
        """
        return {
            "velocity_1m": round(self.velocity_1m, 5),
            "velocity_5m": round(self.velocity_5m, 5),
            "velocity_15m": round(self.velocity_15m, 5),
            "velocity_60m": round(self.velocity_60m, 5) if self.velocity_60m != 0 else None,
            "acceleration": round(self.acceleration, 6),
            "consecutive_drops": self._consecutive_drops,
            "max_down_streak": self._max_down_streak,
            "cascade_risk_score": round(self._cascade_risk_score, 2),
        }


# ---------------------------------------------------------------------------
# Standalone Functional Utilities (Formula Reference v2.2)
# ---------------------------------------------------------------------------

def calculate_velocity(prices: list, times: list) -> float:
    """Computes linear regression slope divided by last price."""
    if len(prices) < 2:
        return 0.0
    x = np.array(times, dtype=float)
    y = np.array(prices, dtype=float)
    slope, _ = np.polyfit(x, y, 1)
    last_price = y[-1]
    return float(slope / last_price) if last_price != 0 else 0.0


def volume_ratio(current_volume: float, baseline_volume: float) -> float:
    """Computes ratio of current volume to baseline volume."""
    if baseline_volume <= 0:
        return 1.0
    return float(current_volume / baseline_volume)


def classify_drop(velocity: float, volume_ratio_value: float = 1.0) -> str:
    """
    Deterministic regime classifier:
    - manipulation: fast drop on thin volume (velocity < -0.04 and volume_ratio < 1.0)
    - panic: fast drop on heavy volume (velocity < -0.05 and volume_ratio >= 2.0)
    - noise: tiny move (abs(velocity) < 0.005)
    - normal_volatility: fallthrough
    """
    if velocity < -0.04 and volume_ratio_value < 1.0:
        return "manipulation"
    if velocity < -0.05 and volume_ratio_value >= 2.0:
        return "panic"
    if abs(velocity) < 0.005:
        return "noise"
    return "normal_volatility"


def calculate_velocity_for_asset(conn, asset: str, lookback_minutes: int = 20) -> float:
    """Calculates velocity for an asset from database market_data rows within lookback window."""
    try:
        from datetime import datetime, timedelta
        cursor = conn.cursor() if hasattr(conn, "cursor") else conn
        cutoff = (datetime.now() - timedelta(minutes=lookback_minutes)).strftime("%Y-%m-%d %H:%M:%S")
        try:
            cursor.execute(
                "SELECT price, timestamp FROM market_data WHERE asset=? AND timestamp >= ? ORDER BY timestamp ASC",
                (asset, cutoff),
            )
            rows = cursor.fetchall()
        except Exception:
            cursor.execute(
                f"SELECT price, timestamp FROM market_data WHERE asset='{asset}' ORDER BY timestamp ASC"
            )
            rows = cursor.fetchall()

        if not rows or len(rows) < 2:
            return 0.0
        prices = [float(r["price"] if hasattr(r, "keys") else r[0]) for r in rows]
        times = list(range(len(prices)))
        return calculate_velocity(prices, times)
    except Exception:
        return 0.0