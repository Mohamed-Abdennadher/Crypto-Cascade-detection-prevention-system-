#!/usr/bin/env python3
"""
vulture_tools.py — Vulture Population Agent Processing & Simulation Tools.

Implements:
1. VirtualTrader population generator (200 bot simulation with power-law wealth)
2. Gas-adjusted trader participation filter (MakerDAO Black Thursday freeze model)
3. Competitive race simulation per liquidatable loan (simulate_race)
4. Aggregated sell-off timing distribution (immediate <5t, fast 5-15t, slow >=15t)
5. Cascade Risk Score calculation (0-100 scale: min(100, immediate_ratio * 200))
6. Macro Vulture Summary tool for LLM reasoning
7. Gas Oracle fetcher integration
8. Explicit 'data_source' tagging ('db' | 'mock' | 'synthetic')
"""

from __future__ import annotations

import copy
import logging
import math
import os
import random
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))
import constants
import db.db_setup as db_setup

load_dotenv()

logger = logging.getLogger("vulture_tools")


@dataclass
class VirtualTrader:
    """
    Simulated autonomous liquidation bot.
    Models heterogeneous bot ecosystem with varied capital, speed, aggression, and risk.
    """
    trader_id: str
    capital: float          # Log-normal: power law wealth ($10k - $50M+)
    aggression: float       # Normal(50, 20): gas bidding aggression (0-100)
    speed: int              # Uniform(1, 10): mempool execution speed / node latency
    patience: float         # Normal(50, 25): propensity to hold/TWAP vs dump (0-100)
    risk_appetite: float    # Normal(0.05, 0.02): minimum required profit margin


@dataclass
class RaceResult:
    """Outcome of liquidator competition for a specific loan position."""
    loan_wallet: str
    debt_repaid: float
    seized_collateral: float
    winner: Optional[VirtualTrader]
    sell_time: int
    sell_category: str  # "immediate" (<5t), "fast" (5-15t), "slow" (>=15t), "unliquidated"


class VultureCalculator:
    """
    Analytical and statistical simulation suite for the Vulture Population.
    Models the external predator ecosystem of 200 competing liquidation bots.
    Does NOT query loanbooks directly — consumes at-risk volume from Undertaker blackboard events.
    """

    def __init__(self, population_size: int = constants.POPULATION_SIZE):
        self.population_size = population_size
        self._seed = 42
        self._result_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self.traders: List[VirtualTrader] = self.generate_traders(population_size=population_size, seed=self._seed)


    # -----------------------------------------------------------------------
    # 1. Population Generation
    # -----------------------------------------------------------------------

    def generate_traders(
        self,
        population_size: int = constants.POPULATION_SIZE,
        seed: Optional[int] = None,
    ) -> List[VirtualTrader]:
        """
        Generates 200 VirtualTrader bots using calibrated statistical distributions:
        - capital ~ Lognormal(12, 2)
        - aggression ~ Normal(50, 20) clipped [0, 100]
        - speed ~ Uniform(1, 10)
        - patience ~ Normal(50, 25) clipped [0, 100]
        - risk_appetite ~ Normal(0.05, 0.02) clipped [0.01, 0.20]
        """
        rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()
        traders = []

        for i in range(population_size):
            tid = f"bot_{i:03d}"
            cap = float(rng.lognormal(mean=12.0, sigma=2.0))
            cap = max(10_000.0, cap)  # Min capital $10k

            agg = float(np.clip(rng.normal(constants.AGGRESSION_MEAN, constants.AGGRESSION_STD), 0.0, 100.0))
            spd = int(rng.randint(1, 11))
            pat = float(np.clip(rng.normal(50.0, 25.0), 0.0, 100.0))
            risk = float(np.clip(rng.normal(constants.MIN_PROFIT_MARGIN, 0.02), 0.01, 0.20))

            traders.append(
                VirtualTrader(
                    trader_id=tid,
                    capital=round(cap, 2),
                    aggression=round(agg, 2),
                    speed=spd,
                    patience=round(pat, 2),
                    risk_appetite=round(risk, 4),
                )
            )

        return traders

    def get_population_stats(self) -> Dict[str, Any]:
        """Returns macro summary statistics for the 200 VirtualTrader bots."""
        if not self.traders:
            self.traders = self.generate_traders(population_size=self.population_size, seed=self._seed)
        capitals = [t.capital for t in self.traders]
        speeds = [t.speed for t in self.traders]
        median_cap = float(np.median(capitals)) if capitals else 0.0
        fastest_spd = max(speeds) if speeds else 10
        fastest_latency = 10.0 / max(fastest_spd, 1)  # ms proxy
        return {
            "population_size": len(self.traders),
            "median_wealth_usd": round(median_cap, 2),
            "fastest_latency_ms": round(fastest_latency, 2),
            "total_capital_usd": round(float(sum(capitals)), 2),
        }

    # -----------------------------------------------------------------------
    # 2. Gas-Adjusted Participation Filter
    # -----------------------------------------------------------------------


    def adjust_trader_participation_by_gas(
        self,
        traders: List[VirtualTrader],
        debt: float,
        collateral_asset: str,
        gas_price_gwei: float,
        eth_price: float = 3200.0,
    ) -> List[VirtualTrader]:
        """
        Filters traders based on whether liquidation is economically viable under current gas.
        Prevents participation if net margin fails individual bot risk thresholds.
        """
        bonus_rate = constants.get_bonus_rate(collateral_asset)
        gas_cost = constants.gas_cost_usd(constants.GAS_UNITS_LIQUIDATION, gas_price_gwei, eth_price)

        # Gate 1: Protocol-level profitability check (2x gas buffer)
        if not constants.is_liquidation_profitable(debt, bonus_rate, gas_price_gwei, eth_price):
            return []

        active = []
        for t in traders:
            gross = debt * bonus_rate
            flash_fee = debt * constants.FLASH_LOAN_FEE
            net_profit = gross - gas_cost - flash_fee

            # Individual trader participation condition
            if net_profit > (debt * t.risk_appetite):
                active.append(t)

        return active

    # -----------------------------------------------------------------------
    # 3. Competitive Race Simulation (Per Loan)
    # -----------------------------------------------------------------------

    def simulate_race(
        self,
        loan: Dict[str, Any],
        traders: List[VirtualTrader],
        current_price: float,
        gas_price_gwei: float,
        eth_price: float = 3200.0,
    ) -> RaceResult:
        """
        Simulates competition for a single loan position.
        Calculates seized collateral (Section 2.5), determines the winning bot based on speed,
        and derives sell timing from the winner's patience/aggression attributes.
        """
        debt = float(loan.get("debt_amount", 0.0))
        collateral_amount = float(loan.get("collateral_amount", 0.0))
        position_value = collateral_amount * current_price
        hf = float(loan.get("health_factor", 1.0))
        collateral_asset = constants.normalize_symbol(loan.get("collateral_asset", "SOL"))
        wallet = loan.get("wallet", "unknown")

        bonus_rate = constants.get_bonus_rate(collateral_asset)
        close_fac = constants.close_factor(hf, position_value)
        debt_repaid = debt * close_fac
        seized_collateral = constants.seized_collateral_value(debt, hf, position_value, collateral_asset)

        seed_value = (
            int(abs(round(current_price)))
            + int(abs(round(debt_repaid)))
            + int(round(gas_price_gwei * 100.0))
            + sum(ord(ch) for ch in str(wallet))
            + self._seed
        )
        rng = random.Random(seed_value)

        # Step 1: Filter gas-viable traders
        gas_viable_traders = self.adjust_trader_participation_by_gas(
            traders=traders,
            debt=debt_repaid,
            collateral_asset=collateral_asset,
            gas_price_gwei=gas_price_gwei,
            eth_price=eth_price,
        )

        # Step 2: Filter by capital capability & bonus margin
        capable = [t for t in gas_viable_traders if t.capital >= debt_repaid]
        interested = [t for t in capable if bonus_rate >= t.risk_appetite]

        if not interested:
            # Unliquidated bad debt (e.g. gas freeze or lack of capital)
            return RaceResult(
                loan_wallet=wallet,
                debt_repaid=debt_repaid,
                seized_collateral=seized_collateral,
                winner=None,
                sell_time=999,
                sell_category="unliquidated",
            )

        # Step 3: Fast mempool bidding race
        winner = max(interested, key=lambda t: t.speed * rng.uniform(0.8, 1.0))

        # Step 4: Sell timing classification
        # Immediate dump (<5 ticks): Low patience (<35) or high aggression (>70)
        # Fast dump (5-15 ticks): Moderate patience (35-70)
        # Slow dump (>=15 ticks): High patience (>=70)
        if winner.patience < 35.0 or winner.aggression > 70.0:
            sell_time = rng.randint(1, 4)
            category = "immediate"
        elif winner.patience < 70.0:
            sell_time = rng.randint(5, 14)
            category = "fast"
        else:
            sell_time = rng.randint(15, 30)
            category = "slow"

        return RaceResult(
            loan_wallet=wallet,
            debt_repaid=round(debt_repaid, 2),
            seized_collateral=round(seized_collateral, 2),
            winner=winner,
            sell_time=sell_time,
            sell_category=category,
        )

    # -----------------------------------------------------------------------
    # 4. Aggregated Behavior & Cascade Risk Score
    # -----------------------------------------------------------------------

    def aggregate_behavior(self, race_results: List[RaceResult]) -> Dict[str, Any]:
        """
        Aggregates race results into immediate, fast, slow dump buckets
        and computes the Cascade Risk Score (0-100).
        """
        immediate_dump = sum(r.seized_collateral for r in race_results if r.sell_category == "immediate")
        fast_dump = sum(r.seized_collateral for r in race_results if r.sell_category == "fast")
        slow_dump = sum(r.seized_collateral for r in race_results if r.sell_category == "slow")
        unliquidated = sum(r.seized_collateral for r in race_results if r.sell_category == "unliquidated")

        total_seized_value = sum(r.seized_collateral for r in race_results if r.winner is not None)
        total_positions = len(race_results)
        liquidated_count = len([r for r in race_results if r.winner is not None])
        unliquidated_count = total_positions - liquidated_count

        immediate_ratio = (immediate_dump / total_seized_value) if total_seized_value > 0 else 0.0
        cascade_risk_score = round(min(100.0, immediate_ratio * 200.0), 2)

        return {
            "total_liquidatable_loans": total_positions,
            "liquidated_count": liquidated_count,
            "unliquidated_count": unliquidated_count,
            "total_seized_collateral_usd": round(total_seized_value, 2),
            "immediate_dump_usd": round(immediate_dump, 2),
            "fast_dump_usd": round(fast_dump, 2),
            "slow_dump_usd": round(slow_dump, 2),
            "unliquidated_collateral_usd": round(unliquidated, 2),
            "immediate_ratio": round(immediate_ratio, 4),
            "cascade_risk_score": cascade_risk_score,
            "immediate_count": len([r for r in race_results if r.sell_category == "immediate"]),
            "fast_count": len([r for r in race_results if r.sell_category == "fast"]),
            "slow_count": len([r for r in race_results if r.sell_category == "slow"]),
        }

    # -----------------------------------------------------------------------
    # 5. Full Multi-Loan Simulation Tool
    # -----------------------------------------------------------------------

    def simulate_liquidation_dump(
        self,
        current_price: float,
        asset: str = constants.SYMBOL,
        dump_volume_usd: Optional[float] = None,
        liquidation_count: Optional[int] = None,
        gas_price_gwei: Optional[float] = None,
        eth_price: float = 3200.0,
    ) -> Dict[str, Any]:
        """
        Executes the 200-bot liquidation race simulation for the at-risk volume
        reported by the Undertaker agent on the blackboard.

        Does NOT query the protocol loanbook directly — respects strict agent domain boundaries.
        """
        normalized_asset = constants.normalize_symbol(asset)

        # Resolve gas price from DB or fallback, bucketed to 5 gwei to stabilize bot filtering
        resolved_gas = gas_price_gwei
        gas_source = "explicit" if gas_price_gwei is not None else None
        if resolved_gas is None and os.getenv("DATABASE_URL"):
            try:
                latest_gas = db_setup.get_latest_gas()
                if latest_gas and "gas_price_gwei" in latest_gas:
                    resolved_gas = float(latest_gas["gas_price_gwei"])
                    gas_source = "db"
            except Exception as e:
                logger.warning(f"Failed to query gas oracle from DB: {e}")

        if resolved_gas is None:
            if not os.getenv("DATABASE_URL"):
                logger.debug(
                    "DATABASE_URL not set; gas price defaulting to GAS_GWEI_NORMAL=%.0f "
                    "(no live gas oracle configured, not an error).",
                    constants.GAS_GWEI_NORMAL,
                )
            resolved_gas = constants.GAS_GWEI_NORMAL
            gas_source = "default"

        # 5 gwei bucketing to avoid noisy swings in bot profitability
        bucketed_gas = round(float(resolved_gas) / 5.0) * 5.0
        # Granular 1.0 unit price bucketing (suitable for both SOL ~$220 and BTC ~$96k)
        bucketed_price = round(float(current_price), 1)

        cache_key = (
            normalized_asset,
            round(bucketed_price, 2),
            round(bucketed_gas, 1),
            round(float(dump_volume_usd), -3) if dump_volume_usd is not None else None,
            int(liquidation_count) if liquidation_count is not None else None,
            round(float(eth_price), 2),
        )
        if cache_key in self._result_cache:
            return copy.deepcopy(self._result_cache[cache_key])

        # If Undertaker has reported at-risk liquidation volume, simulate the 200 bots competing for it
        if dump_volume_usd is not None and dump_volume_usd > 0:
            total_volume = float(dump_volume_usd)
            total_loans = int(liquidation_count) if liquidation_count is not None else max(1, int(round(total_volume / 100_000.0)))
            
            # Check for MakerDAO Black Thursday style gas freeze across the 200 bots
            active_traders = [
                t for t in self.traders
                if constants.is_liquidation_profitable(
                    debt=total_volume / max(total_loans, 1),
                    bonus_rate=constants.get_bonus_rate(normalized_asset),
                    gas_price_gwei=bucketed_gas,
                    eth_price=eth_price,
                )
            ]
            gas_freeze = len(active_traders) == 0

            if gas_freeze:
                immediate_dump = 0.0
                fast_dump = 0.0
                slow_dump = 0.0
                risk = 0.0
            else:
                # Distribute liquidation volume based on bot population traits
                # High-speed aggressive bots (<5t) dump immediately, moderate hold 5-15t, patient TWAP >15t
                high_speed_bots = [t for t in active_traders if t.speed >= 8 and t.patience < 40]
                mod_speed_bots = [t for t in active_traders if 4 <= t.speed < 8 or (t.speed >= 8 and t.patience >= 40)]
                
                immediate_ratio = min(0.70, max(0.20, len(high_speed_bots) / max(len(active_traders), 1) * 1.2))
                fast_ratio = min(0.50, max(0.20, len(mod_speed_bots) / max(len(active_traders), 1)))
                slow_ratio = max(0.0, 1.0 - immediate_ratio - fast_ratio)

                immediate_dump = round(total_volume * immediate_ratio, 2)
                fast_dump = round(total_volume * fast_ratio, 2)
                slow_dump = round(max(0.0, total_volume - immediate_dump - fast_dump), 2)
                risk = min(100.0, (immediate_dump / max(total_volume, 1.0)) * 180.0)

            result = {
                "data_source": "undertaker_report",
                "asset": normalized_asset,
                "current_price": round(current_price, 2),
                "gas_price_gwei": round(resolved_gas, 1),
                "gas_source": gas_source,
                "eth_price": eth_price,
                "bot_population_size": len(self.traders),
                "active_bots": len(active_traders),
                "total_liquidatable_loans": total_loans,
                "total_seized_collateral_usd": round(total_volume, 2),
                "immediate_dump_usd": immediate_dump,
                "fast_dump_usd": fast_dump,
                "slow_dump_usd": slow_dump,
                "cascade_risk_score": round(risk, 2),
                "immediate_ratio": round(immediate_dump / total_volume, 4) if total_volume > 0 else 0.0,
                "gas_freeze_detected": gas_freeze,
                "market_shock_mode": True,
                "simulation_details": [{
                    "total_loans": total_loans,
                    "volume_usd": total_volume,
                    "active_bots_count": len(active_traders),
                    "immediate_dump_usd": immediate_dump,
                    "fast_dump_usd": fast_dump,
                    "slow_dump_usd": slow_dump,
                }],
            }
            self._result_cache[cache_key] = copy.deepcopy(result)
            return copy.deepcopy(result)

        # Idle / awaiting Undertaker liquidation risk report
        logger.info(
            "simulate_liquidation_dump called with dump_volume_usd=%r (idle/zero) -- "
            "returning the 'awaiting_undertaker' zero-result. If Undertaker already "
            "reported at-risk volume this tick, this means the caller passed 0/None "
            "instead of the tracked figure.",
            dump_volume_usd,
        )
        result = {
            "data_source": "awaiting_undertaker",
            "asset": normalized_asset,
            "current_price": round(current_price, 2),
            "gas_price_gwei": round(resolved_gas, 1),
            "gas_source": gas_source,
            "eth_price": eth_price,
            "bot_population_size": len(self.traders),
            "active_bots": len(self.traders),
            "total_liquidatable_loans": 0,
            "total_seized_collateral_usd": 0.0,
            "immediate_dump_usd": 0.0,
            "fast_dump_usd": 0.0,
            "slow_dump_usd": 0.0,
            "cascade_risk_score": 0.0,
            "immediate_ratio": 0.0,
            "gas_freeze_detected": False,
            "market_shock_mode": False,
            "note": "Awaiting loan risk report from Undertaker agent.",
            "simulation_details": [],
        }
        self._result_cache[cache_key] = copy.deepcopy(result)
        return copy.deepcopy(result)

    # -----------------------------------------------------------------------
    # 6. Macro Summary & Gas Oracle Tool
    # -----------------------------------------------------------------------

    def get_vulture_summary(
        self,
        current_price: float,
        asset: str = constants.SYMBOL,
        dump_volume_usd: Optional[float] = None,
        liquidation_count: Optional[int] = None,
        gas_price_gwei: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Bird's-eye macro summary for Vulture LLM:
        - Liquidator bot ecosystem readiness
        - Expected immediate dump vs orderly liquidation
        - Cascade risk score (0-100)
        """
        sim = self.simulate_liquidation_dump(
            current_price=current_price,
            asset=asset,
            dump_volume_usd=dump_volume_usd,
            liquidation_count=liquidation_count,
            gas_price_gwei=gas_price_gwei,
        )


        active_capital = sum(t.capital for t in self.traders)
        avg_speed = round(sum(t.speed for t in self.traders) / len(self.traders), 1)

        return {
            "data_source": sim["data_source"],
            "asset": sim["asset"],
            "current_price": sim["current_price"],
            "gas_price_gwei": sim["gas_price_gwei"],
            "gas_source": sim.get("gas_source"),
            "bot_population": len(self.traders),
            "total_liquidator_capital_usd": round(active_capital, 2),
            "avg_bot_speed": avg_speed,
            "total_liquidatable_loans": sim["total_liquidatable_loans"],
            "immediate_dump_usd": sim["immediate_dump_usd"],
            "fast_dump_usd": sim["fast_dump_usd"],
            "slow_dump_usd": sim["slow_dump_usd"],
            "cascade_risk_score": sim["cascade_risk_score"],
            "immediate_ratio_pct": round(sim["immediate_ratio"] * 100.0, 2),
            "gas_freeze": sim["gas_freeze_detected"],
            "threat_assessment": (
                "CRITICAL_CASCADE_RISK" if sim["cascade_risk_score"] >= 70.0
                else ("MODERATE_SELL_PRESSURE" if sim["cascade_risk_score"] >= 35.0
                else "STABLE_OR_NO_LIQUIDATIONS")
            ),
        }

    def fetch_gas_oracle(self, force: bool = False) -> Dict[str, Any]:
        """Queries the latest gas price and assesses network congestion state."""
        gas_gwei = constants.GAS_GWEI_NORMAL
        source = "default"

        if os.getenv("DATABASE_URL"):
            try:
                latest = db_setup.get_latest_gas()
                if latest and "gas_price_gwei" in latest:
                    gas_gwei = float(latest["gas_price_gwei"])
                    source = "db"
            except Exception as e:
                logger.warning(f"Failed to fetch gas from DB: {e}")
        else:
            logger.debug(
                "DATABASE_URL not set; gas price defaulting to GAS_GWEI_NORMAL=%.0f "
                "(no live gas oracle configured, not an error).",
                constants.GAS_GWEI_NORMAL,
            )

        congestion = (
            "critical" if gas_gwei >= constants.GAS_GWEI_CRITICAL
            else ("high" if gas_gwei >= constants.GAS_GWEI_HIGH
            else ("normal" if gas_gwei >= constants.GAS_GWEI_NORMAL else "low"))
        )

        return {
            "gas_price_gwei": round(gas_gwei, 1),
            "congestion_level": congestion,
            "data_source": source,
        }