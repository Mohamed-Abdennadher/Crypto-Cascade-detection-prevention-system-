#!/usr/bin/env python3
"""
undertaker_tools.py — Undertaker Agent Processing & DB Tools.

Implements:
1. Asset symbol normalization (e.g. BTC-USDT -> WBTC) across all queries
2. Bird's-eye macro risk summary (get_risk_summary) with cascade analytics
3. Death Queue ranking with whale privacy rules (build_death_queue)
4. Liquidation cluster detection (detect_clusters)
5. Multi-step liquidation waterfall prediction (predict_liquidation_sequence / get_liquidation_waterfall)
6. Gas oracle profitability impact check (get_gas_impact)
7. 2-tier data resilience fallback (PostgreSQL loan_risk -> dynamic synthetic generator)
8. Explicit 'data_source' tagging ('db' | 'synthetic') across all tool outputs
"""

import math
import logging
import random
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path
import sys
import os

sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))
import constants
import db.db_setup as db_setup

logger = logging.getLogger("undertaker_tools")


def mask_wallet_address(wallet: str, collateral_usd: float) -> str:
    """
    Privacy Rule: Small retail loan wallets are masked (e.g. '0x1234...abcd').
    Whales (collateral >= $1,000,000) reveal full wallet address for systemic risk tracking.
    """
    if collateral_usd >= constants.WHALE_THRESHOLD_USD:
        return wallet  # Full disclosure for Whales
    if len(wallet) > 10:
        return f"{wallet[:6]}...{wallet[-4:]}"
    return wallet


class UndertakerCalculator:
    """
    Stateful calculator and analytical tool suite for Undertaker Agent.
    Interacts with PostgreSQL database views (loan_risk) if DATABASE_URL is configured,
    otherwise falls back gracefully to dynamic synthetic loan books.
    """
        
    def __init__(self):
        """Initialize the calculator with no mock loans - we always use real DB data."""
        self._synthetic_cache: Dict[str, List[Dict[str, Any]]] = {}

    # -----------------------------------------------------------------------
    # 0. Data Ingestion & 2-Tier Fallback Provider
    # -----------------------------------------------------------------------

    def _generate_dynamic_synthetic_loans(
        self, asset: str, current_price: float
    ) -> List[Dict[str, Any]]:
        """
        Generates realistic on-the-fly synthetic loans for any asset and price point
        when PostgreSQL is unavailable or returns no data.
        """
        # Use deterministic seed per asset for consistency
        seed = hash(asset) % 1000000
        rng = random.Random(seed)
        loans = []
        lt = constants.get_liquidation_threshold(asset)
        bonus = constants.get_bonus_rate(asset)
        debt_assets = ["USDC", "USDT", "DAI"]

        # Scale position units inversely to price so that positions have realistic USD value
        unit_scale = max(1.0, 100_000.0 / max(1.0, current_price))

        # Mix of retail and whale positions with varied health factors
        configurations = [
            {"collateral": 2.0 * unit_scale, "ltv": 0.70},
            {"collateral": 5.0 * unit_scale, "ltv": 0.73},
            {"collateral": 15.0 * unit_scale, "ltv": 0.68},
            {"collateral": 35.0 * unit_scale, "ltv": 0.74},  # Whale
            {"collateral": 50.0 * unit_scale, "ltv": 0.72},  # Mega whale
            {"collateral": 1.5 * unit_scale, "ltv": 0.65},
            {"collateral": 8.0 * unit_scale, "ltv": 0.71},
            {"collateral": 22.0 * unit_scale, "ltv": 0.75},  # Whale
        ]

        for i, config in enumerate(configurations):
            wallet = f"0x{'0' * (36 - len(str(i)))}{i:04d}deadbeef"
            collateral = config["collateral"] * (1.0 + (i % 4) * 0.35)
            ltv = config["ltv"] + ((i % 5) - 2) * 0.025
            debt = collateral * current_price * max(0.55, min(0.82, ltv))
            debt_asset = debt_assets[i % len(debt_assets)]

            loans.append({
                "wallet": wallet,
                "collateral_asset": asset,
                "collateral_amount": round(collateral, 4),
                "debt_asset": debt_asset,
                "debt_amount": round(debt, 2),
                "liquidation_threshold": lt,
                "liquidation_bonus": bonus,
            })

        # Add a small but meaningful spread of whale and retail positions to avoid clustered-only risk.
        whale_seed = [
            {"wallet": "0x1111111111111111111111111111111111111111", "collateral": 20.0 * unit_scale, "ltv": 0.72},
            {"wallet": "0x2222222222222222222222222222222222222222", "collateral": 8.0 * unit_scale, "ltv": 0.78},
            {"wallet": "0x3333333333333333333333333333333333333333", "collateral": 42.0 * unit_scale, "ltv": 0.70},
            {"wallet": "0x4444444444444444444444444444444444444444", "collateral": 3.5 * unit_scale, "ltv": 0.80},
            {"wallet": "0x5555555555555555555555555555555555555555", "collateral": 9.5 * unit_scale, "ltv": 0.74},
        ]
        for idx, seed in enumerate(whale_seed):
            wallet = seed["wallet"]
            collateral = seed["collateral"]
            debt = collateral * current_price * min(0.85, max(0.60, seed["ltv"]))
            loans.append({
                "wallet": wallet,
                "collateral_asset": asset,
                "collateral_amount": round(collateral, 4),
                "debt_asset": debt_assets[(idx + 1) % len(debt_assets)],
                "debt_amount": round(debt, 2),
                "liquidation_threshold": lt,
                "liquidation_bonus": bonus,
            })
        
        # Cache synthetic data for this asset
        self._synthetic_cache[asset] = loans
        return loans

    def _get_loans_with_risk(
        self,
        asset: str,
        current_price: float,
        max_hf: Optional[float] = None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """
        2-Tier Data Provider:
        Tier 1: PostgreSQL `loan_risk` view (real-time joined prices)
        Tier 2: Dynamic synthetic loan generation (when DB unavailable or empty)

        Returns: (enriched_loans_list, data_source)
        data_source is one of: 'db', 'synthetic'
        """
        normalized_asset = constants.normalize_symbol(asset)

        # -------------------------------------------------------------------
        # Tier 1: Try PostgreSQL Database (REAL LOANS ONLY)
        # -------------------------------------------------------------------
        db_url = os.getenv("DATABASE_URL")
        if db_url:
            try:
                raw_rows = db_setup.get_loan_risk_for_asset(normalized_asset, max_hf)
                if raw_rows:
                    enriched = []
                    for row in raw_rows:
                        item = dict(row)
                        # If current_price wasn't in the DB view, compute on the fly
                        c_price = item.get("current_price") or current_price
                        item["current_price"] = c_price
                        item["collateral_usd"] = item["collateral_amount"] * c_price
                        if "liquidation_price" not in item or item["liquidation_price"] is None:
                            calc = self.calculate_health_factor(
                                item["collateral_amount"],
                                item["debt_amount"],
                                item["liquidation_threshold"],
                                c_price,
                            )
                            item["liquidation_price"] = calc["liquidation_price"]
                            item["health_factor"] = calc["health_factor"]
                        enriched.append(item)
                    return enriched, "db"
            except Exception as e:
                logger.warning(
                    f"PostgreSQL loan_risk query failed for asset '{normalized_asset}': {e}. Falling back to synthetic data.",
                    exc_info=False,
                )

        # -------------------------------------------------------------------
        # Tier 2: Dynamic Synthetic Loans (fallback only)
        # -------------------------------------------------------------------
        # Check cache first
        if normalized_asset in self._synthetic_cache:
            synthetic_raw = self._synthetic_cache[normalized_asset]
        else:
            synthetic_raw = self._generate_dynamic_synthetic_loans(normalized_asset, current_price)
        
        enriched = []
        for loan in synthetic_raw:
            calc = self.calculate_health_factor(
                loan["collateral_amount"],
                loan["debt_amount"],
                loan["liquidation_threshold"],
                current_price,
            )
            if max_hf is not None and calc["health_factor"] > max_hf:
                continue
            item = dict(loan)
            item["current_price"] = current_price
            item["collateral_usd"] = loan["collateral_amount"] * current_price
            item["liquidation_price"] = calc["liquidation_price"]
            item["health_factor"] = calc["health_factor"]
            enriched.append(item)
        return enriched, "synthetic"

    # -----------------------------------------------------------------------
    # 1. Financial Math & Zero Guards
    # -----------------------------------------------------------------------

    def calculate_health_factor(
        self,
        collateral_amount: float,
        debt_amount: float,
        liquidation_threshold: float,
        current_price: float,
    ) -> Dict[str, float]:
        """
        Calculate Health Factor (HF) and Liquidation Price (P_liq).

        Zero-Guards & Edge Cases:
        - debt_amount <= 0: Returns float('inf') — health factor is undefined/maximally safe with no debt.
        - collateral_amount <= 0 or current_price <= 0: Returns 0.0 — zero collateral or invalid price.
        """
        if debt_amount <= 0:
            return {"health_factor": float("inf"), "liquidation_price": 0.0}

        if collateral_amount <= 0 or current_price <= 0 or liquidation_threshold <= 0:
            return {"health_factor": 0.0, "liquidation_price": float("inf")}

        # HF = (Collateral * Price * Threshold) / Debt
        hf = (collateral_amount * current_price * liquidation_threshold) / debt_amount

        # P_liq = Debt / (Collateral * Threshold)
        p_liq = debt_amount / (collateral_amount * liquidation_threshold)

        return {
            "health_factor": round(hf, 4),
            "liquidation_price": round(p_liq, 2),
        }

    # -----------------------------------------------------------------------
    # 2. Bird's-Eye Macro Risk Summary (Tool 1)
    # -----------------------------------------------------------------------

    def get_risk_summary(
        self,
        current_price: float,
        asset: str = constants.SYMBOL,
    ) -> Dict[str, Any]:
        """
        Comprehensive macro risk summary for cascade analysis:
        - Loan counts (total, at-risk, liquidatable, whales)
        - Exposure in USD (collateral at risk, debt at risk, estimated dump)
        - Proximity metrics (closest liquidation price, price-to-liq gap %)
        - Asset concentrations & gas pressure
        - Data source tag ('db' | 'synthetic')
        """
        normalized_asset = constants.normalize_symbol(asset)
        loans, data_source = self._get_loans_with_risk(normalized_asset, current_price, max_hf=None)

        if not loans:
            return {
                "data_source": data_source,
                "asset": normalized_asset,
                "current_price": round(current_price, 2),
                "total_loans": 0,
                "loans_at_risk": 0,
                "loans_liquidatable": 0,
                "whale_count": 0,
                "total_collateral_at_risk_usd": 0.0,
                "total_debt_at_risk_usd": 0.0,
                "estimated_liquidation_dump_usd": 0.0,
                "closest_liquidation_price": None,
                "price_to_liq_gap_pct": None,
                "avg_health_factor": None,
                "min_health_factor": None,
                "debt_asset_distribution": {},
                "collateral_concentration_usd": {},
                "gas_pressure_gwei": constants.GAS_GWEI_NORMAL,
                "liquidation_incentive_active": True,
            }

        total_loans = len(loans)
        at_risk_loans = [l for l in loans if l["health_factor"] <= constants.ALERT_THRESHOLD_HF]
        liquidatable_loans = [l for l in loans if l["health_factor"] < constants.LIQUIDATION_HF]
        whales = [l for l in loans if l["collateral_usd"] >= constants.WHALE_THRESHOLD_USD]

        total_collat_at_risk = sum(l["collateral_usd"] for l in at_risk_loans)
        total_debt_at_risk = sum(l["debt_amount"] for l in at_risk_loans)
        estimated_dump_usd = sum(l["collateral_usd"] for l in liquidatable_loans)

        # Closest liquidation price among non-liquidated positions (or max p_liq below current price).
        # IMPORTANT: this is a liquidation reference price, not the live oracle market price. When all
        # positions are already underwater, it may be materially above the live market and therefore must
        # not be used as the current price for downstream simulation or stabilization thresholds.
        safe_loans = [l for l in loans if l["health_factor"] >= constants.LIQUIDATION_HF]
        underwater_loans = [l for l in loans if l["health_factor"] < constants.LIQUIDATION_HF]
        all_positions_underwater = len(safe_loans) == 0 and len(loans) > 0

        next_liquidation_price = max((l["liquidation_price"] for l in safe_loans), default=None)
        highest_breached_wall_price = max((l["liquidation_price"] for l in underwater_loans), default=None)
        closest_liq_price = next_liquidation_price if next_liquidation_price is not None else highest_breached_wall_price

        if next_liquidation_price is not None:
            gap_pct = round(((current_price - next_liquidation_price) / current_price) * 100.0, 2)
            liquidation_reference_note = "Closest liquidation wall among still-viable positions; not current market price (not the live oracle price)."
        elif highest_breached_wall_price is not None:
            gap_pct = 0.0
            liquidation_reference_note = "All positions are already underwater; this reference price reflects the highest liquidation wall in the book, not current market price."
        else:
            gap_pct = None
            liquidation_reference_note = "No liquidation reference available."

        avg_hf = round(sum(l["health_factor"] for l in loans) / total_loans, 3)
        min_hf = round(min(l["health_factor"] for l in loans), 3)

        # Debt breakdown by currency
        debt_distribution: Dict[str, float] = {}
        for l in loans:
            da = l.get("debt_asset", "USDC")
            debt_distribution[da] = round(debt_distribution.get(da, 0.0) + l["debt_amount"], 2)

        # Collateral concentration
        collateral_concentration: Dict[str, float] = {
            normalized_asset: round(sum(l["collateral_usd"] for l in loans), 2)
        }

        # Gas pressure check
        gas_gwei = constants.GAS_GWEI_NORMAL
        if os.getenv("DATABASE_URL"):
            try:
                latest_gas = db_setup.get_latest_gas()
                if latest_gas and "gas_price_gwei" in latest_gas:
                    gas_gwei = float(latest_gas["gas_price_gwei"])
            except Exception as e:
                logger.warning(f"Failed to fetch gas price from DB: {e}")

        # Check if liquidator incentives are active at this gas level
        bonus = constants.get_bonus_rate(normalized_asset)
        sample_debt = total_debt_at_risk / max(len(at_risk_loans), 1)
        profitable = constants.is_liquidation_profitable(
            debt=sample_debt,
            bonus_rate=bonus,
            gas_price_gwei=gas_gwei,
            eth_price=3200.0,
        )

        return {
            "data_source": data_source,
            "asset": normalized_asset,
            "current_price": round(current_price, 2),
            "total_loans": total_loans,
            "loans_at_risk": len(at_risk_loans),
            "loans_liquidatable": len(liquidatable_loans),
            "whale_count": len(whales),
            "total_collateral_at_risk_usd": round(total_collat_at_risk, 2),
            "total_debt_at_risk_usd": round(total_debt_at_risk, 2),
            "estimated_liquidation_dump_usd": round(estimated_dump_usd, 2),
            "closest_liquidation_price": round(closest_liq_price, 2) if closest_liq_price is not None else None,
            "liquidation_reference_price": round(closest_liq_price, 2) if closest_liq_price is not None else None,
            "next_liquidation_price": round(next_liquidation_price, 2) if next_liquidation_price is not None else None,
            "highest_breached_wall_price": round(highest_breached_wall_price, 2) if highest_breached_wall_price is not None else None,
            "all_positions_underwater": bool(all_positions_underwater),
            "liquidation_reference_note": liquidation_reference_note,
            "price_to_liq_gap_pct": gap_pct,
            "avg_health_factor": avg_hf,
            "min_health_factor": min_hf,
            "debt_asset_distribution": debt_distribution,
            "collateral_concentration_usd": collateral_concentration,
            "gas_pressure_gwei": round(gas_gwei, 1),
            "liquidation_incentive_active": profitable,
        }

    # -----------------------------------------------------------------------
    # 3. Death Queue Ranking (Tool 2)
    # -----------------------------------------------------------------------

    def build_death_queue(
        self,
        current_price: float,
        asset: str = constants.SYMBOL,
        buffer_pct: float = constants.DEATH_QUEUE_BUFFER_PCT,
    ) -> Dict[str, Any]:
        """
        Rank loans by proximity (distance DESC) to liquidation price.
        Collects loans where liquidation_price >= current_price * (1 - buffer_pct).
        Applies privacy masking to non-whale wallet addresses.
        """
        if current_price <= 0:
            return {"data_source": "none", "asset": asset, "count": 0, "queue": []}

        normalized_asset = constants.normalize_symbol(asset)
        loans, data_source = self._get_loans_with_risk(normalized_asset, current_price, max_hf=None)

        min_trigger_price = current_price * (1.0 - buffer_pct)
        death_queue = []

        for loan in loans:
            p_liq = loan["liquidation_price"]
            hf = loan["health_factor"]

            if p_liq >= min_trigger_price:
                distance = (p_liq - current_price) / current_price
                collateral_usd = loan["collateral_usd"]

                death_queue.append({
                    "wallet": mask_wallet_address(loan["wallet"], collateral_usd),
                    "raw_wallet": loan["wallet"] if collateral_usd >= constants.WHALE_THRESHOLD_USD else None,
                    "collateral_asset": normalized_asset,
                    "collateral_amount": loan["collateral_amount"],
                    "collateral_usd": round(collateral_usd, 2),
                    "debt_asset": loan.get("debt_asset", "USDC"),
                    "debt_amount": loan["debt_amount"],
                    "liquidation_price": p_liq,
                    "health_factor": hf,
                    "distance": round(distance, 5),
                    "is_whale": collateral_usd >= constants.WHALE_THRESHOLD_USD,
                })

        # Sort distance ASC (closest to liquidation first / most urgent)
        death_queue.sort(key=lambda item: item["distance"])
        total_count = len(death_queue)
        total_collat_usd = sum(item["collateral_usd"] for item in death_queue)
        total_debt_usd = sum(item["debt_amount"] for item in death_queue)
        whale_count = sum(1 for item in death_queue if item["is_whale"])

        # Cap queue returned to LLM to top 8 most urgent positions to keep token consumption low
        preview_queue = death_queue[:8]

        return {
            "data_source": data_source,
            "asset": normalized_asset,
            "current_price": round(current_price, 2),
            "buffer_pct": buffer_pct,
            "count": total_count,
            "total_collateral_usd": round(total_collat_usd, 2),
            "total_debt_usd": round(total_debt_usd, 2),
            "whale_count": whale_count,
            "queue": preview_queue,
            "note": (
                f"Showing top {len(preview_queue)} of {total_count} urgent positions by liquidation proximity."
                if total_count > len(preview_queue)
                else "All urgent positions shown."
            ),
        }

    # -----------------------------------------------------------------------
    # 4. Asset-Scoped Cluster Detection (Tool 3)
    # -----------------------------------------------------------------------

    def detect_clusters(
        self,
        current_price: float,
        asset: str = constants.SYMBOL,
        radius: float = constants.CLUSTER_RADIUS_USD,
        max_hf: float = constants.ALERT_THRESHOLD_HF,
    ) -> Dict[str, Any]:
        """
        Groups vulnerable loans (HF <= max_hf) into price buckets (default radius $500).
        Scoped strictly to canonical collateral asset to prevent cross-asset contamination.
        """
        if current_price <= 0 or radius <= 0:
            return {"data_source": "none", "asset": asset, "clusters": []}

        normalized_asset = constants.normalize_symbol(asset)
        loans, data_source = self._get_loans_with_risk(normalized_asset, current_price, max_hf=max_hf)

        buckets: Dict[float, List[Dict[str, Any]]] = {}

        for loan in loans:
            p_liq = loan["liquidation_price"]
            bucket_price = math.floor(p_liq / radius) * radius
            buckets.setdefault(bucket_price, []).append(loan)

        cluster_results = []
        for bucket_price, items in buckets.items():
            loan_count = len(items)
            total_collateral_usd = sum(item["collateral_usd"] for item in items)
            total_debt_usd = sum(item["debt_amount"] for item in items)
            biggest_loan_usd = max(item["collateral_usd"] for item in items)

            cluster_results.append({
                "trigger_bucket_price": bucket_price,
                "asset": normalized_asset,
                "loan_count": loan_count,
                "total_collateral_usd": round(total_collateral_usd, 2),
                "total_debt_usd": round(total_debt_usd, 2),
                "biggest_loan_usd": round(biggest_loan_usd, 2),
                "is_significant": loan_count >= 2 or total_collateral_usd >= constants.WHALE_THRESHOLD_USD,
            })

        cluster_results.sort(key=lambda c: c["total_collateral_usd"], reverse=True)

        return {
            "data_source": data_source,
            "asset": normalized_asset,
            "current_price": round(current_price, 2),
            "clusters_count": len(cluster_results),
            "clusters": cluster_results,
        }

    # -----------------------------------------------------------------------
    # 5. Liquidation Waterfall Simulation (Tool 4)
    # -----------------------------------------------------------------------

    def predict_liquidation_sequence(
        self,
        current_price: float,
        asset: str = constants.SYMBOL,
        price_drop_pct: float = 0.10,
        steps: int = 5,
    ) -> Dict[str, Any]:
        """
        Simulates step-by-step price drop trajectory and forecasts liquidated loans,
        total collateral dumped in USD, and debt cleared at each drop step.
        """
        if current_price <= 0 or price_drop_pct <= 0:
            return {"error": "Invalid price or drop percentage"}

        normalized_asset = constants.normalize_symbol(asset)
        loans, data_source = self._get_loans_with_risk(normalized_asset, current_price, max_hf=None)

        step_pct = price_drop_pct / max(1, steps)
        sequence_steps = []
        cumulative_collateral_dumped_usd = 0.0
        already_liquidated = set()

        for step in range(1, steps + 1):
            step_price = current_price * (1.0 - step * step_pct)
            liquidated_this_step = []

            for loan in loans:
                w = loan["wallet"]
                if w in already_liquidated:
                    continue

                # Recalculate health factor at new dropped price step
                calc = self.calculate_health_factor(
                    loan["collateral_amount"],
                    loan["debt_amount"],
                    loan["liquidation_threshold"],
                    step_price,
                )
                if calc["health_factor"] < constants.LIQUIDATION_HF:
                    seized = constants.seized_collateral_value(
                        loan["debt_amount"],
                        calc["health_factor"],
                        loan["collateral_amount"] * step_price,
                        normalized_asset,
                    )
                    already_liquidated.add(w)
                    cumulative_collateral_dumped_usd += seized
                    liquidated_this_step.append({
                        "wallet": mask_wallet_address(w, loan["collateral_usd"]),
                        "collateral_dumped_usd": round(seized, 2),
                        "debt_cleared_usd": round(loan["debt_amount"], 2),
                        "liquidation_price": calc["liquidation_price"],
                    })

            sequence_steps.append({
                "step": step,
                "price_level": round(step_price, 2),
                "drop_from_start_pct": round(((current_price - step_price) / current_price) * 100, 2),
                "liquidated_count": len(liquidated_this_step),
                "step_collateral_dumped_usd": round(sum(l["collateral_dumped_usd"] for l in liquidated_this_step), 2),
                "cumulative_collateral_dumped_usd": round(cumulative_collateral_dumped_usd, 2),
                "loans_sample": liquidated_this_step[:3],
            })

        return {
            "data_source": data_source,
            "asset": normalized_asset,
            "starting_price": round(current_price, 2),
            "target_price": round(current_price * (1.0 - price_drop_pct), 2),
            "price_drop_pct": round(price_drop_pct * 100, 2),
            "total_liquidated_loans": len(already_liquidated),
            "total_collateral_dumped_usd": round(cumulative_collateral_dumped_usd, 2),
            "sequence": sequence_steps,
        }

    # -----------------------------------------------------------------------
    # 6. Gas Profitability Impact Check (Tool 5)
    # -----------------------------------------------------------------------

    def get_gas_impact(
        self,
        current_price: float,
        asset: str = constants.SYMBOL,
        gas_price_gwei: Optional[float] = None,
        eth_price: float = 3200.0,
    ) -> Dict[str, Any]:
        """
        Tests whether current or spiked gas prices create a 'gas freeze'
        where liquidators lose incentive to liquidate small/medium positions.
        """
        normalized_asset = constants.normalize_symbol(asset)
        loans, data_source = self._get_loans_with_risk(normalized_asset, current_price, max_hf=constants.ALERT_THRESHOLD_HF)

        # Resolve gas price from DB or constant
        resolved_gas = gas_price_gwei
        if resolved_gas is None and os.getenv("DATABASE_URL"):
            try:
                latest_gas = db_setup.get_latest_gas()
                if latest_gas and "gas_price_gwei" in latest_gas:
                    resolved_gas = float(latest_gas["gas_price_gwei"])
            except Exception as e:
                logger.warning(f"Failed to fetch gas oracle for gas impact check: {e}")

        if resolved_gas is None:
            resolved_gas = constants.GAS_GWEI_NORMAL

        bonus = constants.get_bonus_rate(normalized_asset)
        profitable_loans = []
        frozen_loans = []

        for loan in loans:
            debt = loan["debt_amount"]
            profitable = constants.is_liquidation_profitable(
                debt=debt,
                bonus_rate=bonus,
                gas_price_gwei=resolved_gas,
                eth_price=eth_price,
            )
            entry = {
                "wallet": mask_wallet_address(loan["wallet"], loan["collateral_usd"]),
                "debt_amount": debt,
                "collateral_usd": loan["collateral_usd"],
                "health_factor": loan["health_factor"],
                "profitable": profitable,
            }
            if profitable:
                profitable_loans.append(entry)
            else:
                frozen_loans.append(entry)

        gas_freeze_detected = len(frozen_loans) > 0 and len(profitable_loans) == 0

        return {
            "data_source": data_source,
            "asset": normalized_asset,
            "gas_price_gwei": resolved_gas,
            "eth_price": eth_price,
            "total_vulnerable_loans": len(loans),
            "profitable_count": len(profitable_loans),
            "frozen_count": len(frozen_loans),
            "gas_freeze_detected": gas_freeze_detected,
            "recommendation": "Liquidations stalled by gas spike" if gas_freeze_detected else "Liquidators economically active",
        }

    # -----------------------------------------------------------------------
    # 7. DB Query & Guarded Mutation Helpers
    # -----------------------------------------------------------------------

    def query_loan_database(
        self,
        current_price: float,
        asset: str = constants.SYMBOL,
        max_health_factor: Optional[float] = None, 
        min_collateral_usd: float = 0.0,
    ) -> Dict[str, Any]:
        """Query loan positions filtered by asset, health factor, and collateral size."""
        normalized_asset = constants.normalize_symbol(asset)
        loans, data_source = self._get_loans_with_risk(normalized_asset, current_price, max_hf=max_health_factor)

        results = []
        for loan in loans:
            collat_usd = loan["collateral_usd"]
            if collat_usd >= min_collateral_usd:
                results.append({
                    "wallet": mask_wallet_address(loan["wallet"], collat_usd),
                    "collateral_asset": normalized_asset,
                    "collateral_amount": loan["collateral_amount"],
                    "collateral_usd": round(collat_usd, 2),
                    "debt_asset": loan.get("debt_asset", "USDC"),
                    "debt_amount": loan["debt_amount"],
                    "health_factor": loan["health_factor"],
                    "liquidation_price": loan["liquidation_price"],
                    "is_whale": collat_usd >= constants.WHALE_THRESHOLD_USD,
                })

        total_count = len(results)
        results.sort(key=lambda x: x["health_factor"])
        preview_loans = results[:8]

        return {
            "data_source": data_source,
            "asset": normalized_asset,
            "count": total_count,
            "loans": preview_loans,
            "note": (
                f"Showing top {len(preview_loans)} of {total_count} positions sorted by lowest health factor."
                if total_count > len(preview_loans)
                else "All positions shown."
            ),
        }

    def update_loan_position(
        self,
        wallet: str,
        collateral_asset: str,
        collateral_amount: float,
        debt_asset: str,
        debt_amount: float,
        liquidation_threshold: Optional[float] = None,
        liquidation_bonus: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Guarded position update tool.
        Validates parameter types, positive bounds, and threshold ranges before mutating DB.
        """
        if not wallet or not isinstance(wallet, str):
            return {"error": "Invalid wallet address"}
        if collateral_amount < 0 or debt_amount < 0:
            return {"error": "Collateral and debt amounts must be non-negative"}

        normalized_asset = constants.normalize_symbol(collateral_asset)
        lt = liquidation_threshold or constants.get_liquidation_threshold(normalized_asset)
        bonus = liquidation_bonus or constants.get_bonus_rate(normalized_asset)

        if not (0.0 < lt <= 1.0):
            return {"error": "Liquidation threshold must be between 0.0 and 1.0"}

        # Perform PostgreSQL upsert if database is available
        if os.getenv("DATABASE_URL"):
            try:
                db_setup.upsert_loan(
                    wallet=wallet,
                    collateral_asset=normalized_asset,
                    collateral_amount=float(collateral_amount),
                    debt_asset=debt_asset,
                    debt_amount=float(debt_amount),
                    liquidation_threshold=float(lt),
                    liquidation_bonus=float(bonus),
                )
                logger.info(f"Updated loan position for wallet {wallet[:6]}... (collateral={collateral_amount}, debt={debt_amount})")
                return {
                    "status": "success",
                    "wallet": wallet,
                    "collateral_asset": normalized_asset,
                    "collateral_amount": collateral_amount,
                    "debt_amount": debt_amount,
                    "data_source": "db",
                }
            except Exception as e:
                logger.warning(f"PostgreSQL upsert_loan failed: {e}")
                return {"error": f"Database update failed: {str(e)}"}
        else:
            return {"error": "DATABASE_URL not configured - cannot update loan positions"}

    # -----------------------------------------------------------------------
    # 8. Wallet Danger & Importance Categorization
    # -----------------------------------------------------------------------

    def categorize_wallets_by_danger_and_importance(
        self,
        current_price: float,
        asset: str = constants.SYMBOL,
        target_safe_hf: float = 1.20,
    ) -> Dict[str, Any]:
        """
        Categorizes loanbook accounts by importance (Whales vs Retail),
        herd risk (liquidation threshold price clusters), and danger tiers (CRITICAL, HAZARDOUS, WATCHLIST).
        Calculates exact margin top-up needed for each whale to reach target_safe_hf.
        """
        if current_price <= 0:
            return {"error": "Invalid price"}

        normalized_asset = constants.normalize_symbol(asset)
        loans, data_source = self._get_loans_with_risk(normalized_asset, current_price, max_hf=None)

        whales = []
        critical_loans = []
        hazardous_loans = []
        watchlist_loans = []
        safe_loans = []

        for l in loans:
            collat_usd = l["collateral_usd"]
            debt_usd = l["debt_amount"]
            hf = l["health_factor"]
            lt = l["liquidation_threshold"]
            p_liq = l["liquidation_price"]
            masked = mask_wallet_address(l["wallet"], collat_usd)

            target_collat_usd = (debt_usd * target_safe_hf) / max(lt, 0.01)
            margin_topup_needed_usd = max(0.0, target_collat_usd - collat_usd)

            entry = {
                "wallet": masked,
                "raw_wallet": l["wallet"],
                "collateral_usd": round(collat_usd, 2),
                "debt_usd": round(debt_usd, 2),
                "health_factor": round(hf, 3),
                "liquidation_price": round(p_liq, 2),
                "margin_topup_to_safe_usd": round(margin_topup_needed_usd, 2),
                "is_whale": collat_usd >= constants.WHALE_THRESHOLD_USD,
            }

            if collat_usd >= constants.WHALE_THRESHOLD_USD:
                whales.append(entry)

            if hf < constants.LIQUIDATION_HF:
                critical_loans.append(entry)
            elif hf < 1.08:
                hazardous_loans.append(entry)
            elif hf < constants.ALERT_THRESHOLD_HF:
                watchlist_loans.append(entry)
            else:
                safe_loans.append(entry)

        # Detect herd risk / price clusters within calibrated bands (~2% of price or min $2.50)
        band_size = max(2.5, round(current_price * 0.02, 1))
        cluster_buckets: Dict[float, List[Dict[str, Any]]] = {}
        for l in (critical_loans + hazardous_loans + watchlist_loans):
            bucket = round(math.floor(l["liquidation_price"] / band_size) * band_size, 2)
            cluster_buckets.setdefault(bucket, []).append(l)

        herd_clusters = []
        for bucket_price, members in cluster_buckets.items():
            if len(members) >= 2 or any(m["is_whale"] for m in members):
                total_collat = sum(m["collateral_usd"] for m in members)
                total_topup = sum(m["margin_topup_to_safe_usd"] for m in members)
                herd_clusters.append({
                    "price_floor_band": f"${bucket_price:,.2f} - ${bucket_price + band_size:,.2f}",
                    "account_count": len(members),
                    "total_collateral_dump_usd": round(total_collat, 2),
                    "total_rescue_topup_usd": round(total_topup, 2),
                    "has_whale": any(m["is_whale"] for m in members),
                })
        herd_clusters.sort(key=lambda c: c["total_collateral_dump_usd"], reverse=True)

        return {
            "data_source": data_source,
            "asset": normalized_asset,
            "current_price": round(current_price, 2),
            "total_accounts": len(loans),
            "whale_count": len(whales),
            "whales": whales[:6],
            "danger_breakdown": {
                "critical_count": len(critical_loans),
                "hazardous_count": len(hazardous_loans),
                "watchlist_count": len(watchlist_loans),
                "safe_count": len(safe_loans),
            },
            "herd_clusters": herd_clusters[:5],
        }

    # -----------------------------------------------------------------------
    # 9. Tactical Loan Rescue Simulation
    # -----------------------------------------------------------------------

    def simulate_loan_rescue(
        self,
        current_price: float,
        asset: str = constants.SYMBOL,
        target_wallet_prefix: Optional[str] = None,
        topup_usd: float = 0.0,
        partial_close_factor: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Simulates loan rescue / loss-cutting strategies:
        1. Targeted margin injection into high-risk whale accounts to prevent liquidation.
        2. Partial close factor liquidation (e.g. 50%) to clear bad debt with reduced market impact.
        Returns the averted liquidation dump in USD and the updated health factors.
        """
        normalized_asset = constants.normalize_symbol(asset)
        loans, data_source = self._get_loans_with_risk(normalized_asset, current_price, max_hf=None)

        baseline_dump_usd = sum(l["collateral_usd"] for l in loans if l["health_factor"] < constants.LIQUIDATION_HF)

        rescued_accounts = []
        new_dump_usd = 0.0

        for l in loans:
            collat = l["collateral_usd"]
            debt = l["debt_amount"]
            lt = l["liquidation_threshold"]
            orig_hf = l["health_factor"]
            w_masked = mask_wallet_address(l["wallet"], collat)

            is_target = True
            if target_wallet_prefix:
                is_target = target_wallet_prefix.lower() in l["wallet"].lower() or target_wallet_prefix.lower() in w_masked.lower()

            sim_collat = collat
            sim_debt = debt

            if is_target and topup_usd > 0:
                sim_collat += topup_usd
            if is_target and partial_close_factor > 0:
                repaid = debt * min(1.0, partial_close_factor)
                sim_debt -= repaid
                sim_collat -= repaid * (1.0 + l.get("liquidation_bonus", 0.05))

            new_hf = (sim_collat * lt) / max(sim_debt, 0.01)

            if new_hf < constants.LIQUIDATION_HF:
                new_dump_usd += sim_collat
            elif orig_hf < constants.LIQUIDATION_HF and new_hf >= constants.LIQUIDATION_HF:
                rescued_accounts.append({
                    "wallet": w_masked,
                    "original_hf": round(orig_hf, 3),
                    "new_hf": round(new_hf, 3),
                    "dump_averted_usd": round(collat, 2),
                })

        averted_dump_usd = max(0.0, baseline_dump_usd - new_dump_usd)

        return {
            "data_source": data_source,
            "asset": normalized_asset,
            "baseline_liquidation_dump_usd": round(baseline_dump_usd, 2),
            "post_rescue_liquidation_dump_usd": round(new_dump_usd, 2),
            "averted_dump_usd": round(averted_dump_usd, 2),
            "rescued_accounts_count": len(rescued_accounts),
            "rescued_accounts": rescued_accounts[:6],
            "recommendation": (
                f"Rescue strategy averts ${averted_dump_usd:,.0f} in DEX dump pressure."
                if averted_dump_usd > 0
                else "No liquidation volume averted with these parameters."
            ),
        }