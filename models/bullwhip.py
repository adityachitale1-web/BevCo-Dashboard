"""
Bullwhip Effect Simulator for the BevCo supply chain.

Models how demand variability amplifies as it moves upstream:
Retailer → Distributor → Manufacturer

Includes order smoothing, safety stock policies, and information delay effects.
"""
import numpy as np
import pandas as pd


class BullwhipSimulator:
    """
    Simulates the Bullwhip Effect across the 3-tier supply chain.
    Generates demand signals and shows order amplification upstream.
    """

    def __init__(self, n_weeks=104, seed=42):
        self.n_weeks = n_weeks
        self.rng = np.random.default_rng(seed)

        # Base demand parameters (cases per week, in thousands)
        self.base_demand = 500  # 500k cases/week global
        self.seasonality_amplitude = 0.25
        self.trend_rate = 0.001  # slight growth

        # Agent-specific parameters
        self.retailer_params = {
            "order_up_to_weeks": 2,
            "safety_stock_factor": 1.3,
            "demand_forecast_smoothing": 0.3,  # alpha for exponential smoothing
            "promotion_boost": 0.15,
            "promotion_weeks": [],  # filled during simulation
        }
        self.distributor_params = {
            "order_up_to_weeks": 3,
            "safety_stock_factor": 1.5,
            "lead_time": 2,  # weeks
            "batch_size": 50,  # order in multiples of 50k
            "info_delay": 1,  # weeks of information delay
        }
        self.manufacturer_params = {
            "production_smoothing": 0.4,
            "min_production": 300,
            "max_production": 800,
            "changeover_cost_factor": 0.1,
        }

    def generate_consumer_demand(self):
        """Generate realistic consumer demand with seasonality, trend, and noise."""
        t = np.arange(self.n_weeks)

        # Trend component
        trend = self.base_demand * (1 + self.trend_rate * t)

        # Seasonality (summer peak + Ramadan effect)
        summer_peak = self.seasonality_amplitude * np.sin(2 * np.pi * t / 52)
        # Ramadan effect (shifts each year, simplified as offset seasonal)
        ramadan_effect = 0.08 * np.sin(2 * np.pi * (t - 13) / 52)

        seasonal = trend * (1 + summer_peak + ramadan_effect)

        # Random noise (demand uncertainty)
        noise = self.rng.normal(0, 0.05 * self.base_demand, self.n_weeks)

        # Promotional spikes (random weeks with demand boosts)
        promo_mask = np.zeros(self.n_weeks)
        promo_weeks = sorted(self.rng.choice(range(4, self.n_weeks - 4), size=8, replace=False).tolist())
        self.retailer_params["promotion_weeks"] = promo_weeks
        for w in promo_weeks:
            promo_mask[w] = self.retailer_params["promotion_boost"] * self.base_demand
            if w + 1 < self.n_weeks:
                promo_mask[w + 1] = 0.07 * self.base_demand  # lingering effect

        # Disruption events
        disruption = np.zeros(self.n_weeks)
        disruption_start = self.rng.integers(30, 50)
        disruption[disruption_start:disruption_start + 3] = -0.15 * self.base_demand

        consumer_demand = seasonal + noise + promo_mask + disruption
        consumer_demand = np.maximum(consumer_demand, 100)  # floor

        return consumer_demand

    def simulate(self, consumer_demand=None):
        """
        Run the full bullwhip simulation.

        Returns:
            DataFrame with columns for each tier's demand, orders, inventory, etc.
        """
        if consumer_demand is None:
            consumer_demand = self.generate_consumer_demand()

        n = self.n_weeks
        rp = self.retailer_params
        dp = self.distributor_params
        mp = self.manufacturer_params

        # --- Retailer tier ---
        retailer_demand = consumer_demand.copy()
        retailer_orders = np.zeros(n)
        retailer_inventory = np.zeros(n)
        retailer_forecast = np.zeros(n)
        retailer_inventory[0] = self.base_demand * rp["order_up_to_weeks"] * rp["safety_stock_factor"]
        retailer_forecast[0] = self.base_demand

        for t in range(n):
            # Exponential smoothing forecast
            if t > 0:
                retailer_forecast[t] = (rp["demand_forecast_smoothing"] * retailer_demand[t] +
                                         (1 - rp["demand_forecast_smoothing"]) * retailer_forecast[t - 1])
            else:
                retailer_forecast[t] = retailer_demand[t]

            # Order-up-to policy
            target_inventory = retailer_forecast[t] * rp["order_up_to_weeks"] * rp["safety_stock_factor"]
            current_inv = retailer_inventory[t] if t == 0 else retailer_inventory[t]

            order = max(0, target_inventory - current_inv + retailer_demand[t])

            # Add forecast error amplification (key bullwhip driver)
            if t > 2:
                demand_var = np.std(retailer_demand[max(0, t - 8):t])
                order += demand_var * 0.3  # variance amplification

            retailer_orders[t] = order

            # Update inventory
            if t + 1 < n:
                retailer_inventory[t + 1] = max(0, current_inv - retailer_demand[t] +
                                                  (retailer_orders[max(0, t - 1)] if t > 0 else 0))

        # --- Distributor tier ---
        distributor_demand = np.zeros(n)
        distributor_orders = np.zeros(n)
        distributor_inventory = np.zeros(n)
        distributor_inventory[0] = self.base_demand * dp["order_up_to_weeks"] * dp["safety_stock_factor"]

        for t in range(n):
            # Distributor sees retailer orders with info delay
            delayed_t = max(0, t - dp["info_delay"])
            distributor_demand[t] = retailer_orders[delayed_t]

            # Order-up-to with batching
            target_inv = distributor_demand[t] * dp["order_up_to_weeks"] * dp["safety_stock_factor"]
            current_inv = distributor_inventory[t]

            raw_order = max(0, target_inv - current_inv + distributor_demand[t])

            # Batch ordering (round up to batch size) — key bullwhip amplifier
            if raw_order > 0:
                batched_order = np.ceil(raw_order / dp["batch_size"]) * dp["batch_size"]
            else:
                batched_order = 0

            # Variance amplification from lead time
            if t > 4:
                demand_var = np.std(distributor_demand[max(0, t - 12):t])
                batched_order += demand_var * dp["lead_time"] * 0.5

            distributor_orders[t] = batched_order

            # Update inventory
            supply_arriving = distributor_orders[max(0, t - dp["lead_time"])] if t >= dp["lead_time"] else 0
            if t + 1 < n:
                distributor_inventory[t + 1] = max(0, current_inv - distributor_demand[t] + supply_arriving)

        # --- Manufacturer tier ---
        manufacturer_demand = np.zeros(n)
        manufacturer_production = np.zeros(n)
        manufacturer_inventory = np.zeros(n)
        manufacturer_inventory[0] = self.base_demand * 4 * 1.2

        for t in range(n):
            manufacturer_demand[t] = distributor_orders[t]

            # Production smoothing
            if t > 0:
                smooth_demand = (mp["production_smoothing"] * manufacturer_demand[t] +
                                  (1 - mp["production_smoothing"]) * manufacturer_production[t - 1])
            else:
                smooth_demand = manufacturer_demand[t]

            # Capacity constraints
            production = np.clip(smooth_demand, mp["min_production"], mp["max_production"])

            # React to inventory position
            if manufacturer_inventory[t] < self.base_demand:
                production = min(production * 1.2, mp["max_production"])

            manufacturer_production[t] = production

            if t + 1 < n:
                manufacturer_inventory[t + 1] = max(
                    0, manufacturer_inventory[t] - manufacturer_demand[t] + production
                )

        # Build results DataFrame
        weeks = np.arange(1, n + 1)
        df = pd.DataFrame({
            "Week": weeks,
            "Consumer Demand": consumer_demand,
            "Retailer Orders": retailer_orders,
            "Retailer Inventory": retailer_inventory,
            "Retailer Forecast": retailer_forecast,
            "Distributor Demand": distributor_demand,
            "Distributor Orders": distributor_orders,
            "Distributor Inventory": distributor_inventory,
            "Manufacturer Demand": manufacturer_demand,
            "Manufacturer Production": manufacturer_production,
            "Manufacturer Inventory": manufacturer_inventory,
        })

        return df

    def compute_bullwhip_metrics(self, df):
        """Compute bullwhip effect metrics from simulation results."""
        # Coefficient of Variation for each tier
        cv_consumer = df["Consumer Demand"].std() / df["Consumer Demand"].mean()
        cv_retailer = df["Retailer Orders"].std() / df["Retailer Orders"].mean()
        cv_distributor = df["Distributor Orders"].std() / df["Distributor Orders"].mean()
        cv_manufacturer = df["Manufacturer Demand"].std() / df["Manufacturer Demand"].mean()

        # Bullwhip ratios (CV ratio between adjacent tiers)
        bw_retail_consumer = cv_retailer / cv_consumer if cv_consumer > 0 else 1
        bw_dist_retail = cv_distributor / cv_retailer if cv_retailer > 0 else 1
        bw_mfg_dist = cv_manufacturer / cv_distributor if cv_distributor > 0 else 1
        bw_total = cv_manufacturer / cv_consumer if cv_consumer > 0 else 1

        # Order variance amplification
        var_consumer = df["Consumer Demand"].var()
        var_retailer = df["Retailer Orders"].var()
        var_distributor = df["Distributor Orders"].var()
        var_manufacturer = df["Manufacturer Demand"].var()

        metrics = {
            "CV Consumer Demand": round(cv_consumer, 4),
            "CV Retailer Orders": round(cv_retailer, 4),
            "CV Distributor Orders": round(cv_distributor, 4),
            "CV Manufacturer Demand": round(cv_manufacturer, 4),
            "Bullwhip Ratio (Retailer/Consumer)": round(bw_retail_consumer, 3),
            "Bullwhip Ratio (Distributor/Retailer)": round(bw_dist_retail, 3),
            "Bullwhip Ratio (Manufacturer/Distributor)": round(bw_mfg_dist, 3),
            "Total Amplification": round(bw_total, 3),
            "Variance Consumer": round(var_consumer, 1),
            "Variance Retailer": round(var_retailer, 1),
            "Variance Distributor": round(var_distributor, 1),
            "Variance Manufacturer": round(var_manufacturer, 1),
        }
        return metrics

    def simulate_with_mitigation(self, strategy="information_sharing"):
        """
        Simulate with bullwhip mitigation strategies for comparison.
        """
        consumer_demand = self.generate_consumer_demand()
        base_result = self.simulate(consumer_demand)

        # Save original params
        orig_dp = self.distributor_params.copy()
        orig_rp = self.retailer_params.copy()

        if strategy == "information_sharing":
            # Reduce info delay, improve forecast
            self.distributor_params["info_delay"] = 0
            self.retailer_params["demand_forecast_smoothing"] = 0.5
        elif strategy == "batch_reduction":
            # Smaller batch sizes
            self.distributor_params["batch_size"] = 10
        elif strategy == "safety_stock_optimization":
            # Lower safety stock factors
            self.retailer_params["safety_stock_factor"] = 1.1
            self.distributor_params["safety_stock_factor"] = 1.2
        elif strategy == "combined":
            self.distributor_params["info_delay"] = 0
            self.retailer_params["demand_forecast_smoothing"] = 0.5
            self.distributor_params["batch_size"] = 10
            self.retailer_params["safety_stock_factor"] = 1.1
            self.distributor_params["safety_stock_factor"] = 1.2

        mitigated_result = self.simulate(consumer_demand)

        # Restore params
        self.distributor_params = orig_dp
        self.retailer_params = orig_rp

        return base_result, mitigated_result
