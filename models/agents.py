"""
Agent definitions for the BevCo Global Supply Chain Multi-Agent System.
Three agents: Manufacturer, Distributor, Retailer — each with states, actions, and reward components.
"""
import numpy as np


class SupplyChainAgent:
    """Base class for supply chain agents."""

    def __init__(self, name, states, actions, reward_components):
        self.name = name
        self.states = states
        self.actions = actions
        self.reward_components = reward_components
        self.n_states = len(states)
        self.n_actions = len(actions)
        self.state_index = {s: i for i, s in enumerate(states)}
        self.action_index = {a: i for i, a in enumerate(actions)}

    def get_state_idx(self, state):
        return self.state_index[state]

    def get_action_idx(self, action):
        return self.action_index[action]


class Manufacturer(SupplyChainAgent):
    """Agent 1 — Global Manufacturer (Concentrate Producer).
    Controls global production allocation, formula sourcing, plant utilization across continents.
    """

    def __init__(self):
        states = [
            "Surplus capacity globally",
            "Balanced — normal ops",
            "Capacity constrained",
            "Raw material disruption",
            "Geopolitical trade block",
        ]
        actions = [
            "Shift production to cheaper plant",
            "Run all plants at 80% capacity",
            "Run all plants at full capacity",
            "Open emergency co-packer",
            "Re-route via neutral country",
        ]
        reward_components = {
            "Production cost/case (USD)": -1,      # negative = cost
            "FX conversion loss": -1,
            "Carbon tax penalties": -1,
            "Global fill rate %": +1,               # positive = benefit
            "Tariff & import duties": -1,
        }
        super().__init__("Manufacturer", states, actions, reward_components)
        self._build_transition_model()
        self._build_reward_model()

    def _build_transition_model(self):
        """Transition probabilities P(s'|s,a) — shape: (n_states, n_actions, n_states)."""
        n_s, n_a = self.n_states, self.n_actions
        self.transitions = np.zeros((n_s, n_a, n_s))

        # State 0: Surplus capacity globally
        self.transitions[0, 0] = [0.10, 0.60, 0.15, 0.10, 0.05]  # shift to cheaper
        self.transitions[0, 1] = [0.30, 0.50, 0.10, 0.05, 0.05]  # 80% capacity
        self.transitions[0, 2] = [0.05, 0.40, 0.40, 0.10, 0.05]  # full capacity
        self.transitions[0, 3] = [0.20, 0.50, 0.15, 0.10, 0.05]  # emergency co-packer
        self.transitions[0, 4] = [0.25, 0.45, 0.10, 0.10, 0.10]  # re-route

        # State 1: Balanced
        self.transitions[1, 0] = [0.15, 0.50, 0.20, 0.10, 0.05]
        self.transitions[1, 1] = [0.10, 0.55, 0.20, 0.10, 0.05]
        self.transitions[1, 2] = [0.05, 0.35, 0.40, 0.15, 0.05]
        self.transitions[1, 3] = [0.10, 0.50, 0.20, 0.15, 0.05]
        self.transitions[1, 4] = [0.10, 0.45, 0.15, 0.15, 0.15]

        # State 2: Capacity constrained
        self.transitions[2, 0] = [0.10, 0.35, 0.35, 0.15, 0.05]
        self.transitions[2, 1] = [0.05, 0.30, 0.45, 0.15, 0.05]
        self.transitions[2, 2] = [0.02, 0.18, 0.55, 0.20, 0.05]
        self.transitions[2, 3] = [0.10, 0.40, 0.25, 0.15, 0.10]
        self.transitions[2, 4] = [0.05, 0.30, 0.30, 0.15, 0.20]

        # State 3: Raw material disruption
        self.transitions[3, 0] = [0.05, 0.25, 0.30, 0.30, 0.10]
        self.transitions[3, 1] = [0.05, 0.20, 0.25, 0.40, 0.10]
        self.transitions[3, 2] = [0.02, 0.15, 0.30, 0.43, 0.10]
        self.transitions[3, 3] = [0.10, 0.30, 0.20, 0.25, 0.15]
        self.transitions[3, 4] = [0.05, 0.25, 0.20, 0.30, 0.20]

        # State 4: Geopolitical trade block
        self.transitions[4, 0] = [0.05, 0.20, 0.20, 0.15, 0.40]
        self.transitions[4, 1] = [0.05, 0.15, 0.20, 0.15, 0.45]
        self.transitions[4, 2] = [0.02, 0.10, 0.25, 0.18, 0.45]
        self.transitions[4, 3] = [0.05, 0.25, 0.15, 0.15, 0.40]
        self.transitions[4, 4] = [0.10, 0.30, 0.10, 0.10, 0.40]

    def _build_reward_model(self):
        """Reward matrix R(s,a) — shape: (n_states, n_actions, n_reward_components)."""
        n_s, n_a = self.n_states, self.n_actions
        n_r = len(self.reward_components)
        self.rewards = np.zeros((n_s, n_a, n_r))

        # [prod_cost, fx_loss, carbon_tax, fill_rate, tariff]
        # State 0: Surplus — low costs, high fill rates
        self.rewards[0] = [
            [-2.1, -0.3, -0.5, 92, -1.0],   # shift cheaper
            [-2.5, -0.4, -0.8, 88, -1.2],   # 80%
            [-3.0, -0.5, -1.2, 95, -1.5],   # full
            [-3.5, -0.6, -0.6, 90, -1.0],   # emergency
            [-2.8, -0.8, -0.7, 85, -2.0],   # re-route
        ]
        # State 1: Balanced
        self.rewards[1] = [
            [-2.5, -0.4, -0.6, 88, -1.2],
            [-2.8, -0.5, -0.9, 85, -1.4],
            [-3.2, -0.6, -1.4, 92, -1.6],
            [-3.8, -0.7, -0.7, 87, -1.2],
            [-3.0, -1.0, -0.8, 82, -2.2],
        ]
        # State 2: Capacity constrained
        self.rewards[2] = [
            [-3.0, -0.5, -0.7, 78, -1.5],
            [-3.2, -0.6, -1.0, 75, -1.6],
            [-3.8, -0.8, -1.8, 82, -1.8],
            [-4.5, -0.9, -0.8, 80, -1.5],
            [-3.5, -1.2, -0.9, 72, -2.5],
        ]
        # State 3: Raw material disruption
        self.rewards[3] = [
            [-4.0, -0.8, -0.6, 65, -1.8],
            [-4.2, -0.9, -0.8, 60, -2.0],
            [-5.0, -1.0, -1.5, 70, -2.2],
            [-5.5, -1.2, -0.7, 72, -1.8],
            [-4.5, -1.5, -0.8, 58, -3.0],
        ]
        # State 4: Geopolitical trade block
        self.rewards[4] = [
            [-3.5, -1.5, -0.8, 60, -4.0],
            [-3.8, -1.6, -1.0, 55, -4.5],
            [-4.5, -1.8, -1.6, 65, -5.0],
            [-5.0, -2.0, -0.9, 68, -3.5],
            [-3.0, -1.0, -0.7, 70, -2.5],
        ]


class Distributor(SupplyChainAgent):
    """Agent 2 — Regional Distributors (Franchise Bottlers).
    3 regional DCs: EMEA, APAC, Americas — each with own state space.
    """

    def __init__(self):
        states = [
            "Port congestion / delay",
            "Normal inbound flow",
            "Excess regional stock",
            "Cross-region stock imbalance",
            "Regulatory hold at customs",
        ]
        actions = [
            "Standard weekly order cycle",
            "Inter-region lateral transfer",
            "Air freight emergency order",
            "Activate safety stock buffer",
            "Delay order — wait for rate drop",
        ]
        reward_components = {
            "Freight cost (sea vs air)": -1,
            "Customs duties & delays": -1,
            "Regional service level %": +1,
            "Currency hedging cost": -1,
            "Cold chain failure loss": -1,
        }
        super().__init__("Distributor", states, actions, reward_components)
        self._build_transition_model()
        self._build_reward_model()

    def _build_transition_model(self):
        n_s, n_a = self.n_states, self.n_actions
        self.transitions = np.zeros((n_s, n_a, n_s))

        # State 0: Port congestion
        self.transitions[0, 0] = [0.40, 0.30, 0.05, 0.15, 0.10]
        self.transitions[0, 1] = [0.25, 0.35, 0.10, 0.20, 0.10]
        self.transitions[0, 2] = [0.15, 0.45, 0.10, 0.15, 0.15]
        self.transitions[0, 3] = [0.30, 0.35, 0.10, 0.15, 0.10]
        self.transitions[0, 4] = [0.50, 0.15, 0.05, 0.20, 0.10]

        # State 1: Normal flow
        self.transitions[1, 0] = [0.10, 0.55, 0.15, 0.10, 0.10]
        self.transitions[1, 1] = [0.10, 0.45, 0.20, 0.15, 0.10]
        self.transitions[1, 2] = [0.08, 0.42, 0.20, 0.15, 0.15]
        self.transitions[1, 3] = [0.05, 0.55, 0.20, 0.10, 0.10]
        self.transitions[1, 4] = [0.15, 0.40, 0.10, 0.15, 0.20]

        # State 2: Excess stock
        self.transitions[2, 0] = [0.10, 0.40, 0.30, 0.15, 0.05]
        self.transitions[2, 1] = [0.10, 0.45, 0.15, 0.25, 0.05]
        self.transitions[2, 2] = [0.10, 0.35, 0.25, 0.20, 0.10]
        self.transitions[2, 3] = [0.05, 0.40, 0.35, 0.15, 0.05]
        self.transitions[2, 4] = [0.10, 0.30, 0.40, 0.15, 0.05]

        # State 3: Cross-region imbalance
        self.transitions[3, 0] = [0.15, 0.30, 0.10, 0.35, 0.10]
        self.transitions[3, 1] = [0.10, 0.40, 0.10, 0.25, 0.15]
        self.transitions[3, 2] = [0.10, 0.35, 0.10, 0.30, 0.15]
        self.transitions[3, 3] = [0.10, 0.35, 0.10, 0.30, 0.15]
        self.transitions[3, 4] = [0.20, 0.20, 0.05, 0.40, 0.15]

        # State 4: Regulatory hold
        self.transitions[4, 0] = [0.15, 0.20, 0.05, 0.15, 0.45]
        self.transitions[4, 1] = [0.10, 0.25, 0.05, 0.15, 0.45]
        self.transitions[4, 2] = [0.10, 0.30, 0.05, 0.10, 0.45]
        self.transitions[4, 3] = [0.10, 0.25, 0.10, 0.15, 0.40]
        self.transitions[4, 4] = [0.20, 0.15, 0.05, 0.10, 0.50]

    def _build_reward_model(self):
        n_s, n_a = self.n_states, self.n_actions
        n_r = len(self.reward_components)
        self.rewards = np.zeros((n_s, n_a, n_r))

        # [freight_cost, customs, service_level, hedging, cold_chain]
        # State 0: Port congestion
        self.rewards[0] = [
            [-3.5, -2.5, 72, -0.8, -1.5],
            [-2.0, -1.5, 78, -1.2, -1.0],
            [-8.0, -1.0, 88, -0.5, -0.5],
            [-3.0, -2.0, 80, -0.8, -1.2],
            [-2.0, -3.5, 60, -0.5, -2.5],
        ]
        # State 1: Normal flow
        self.rewards[1] = [
            [-2.0, -1.0, 90, -0.5, -0.3],
            [-2.5, -1.2, 85, -0.8, -0.4],
            [-7.0, -0.8, 95, -0.4, -0.2],
            [-2.2, -1.0, 92, -0.5, -0.3],
            [-1.5, -0.8, 82, -0.3, -0.5],
        ]
        # State 2: Excess stock
        self.rewards[2] = [
            [-2.5, -1.2, 88, -0.6, -1.0],
            [-1.5, -1.0, 82, -1.0, -0.8],
            [-7.5, -0.8, 90, -0.4, -0.5],
            [-2.0, -1.0, 85, -0.5, -1.2],
            [-1.0, -0.8, 78, -0.3, -1.5],
        ]
        # State 3: Cross-region imbalance
        self.rewards[3] = [
            [-3.0, -2.0, 70, -1.0, -1.2],
            [-1.8, -1.5, 82, -1.5, -0.8],
            [-8.5, -1.2, 85, -0.8, -0.6],
            [-2.5, -1.8, 75, -1.0, -1.0],
            [-2.0, -2.5, 62, -0.5, -2.0],
        ]
        # State 4: Regulatory hold
        self.rewards[4] = [
            [-3.5, -4.0, 55, -1.2, -2.0],
            [-2.5, -3.0, 65, -1.5, -1.5],
            [-9.0, -2.0, 75, -0.8, -1.0],
            [-3.0, -3.5, 60, -1.0, -1.8],
            [-2.0, -5.0, 45, -0.5, -3.0],
        ]


class Retailer(SupplyChainAgent):
    """Agent 3 — Global Retailers.
    Demand signals span 180 countries with vastly different consumer patterns, regulations, price sensitivity.
    """

    def __init__(self):
        states = [
            "Multi-region peak (summer + Ramadan)",
            "Single-region peak",
            "Global off-peak",
            "Sugar tax regulation active",
            "Competitor global campaign",
        ]
        actions = [
            "Global price hold strategy",
            "Region-specific promotion",
            "SKU rationalisation",
            "Push zero-sugar variant",
            "Bundling with local brand",
        ]
        reward_components = {
            "Global revenue (multi-currency)": +1,
            "Localisation compliance cost": -1,
            "Global stockout penalty": -1,
            "Market share vs competitor": +1,
            "Waste (perishability by region)": -1,
        }
        super().__init__("Retailer", states, actions, reward_components)
        self._build_transition_model()
        self._build_reward_model()

    def _build_transition_model(self):
        n_s, n_a = self.n_states, self.n_actions
        self.transitions = np.zeros((n_s, n_a, n_s))

        # State 0: Multi-region peak
        self.transitions[0, 0] = [0.30, 0.35, 0.15, 0.10, 0.10]
        self.transitions[0, 1] = [0.25, 0.40, 0.15, 0.10, 0.10]
        self.transitions[0, 2] = [0.20, 0.35, 0.25, 0.10, 0.10]
        self.transitions[0, 3] = [0.25, 0.30, 0.15, 0.20, 0.10]
        self.transitions[0, 4] = [0.30, 0.30, 0.10, 0.10, 0.20]

        # State 1: Single-region peak
        self.transitions[1, 0] = [0.15, 0.40, 0.25, 0.10, 0.10]
        self.transitions[1, 1] = [0.20, 0.35, 0.20, 0.10, 0.15]
        self.transitions[1, 2] = [0.10, 0.30, 0.40, 0.10, 0.10]
        self.transitions[1, 3] = [0.10, 0.35, 0.20, 0.25, 0.10]
        self.transitions[1, 4] = [0.15, 0.30, 0.15, 0.10, 0.30]

        # State 2: Global off-peak
        self.transitions[2, 0] = [0.10, 0.20, 0.50, 0.10, 0.10]
        self.transitions[2, 1] = [0.15, 0.25, 0.35, 0.10, 0.15]
        self.transitions[2, 2] = [0.05, 0.15, 0.60, 0.10, 0.10]
        self.transitions[2, 3] = [0.08, 0.17, 0.40, 0.25, 0.10]
        self.transitions[2, 4] = [0.10, 0.20, 0.35, 0.10, 0.25]

        # State 3: Sugar tax active
        self.transitions[3, 0] = [0.10, 0.15, 0.15, 0.45, 0.15]
        self.transitions[3, 1] = [0.10, 0.20, 0.10, 0.45, 0.15]
        self.transitions[3, 2] = [0.08, 0.12, 0.20, 0.50, 0.10]
        self.transitions[3, 3] = [0.10, 0.15, 0.10, 0.50, 0.15]
        self.transitions[3, 4] = [0.10, 0.15, 0.10, 0.40, 0.25]

        # State 4: Competitor campaign
        self.transitions[4, 0] = [0.10, 0.15, 0.15, 0.10, 0.50]
        self.transitions[4, 1] = [0.10, 0.20, 0.10, 0.10, 0.50]
        self.transitions[4, 2] = [0.05, 0.10, 0.20, 0.10, 0.55]
        self.transitions[4, 3] = [0.10, 0.15, 0.10, 0.20, 0.45]
        self.transitions[4, 4] = [0.15, 0.25, 0.10, 0.10, 0.40]

    def _build_reward_model(self):
        n_s, n_a = self.n_states, self.n_actions
        n_r = len(self.reward_components)
        self.rewards = np.zeros((n_s, n_a, n_r))

        # [revenue, compliance_cost, stockout, market_share, waste]
        # State 0: Multi-region peak
        self.rewards[0] = [
            [120, -3.0, -8.0, 42, -5.0],
            [135, -5.0, -4.0, 45, -4.0],
            [105, -2.0, -6.0, 38, -3.0],
            [115, -4.0, -5.0, 44, -3.5],
            [125, -6.0, -3.0, 46, -4.5],
        ]
        # State 1: Single-region peak
        self.rewards[1] = [
            [95, -2.0, -5.0, 40, -3.0],
            [110, -4.0, -3.0, 44, -2.5],
            [85, -1.5, -4.0, 37, -2.0],
            [92, -3.0, -3.5, 42, -2.0],
            [100, -5.0, -2.0, 43, -3.0],
        ]
        # State 2: Global off-peak
        self.rewards[2] = [
            [70, -1.5, -2.0, 38, -2.0],
            [80, -3.0, -1.5, 40, -1.5],
            [65, -1.0, -2.5, 35, -1.0],
            [72, -2.0, -2.0, 39, -1.2],
            [75, -4.0, -1.0, 41, -2.5],
        ]
        # State 3: Sugar tax active
        self.rewards[3] = [
            [80, -5.0, -4.0, 35, -3.0],
            [90, -7.0, -3.0, 38, -2.5],
            [75, -3.5, -5.0, 32, -2.0],
            [95, -4.0, -2.0, 42, -1.5],
            [85, -6.0, -3.0, 40, -2.5],
        ]
        # State 4: Competitor campaign
        self.rewards[4] = [
            [75, -2.0, -6.0, 30, -3.0],
            [90, -4.0, -4.0, 36, -2.5],
            [70, -1.5, -5.0, 28, -2.0],
            [80, -3.0, -4.5, 34, -2.0],
            [95, -5.0, -3.0, 38, -3.5],
        ]
