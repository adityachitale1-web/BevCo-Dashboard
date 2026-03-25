"""
AHP (Analytic Hierarchy Process) and TOPSIS (Technique for Order of Preference
by Similarity to Ideal Solution) for multi-criteria decision making.

Evaluates trade-offs across: Cost, Delivery Speed, Sustainability, and Risk
for each agent's action alternatives.
"""
import numpy as np
import pandas as pd


class AHP:
    """
    Analytic Hierarchy Process for computing criteria weights.
    Criteria: Cost, Delivery Speed, Sustainability, Risk
    """

    CRITERIA = ["Cost", "Delivery Speed", "Sustainability", "Risk"]

    def __init__(self, pairwise_matrix=None):
        if pairwise_matrix is not None:
            self.pairwise = np.array(pairwise_matrix, dtype=float)
        else:
            # Default pairwise comparison matrix (expert judgement for BevCo scenario)
            # Scale: 1=equal, 3=moderate, 5=strong, 7=very strong, 9=extreme
            self.pairwise = np.array([
                #  Cost   Speed  Sust   Risk
                [1,     3,     2,     1/2],    # Cost vs others
                [1/3,   1,     1/2,   1/3],    # Delivery Speed
                [1/2,   2,     1,     1/2],    # Sustainability
                [2,     3,     2,     1],       # Risk
            ])

        self.n_criteria = len(self.CRITERIA)
        self.weights = None
        self.cr = None  # consistency ratio

    def compute_weights(self):
        """Compute priority weights using the eigenvector method."""
        # Normalize columns
        col_sums = self.pairwise.sum(axis=0)
        normalized = self.pairwise / col_sums

        # Average across rows = priority vector
        self.weights = normalized.mean(axis=1)

        # Consistency check
        self._check_consistency()
        return self.weights

    def _check_consistency(self):
        """Compute Consistency Ratio (CR). CR < 0.10 is acceptable."""
        # Random Index values for n=1..10
        ri_table = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12,
                    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}

        n = self.n_criteria
        # Compute lambda_max
        weighted_sum = self.pairwise @ self.weights
        lambda_vals = weighted_sum / self.weights
        lambda_max = np.mean(lambda_vals)

        # Consistency Index
        ci = (lambda_max - n) / (n - 1)
        ri = ri_table.get(n, 1.0)
        self.cr = ci / ri if ri > 0 else 0
        self.ci = ci
        self.lambda_max = lambda_max

    def get_results_df(self):
        """Return AHP results as a DataFrame."""
        if self.weights is None:
            self.compute_weights()

        return pd.DataFrame({
            "Criterion": self.CRITERIA,
            "Weight": self.weights,
            "Weight %": self.weights * 100,
        })


class TOPSIS:
    """
    TOPSIS for ranking action alternatives based on multiple criteria.
    """

    def __init__(self, decision_matrix, weights, criteria_types):
        """
        Parameters:
            decision_matrix: (n_alternatives x n_criteria) matrix
            weights: criteria weights from AHP
            criteria_types: list of +1 (benefit) or -1 (cost) for each criterion
        """
        self.original_matrix = np.array(decision_matrix, dtype=float)
        self.weights = np.array(weights, dtype=float)
        self.criteria_types = np.array(criteria_types)
        self.n_alternatives = self.original_matrix.shape[0]
        self.n_criteria = self.original_matrix.shape[1]

    def solve(self):
        """Execute the TOPSIS procedure and return rankings."""
        # Step 1: Normalize the decision matrix (vector normalization)
        norms = np.sqrt((self.original_matrix ** 2).sum(axis=0))
        norms = np.where(norms == 0, 1, norms)  # avoid division by zero
        normalized = self.original_matrix / norms

        # Step 2: Weighted normalized matrix
        weighted = normalized * self.weights

        # Step 3: Determine ideal best (A+) and ideal worst (A-)
        ideal_best = np.zeros(self.n_criteria)
        ideal_worst = np.zeros(self.n_criteria)

        for j in range(self.n_criteria):
            if self.criteria_types[j] == 1:  # benefit
                ideal_best[j] = weighted[:, j].max()
                ideal_worst[j] = weighted[:, j].min()
            else:  # cost
                ideal_best[j] = weighted[:, j].min()
                ideal_worst[j] = weighted[:, j].max()

        # Step 4: Euclidean distances
        dist_best = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
        dist_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))

        # Step 5: Relative closeness to ideal solution
        closeness = dist_worst / (dist_best + dist_worst + 1e-10)

        # Rank (higher closeness = better)
        ranks = closeness.argsort()[::-1] + 1
        rank_order = np.empty_like(ranks)
        rank_order[ranks - 1] = np.arange(1, len(ranks) + 1)

        self.results = {
            "normalized": normalized,
            "weighted": weighted,
            "ideal_best": ideal_best,
            "ideal_worst": ideal_worst,
            "dist_best": dist_best,
            "dist_worst": dist_worst,
            "closeness": closeness,
            "ranks": rank_order,
        }
        return self.results

    def get_results_df(self, alternative_names=None):
        """Return TOPSIS results as a DataFrame."""
        if not hasattr(self, "results"):
            self.solve()

        if alternative_names is None:
            alternative_names = [f"A{i+1}" for i in range(self.n_alternatives)]

        return pd.DataFrame({
            "Alternative": alternative_names,
            "D+ (Dist to Best)": self.results["dist_best"],
            "D- (Dist to Worst)": self.results["dist_worst"],
            "Closeness Score": self.results["closeness"],
            "Rank": self.results["ranks"],
        }).sort_values("Rank")


def build_agent_decision_matrix(agent, state_idx, criteria_mapping=None):
    """
    Build a TOPSIS decision matrix for a given agent in a given state.
    Maps the agent's reward components to the 4 MCDM criteria:
    Cost, Delivery Speed, Sustainability, Risk.

    Returns:
        decision_matrix: (n_actions x 4) matrix
        criteria_types: [cost(-1), benefit(+1), benefit(+1), cost(-1)]
    """
    rewards = agent.rewards[state_idx]  # (n_actions, n_reward_components)

    if criteria_mapping is None:
        # Default mapping based on agent type
        if agent.name == "Manufacturer":
            # Cost = prod_cost + tariff, Speed = fill_rate, Sust = -carbon, Risk = fx + disruption proxy
            decision_matrix = np.column_stack([
                np.abs(rewards[:, 0]) + np.abs(rewards[:, 4]),  # Cost
                rewards[:, 3],                                    # Speed (fill rate)
                100 - np.abs(rewards[:, 2]) * 20,                # Sustainability
                100 - (np.abs(rewards[:, 1]) + np.abs(rewards[:, 4])) * 15,  # Risk (inverted)
            ])
        elif agent.name == "Distributor":
            # Cost = freight + customs, Speed = service_level, Sust = -cold_chain, Risk = hedging proxy
            decision_matrix = np.column_stack([
                np.abs(rewards[:, 0]) + np.abs(rewards[:, 1]),  # Cost
                rewards[:, 2],                                    # Speed (service level)
                100 - np.abs(rewards[:, 4]) * 15,                # Sustainability
                100 - np.abs(rewards[:, 3]) * 20,                # Risk
            ])
        else:  # Retailer
            # Cost = compliance, Speed = -stockout (proxy), Sust = -waste, Risk = competitor share
            decision_matrix = np.column_stack([
                np.abs(rewards[:, 1]),                           # Cost
                100 - np.abs(rewards[:, 2]) * 5,                 # Speed
                100 - np.abs(rewards[:, 4]) * 10,                # Sustainability
                rewards[:, 3],                                    # Risk (market share)
            ])
    else:
        decision_matrix = criteria_mapping(rewards)

    criteria_types = [-1, 1, 1, 1]  # Cost=minimize, others=maximize
    return decision_matrix, criteria_types


def run_ahp_topsis_for_agent(agent, state_idx, ahp_weights):
    """Run full AHP-TOPSIS analysis for an agent in a given state."""
    dm, ct = build_agent_decision_matrix(agent, state_idx)
    topsis = TOPSIS(dm, ahp_weights, ct)
    results = topsis.solve()
    results_df = topsis.get_results_df(agent.actions)
    return results_df, dm, results
