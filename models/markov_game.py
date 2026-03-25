"""
Markov Game framework for multi-agent supply chain simulation.
Models the joint state-action space and computes transition dynamics
and expected rewards under uncertainty for 3 interacting agents.
"""
import numpy as np
import pandas as pd


class MarkovSupplyChainGame:
    """
    A Markov Game M = (N, S, {A_i}, P, {R_i}, gamma) for the supply chain.
    N = 3 agents (Manufacturer, Distributor, Retailer)
    S = joint state space (S1 x S2 x S3)
    A_i = action set for agent i
    P = joint transition probabilities
    R_i = reward function for agent i
    gamma = discount factor
    """

    def __init__(self, manufacturer, distributor, retailer, gamma=0.95):
        self.agents = [manufacturer, distributor, retailer]
        self.agent_names = [a.name for a in self.agents]
        self.gamma = gamma
        self.n_agents = 3

        # Joint state is a tuple (s1, s2, s3)
        self.state_dims = [a.n_states for a in self.agents]
        self.action_dims = [a.n_actions for a in self.agents]
        self.n_joint_states = np.prod(self.state_dims)
        self.n_joint_actions = np.prod(self.action_dims)

        # Cross-agent influence factors — how one agent's action affects others
        self._build_cross_influence()

    def _build_cross_influence(self):
        """
        Build cross-agent influence matrices.
        E.g., Manufacturer running at full capacity increases Distributor's
        probability of normal flow; Retailer promotions increase Distributor demand.
        """
        # influence[i][j] = how agent j's action affects agent i's transitions
        # shape: (target_agent_n_actions, source_agent_n_actions) -> modifier
        self.cross_influence = {}

        # Manufacturer -> Distributor influence
        # If manufacturer runs full capacity → more supply → higher chance of normal flow for distributor
        self.cross_influence[("Distributor", "Manufacturer")] = np.array([
            [0.00, 0.02, -0.03, 0.01, -0.02],   # shift cheaper → slight positive
            [0.01, 0.00, -0.02, 0.00, -0.01],   # 80% → minimal
            [0.03, 0.05, 0.00, 0.02, -0.01],    # full capacity → more supply
            [0.02, 0.03, -0.01, 0.00, 0.01],    # emergency → helps
            [-0.02, -0.01, -0.04, -0.01, 0.00], # re-route → delays
        ])

        # Retailer -> Distributor influence
        # If retailer runs promotions → demand surge → distributor may face imbalance
        self.cross_influence[("Distributor", "Retailer")] = np.array([
            [0.00, -0.02, 0.02, 0.01, -0.01],
            [-0.03, 0.00, 0.01, -0.01, -0.02],
            [0.01, 0.01, 0.00, 0.02, -0.01],
            [-0.01, -0.02, 0.01, 0.00, 0.01],
            [0.02, 0.01, -0.01, -0.01, 0.00],
        ])

        # Distributor -> Manufacturer influence
        self.cross_influence[("Manufacturer", "Distributor")] = np.array([
            [0.00, 0.01, 0.02, -0.01, -0.02],
            [-0.01, 0.00, 0.01, 0.01, -0.01],
            [0.02, 0.01, 0.00, -0.02, 0.01],
            [0.01, -0.01, -0.01, 0.00, 0.02],
            [-0.02, -0.01, 0.01, 0.01, 0.00],
        ])

        # Distributor -> Retailer influence
        self.cross_influence[("Retailer", "Distributor")] = np.array([
            [0.00, -0.01, 0.03, 0.01, -0.02],
            [0.01, 0.00, 0.02, -0.01, -0.01],
            [-0.02, 0.01, 0.00, 0.01, 0.02],
            [0.01, -0.01, 0.01, 0.00, -0.01],
            [-0.01, 0.02, -0.01, 0.01, 0.00],
        ])

    def get_transition_prob(self, agent_idx, state, action, other_actions):
        """
        Get modified transition probability for an agent, considering cross-agent influence.
        """
        agent = self.agents[agent_idx]
        base_prob = agent.transitions[state, action].copy()

        # Apply cross-agent influences
        for j, other_action in enumerate(other_actions):
            if j == agent_idx:
                continue
            key = (agent.name, self.agents[j].name)
            if key in self.cross_influence:
                influence = self.cross_influence[key]
                modifier = influence[action, other_action]
                # Shift probability toward "better" or "worse" states
                base_prob[1] += modifier  # normal state
                base_prob[0] -= modifier * 0.5
                base_prob[-1] -= modifier * 0.5

        # Ensure valid probability distribution
        base_prob = np.clip(base_prob, 0.01, 1.0)
        base_prob /= base_prob.sum()
        return base_prob

    def simulate_episode(self, n_steps=52, initial_states=None, policies=None, rng=None):
        """
        Simulate one episode of the Markov game for n_steps (weeks).

        Parameters:
            n_steps: number of time steps (default 52 = 1 year)
            initial_states: tuple of initial state indices for each agent
            policies: list of policy functions (state -> action) for each agent,
                      or None for random policies
            rng: numpy random generator

        Returns:
            history: dict with keys 'states', 'actions', 'rewards' — each a list of tuples
        """
        if rng is None:
            rng = np.random.default_rng(42)

        if initial_states is None:
            initial_states = tuple(rng.integers(0, d) for d in self.state_dims)

        current_states = list(initial_states)
        history = {"states": [], "actions": [], "rewards": [], "reward_details": []}

        for t in range(n_steps):
            # Select actions
            if policies is None:
                actions = [rng.integers(0, d) for d in self.action_dims]
            else:
                actions = [policies[i](current_states[i]) for i in range(self.n_agents)]

            # Record
            history["states"].append(tuple(current_states))
            history["actions"].append(tuple(actions))

            # Compute rewards
            step_rewards = []
            step_reward_details = []
            for i in range(self.n_agents):
                reward_vec = self.agents[i].rewards[current_states[i], actions[i]]
                signs = list(self.agents[i].reward_components.values())
                # Aggregate: costs are negative, benefits weighted
                total = sum(r * s for r, s in zip(reward_vec, signs))
                step_rewards.append(total)
                step_reward_details.append(reward_vec.copy())

            history["rewards"].append(tuple(step_rewards))
            history["reward_details"].append(step_reward_details)

            # Transition to next states
            next_states = []
            for i in range(self.n_agents):
                trans_prob = self.get_transition_prob(i, current_states[i], actions[i], actions)
                next_s = rng.choice(self.state_dims[i], p=trans_prob)
                next_states.append(next_s)

            current_states = next_states

        return history

    def simulate_multiple_episodes(self, n_episodes=100, n_steps=52, policies=None, seed=42):
        """Run multiple episodes and aggregate results."""
        rng = np.random.default_rng(seed)
        all_histories = []
        for ep in range(n_episodes):
            ep_rng = np.random.default_rng(seed + ep)
            history = self.simulate_episode(n_steps=n_steps, policies=policies, rng=ep_rng)
            all_histories.append(history)
        return all_histories

    def history_to_dataframe(self, history):
        """Convert a simulation history to a pandas DataFrame."""
        rows = []
        for t in range(len(history["states"])):
            row = {"week": t + 1}
            for i, agent in enumerate(self.agents):
                row[f"{agent.name}_state"] = agent.states[history["states"][t][i]]
                row[f"{agent.name}_action"] = agent.actions[history["actions"][t][i]]
                row[f"{agent.name}_reward"] = history["rewards"][t][i]

                # Reward details
                for j, comp in enumerate(agent.reward_components.keys()):
                    row[f"{agent.name}_{comp}"] = history["reward_details"][t][i][j]

            rows.append(row)
        return pd.DataFrame(rows)

    def compute_state_frequencies(self, histories):
        """Compute state visitation frequencies from multiple episodes."""
        freq = {}
        for i, agent in enumerate(self.agents):
            counts = np.zeros(agent.n_states)
            total = 0
            for hist in histories:
                for states in hist["states"]:
                    counts[states[i]] += 1
                    total += 1
            freq[agent.name] = {
                agent.states[s]: counts[s] / total for s in range(agent.n_states)
            }
        return freq

    def compute_avg_rewards(self, histories):
        """Compute average rewards per agent across episodes."""
        avg = {}
        for i, agent in enumerate(self.agents):
            rewards = []
            for hist in histories:
                ep_reward = np.mean([r[i] for r in hist["rewards"]])
                rewards.append(ep_reward)
            avg[agent.name] = {
                "mean": np.mean(rewards),
                "std": np.std(rewards),
                "min": np.min(rewards),
                "max": np.max(rewards),
            }
        return avg
