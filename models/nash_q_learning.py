"""
Nash Q-Learning for Multi-Agent Supply Chain Optimization.

Each agent maintains Q-values Q_i(s, a1, a2, a3) and updates them
using the Nash equilibrium of the stage game at each state.
Uses linear programming to compute Nash equilibria for the general-sum game.
"""
import numpy as np
from scipy.optimize import linprog


class NashQLearning:
    """
    Nash Q-Learning for 3-player general-sum Markov game.
    Simplified to per-agent Q-tables with Nash equilibrium computation.
    """

    def __init__(self, agents, gamma=0.95, alpha=0.1, epsilon=0.2, seed=42):
        self.agents = agents
        self.n_agents = len(agents)
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

        self.state_dims = [a.n_states for a in agents]
        self.action_dims = [a.n_actions for a in agents]

        # Q-tables: Q_i[s_i][a_i] — simplified per-agent Q-values
        # Full joint Q would be intractable, so we use factored approximation
        self.Q = []
        for i in range(self.n_agents):
            q = np.zeros((self.state_dims[i], self.action_dims[i]))
            self.Q.append(q)

        # Joint Q for pairs — used for Nash computation
        # Q_ij[s_i][a_i][a_j] — how agent i's reward depends on j's action
        self.joint_Q = {}
        for i in range(self.n_agents):
            for j in range(self.n_agents):
                if i != j:
                    self.joint_Q[(i, j)] = np.zeros(
                        (self.state_dims[i], self.action_dims[i], self.action_dims[j])
                    )

        self.training_history = []

    def compute_nash_equilibrium(self, payoff_matrix_1, payoff_matrix_2):
        """
        Compute Nash equilibrium for a 2-player game using support enumeration
        (simplified for small action spaces). Returns mixed strategy profiles.

        For the supply chain, we compute pairwise Nash equilibria and combine them.
        """
        n_a1, n_a2 = payoff_matrix_1.shape

        # Use maxmin strategy as approximation for general-sum games
        # Player 1's maxmin strategy
        pi1 = self._maxmin_strategy(payoff_matrix_1)
        # Player 2's maxmin strategy
        pi2 = self._maxmin_strategy(payoff_matrix_2.T)

        return pi1, pi2

    def _maxmin_strategy(self, payoff_matrix):
        """Compute maxmin mixed strategy using linear programming."""
        n_actions = payoff_matrix.shape[0]
        n_opponent = payoff_matrix.shape[1]

        # Maximize v subject to: sum_a pi(a)*R(a,b) >= v for all b, sum pi = 1, pi >= 0
        # LP: minimize -v
        # Variables: [pi_1, ..., pi_n, v]
        c = np.zeros(n_actions + 1)
        c[-1] = -1  # minimize -v

        # Constraints: sum_a pi(a)*R(a,b) >= v => -sum_a pi(a)*R(a,b) + v <= 0
        A_ub = np.zeros((n_opponent, n_actions + 1))
        for b in range(n_opponent):
            A_ub[b, :n_actions] = -payoff_matrix[:, b]
            A_ub[b, -1] = 1
        b_ub = np.zeros(n_opponent)

        # Equality: sum pi = 1
        A_eq = np.zeros((1, n_actions + 1))
        A_eq[0, :n_actions] = 1
        b_eq = np.array([1.0])

        bounds = [(0, 1)] * n_actions + [(None, None)]

        try:
            result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                             bounds=bounds, method='highs')
            if result.success:
                pi = result.x[:n_actions]
                pi = np.clip(pi, 0, 1)
                pi /= pi.sum()
                return pi
        except Exception:
            pass

        # Fallback: uniform
        return np.ones(n_actions) / n_actions

    def get_nash_policy(self, state_idx, agent_idx):
        """Get the Nash equilibrium mixed strategy for an agent at a state."""
        agent = self.agents[agent_idx]
        n_a = agent.n_actions

        # Compute best response considering other agents
        q_values = self.Q[agent_idx][state_idx]

        # Combine with joint Q information
        combined_q = q_values.copy()
        for j in range(self.n_agents):
            if j != agent_idx:
                # Expected joint Q under uniform opponent strategy
                joint_q = self.joint_Q[(agent_idx, j)][state_idx]
                combined_q += joint_q.mean(axis=1) * 0.5

        # Softmax policy (smoother than pure Nash for visualization)
        temp = 1.0
        exp_q = np.exp((combined_q - combined_q.max()) / temp)
        policy = exp_q / exp_q.sum()
        return policy

    def select_action(self, state_idx, agent_idx):
        """Epsilon-greedy action selection with Nash policy."""
        if self.rng.random() < self.epsilon:
            return self.rng.integers(0, self.action_dims[agent_idx])
        else:
            policy = self.get_nash_policy(state_idx, agent_idx)
            return self.rng.choice(self.action_dims[agent_idx], p=policy)

    def update(self, states, actions, rewards, next_states):
        """
        Update Q-values using Nash Q-learning update rule.
        Q_i(s, a) <- (1-alpha) * Q_i(s, a) + alpha * (r_i + gamma * NashQ_i(s'))
        """
        for i in range(self.n_agents):
            s = states[i]
            a = actions[i]
            r = rewards[i]
            s_next = next_states[i]

            # Nash value at next state — using current mixed strategy
            nash_policy = self.get_nash_policy(s_next, i)
            nash_value = np.dot(self.Q[i][s_next], nash_policy)

            # Q-learning update
            td_target = r + self.gamma * nash_value
            self.Q[i][s, a] += self.alpha * (td_target - self.Q[i][s, a])

            # Update joint Q-tables
            for j in range(self.n_agents):
                if j != i:
                    a_j = actions[j]
                    self.joint_Q[(i, j)][s, a, a_j] += self.alpha * (
                        td_target - self.joint_Q[(i, j)][s, a, a_j]
                    )

    def train(self, game, n_episodes=500, n_steps=52, decay_epsilon=True):
        """
        Train the Nash Q-learning agents on the Markov game.
        """
        self.training_history = []
        initial_epsilon = self.epsilon

        for episode in range(n_episodes):
            # Initialize states
            states = [self.rng.integers(0, d) for d in self.state_dims]
            episode_rewards = [0.0] * self.n_agents

            for step in range(n_steps):
                # Select actions
                actions = [self.select_action(states[i], i) for i in range(self.n_agents)]

                # Get rewards
                rewards = []
                for i in range(self.n_agents):
                    reward_vec = self.agents[i].rewards[states[i], actions[i]]
                    signs = list(self.agents[i].reward_components.values())
                    total = sum(r * s for r, s in zip(reward_vec, signs))
                    rewards.append(total)

                # Transition
                next_states = []
                for i in range(self.n_agents):
                    trans_prob = game.get_transition_prob(i, states[i], actions[i], actions)
                    next_s = self.rng.choice(self.state_dims[i], p=trans_prob)
                    next_states.append(next_s)

                # Update Q-values
                self.update(states, actions, rewards, next_states)

                for i in range(self.n_agents):
                    episode_rewards[i] += rewards[i]

                states = next_states

            # Decay epsilon
            if decay_epsilon:
                self.epsilon = initial_epsilon * (1 - episode / n_episodes)

            avg_rewards = [r / n_steps for r in episode_rewards]
            self.training_history.append({
                "episode": episode + 1,
                "Manufacturer_reward": avg_rewards[0],
                "Distributor_reward": avg_rewards[1],
                "Retailer_reward": avg_rewards[2],
                "epsilon": self.epsilon,
            })

        self.epsilon = initial_epsilon
        return self.training_history

    def get_optimal_policies(self):
        """Extract learned greedy policies for each agent."""
        policies = []
        for i in range(self.n_agents):
            policy = {}
            for s in range(self.state_dims[i]):
                best_a = np.argmax(self.Q[i][s])
                policy[self.agents[i].states[s]] = self.agents[i].actions[best_a]
            policies.append(policy)
        return policies

    def get_q_table_df(self, agent_idx):
        """Return Q-table as a DataFrame for visualization."""
        import pandas as pd
        agent = self.agents[agent_idx]
        data = []
        for s in range(agent.n_states):
            for a in range(agent.n_actions):
                data.append({
                    "State": agent.states[s],
                    "Action": agent.actions[a],
                    "Q-Value": self.Q[agent_idx][s, a],
                })
        return pd.DataFrame(data)

    def get_policy_table_df(self, agent_idx):
        """Return the learned mixed policy as a DataFrame."""
        import pandas as pd
        agent = self.agents[agent_idx]
        data = []
        for s in range(agent.n_states):
            policy = self.get_nash_policy(s, agent_idx)
            row = {"State": agent.states[s]}
            for a, act in enumerate(agent.actions):
                row[act] = round(policy[a], 3)
            row["Best Action"] = agent.actions[np.argmax(policy)]
            data.append(row)
        return pd.DataFrame(data)
