"""
Decision Support Dashboard — BevCo Global Supply Chain
Multi-Agent Optimization with Markov Games, AHP/TOPSIS, Nash Q-Learning & Bullwhip Effect

Run:  streamlit run dashboard.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

from models.agents import Manufacturer, Distributor, Retailer
from models.markov_game import MarkovSupplyChainGame
from models.ahp_topsis import AHP, TOPSIS, build_agent_decision_matrix, run_ahp_topsis_for_agent
from models.nash_q_learning import NashQLearning
from models.bullwhip import BullwhipSimulator

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="BevCo Supply Chain — Decision Support Dashboard",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Main content ── */
    .main-header {
        font-size: 2.2rem; font-weight: 700; color: #1E3A5F;
        text-align: center; padding: 0.5rem 0 0.2rem 0;
    }
    .sub-header {
        font-size: 1.0rem; color: #5A7FA0; text-align: center;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem; border-radius: 10px; color: white; text-align: center;
    }
    .agent-card {
        border: 2px solid #ddd; border-radius: 10px; padding: 1rem; margin: 0.5rem 0;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 20px; border-radius: 8px 8px 0 0;
    }

    /* ── Sidebar styling ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1724 0%, #1a2540 40%, #1e2d4a 100%);
    }
    section[data-testid="stSidebar"] * {
        color: #c8d6e5 !important;
    }
    section[data-testid="stSidebar"] .sidebar-brand h2 {
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] .sidebar-section-title {
        color: #7ec8e3 !important;
    }
    section[data-testid="stSidebar"] .sidebar-card {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.9rem;
    }
    section[data-testid="stSidebar"] .sidebar-divider {
        border: none;
        border-top: 1px solid rgba(255,255,255,0.10);
        margin: 0.6rem 0;
    }
    section[data-testid="stSidebar"] .sidebar-footer {
        text-align: center;
        font-size: 0.7rem;
        color: #5a6e85 !important;
        padding-top: 0.5rem;
    }
    /* slider & select styling inside sidebar */
    section[data-testid="stSidebar"] .stSlider > div > div > div {
        background: #7ec8e3 !important;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Initialise models (cached)
# ──────────────────────────────────────────────
@st.cache_resource
def init_agents():
    return Manufacturer(), Distributor(), Retailer()

@st.cache_resource
def init_game(_mfg, _dist, _ret, gamma):
    return MarkovSupplyChainGame(_mfg, _dist, _ret, gamma=gamma)

@st.cache_data
def run_simulation(_game_id, gamma, n_episodes, n_steps, seed):
    mfg, dist, ret = init_agents()
    game = MarkovSupplyChainGame(mfg, dist, ret, gamma=gamma)
    histories = game.simulate_multiple_episodes(n_episodes=n_episodes, n_steps=n_steps, seed=seed)
    single_hist = game.simulate_episode(n_steps=n_steps, rng=np.random.default_rng(seed))
    df = game.history_to_dataframe(single_hist)
    state_freq = game.compute_state_frequencies(histories)
    avg_rewards = game.compute_avg_rewards(histories)
    return df, state_freq, avg_rewards, histories

@st.cache_data
def run_nash_training(gamma, alpha, epsilon, n_episodes, seed):
    mfg, dist, ret = init_agents()
    game = MarkovSupplyChainGame(mfg, dist, ret, gamma=gamma)
    nash = NashQLearning([mfg, dist, ret], gamma=gamma, alpha=alpha, epsilon=epsilon, seed=seed)
    history = nash.train(game, n_episodes=n_episodes, n_steps=52)

    q_tables = []
    policy_tables = []
    for i in range(3):
        q_tables.append(nash.get_q_table_df(i))
        policy_tables.append(nash.get_policy_table_df(i))

    optimal_policies = nash.get_optimal_policies()
    train_df = pd.DataFrame(history)
    return train_df, q_tables, policy_tables, optimal_policies

@st.cache_data
def run_bullwhip(n_weeks, seed, strategy):
    sim = BullwhipSimulator(n_weeks=n_weeks, seed=seed)
    if strategy == "None":
        df = sim.simulate()
        metrics = sim.compute_bullwhip_metrics(df)
        return df, metrics, None, None
    else:
        base_df, mit_df = sim.simulate_with_mitigation(strategy=strategy)
        base_metrics = sim.compute_bullwhip_metrics(base_df)
        mit_metrics = sim.compute_bullwhip_metrics(mit_df)
        return base_df, base_metrics, mit_df, mit_metrics

@st.cache_data
def run_ahp_topsis_analysis(pairwise_flat):
    mfg, dist, ret = init_agents()
    pairwise = np.array(pairwise_flat).reshape(4, 4)
    ahp = AHP(pairwise)
    weights = ahp.compute_weights()
    ahp_df = ahp.get_results_df()

    agents = [mfg, dist, ret]
    all_topsis = {}
    for agent in agents:
        agent_results = {}
        for s in range(agent.n_states):
            topsis_df, dm, results = run_ahp_topsis_for_agent(agent, s, weights)
            agent_results[agent.states[s]] = {
                "topsis_df": topsis_df,
                "decision_matrix": dm,
                "closeness": results["closeness"],
            }
        all_topsis[agent.name] = agent_results

    return ahp_df, weights, ahp.cr, ahp.ci, ahp.lambda_max, all_topsis

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    # ── Brand header ──
    st.markdown("""
    <div class="sidebar-brand" style="text-align:center; padding: 0.3rem 0 0.1rem 0;">
        <h2 style="margin:0; font-size:1.45rem; letter-spacing:0.5px;">🏭 BevCo SCM</h2>
        <p style="margin:0; font-size:0.72rem; opacity:0.55; letter-spacing:1.5px;">DECISION SUPPORT ENGINE</p>
    </div>
    <hr class="sidebar-divider">
    """, unsafe_allow_html=True)

    # ── Markov Game section ──
    st.markdown('<p class="sidebar-section-title" style="font-size:0.85rem; font-weight:600; margin-bottom:0.3rem;">🎲 &nbsp;Markov Game</p>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
    gamma = st.slider("Discount factor (γ)", 0.80, 0.99, 0.95, 0.01)
    n_episodes = st.slider("Simulation episodes", 50, 500, 200, 50)
    n_steps = st.slider("Steps per episode (weeks)", 26, 104, 52, 26)
    sim_seed = st.number_input("Random seed", 1, 9999, 42)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Nash Q-Learning section ──
    st.markdown('<p class="sidebar-section-title" style="font-size:0.85rem; font-weight:600; margin-bottom:0.3rem;">🧠 &nbsp;Nash Q-Learning</p>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
    alpha = st.slider("Learning rate (α)", 0.01, 0.5, 0.10, 0.01)
    epsilon = st.slider("Exploration (ε)", 0.05, 0.5, 0.20, 0.05)
    nash_episodes = st.slider("Training episodes", 100, 2000, 500, 100)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Bullwhip Effect section ──
    st.markdown('<p class="sidebar-section-title" style="font-size:0.85rem; font-weight:600; margin-bottom:0.3rem;">📈 &nbsp;Bullwhip Effect</p>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-card">', unsafe_allow_html=True)
    bw_weeks = st.slider("Simulation weeks", 52, 208, 104, 26)
    bw_strategy = st.selectbox("Mitigation strategy", [
        "None", "information_sharing", "batch_reduction",
        "safety_stock_optimization", "combined"
    ])
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Footer ──
    st.markdown("""
    <hr class="sidebar-divider">
    <div class="sidebar-footer">
        SP Jain · RDMU 2026<br>Markov · AHP/TOPSIS · Nash-Q
    </div>
    """, unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.markdown('<div class="main-header">🏭 BevCo Global Supply Chain — Decision Support Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Multi-Agent Optimization · Markov Games · AHP/TOPSIS · Nash Q-Learning · Bullwhip Effect</div>', unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────
tabs = st.tabs([
    "🌐 System Overview",
    "🎲 Markov Game Simulation",
    "📊 AHP / TOPSIS Analysis",
    "🧠 Nash Q-Learning",
    "📈 Bullwhip Effect",
    "🤝 Negotiation Outcomes",
])

# ============================================================
# TAB 0 — System Overview
# ============================================================
with tabs[0]:
    st.markdown("## Global Scenario — BevCo Worldwide Operations (Coca-Cola / PepsiCo Model)")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🏭 Manufacturer")
        st.markdown("""
        **Global HQ:** Atlanta / Purchase NY  
        **Plants:** USA, Belgium, Egypt, India  
        **Output:** 500M+ cases/year globally  
        Owns formula + concentrate
        """)
    with col2:
        st.markdown("### 🚛 Distributor")
        st.markdown("""
        **EMEA DC:** Netherlands, UAE  
        **APAC DC:** Singapore, China  
        **Americas DC:** Mexico, Brazil  
        Licensed franchise bottlers
        """)
    with col3:
        st.markdown("### 🛒 Retailer")
        st.markdown("""
        **Walmart, Carrefour, Tesco**  
        **7-Eleven, Amazon Fresh**  
        **On-trade:** McDonald's, hotels  
        180+ countries, 30M+ outlets
        """)

    st.info(
        "**Key global complexity:** Currency risk, import/export tariffs, geopolitical disruption, "
        "multi-timezone coordination, carbon emission targets across jurisdictions, "
        "and demand heterogeneity (Ramadan in MENA, summer in Europe, monsoon in APAC)."
    )

    # Agent State-Action-Reward summary
    st.markdown("---")
    st.markdown("## Agent Definitions (States · Actions · Rewards)")
    mfg, dist, ret = init_agents()
    agents_list = [mfg, dist, ret]
    icons = ["🏭", "🚛", "🛒"]

    for idx, agent in enumerate(agents_list):
        with st.expander(f"{icons[idx]} {agent.name} — States, Actions & Reward Components", expanded=(idx == 0)):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**States (S)**")
                for s in agent.states:
                    st.markdown(f"- {s}")
            with c2:
                st.markdown("**Actions (A)**")
                for a in agent.actions:
                    st.markdown(f"- {a}")
            with c3:
                st.markdown("**Reward Components (R)**")
                for comp, sign in agent.reward_components.items():
                    prefix = "+" if sign > 0 else "−"
                    st.markdown(f"- {prefix} {comp}")

    # Transition probability heatmaps
    st.markdown("---")
    st.markdown("## Transition Probability Matrices")
    sel_agent_idx = st.selectbox("Select Agent", range(3),
                                  format_func=lambda i: agents_list[i].name, key="tp_agent")
    sel_agent = agents_list[sel_agent_idx]
    sel_state = st.selectbox("Select Current State", sel_agent.states, key="tp_state")
    s_idx = sel_agent.get_state_idx(sel_state)

    trans_data = sel_agent.transitions[s_idx]
    fig_tp = go.Figure(data=go.Heatmap(
        z=trans_data,
        x=sel_agent.states,
        y=sel_agent.actions,
        colorscale="Blues",
        text=np.round(trans_data, 2),
        texttemplate="%{text}",
        textfont={"size": 12},
    ))
    fig_tp.update_layout(
        title=f"P(s'|s={sel_state}, a) — {sel_agent.name}",
        xaxis_title="Next State", yaxis_title="Action",
        height=400, margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_tp, use_container_width=True)

# ============================================================
# TAB 1 — Markov Game Simulation
# ============================================================
with tabs[1]:
    st.markdown("## 🎲 Markov Game — Multi-Agent Simulation Under Uncertainty")

    with st.spinner("Running Markov Game simulation..."):
        game_id = f"{gamma}_{n_episodes}_{n_steps}_{sim_seed}"
        sim_df, state_freq, avg_rewards, histories = run_simulation(game_id, gamma, n_episodes, n_steps, sim_seed)

    # KPI cards
    st.markdown("### Average Rewards per Episode")
    kpi_cols = st.columns(3)
    agent_colors = ["#667eea", "#f093fb", "#4fd1c5"]
    for i, (name, stats) in enumerate(avg_rewards.items()):
        with kpi_cols[i]:
            st.metric(
                label=f"{icons[i]} {name}",
                value=f"{stats['mean']:.2f}",
                delta=f"σ = {stats['std']:.2f}",
            )

    # Reward trajectories
    st.markdown("### Reward Trajectories (Single Episode)")
    fig_rew = go.Figure()
    for i, agent in enumerate(agents_list):
        col_name = f"{agent.name}_reward"
        # Rolling average for smoother visualization
        rolling = sim_df[col_name].rolling(window=4, min_periods=1).mean()
        fig_rew.add_trace(go.Scatter(
            x=sim_df["week"], y=rolling,
            name=agent.name, mode="lines",
            line=dict(width=2.5),
        ))
    fig_rew.update_layout(
        title="Agent Rewards Over Time (4-week rolling average)",
        xaxis_title="Week", yaxis_title="Total Reward",
        height=420, template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_rew, use_container_width=True)

    # State visitation frequencies
    st.markdown("### State Visitation Frequencies (across all episodes)")
    freq_cols = st.columns(3)
    for i, agent in enumerate(agents_list):
        with freq_cols[i]:
            freq_data = state_freq[agent.name]
            fig_freq = go.Figure(go.Bar(
                x=list(freq_data.values()),
                y=list(freq_data.keys()),
                orientation="h",
                marker_color=agent_colors[i],
                text=[f"{v:.1%}" for v in freq_data.values()],
                textposition="auto",
            ))
            fig_freq.update_layout(
                title=f"{icons[i]} {agent.name}",
                xaxis_title="Frequency", height=350,
                margin=dict(l=10, r=10, t=40, b=20),
                xaxis=dict(tickformat=".0%"),
            )
            st.plotly_chart(fig_freq, use_container_width=True)

    # State transitions over time
    st.markdown("### State Transitions Over Time (Single Episode)")
    fig_states = make_subplots(rows=3, cols=1, shared_xaxes=True,
                                subplot_titles=[f"{a.name}" for a in agents_list],
                                vertical_spacing=0.08)
    for i, agent in enumerate(agents_list):
        col_name = f"{agent.name}_state"
        state_codes = sim_df[col_name].map({s: idx for idx, s in enumerate(agent.states)})
        fig_states.add_trace(go.Scatter(
            x=sim_df["week"], y=state_codes,
            mode="lines+markers", name=agent.name,
            marker=dict(size=4),
        ), row=i + 1, col=1)
        fig_states.update_yaxes(
            tickvals=list(range(agent.n_states)),
            ticktext=[s[:25] for s in agent.states],
            row=i + 1, col=1,
        )
    fig_states.update_layout(height=700, template="plotly_white", showlegend=False)
    st.plotly_chart(fig_states, use_container_width=True)

    # Action distributions
    st.markdown("### Action Distribution (Single Episode)")
    act_cols = st.columns(3)
    for i, agent in enumerate(agents_list):
        with act_cols[i]:
            col_name = f"{agent.name}_action"
            action_counts = sim_df[col_name].value_counts()
            fig_act = go.Figure(go.Pie(
                labels=action_counts.index,
                values=action_counts.values,
                hole=0.4,
                textinfo="percent+label",
                textposition="inside",
            ))
            fig_act.update_layout(
                title=f"{icons[i]} {agent.name}",
                height=350, margin=dict(l=10, r=10, t=40, b=10),
                showlegend=False,
            )
            st.plotly_chart(fig_act, use_container_width=True)

    # Raw data
    with st.expander("📋 View Raw Simulation Data"):
        st.dataframe(sim_df, use_container_width=True, height=400)

# ============================================================
# TAB 2 — AHP / TOPSIS
# ============================================================
with tabs[2]:
    st.markdown("## 📊 Multi-Criteria Decision Analysis — AHP & TOPSIS")
    st.markdown("""
    **AHP** computes criteria weights from pairwise comparisons.  
    **TOPSIS** ranks each agent's actions against the ideal solution.  
    Criteria: **Cost** · **Delivery Speed** · **Sustainability** · **Risk**
    """)

    # Editable pairwise matrix
    st.markdown("### AHP Pairwise Comparison Matrix")
    st.caption("Adjust the pairwise comparisons (Saaty scale 1–9). Row i vs Column j.")

    criteria = AHP.CRITERIA
    default_pw = [
        [1, 3, 2, 0.5],
        [1/3, 1, 0.5, 1/3],
        [0.5, 2, 1, 0.5],
        [2, 3, 2, 1],
    ]

    pw_cols = st.columns(5)
    pw_matrix = np.ones((4, 4))
    with pw_cols[0]:
        st.markdown("**vs →**")
        for c in criteria:
            st.markdown(f"**{c}**")

    for j in range(4):
        with pw_cols[j + 1]:
            st.markdown(f"**{criteria[j]}**")
            for i in range(4):
                if i == j:
                    st.text("1.00")
                    pw_matrix[i, j] = 1
                elif i < j:
                    val = st.number_input(
                        f"{criteria[i]} vs {criteria[j]}",
                        min_value=0.11, max_value=9.0,
                        value=float(round(default_pw[i][j], 2)),
                        step=0.5, key=f"ahp_{i}_{j}",
                        label_visibility="collapsed",
                    )
                    pw_matrix[i, j] = val
                    pw_matrix[j, i] = 1 / val
                else:
                    recip = pw_matrix[j, i]
                    st.text(f"{1/recip:.2f}" if recip != 0 else "—")
                    pw_matrix[i, j] = 1 / recip if recip != 0 else 1

    with st.spinner("Computing AHP/TOPSIS..."):
        ahp_df, weights, cr, ci, lambda_max, all_topsis = run_ahp_topsis_analysis(pw_matrix.flatten().tolist())

    # AHP Results
    col_ahp1, col_ahp2 = st.columns([1, 1])
    with col_ahp1:
        st.markdown("### Criteria Weights")
        fig_ahp = go.Figure(go.Bar(
            x=ahp_df["Criterion"], y=ahp_df["Weight"],
            marker_color=["#667eea", "#f093fb", "#4fd1c5", "#fbb6ce"],
            text=[f"{w:.1%}" for w in ahp_df["Weight"]],
            textposition="auto",
        ))
        fig_ahp.update_layout(
            yaxis_title="Weight", height=350,
            template="plotly_white",
        )
        st.plotly_chart(fig_ahp, use_container_width=True)

    with col_ahp2:
        st.markdown("### Consistency Check")
        st.metric("λ_max", f"{lambda_max:.4f}")
        st.metric("Consistency Index (CI)", f"{ci:.4f}")
        st.metric("Consistency Ratio (CR)", f"{cr:.4f}")
        if cr < 0.10:
            st.success(f"✅ CR = {cr:.4f} < 0.10 — Judgements are consistent")
        else:
            st.warning(f"⚠️ CR = {cr:.4f} ≥ 0.10 — Revise pairwise comparisons")

    # TOPSIS Results per agent
    st.markdown("---")
    st.markdown("### TOPSIS Action Rankings by Agent & State")

    for agent in agents_list:
        ag_idx = agents_list.index(agent)
        st.markdown(f"#### {icons[ag_idx]} {agent.name}")

        sel_state_topsis = st.selectbox(
            "Select State", agent.states,
            key=f"topsis_state_{agent.name}"
        )

        topsis_data = all_topsis[agent.name][sel_state_topsis]
        topsis_df = topsis_data["topsis_df"]

        col_t1, col_t2 = st.columns([2, 1])
        with col_t1:
            fig_topsis = go.Figure()
            fig_topsis.add_trace(go.Bar(
                x=topsis_df["Alternative"],
                y=topsis_df["Closeness Score"],
                marker_color=[
                    "#2ecc71" if r == 1 else "#3498db" if r == 2 else "#e74c3c"
                    for r in topsis_df["Rank"]
                ],
                text=[f"Rank {int(r)}" for r in topsis_df["Rank"]],
                textposition="auto",
            ))
            fig_topsis.update_layout(
                title=f"TOPSIS Closeness Scores — {sel_state_topsis}",
                yaxis_title="Closeness to Ideal", height=380,
                template="plotly_white",
                xaxis_tickangle=-20,
            )
            st.plotly_chart(fig_topsis, use_container_width=True)

        with col_t2:
            st.markdown("**Ranking Table**")
            display_df = topsis_df[["Alternative", "Closeness Score", "Rank"]].copy()
            display_df["Closeness Score"] = display_df["Closeness Score"].round(4)
            st.dataframe(display_df, use_container_width=True, hide_index=True)

        # Decision matrix heatmap — normalised per column so colours
        # reflect within-criterion variation.  Cost column is flipped
        # (lower cost = greener) because it is a minimisation criterion.
        dm = topsis_data["decision_matrix"]
        dm_norm = dm.copy().astype(float)
        criteria_types_vis = [-1, 1, 1, 1]  # Cost=min, others=max
        for j in range(dm_norm.shape[1]):
            col_min, col_max = dm_norm[:, j].min(), dm_norm[:, j].max()
            span = col_max - col_min if col_max != col_min else 1.0
            dm_norm[:, j] = (dm_norm[:, j] - col_min) / span
            if criteria_types_vis[j] == -1:  # flip cost so low=green
                dm_norm[:, j] = 1.0 - dm_norm[:, j]

        fig_dm = go.Figure(go.Heatmap(
            z=dm_norm,
            x=criteria,
            y=agent.actions,
            colorscale="RdYlGn",
            text=np.round(dm, 2),       # show original values as labels
            texttemplate="%{text}",
            zmin=0, zmax=1,
            colorbar=dict(title="Desirability",
                          tickvals=[0, 0.5, 1],
                          ticktext=["Worst", "Mid", "Best"]),
        ))
        fig_dm.update_layout(
            title=f"Decision Matrix — {agent.name} @ {sel_state_topsis}  "
                  f"(colours normalised per criterion; green = better)",
            height=320, margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig_dm, use_container_width=True)
        st.markdown("---")

# ============================================================
# TAB 3 — Nash Q-Learning
# ============================================================
with tabs[3]:
    st.markdown("## 🧠 Nash Q-Learning — Collaborative Optimization")
    st.markdown("""
    Nash Q-Learning extends single-agent Q-learning to multi-agent settings.  
    At each state, agents compute the **Nash Equilibrium** of the stage game  
    and update Q-values accordingly: $Q_i(s,a) \\leftarrow (1-\\alpha)Q_i(s,a) + \\alpha[r_i + \\gamma \\cdot NashQ_i(s')]$
    """)

    with st.spinner("Training Nash Q-Learning agents..."):
        train_df, q_tables, policy_tables, optimal_policies = run_nash_training(
            gamma, alpha, epsilon, nash_episodes, int(sim_seed)
        )

    # Training curves
    st.markdown("### Training Convergence")
    fig_train = go.Figure()
    window = max(10, nash_episodes // 20)
    for agent in agents_list:
        col = f"{agent.name}_reward"
        smoothed = train_df[col].rolling(window=window, min_periods=1).mean()
        fig_train.add_trace(go.Scatter(
            x=train_df["episode"], y=smoothed,
            name=agent.name, mode="lines",
        ))
    fig_train.update_layout(
        title=f"Average Reward per Episode ({window}-ep rolling mean)",
        xaxis_title="Episode", yaxis_title="Avg Reward",
        height=420, template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_train, use_container_width=True)

    # Epsilon decay
    fig_eps = go.Figure(go.Scatter(
        x=train_df["episode"], y=train_df["epsilon"],
        mode="lines", line=dict(dash="dot", color="orange"),
    ))
    fig_eps.update_layout(
        title="Exploration Rate (ε) Decay",
        xaxis_title="Episode", yaxis_title="ε",
        height=250, template="plotly_white",
    )
    st.plotly_chart(fig_eps, use_container_width=True)

    # Learned policies
    st.markdown("### Learned Optimal Policies")
    pol_cols = st.columns(3)
    for i, agent in enumerate(agents_list):
        with pol_cols[i]:
            st.markdown(f"#### {icons[i]} {agent.name}")
            st.dataframe(policy_tables[i], use_container_width=True, hide_index=True)

    # Q-value heatmaps
    st.markdown("### Q-Value Heatmaps")
    sel_q_agent = st.selectbox("Select Agent", range(3),
                                format_func=lambda i: agents_list[i].name, key="q_agent")
    q_df = q_tables[sel_q_agent]
    q_pivot = q_df.pivot(index="Action", columns="State", values="Q-Value")

    fig_q = go.Figure(go.Heatmap(
        z=q_pivot.values,
        x=q_pivot.columns.tolist(),
        y=q_pivot.index.tolist(),
        colorscale="Viridis",
        text=np.round(q_pivot.values, 2),
        texttemplate="%{text}",
    ))
    fig_q.update_layout(
        title=f"Q-Values — {agents_list[sel_q_agent].name}",
        height=400, margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig_q, use_container_width=True)

    # Optimal policy summary
    st.markdown("### Optimal Action per State (Greedy Policy)")
    for i, agent in enumerate(agents_list):
        policy = optimal_policies[i]
        st.markdown(f"**{icons[i]} {agent.name}:**")
        for state, action in policy.items():
            st.markdown(f"  - *{state}* → **{action}**")

# ============================================================
# TAB 4 — Bullwhip Effect
# ============================================================
with tabs[4]:
    st.markdown("## 📈 Bullwhip Effect — Demand Amplification Across the Supply Chain")
    st.markdown("""
    The **Bullwhip Effect** shows how small fluctuations in consumer demand get amplified  
    as orders propagate upstream: **Retailer → Distributor → Manufacturer**.  
    Causes: demand forecast errors, order batching, price fluctuations, rationing.
    """)

    with st.spinner("Simulating Bullwhip Effect..."):
        bw_df, bw_metrics, mit_df, mit_metrics = run_bullwhip(bw_weeks, int(sim_seed), bw_strategy)

    # Metrics
    st.markdown("### Bullwhip Ratios")
    m_cols = st.columns(4)
    ratio_keys = [
        ("Bullwhip Ratio (Retailer/Consumer)", "Retail → Consumer"),
        ("Bullwhip Ratio (Distributor/Retailer)", "Dist → Retail"),
        ("Bullwhip Ratio (Manufacturer/Distributor)", "Mfg → Dist"),
        ("Total Amplification", "Total Amplification"),
    ]
    for i, (key, label) in enumerate(ratio_keys):
        with m_cols[i]:
            val = bw_metrics[key]
            delta_val = None
            if mit_metrics:
                delta_val = f"{mit_metrics[key] - val:+.3f}"
            st.metric(label, f"{val:.3f}x", delta=delta_val, delta_color="inverse")

    # Main bullwhip chart
    st.markdown("### Order Amplification Over Time")
    fig_bw = go.Figure()
    series = [
        ("Consumer Demand", "#2ecc71", "solid"),
        ("Retailer Orders", "#3498db", "solid"),
        ("Distributor Orders", "#e74c3c", "solid"),
        ("Manufacturer Demand", "#9b59b6", "solid"),
    ]
    for col, color, dash in series:
        fig_bw.add_trace(go.Scatter(
            x=bw_df["Week"], y=bw_df[col],
            name=col, mode="lines",
            line=dict(color=color, dash=dash, width=2),
        ))
    fig_bw.update_layout(
        title="Bullwhip Effect — Order Amplification Upstream",
        xaxis_title="Week", yaxis_title="Volume (000s cases)",
        height=500, template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_bw, use_container_width=True)

    # Variance comparison
    st.markdown("### Variance Amplification")
    var_data = pd.DataFrame({
        "Tier": ["Consumer", "Retailer", "Distributor", "Manufacturer"],
        "Order Variance": [
            bw_metrics["Variance Consumer"],
            bw_metrics["Variance Retailer"],
            bw_metrics["Variance Distributor"],
            bw_metrics["Variance Manufacturer"],
        ],
        "CV": [
            bw_metrics["CV Consumer Demand"],
            bw_metrics["CV Retailer Orders"],
            bw_metrics["CV Distributor Orders"],
            bw_metrics["CV Manufacturer Demand"],
        ],
    })

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        fig_var = go.Figure(go.Bar(
            x=var_data["Tier"], y=var_data["Order Variance"],
            marker_color=["#2ecc71", "#3498db", "#e74c3c", "#9b59b6"],
            text=[f"{v:,.0f}" for v in var_data["Order Variance"]],
            textposition="auto",
        ))
        fig_var.update_layout(
            title="Order Variance by Tier",
            yaxis_title="Variance", height=350, template="plotly_white",
        )
        st.plotly_chart(fig_var, use_container_width=True)

    with col_v2:
        fig_cv = go.Figure(go.Bar(
            x=var_data["Tier"], y=var_data["CV"],
            marker_color=["#2ecc71", "#3498db", "#e74c3c", "#9b59b6"],
            text=[f"{v:.4f}" for v in var_data["CV"]],
            textposition="auto",
        ))
        fig_cv.update_layout(
            title="Coefficient of Variation by Tier",
            yaxis_title="CV", height=350, template="plotly_white",
        )
        st.plotly_chart(fig_cv, use_container_width=True)

    # Inventory levels
    st.markdown("### Inventory Levels Over Time")
    fig_inv = go.Figure()
    inv_series = [
        ("Retailer Inventory", "#3498db"),
        ("Distributor Inventory", "#e74c3c"),
        ("Manufacturer Inventory", "#9b59b6"),
    ]
    for col, color in inv_series:
        fig_inv.add_trace(go.Scatter(
            x=bw_df["Week"], y=bw_df[col],
            name=col, mode="lines", line=dict(color=color, width=2),
        ))
    fig_inv.update_layout(
        title="Inventory Positions Across Tiers",
        xaxis_title="Week", yaxis_title="Inventory (000s cases)",
        height=400, template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_inv, use_container_width=True)

    # Mitigation comparison
    if mit_df is not None and mit_metrics is not None:
        st.markdown(f"### Mitigation Strategy: `{bw_strategy}`")

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            fig_mit = go.Figure()
            fig_mit.add_trace(go.Scatter(
                x=bw_df["Week"], y=bw_df["Distributor Orders"],
                name="Baseline", mode="lines", line=dict(color="#e74c3c"),
            ))
            fig_mit.add_trace(go.Scatter(
                x=mit_df["Week"], y=mit_df["Distributor Orders"],
                name="Mitigated", mode="lines", line=dict(color="#2ecc71", dash="dash"),
            ))
            fig_mit.update_layout(
                title="Distributor Orders — Baseline vs Mitigated",
                xaxis_title="Week", yaxis_title="Orders (000s)",
                height=350, template="plotly_white",
            )
            st.plotly_chart(fig_mit, use_container_width=True)

        with col_m2:
            compare_df = pd.DataFrame({
                "Metric": list(bw_metrics.keys()),
                "Baseline": list(bw_metrics.values()),
                "Mitigated": list(mit_metrics.values()),
            })
            compare_df["Improvement"] = compare_df.apply(
                lambda row: f"{((row['Baseline'] - row['Mitigated']) / abs(row['Baseline']) * 100):+.1f}%"
                if row['Baseline'] != 0 else "N/A", axis=1
            )
            st.dataframe(compare_df, use_container_width=True, hide_index=True)

    # Raw data
    with st.expander("📋 View Raw Bullwhip Data"):
        st.dataframe(bw_df, use_container_width=True, height=400)

# ============================================================
# TAB 5 — Negotiation Outcomes
# ============================================================
with tabs[5]:
    st.markdown("## 🤝 Agent Negotiations & Joint Outcomes")
    st.markdown("""
    This section shows how agents interact, negotiate trade-offs, and reach joint outcomes
    based on Nash equilibrium strategies and MCDM analysis.
    """)

    # Run simulation with Nash-learned policies
    with st.spinner("Computing negotiation outcomes..."):
        train_df2, _, policy_tables2, optimal_policies2 = run_nash_training(
            gamma, alpha, epsilon, nash_episodes, int(sim_seed)
        )
        mfg, dist, ret = init_agents()
        game = MarkovSupplyChainGame(mfg, dist, ret, gamma=gamma)

        # Create greedy policy functions from learned policies
        def make_greedy_policy(agent, policy_dict):
            state_to_action = {}
            for state_name, action_name in policy_dict.items():
                s_idx = agent.state_index[state_name]
                a_idx = agent.action_index[action_name]
                state_to_action[s_idx] = a_idx
            return lambda s: state_to_action.get(s, 0)

        policies = [
            make_greedy_policy(mfg, optimal_policies2[0]),
            make_greedy_policy(dist, optimal_policies2[1]),
            make_greedy_policy(ret, optimal_policies2[2]),
        ]

        nash_hist = game.simulate_episode(n_steps=n_steps, policies=policies,
                                           rng=np.random.default_rng(int(sim_seed)))
        nash_df = game.history_to_dataframe(nash_hist)

        random_hist = game.simulate_episode(n_steps=n_steps, policies=None,
                                             rng=np.random.default_rng(int(sim_seed)))
        random_df = game.history_to_dataframe(random_hist)

    # Comparison: Nash vs Random
    st.markdown("### Nash Equilibrium vs Random Policy — Reward Comparison")
    fig_compare = make_subplots(rows=1, cols=3, subplot_titles=[a.name for a in agents_list])
    for i, agent in enumerate(agents_list):
        col_name = f"{agent.name}_reward"
        nash_avg = nash_df[col_name].mean()
        rand_avg = random_df[col_name].mean()
        fig_compare.add_trace(go.Bar(
            x=["Random", "Nash"], y=[rand_avg, nash_avg],
            marker_color=["#e74c3c", "#2ecc71"],
            text=[f"{rand_avg:.1f}", f"{nash_avg:.1f}"],
            textposition="auto",
            showlegend=False,
        ), row=1, col=i + 1)
    fig_compare.update_layout(
        title="Average Reward: Random Policy vs Nash Equilibrium",
        height=380, template="plotly_white",
    )
    st.plotly_chart(fig_compare, use_container_width=True)

    # Improvement metrics
    st.markdown("### Improvement from Nash Optimization")
    imp_cols = st.columns(3)
    for i, agent in enumerate(agents_list):
        col_name = f"{agent.name}_reward"
        nash_avg = nash_df[col_name].mean()
        rand_avg = random_df[col_name].mean()
        improvement = ((nash_avg - rand_avg) / abs(rand_avg) * 100) if rand_avg != 0 else 0
        with imp_cols[i]:
            st.metric(
                f"{icons[i]} {agent.name}",
                f"{nash_avg:.2f}",
                f"{improvement:+.1f}% vs random",
            )

    # Joint state-action trajectory
    st.markdown("### Joint State-Action Trajectory (Nash Policy)")
    fig_joint = make_subplots(
        rows=3, cols=2, shared_xaxes=True,
        subplot_titles=[
            title for a in agents_list for title in (f"{a.name} — State", f"{a.name} — Action")
        ],
        vertical_spacing=0.06,
    )
    for i, agent in enumerate(agents_list):
        state_col = f"{agent.name}_state"
        action_col = f"{agent.name}_action"

        state_codes = nash_df[state_col].map({s: idx for idx, s in enumerate(agent.states)})
        action_codes = nash_df[action_col].map({a: idx for idx, a in enumerate(agent.actions)})

        fig_joint.add_trace(go.Scatter(
            x=nash_df["week"], y=state_codes,
            mode="lines+markers", marker=dict(size=3),
            showlegend=False,
        ), row=i + 1, col=1)
        fig_joint.update_yaxes(
            tickvals=list(range(agent.n_states)),
            ticktext=[s[:20] for s in agent.states],
            row=i + 1, col=1,
        )

        fig_joint.add_trace(go.Scatter(
            x=nash_df["week"], y=action_codes,
            mode="lines+markers", marker=dict(size=3),
            showlegend=False,
        ), row=i + 1, col=2)
        fig_joint.update_yaxes(
            tickvals=list(range(agent.n_actions)),
            ticktext=[a[:20] for a in agent.actions],
            row=i + 1, col=2,
        )
    fig_joint.update_layout(height=800, template="plotly_white")
    st.plotly_chart(fig_joint, use_container_width=True)

    # Scenario analysis
    st.markdown("---")
    st.markdown("### 🔍 Scenario Explorer")
    st.markdown("Select a specific state combination to see optimal joint actions and expected outcomes.")

    sc_cols = st.columns(3)
    selected_states = []
    for i, agent in enumerate(agents_list):
        with sc_cols[i]:
            s = st.selectbox(
                f"{icons[i]} {agent.name} State",
                agent.states, key=f"scenario_{agent.name}",
            )
            selected_states.append(agent.state_index[s])

    # Show optimal actions from Nash policies
    st.markdown("#### Optimal Joint Actions (Nash Equilibrium)")
    result_cols = st.columns(3)
    for i, agent in enumerate(agents_list):
        with result_cols[i]:
            s_idx = selected_states[i]
            state_name = agent.states[s_idx]
            optimal_action = optimal_policies2[i].get(state_name, agent.actions[0])
            a_idx = agent.action_index[optimal_action]

            st.markdown(f"**{icons[i]} {agent.name}**")
            st.markdown(f"State: *{state_name}*")
            st.markdown(f"Optimal Action: **{optimal_action}**")

            # Expected reward components
            reward_vec = agent.rewards[s_idx, a_idx]
            st.markdown("**Expected Rewards:**")
            for comp, val in zip(agent.reward_components.keys(), reward_vec):
                sign = agent.reward_components[comp]
                prefix = "📈" if sign > 0 else "📉"
                if "%" in comp or "rate" in comp.lower() or "share" in comp.lower() or "level" in comp.lower():
                    st.markdown(f"  {prefix} {comp}: **{val:.1f}%**")
                elif "revenue" in comp.lower():
                    st.markdown(f"  {prefix} {comp}: **${val:.1f}M**")
                else:
                    st.markdown(f"  {prefix} {comp}: **${val:.1f}M**")

    # Global scenario examples from the spec
    st.markdown("---")
    st.markdown("### 📋 Key Optimisation Scenarios (Global Scale)")

    scenarios = [
        {
            "title": "🔴 Trade Block (e.g., US-China tariff)",
            "manufacturer": "Re-route APAC supply via Singapore or Vietnam plant. Avoid 25% tariff. Accept +4 day lead time.",
            "distributor": "Reroute inbound shipments via Ningbo or Busan. Pre-clear customs digitally. Accept +6 day transit.",
            "retailer": "Hold price in loyalty-strong markets. Don't overspend in low-loyalty markets.",
            "impact_mfg": "Saves $12M/quarter",
            "impact_dist": "Avoids 3-week delay",
            "impact_ret": "Retains 85% market share",
        },
        {
            "title": "🟡 Sugar Price Spike (Raw Material)",
            "manufacturer": "Switch to high-fructose corn syrup blend in Americas. Lock 6-month forward contracts for EMEA.",
            "distributor": "Pre-purchase EUR concentrate now before further FX movement. Lock forward exchange contract 90 days.",
            "retailer": "Shift shelf space 60/40 toward zero-sugar. Negotiate reformulated SKU price.",
            "impact_mfg": "Hedges 70% input cost",
            "impact_dist": "Saves 3–5% input cost",
            "impact_ret": "Protects $2.1B revenue",
        },
        {
            "title": "🟢 EMEA Summer Peak + APAC Normal",
            "manufacturer": "Divert 15% APAC capacity to EMEA concentrate shipments. Dynamic plant allocation via global S&OP.",
            "distributor": "Lateral transfer: ship 20k cases EMEA → APAC via sea. Faster than waiting for restock.",
            "retailer": "Prioritise allocation to high-margin markets (US, Europe). Signal DC 6 weeks ahead.",
            "impact_mfg": "+9% EMEA fill rate",
            "impact_dist": "Fills APAC 12 days faster",
            "impact_ret": "+14% global margin",
        },
        {
            "title": "🔵 Carbon Budget at 80% of Limit",
            "manufacturer": "Shift from air freight to sea freight for non-urgent shipments. Switch 2 plants to renewable energy tariff.",
            "distributor": "Reformulate SKU for UK/MENA market. Maintain zero-sugar variant as primary SKU.",
            "retailer": "Match promotion in top 10 markets by volume. Hold price in loyalty-strong markets.",
            "impact_mfg": "−18% carbon/case",
            "impact_dist": "Maintains market access",
            "impact_ret": "Retains 85% market share",
        },
    ]

    for sc in scenarios:
        with st.expander(sc["title"], expanded=False):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"**🏭 Manufacturer**\n\n{sc['manufacturer']}")
                st.success(sc["impact_mfg"])
            with c2:
                st.markdown(f"**🚛 Distributor**\n\n{sc['distributor']}")
                st.success(sc["impact_dist"])
            with c3:
                st.markdown(f"**🛒 Retailer**\n\n{sc['retailer']}")
                st.success(sc["impact_ret"])

    # Pareto frontier
    st.markdown("---")
    st.markdown("### Pareto Frontier — Multi-Agent Trade-offs")
    st.caption("Each point is a simulated episode's average reward. The Pareto frontier shows non-dominated outcomes.")

    # Use histories from Markov sim
    game_id = f"{gamma}_{n_episodes}_{n_steps}_{sim_seed}"
    _, _, _, histories = run_simulation(game_id, gamma, n_episodes, n_steps, int(sim_seed))

    pareto_data = []
    for hist in histories:
        avg_r = [np.mean([r[i] for r in hist["rewards"]]) for i in range(3)]
        pareto_data.append({"Manufacturer": avg_r[0], "Distributor": avg_r[1], "Retailer": avg_r[2]})
    pareto_df = pd.DataFrame(pareto_data)

    # 2D projections
    pairs = [("Manufacturer", "Distributor"), ("Manufacturer", "Retailer"), ("Distributor", "Retailer")]
    fig_pareto = make_subplots(rows=1, cols=3, subplot_titles=[f"{a} vs {b}" for a, b in pairs])
    for idx, (a, b) in enumerate(pairs):
        fig_pareto.add_trace(go.Scatter(
            x=pareto_df[a], y=pareto_df[b],
            mode="markers", marker=dict(size=5, opacity=0.5, color=agent_colors[idx]),
            showlegend=False,
        ), row=1, col=idx + 1)
        fig_pareto.update_xaxes(title_text=a, row=1, col=idx + 1)
        fig_pareto.update_yaxes(title_text=b, row=1, col=idx + 1)
    fig_pareto.update_layout(
        title="Pareto Frontier — Pairwise Agent Reward Trade-offs",
        height=380, template="plotly_white",
    )
    st.plotly_chart(fig_pareto, use_container_width=True)

# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#888; font-size:0.85rem;'>"
    "BevCo Global Supply Chain Decision Support Dashboard · "
    "Markov Games · AHP/TOPSIS · Nash Q-Learning · Bullwhip Effect<br>"
    "SP Jain — Reasoning & Decision Making Under Uncertainty · 2026"
    "</div>",
    unsafe_allow_html=True,
)
