import streamlit as st
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

# Page Configuration
st.set_page_config(page_title="Hypothesis Testing Simulator", layout="wide")
st.title("📊 Interactive Hypothesis Testing Simulator (5-Step Procedure)")
st.markdown("Click the **Show Solution** button under any step to inspect the detailed mathematical derivation.")

# --- Initialize Button States in Session State ---
for step_key in ["show_s2", "show_s3", "show_s4"]:
    if step_key not in st.session_state:
        st.session_state[step_key] = False

def toggle_step(key):
    st.session_state[key] = not st.session_state[key]

# --- Sidebar: Interactive Inputs ---
st.sidebar.header("1. Problem & Sample Parameters")
test_type = st.sidebar.selectbox(
    "Alternative Hypothesis Type (H₁):",
    ["Two-Tailed (≠)", "Right-Tailed (>)", "Left-Tailed (<)"]
)

mu_0 = st.sidebar.number_input("Hypothesized Population Mean (μ₀):", value=100.0)
x_bar = st.sidebar.slider("Sample Mean (x̄):", min_value=80.0, max_value=120.0, value=90.0, step=0.5)
sigma = st.sidebar.number_input("Population Standard Deviation (σ):", value=15.0, min_value=1.0)
n = st.sidebar.slider("Sample Size (n):", min_value=10, max_value=200, value=36, step=1)
alpha = st.sidebar.slider("Significance Level (α):", min_value=0.01, max_value=0.20, value=0.05, step=0.01)

# --- Mathematical Calculations ---
se = sigma / np.sqrt(n)          # Standard Error
diff = x_bar - mu_0              # Numerator
z_stat = diff / se               # Test Statistic (Step 3)

if test_type == "Two-Tailed (≠)":
    z_crit = stats.norm.ppf(1 - alpha / 2)
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    reject = abs(z_stat) > z_crit
    h1_symbol = "≠"
    crit_formula = f"Z_{{1 - \\alpha/2}} = Z_{{1 - {alpha/2:.3f}}} = Z_{{{1 - alpha/2:.3f}}} = \\pm {z_crit:.3f}"
    decision_rule = f"|Z_{{stat}}| > Z_{{crit}} \\implies |{z_stat:.3f}| > {z_crit:.3f}"
elif test_type == "Right-Tailed (>)":
    z_crit = stats.norm.ppf(1 - alpha)
    p_value = 1 - stats.norm.cdf(z_stat)
    reject = z_stat > z_crit
    h1_symbol = ">"
    crit_formula = f"Z_{{1 - \\alpha}} = Z_{{1 - {alpha:.2f}}} = Z_{{{1 - alpha:.2f}}} = {z_crit:.3f}"
    decision_rule = f"Z_{{stat}} > Z_{{crit}} \\implies {z_stat:.3f} > {z_crit:.3f}"
else:  # Left-Tailed (<)
    z_crit = stats.norm.ppf(alpha)
    p_value = stats.norm.cdf(z_stat)
    reject = z_stat < z_crit
    h1_symbol = "<"
    crit_formula = f"Z_{{\\alpha}} = Z_{{{alpha:.2f}}} = {z_crit:.3f}"
    decision_rule = f"Z_{{stat}} < Z_{{crit}} \\implies {z_stat:.3f} < {z_crit:.3f}"

# --- Layout: Steps on Left, Visualization on Right ---
col1, col2 = st.columns([1.15, 1.35])

with col1:
    st.subheader("📝 5-Step Hypothesis Testing Procedure")

    # STEP 1
    st.info(f"**Step 1: State the Hypotheses**\n\n- **Null Hypothesis ($H_0$):** $\\mu = {mu_0}$\n- **Alternative Hypothesis ($H_1$):** $\\mu {h1_symbol} {mu_0}$")

    st.divider()

    # STEP 2 + BUTTON
    c2_text, c2_btn = st.columns([2.2, 1])
    with c2_text:
        if test_type == "Two-Tailed (≠)":
            st.markdown(f"**Step 2: Critical Value(s):** $Z_{{crit}} = \\pm {z_crit:.3f}$")
        else:
            st.markdown(f"**Step 2: Critical Value:** $Z_{{crit}} = {z_crit:.3f}$")
    with c2_btn:
        btn2_label = "Hide Solution ✖" if st.session_state.show_s2 else "Show Solution 🧮"
        st.button(btn2_label, key="btn_s2", on_click=toggle_step, args=("show_s2",))

    if st.session_state.show_s2:
        with st.container(border=True):
            st.markdown(f"**Step 2 Derivation (at $\\alpha = {alpha}$):**")
            st.markdown(f"- **Test Type:** {test_type}")
            st.latex(crit_formula)

    st.divider()

    # STEP 3 + BUTTON
    c3_text, c3_btn = st.columns([2.2, 1])
    with c3_text:
        st.markdown(f"**Step 3: Test Statistic:** $Z_{{stat}} = {z_stat:.3f}$ | **P-value:** `{p_value:.4f}`")
    with c3_btn:
        btn3_label = "Hide Solution ✖" if st.session_state.show_s3 else "Show Solution 🧮"
        st.button(btn3_label, key="btn_s3", on_click=toggle_step, args=("show_s3",))

    if st.session_state.show_s3:
        with st.container(border=True):
            st.markdown("**Step 3 Derivation (Formula & Substitution):**")
            st.latex(r"Z_{stat} = \frac{\bar{x} - \mu_0}{\sigma / \sqrt{n}}")
            st.markdown("**1. Compute Standard Error ($SE$):**")
            st.latex(f"SE = \\frac{{{sigma}}}{{\\sqrt{{{n}}}}} = \\frac{{{sigma}}}{{{np.sqrt(n):.3f}}} = {se:.4f}")
            st.markdown("**2. Substitute into $Z$-Formula:**")
            st.latex(f"Z_{{stat}} = \\frac{{{x_bar} - {mu_0}}}{{{se:.4f}}} = \\frac{{{diff:.2f}}}{{{se:.4f}}} = {z_stat:.3f}")

    st.divider()

    # STEP 4 + BUTTON
    c4_text, c4_btn = st.columns([2.2, 1])
    with c4_text:
        if reject:
            st.error("**Step 4: Decision:** **Reject $H_0$**")
        else:
            st.warning("**Step 4: Decision:** **Fail to Reject $H_0$**")
    with c4_btn:
        btn4_label = "Hide Solution ✖" if st.session_state.show_s4 else "Show Solution 🧮"
        st.button(btn4_label, key="btn_s4", on_click=toggle_step, args=("show_s4",))

    if st.session_state.show_s4:
        with st.container(border=True):
            st.markdown("**Step 4 Decision Rule Comparison:**")
            st.latex(decision_rule + f" \\quad (\\text{{{'True → Reject' if reject else 'False → Fail to Reject'}}})")
            st.latex(f"P\\text{{-value}} = {p_value:.4f} {'<' if p_value < alpha else '\\ge'} \\alpha = {alpha}")

    st.divider()

    # STEP 5
    if reject:
        st.success(f"**Step 5: Conclusion:** At the $\\alpha = {alpha}$ significance level, there is **sufficient statistical evidence** to support the claim that $\\mu {h1_symbol} {mu_0}$.")
    else:
        st.info(f"**Step 5: Conclusion:** At the $\\alpha = {alpha}$ significance level, there is **insufficient statistical evidence** to reject the null hypothesis ($\\mu = {mu_0}$).")

with col2:
    st.subheader("📈 Sampling Distribution & Rejection Region")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.linspace(-4, 4, 1000)
    y = stats.norm.pdf(x, 0, 1)

    ax.plot(x, y, color='black', lw=2, label='Standard Normal Distribution N(0,1)')

    if test_type == "Two-Tailed (≠)":
        ax.fill_between(x, y, where=(x >= z_crit), color='red', alpha=0.4, label=f'Rejection Region (α/2 = {alpha/2:.3f})')
        ax.fill_between(x, y, where=(x <= -z_crit), color='red', alpha=0.4)
        ax.axvline(z_crit, color='red', linestyle='--')
        ax.axvline(-z_crit, color='red', linestyle='--')
    elif test_type == "Right-Tailed (>)":
        ax.fill_between(x, y, where=(x >= z_crit), color='red', alpha=0.4, label=f'Rejection Region (α = {alpha})')
        ax.axvline(z_crit, color='red', linestyle='--')
    else:
        ax.fill_between(x, y, where=(x <= z_crit), color='red', alpha=0.4, label=f'Rejection Region (α = {alpha})')
        ax.axvline(z_crit, color='red', linestyle='--')

    z_plot = np.clip(z_stat, -3.9, 3.9)
    ax.axvline(z_plot, color='blue', lw=2.5, label=f'Test Statistic (Z = {z_stat:.2f})')
    ax.scatter([z_plot], [stats.norm.pdf(z_plot)], color='blue', s=80, zorder=5)

    ax.set_xlim(-4, 4)
    ax.set_ylim(0, 0.45)
    ax.set_xlabel("Z-Score")
    ax.set_ylabel("Probability Density")
    ax.legend(loc='upper right')
    st.pyplot(fig)
