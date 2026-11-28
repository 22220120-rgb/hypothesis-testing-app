import streamlit as st
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

# إعدادات الصفحة
st.set_page_config(page_title="Hypothesis Testing Simulator", layout="wide")
st.title("📊 Interactive Hypothesis Testing Simulator (5-Step Procedure)")
st.markdown("أداة تفاعلية لتطبيق الخطوات الخمس لاختبار الفرضيات ومراقبة تغير منطقة الرفض لحظياً.")

# --- الشريط الجانبي لإدخال المعطيات (تفاعلي) ---
st.sidebar.header("1. إعدادات المسألة والعينة")
test_type = st.sidebar.selectbox("نوع الاختبار (Alternative Hypothesis H1):", 
                                 ["Two-Tailed (≠)", "Right-Tailed (>)", "Left-Tailed (<)"])

mu_0 = st.sidebar.number_input("القيمة المفترضة للمجتمع (μ₀):", value=100.0)
x_bar = st.sidebar.slider("الوسط الحسابي للعينة (x̄):", min_value=80.0, max_value=120.0, value=104.0, step=0.5)
sigma = st.sidebar.number_input("الانحراف المعياري للمجتمع (σ):", value=15.0, min_value=1.0)
n = st.sidebar.slider("حجم العينة (n):", min_value=10, max_value=200, value=36, step=1)
alpha = st.sidebar.slider("مستوى المعنوية (α):", min_value=0.01, max_value=0.20, value=0.05, step=0.01)

# --- الحسابات الرياضية (الخطوات الخمس) ---
se = sigma / np.sqrt(n)  # الخطأ المعياري
z_stat = (x_bar - mu_0) / se  # إحصاءة الاختبار (Step 3)

# حساب القيم الحرجة (Step 2) و P-value
if test_type == "Two-Tailed (≠)":
    z_crit = stats.norm.ppf(1 - alpha / 2)
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    reject = abs(z_stat) > z_crit
    h1_symbol = "≠"
elif test_type == "Right-Tailed (>)":
    z_crit = stats.norm.ppf(1 - alpha)
    p_value = 1 - stats.norm.cdf(z_stat)
    reject = z_stat > z_crit
    h1_symbol = ">"
else:  # Left-Tailed (<)
    z_crit = stats.norm.ppf(alpha)
    p_value = stats.norm.cdf(z_stat)
    reject = z_stat < z_crit
    h1_symbol = "<"

# --- تقسيم الشاشة: النتائج النصية يميناً، والرسم البياني يساراً ---
col1, col2 = st.columns([1, 1.4])

with col1:
    st.subheader("📝 تنفيذ الخطوات الخمس:")
    st.info(f"**Step 1 (Hypotheses):**\n\n $H_0: \\mu = {mu_0}$ \n\n $H_1: \\mu {h1_symbol} {mu_0}$")
    
    if test_type == "Two-Tailed (≠)":
        st.write(f"**Step 2 (Critical Values):** $Z_{{crit}} = \\pm {z_crit:.3f}$ (at $\\alpha = {alpha}$)")
    else:
        st.write(f"**Step 2 (Critical Value):** $Z_{{crit}} = {z_crit:.3f}$ (at $\\alpha = {alpha}$)")
        
    st.write(f"**Step 3 (Test Statistic):** $Z_{{stat}} = {z_stat:.3f}$  |  **P-value:** `{p_value:.4f}`")
    
    # Step 4 & 5: القرار والتفسير
    if reject:
        st.error(f"**Step 4 (Decision):** Reject $H_0$ (إحصاءة الاختبار وقعت داخل منطقة الرفض الحمراء).")
        st.success(f"**Step 5 (Conclusion):** يوجد دليل إحصائي كافٍ عند مستوى معنوية {alpha} لدعم الفرضية البديلة ($\\mu {h1_symbol} {mu_0}$).")
    else:
        st.warning(f"**Step 4 (Decision):** Fail to Reject $H_0$ (إحصاءة الاختبار وقعت داخل منطقة القبول).")
        st.info(f"**Step 5 (Conclusion):** لا يوجد دليل إحصائي كافٍ عند مستوى معنوية {alpha} لرفض الفرضية الصفرية.")

with col2:
    st.subheader("📈 التمثيل البياني لمنطقة الرفض وإحصاءة الاختبار")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.linspace(-4, 4, 1000)
    y = stats.norm.pdf(x, 0, 1)
    
    # رسم المنحنى الطبيعي القياسي
    ax.plot(x, y, color='black', lw=2, label='Standard Normal Distribution')
    
    # تظليل مناطق الرفض باللون الأحمر
    if test_type == "Two-Tailed (≠)":
        ax.fill_between(x, y, where=(x >= z_crit), color='red', alpha=0.4, label='Rejection Region (α/2)')
        ax.fill_between(x, y, where=(x <= -z_crit), color='red', alpha=0.4)
        ax.axvline(z_crit, color='red', linestyle='--')
        ax.axvline(-z_crit, color='red', linestyle='--')
    elif test_type == "Right-Tailed (>)":
        ax.fill_between(x, y, where=(x >= z_crit), color='red', alpha=0.4, label='Rejection Region (α)')
        ax.axvline(z_crit, color='red', linestyle='--')
    else:
        ax.fill_between(x, y, where=(x <= z_crit), color='red', alpha=0.4, label='Rejection Region (α)')
        ax.axvline(z_crit, color='red', linestyle='--')
        
    # رسم موقع إحصاءة الاختبار المحسوبة (Z_stat)
    z_plot = np.clip(z_stat, -3.9, 3.9) # لضمان بقاء العلامة داخل حدود الرسم
    ax.axvline(z_plot, color='blue', lw=2.5, label=f'Test Statistic (Z = {z_stat:.2f})')
    ax.scatter([z_plot], [stats.norm.pdf(z_plot)], color='blue', s=80, zorder=5)
    
    ax.set_xlim(-4, 4)
    ax.set_ylim(0, 0.45)
    ax.set_xlabel("Z-Score")
    ax.set_ylabel("Probability Density")
    ax.legend(loc='upper right')
    st.pyplot(fig)
