import random
import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from core.network_sim import generate_agent_network, apply_evt_shock

# پیکربندی صفحه
st.set_page_config(page_title="Heavy-tailed shock cascade demo", layout="wide")
st.title("نمایش آموزشی: سرریز شوک دنباله‌پهن روی یک شبکهٔ تصادفی")
st.warning(
    "این یک نمایش آموزشی و ساده است. یادگیری تقویتی چندعامله، جریمهٔ CVaR، "
    "داده‌های واقعی USD/IRR و نتایج مقاله را اجرا نمی‌کند و نباید به‌عنوان شواهد "
    "آن نتایج استفاده شود."
)

# پنل تنظیمات پارامترها
st.sidebar.header("پارامترهای محیط و ریسک")
seed = st.sidebar.number_input("seed (برای تکرارپذیری)", min_value=0, max_value=100000, value=42, step=1)
n_agents = st.sidebar.slider("تعداد عامل‌ها (Network Size)", 20, 150, 50)
shape_param = st.sidebar.slider("پارامتر شکل توزیع (Tail Heaviness - α)", 1.1, 4.0, 2.0, step=0.1)
st.sidebar.caption("اگر این پارامتر شاخص دم پارتو باشد، کوچک‌تر یعنی دم سنگین‌تر (ξ = 1/α).")
threshold = st.sidebar.slider("آستانه ریسک پایه (POT Threshold)", 1, 30, 5)

# تکرارپذیری: seed برای هر دو مولد تصادفی رایج
random.seed(int(seed))
np.random.seed(int(seed))

# اجرای شبیه‌سازی
G = generate_agent_network(n_agents)
G, failed_nodes, shocks = apply_evt_shock(G, threshold, shape_param)

# بخش‌بندی صفحه برای نمایش داده‌ها
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("توپولوژی شبکه و وضعیت عامل‌ها")
    fig, ax = plt.subplots(figsize=(10, 6))
    pos = nx.spring_layout(G, seed=42)

    # رنگ‌بندی بر اساس وضعیت شکست یا ایمنی
    color_map = ['#FF4B4B' if G.nodes[node]['risk_state'] == 'Failed' else '#00CC96' for node in G]
    node_sizes = [G.nodes[node]['capacity'] * 10 for node in G]

    nx.draw(G, pos, node_color=color_map, node_size=node_sizes,
            with_labels=False, ax=ax, edge_color='#E0E0E0', alpha=0.9)
    st.pyplot(fig)

with col2:
    st.subheader("متریک‌های ریسک سیستمی")
    failure_rate = (len(failed_nodes) / n_agents) * 100

    st.metric(label="عامل‌های از کار افتاده", value=f"{len(failed_nodes)} / {n_agents}")
    st.metric(label="نرخ شکست سیستمی", value=f"{failure_rate:.1f}%")
    st.metric(label="شدیدترین شوک ثبت شده", value=f"{np.max(shocks):.2f}")

    st.markdown("---")
    st.markdown("**راهنمای رنگ‌ها:**")
    st.markdown("🟢 **سبز:** ظرفیت عامل > شدت شوک")
    st.markdown("🔴 **قرمز:** وقوع شکست (سرریز ریسک فرین)")
