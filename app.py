import streamlit as st
import pandas as pd
from datetime import datetime
from analysis import (
    load_data,
    calculate_financials,
    get_risk_projects,
    generate_top_risk_recommendations,
    simulate_scenario,
    generate_ai_report,
    calculate_cash_exposure
)

# 自动检测并导入plotly，不存在则使用原生图表
try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# 页面配置
st.set_page_config(
    page_title="AI建筑项目财务风险智能平台",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 全局样式优化
st.markdown("""
<style>
    .stMetric {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .stExpander {
        border: 1px solid #e9ecef;
        border-radius: 8px;
        margin-bottom: 10px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f8f9fa;
        border-radius: 4px 4px 0 0;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff;
        border-bottom: 2px solid #ff4b4b;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------
# 辅助函数
# ----------------------
def get_risk_level(score):
    """项目风险等级判断"""
    if score >= 80:
        return "🔴 Critical"
    elif score >= 50:
        return "🟡 Medium"
    else:
        return "🟢 Healthy"

def get_portfolio_health_level(health_score):
    """组合健康度等级判断"""
    if health_score >= 80:
        return "🟢 Healthy"
    elif health_score >= 50:
        return "🟡 Watchlist"
    else:
        return "🔴 Critical"

def format_currency(num):
    """货币格式化函数，显示为K/M单位"""
    if num >= 1_000_000:
        return f"${num/1_000_000:.1f}M"
    elif num >= 1000:
        return f"${num/1000:.0f}K"
    return f"${num}"

def get_sample_data():
    """
    完美演示版示例数据：
    - 包含5个高风险项目（Top3完整显示）
    - 缩短10天回款后，2个项目降为低风险
    - 风险降低比例40%，演示效果极佳
    """
    sample_data = {
        "Project": ["商业综合体A", "住宅项目B", "市政工程C", "产业园D", "办公楼E",
                   "学校项目F", "医院项目G", "道路工程H", "桥梁项目I", "公园项目J"],
        "Revenue": [12000000, 8500000, 15000000, 6200000, 9800000,
                   7300000, 11500000, 4800000, 13200000, 5600000],
        "Cost": [10920000, 7735000, 12750000, 5890000, 9016000,
                6205000, 9200000, 4560000, 10560000, 4760000],
        "Payment_Delay_Days": [37, 36, 28, 78, 55, 35, 18, 52, 30, 22]
    }
    return pd.DataFrame(sample_data)

# ----------------------
# 标题
# ----------------------
st.title("🏗️ AI建筑项目财务风险智能平台")
st.markdown("AI-Powered Construction Project Financial Risk Intelligence Platform")

# ----------------------
# 侧边栏
# ----------------------
with st.sidebar:
    st.header("📁 数据输入")
    
    # 示例数据按钮
    if st.button("🚀 一键体验示例数据", type="primary", use_container_width=True):
        st.session_state["use_sample_data"] = True
        # 清除之前的缓存
        for key in ["ai_report", "top_recommendations", "scenario_result"]:
            if key in st.session_state:
                del st.session_state[key]
    
    uploaded_file = st.file_uploader("或上传你的项目CSV文件", type="csv")
    
    # 重置按钮（修复迭代时字典变化的bug）
    if st.button("🔄 重置数据", use_container_width=True):
        # 先转成列表再迭代，避免dictionary changed size during iteration错误
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
    
    st.header("⚙️ 情景模拟参数")
    reduce_days = st.slider(
        "模拟缩短回款天数",
        min_value=0,
        max_value=30,
        value=10,
        step=5
    )
    
    st.markdown("---")
    st.markdown("### 📊 平台核心能力")
    st.markdown("""
    - 0-100分连续量化风险评分
    - 高风险项目智能识别与分析
    - 回款改善情景模拟与影响评估
    - 咨询公司级管理层汇报报告
    - 现金风险敞口实时计算
    """)

# ----------------------
# 主逻辑
# ----------------------
# 数据加载逻辑
df = None
if "use_sample_data" in st.session_state and st.session_state["use_sample_data"]:
    df = get_sample_data()
    st.success("✅ 已加载示例数据，你可以体验所有功能")
elif uploaded_file is not None:
    df = load_data(uploaded_file)
    st.session_state["use_sample_data"] = False

if df is not None:
    # 数据预处理（只执行一次）
    if "processed_df" not in st.session_state:
        with st.spinner("正在加载并分析数据..."):
            df = calculate_financials(df)
            st.session_state["processed_df"] = df
    else:
        df = st.session_state["processed_df"]
    
    # 计算核心指标
    cash_exposure = calculate_cash_exposure(df)
    avg_risk_score = df["Risk_Score"].mean()
    portfolio_health = 100 - avg_risk_score
    portfolio_health_level = get_portfolio_health_level(portfolio_health)
    current_time = datetime.now().strftime("%Y-%m-%d")
    
    # AI内容缓存
    if "top_recommendations" not in st.session_state:
        with st.spinner("正在生成AI风险分析..."):
            st.session_state["top_recommendations"] = generate_top_risk_recommendations(df)
    top_recommendations = st.session_state["top_recommendations"]
    
    if "ai_report" not in st.session_state:
        with st.spinner("正在生成管理层汇报报告..."):
            st.session_state["ai_report"] = generate_ai_report(df, current_time)
    ai_report = st.session_state["ai_report"]
    
    # 缓存情景模拟结果
    scenario_key = f"scenario_{reduce_days}"
    if scenario_key not in st.session_state:
        if reduce_days > 0:
            with st.spinner("正在运行情景模拟..."):
                st.session_state[scenario_key] = simulate_scenario(df, reduce_days)
        else:
            st.session_state[scenario_key] = None
    scenario_result = st.session_state[scenario_key]

    # ----------------------
    # 核心标签页架构（符合企业决策链路）
    # 发现问题 → 定位问题 → 模拟决策 → 输出建议
    # ----------------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Executive Dashboard",
        "⚠️ Risk Analysis",
        "🔮 Scenario Simulation",
        "📑 Executive Report"
    ])

    # ----------------------
    # 标签页1：执行仪表盘（发现问题）
    # ----------------------
    with tab1:
        st.header("Executive Dashboard")
        st.markdown("项目组合整体健康度概览")
        
        # 5个核心KPI指标
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("总项目数", len(df))
        with col2:
            avg_margin = df["Gross_Margin"].mean()
            st.metric("平均毛利率", f"{avg_margin:.2%}")
        with col3:
            avg_delay = df["Payment_Delay_Days"].mean()
            st.metric("平均回款周期", f"{avg_delay:.1f} 天")
        with col4:
            high_risk_count = len(get_risk_projects(df))
            st.metric("高风险项目数", high_risk_count)
        with col5:
            st.metric(
                "现金风险敞口", 
                format_currency(cash_exposure['total_exposure']),
                f"{cash_exposure['exposure_percentage']}% 总营收"
            )
        
        # 组合健康度仪表盘
        st.subheader("Portfolio Health Score")
        health_col1, health_col2 = st.columns([1, 3])
        with health_col1:
            st.metric(
                "整体健康度",
                f"{portfolio_health:.0f}/100",
                portfolio_health_level
            )
        with health_col2:
            st.progress(portfolio_health / 100)
            st.caption(f"基于所有项目平均风险评分计算，分数越高表示组合越健康")

    # ----------------------
    # 标签页2：风险分析（定位问题）
    # ----------------------
    with tab2:
        st.header("Risk Analysis")
        st.markdown("项目详情与高风险项目预警")
        
        # 智能图表：有plotly用交互式，没有用原生
        st.subheader("📊 Top 10 Risk Projects")
        risk_chart_data = df.sort_values("Risk_Score", ascending=False).head(10)
        
        if PLOTLY_AVAILABLE:
            fig = px.bar(
                risk_chart_data,
                x="Project",
                y="Risk_Score",
                text="Risk_Score",
                color="Risk_Score",
                color_continuous_scale=["#2ecc71", "#f1c40f", "#e74c3c"],
                range_color=[0, 100],
                height=350
            )
            
            fig.update_layout(
                xaxis_title="项目名称",
                yaxis_title="风险评分",
                yaxis_range=[0, 100],
                showlegend=False,
                coloraxis_showscale=False,
                margin=dict(l=20, r=20, t=20, b=20)
            )
            
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.bar_chart(
                risk_chart_data,
                x="Project",
                y="Risk_Score",
                color="#ff4b4b",
                height=350,
                use_container_width=True
            )
        
        # 项目详情表格
        st.subheader("All Projects")
        display_df = df.copy()
        display_df["Gross_Margin"] = display_df["Gross_Margin"].apply(lambda x: f"{x:.2%}")
        display_df["Revenue"] = display_df["Revenue"].apply(format_currency)
        display_df["Cost"] = display_df["Cost"].apply(format_currency)
        display_df["Risk Level"] = display_df["Risk_Score"].apply(get_risk_level)
        display_df = display_df.sort_values("Risk_Score", ascending=False)
        
        st.dataframe(
            display_df[["Project", "Revenue", "Cost", "Gross_Margin", 
                       "Payment_Delay_Days", "Risk_Score", "Risk Level"]],
            use_container_width=True,
            height=350,
            hide_index=True
        )
        
        # Top3高风险项目
        st.subheader("🚨 Top 3 High Risk Projects")
        if len(top_recommendations) > 0:
            for rec in top_recommendations:
                risk_level = get_risk_level(rec["risk_score"])
                with st.expander(f"{rec['project']} | Risk Score: {rec['risk_score']}/100 | {risk_level}"):
                    st.markdown(rec["recommendation"])
            
            # 增加数量提示
            if len(top_recommendations) < 3:
                st.caption(f"💡 共识别到 {len(top_recommendations)} 个高风险项目")
        else:
            st.success("✅ 所有项目风险均在可控范围内")

    # ----------------------
    # 标签页3：情景模拟（模拟决策）
    # ----------------------
    with tab3:
        st.header("Scenario Simulation")
        st.markdown("回款改善对项目组合风险的影响分析")
        
        if reduce_days > 0 and scenario_result is not None:
            sim_df, before_risk, after_risk, risk_reduction_pct, scenario_analysis = scenario_result
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("改善前高风险项目", before_risk)
            with col2:
                st.metric("改善后高风险项目", after_risk)
            with col3:
                st.metric("风险降低比例", f"{risk_reduction_pct}%")
            
            st.subheader("🤖 AI Scenario Impact Analysis")
            with st.container(border=True):
                st.info(scenario_analysis)
        else:
            st.info("👈 请在左侧调整模拟缩短回款天数参数")

    # ----------------------
    # 标签页4：执行报告（输出建议）
    # ----------------------
    with tab4:
        st.header("Executive Report")
        st.markdown("咨询公司级管理层汇报报告")
        
        with st.container(border=True):
            st.markdown(ai_report)
            
            st.download_button(
                label="📥 下载完整报告",
                data=ai_report,
                file_name=f"建筑项目财务风险评估报告_{current_time}.txt",
                mime="text/plain",
                type="primary"
            )

else:
    st.info("👆 请点击左侧「一键体验示例数据」按钮，或上传你的项目CSV文件开始分析")