import pandas as pd
from dotenv import load_dotenv
import os
import requests
import json
import streamlit as st

# 加载环境变量
load_dotenv()

# ---- API配置----
ARK_API_KEY = os.getenv("ARK_API_KEY")     
ENDPOINT_ID = os.getenv("ENDPOINT_ID")      
API_URL = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"

# ----------------------
# 通用LLM调用函数
# ----------------------
def call_llm(prompt, system_prompt="你是资深CFO，擅长建筑项目财务与风险分析，输出专业、简洁、可执行的内容。", max_tokens=1500):
    """统一调用豆包API，复用原有错误处理和配置"""
    if not ARK_API_KEY or not ENDPOINT_ID:
        return "🔧 请配置 ARK_API_KEY 和 ENDPOINT_ID 后使用AI功能。"

    try:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {ARK_API_KEY}"
        }

        payload = {
            "model": ENDPOINT_ID,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3,
            "max_tokens": max_tokens
        }

        response = requests.post(API_URL, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()

        return result["choices"][0]["message"]["content"].strip()

    except Exception as e:
        return f"❌ AI调用失败：{str(e)}"

# ----------------------
# 1. 读取数据
# ----------------------
def load_data(uploaded_file):
    return pd.read_csv(uploaded_file)

# ----------------------
# 2. 计算核心指标
# ----------------------
def calculate_financials(df):
    """计算毛利率、回款延迟天数、连续量化风险评分及现金风险敞口"""
    # 基础财务指标
    df["Gross_Margin"] = (df["Revenue"] - df["Cost"]) / df["Revenue"]
    df["Gross_Margin"] = df["Gross_Margin"].replace([float("inf"), -float("inf")], 0).fillna(0)
    
    df["Payment_Delay_Days"] = pd.to_numeric(df["Payment_Delay_Days"], errors="coerce").fillna(0)
    
    # 0-100分连续量化风险评分体系
    df["Risk_Score"] = 0
    # 毛利率贡献：20%毛利率得0分，0%毛利率得50分，线性插值
    df["Risk_Score"] += df["Gross_Margin"].apply(lambda x: max(0, (0.2 - x) * 250))
    # 回款周期贡献：0天得0分，62.5天得50分，封顶50分
    df["Risk_Score"] += df["Payment_Delay_Days"].apply(lambda x: min(50, x * 0.8))
    # 分数精确到整数，封顶100
    df["Risk_Score"] = df["Risk_Score"].round(0).clip(0, 100).astype(int)
    
    # 保留原有Cash_Risk字段，完全兼容前端展示
    df["Cash_Risk"] = df["Risk_Score"].apply(lambda x: "High Risk" if x >= 50 else "Low Risk")
    
    return df

# ----------------------
# 3. 计算现金风险敞口
# ----------------------
def calculate_cash_exposure(df):
    """计算高风险项目的总现金风险敞口"""
    high_risk_revenue = df[df["Cash_Risk"] == "High Risk"]["Revenue"].sum()
    total_revenue = df["Revenue"].sum()
    exposure_pct = (high_risk_revenue / total_revenue * 100) if total_revenue > 0 else 0
    
    return {
        "total_exposure": high_risk_revenue,
        "exposure_percentage": round(exposure_pct, 1),
        "total_revenue": total_revenue
    }

# ----------------------
# 4. 高风险项目筛选
# ----------------------
def get_risk_projects(df):
    return df[df["Cash_Risk"] == "High Risk"]

# ----------------------
# 5. AI生成项目建议
# ----------------------
def generate_top_risk_recommendations(df, top_n=3):
    """
    优化版AI建议生成：一次性分析Top N个高风险项目
    仅调用1次API，大幅提升速度并节省API额度
    """
    # 按风险评分降序排列，取Top N
    top_risk_projects = df.sort_values("Risk_Score", ascending=False).head(top_n)
    
    if len(top_risk_projects) == 0:
        return []
    
    # 准备项目核心数据
    projects_data = top_risk_projects[
        ["Project", "Revenue", "Cost", "Gross_Margin", "Payment_Delay_Days", "Risk_Score"]
    ].to_string(index=False, float_format=lambda x: f"{x:.2%}" if x < 1 else f"{x:.0f}")
    
    prompt = f"""
你是一名建筑行业财务总监。
以下是风险最高的{len(top_risk_projects)}个项目数据：
{projects_data}

请分别为每个项目输出分析结果，严格按照以下格式：
---
项目名称：[项目名]
风险来源：[1-2句话]
优先行动：[1条最紧急的行动]
管理建议：[1-2条具体建议]
---
每个项目控制在100字以内，不要使用Markdown格式。
"""
    
    # 仅调用1次API
    response = call_llm(prompt, max_tokens=800)
    
    # 解析AI返回结果
    recommendations = []
    # 按分隔符分割每个项目的分析
    project_sections = [s.strip() for s in response.split("---") if s.strip()]
    
    for i, section in enumerate(project_sections):
        if i >= len(top_risk_projects):
            break
            
        lines = [line.strip() for line in section.split("\n") if line.strip()]
        project_info = top_risk_projects.iloc[i]
        
        # 提取各部分内容
        risk_source = ""
        priority_action = ""
        management_advice = ""
        
        for line in lines:
            if line.startswith("风险来源："):
                risk_source = line.replace("风险来源：", "").strip()
            elif line.startswith("优先行动："):
                priority_action = line.replace("优先行动：", "").strip()
            elif line.startswith("管理建议："):
                management_advice = line.replace("管理建议：", "").strip()
        
        # 组合成完整的建议文本
        full_recommendation = f"风险来源：{risk_source}\n优先行动：{priority_action}\n管理建议：{management_advice}"
        
        recommendations.append({
            "project": project_info["Project"],
            "risk_score": project_info["Risk_Score"],
            "recommendation": full_recommendation
        })
    
    return recommendations

# 保留原有规则版建议作为备用（可选，前端可切换）
def generate_rule_based_recommendation(df):
    """原有规则版建议，保留作为AI功能的兜底方案"""
    def action(row):
        actions = []
        if row["Gross_Margin"] < 0.1:
            actions.append("⚠️ 立即审查成本结构，压缩支出")
        if row["Payment_Delay_Days"] > 45:
            actions.append("⏰ 优先催收回款")
        if row["Payment_Delay_Days"] > 30:
            actions.append("📉 现金流风险偏高")
        if not actions:
            actions.append("✅ 项目健康，正常执行")
        return " | ".join(actions)
    
    df["Rule_Recommendation"] = df.apply(action, axis=1)
    return df

# ----------------------
# 6. 情景模拟
# ----------------------
def simulate_scenario(df, reduce_days):
    """
    回款加速模拟，返回：
    模拟后数据、改善前高风险数、改善后高风险数、风险降低百分比、AI场景分析报告
    """
    sim = df.copy()
    # 模拟缩短回款天数
    sim["Payment_Delay_Days"] = sim["Payment_Delay_Days"] - reduce_days
    sim["Payment_Delay_Days"] = sim["Payment_Delay_Days"].clip(0)
    
    # 重新计算连续风险评分和等级
    sim["Risk_Score"] = 0
    sim["Risk_Score"] += sim["Gross_Margin"].apply(lambda x: max(0, (0.2 - x) * 250))
    sim["Risk_Score"] += sim["Payment_Delay_Days"].apply(lambda x: min(50, x * 0.8))
    sim["Risk_Score"] = sim["Risk_Score"].round(0).clip(0, 100).astype(int)
    sim["Cash_Risk_Sim"] = sim["Risk_Score"].apply(lambda x: "High Risk" if x >= 50 else "Low Risk")
    
    # 统计风险变化
    before_risk = len(df[df["Cash_Risk"] == "High Risk"])
    after_risk = len(sim[sim["Cash_Risk_Sim"] == "High Risk"])
    risk_reduction_pct = ((before_risk - after_risk) / before_risk * 100) if before_risk > 0 else 0
    risk_reduction_pct = round(risk_reduction_pct, 1)
    
    # 生成AI场景分析
    scenario_analysis = generate_scenario_analysis(before_risk, after_risk, reduce_days, risk_reduction_pct)
    
    return sim, before_risk, after_risk, risk_reduction_pct, scenario_analysis

def generate_scenario_analysis(before_risk, after_risk, reduce_days, risk_reduction_pct):
    """AI分析回款改善对企业经营的实际影响"""
    prompt = f"""
某建筑企业进行了回款改善模拟。
回款周期改善：{reduce_days}天
改善前高风险项目：{before_risk} 个
改善后高风险项目：{after_risk} 个
高风险项目减少比例：{risk_reduction_pct}%

请分析：
1. 对现金流的具体影响
2. 对企业经营稳定性的影响
3. 管理层下一步可执行建议
控制在300字以内，不要使用Markdown格式。
"""
    return call_llm(prompt, max_tokens=600)

# ----------------------
# 7. 豆包AI管理报告
# ----------------------
def generate_portfolio_summary(df):
    """Python先做数据汇总和筛选，只把核心信息传给AI"""
    total_projects = len(df)
    avg_margin = df["Gross_Margin"].mean()
    avg_delay = df["Payment_Delay_Days"].mean()
    high_risk_count = len(df[df["Cash_Risk"] == "High Risk"])
    
    # 新增：现金风险敞口数据
    cash_exposure = calculate_cash_exposure(df)
    
    # 只提取高风险项目的核心字段，减少token消耗
    risk_projects = df[df["Cash_Risk"] == "High Risk"][["Project", "Risk_Score", "Gross_Margin", "Payment_Delay_Days"]]
    
    summary = f"""
项目组合概览：
总项目数：{total_projects}
总营收：{cash_exposure["total_revenue"]}
平均毛利率：{avg_margin:.2%}
平均回款周期：{avg_delay:.1f} 天
高风险项目数：{high_risk_count}
现金风险敞口：{cash_exposure["total_exposure"]} ({cash_exposure["exposure_percentage"]}% 总营收)

高风险项目明细：
{risk_projects.to_string(index=False, float_format=lambda x: f"{x:.2%}" if x < 1 else f"{x:.0f}")}
"""
    return summary

def generate_ai_report(df, report_date=None):
    """生成AI总报告（升级：正式咨询报告格式，包含报告头信息）"""
    from datetime import datetime
    if report_date is None:
        report_date = datetime.now().strftime("%Y-%m-%d")
    
    summary = generate_portfolio_summary(df)
    total_projects = len(df)
    total_revenue = df["Revenue"].sum()
    
    prompt = f"""
你是普华永道资深财务咨询顾问，正在为建筑企业CEO准备正式的项目组合风险评估报告。
请基于以下核心数据，输出一份专业、简洁、可执行的管理层汇报报告。

报告开头必须严格按照以下格式输出：
# 建筑项目组合财务风险评估报告
生成时间：{report_date}
项目数量：{total_projects}
总营收：${total_revenue:,}

然后按照以下结构展开：
1. Executive Summary（执行摘要）
2. Portfolio Health Assessment（项目组合健康度评估）
3. Key Risk Drivers（核心风险驱动因素）
4. Recommended Actions（建议行动方案）
5. Management Priorities (Next 30 Days)（30天管理优先级）

数据：
{summary}

要求：
- 语言专业、正式，符合咨询报告风格
- 数据准确，结论基于提供的数据
- 建议具体可执行，按优先级排序
- 控制在500字以内
- 不要使用Markdown标题以外的格式
"""
    return call_llm(prompt, max_tokens=1200)