"""Streamlit demo for the Agent Skill Router."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import streamlit as st


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from router import AgentSkillRouter


EXAMPLES = [
    "帮我总结这篇文章",
    "帮我给导师发邮件并安排明天会议",
    "让 ESP32 根据光照控制 LED",
    "修复这个 PyTorch 训练脚本的报错",
    "把这篇论文做成 Nature 风格组会 PPT",
]


def main() -> None:
    st.set_page_config(page_title="Agent Skill Router", layout="wide")
    st.title("Agent Skill Router")
    st.caption("从自然语言任务到智能体 Skill 路由与模拟执行计划")

    if "instruction" not in st.session_state:
        st.session_state.instruction = EXAMPLES[0]

    cols = st.columns(len(EXAMPLES))
    for idx, example in enumerate(EXAMPLES):
        if cols[idx].button(example, use_container_width=True):
            st.session_state.instruction = example

    instruction = st.text_area(
        "输入自然语言任务",
        key="instruction",
        height=120,
        placeholder="例如：帮我给导师发邮件并安排明天会议",
    )

    router = AgentSkillRouter()
    if st.button("开始路由", type="primary"):
        result = router.route_with_plan(instruction)
        left, right = st.columns([1, 2])
        with left:
            st.metric("agent_label", result["agent_label"])
            st.metric("skill_label", result["skill_label"])
            st.metric("risk_level", result["risk_level"])
            st.metric("confidence", f"{result['confidence']:.2f}")
            st.write("需要用户确认：", "是" if result["permission_required"] else "否")
        with right:
            st.subheader("JSON 执行计划")
            st.json(result["execution_plan"])
            st.download_button(
                "下载执行计划 JSON",
                data=json.dumps(result["execution_plan"], ensure_ascii=False, indent=2),
                file_name="agent_skill_plan.json",
                mime="application/json",
            )

    st.info("安全说明：本演示只生成模拟计划，不会发送邮件、修改日历、控制硬件或提交 PR。")


if __name__ == "__main__":
    main()
