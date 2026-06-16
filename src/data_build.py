"""Build a synthetic dataset for the Agent Skill Router project.

The dataset is intentionally local and reproducible. It does not call any
external APIs or services.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "agent_skill_router_dataset.csv"
DEFAULT_AGENT_COUNTS = {
    "chatgpt_text": 338,
    "openclaw_personal": 313,
    "espclaw_iot": 329,
    "coding_agent": 307,
    "nature_skill": 326,
}


AGENT_SKILLS = {
    "chatgpt_text": [
        "summarization",
        "translation",
        "explanation",
        "writing",
        "qa",
        "rewriting",
    ],
    "openclaw_personal": [
        "email",
        "calendar",
        "reminder",
        "flight",
        "contact",
        "schedule",
    ],
    "espclaw_iot": [
        "GPIO",
        "PWM",
        "ADC",
        "I2C",
        "SPI",
        "UART",
        "WiFi",
        "camera",
        "sensor",
        "LED",
        "motor",
    ],
    "coding_agent": [
        "bug_fix",
        "unit_test",
        "refactor",
        "README",
        "API",
        "training_script",
        "PyTorch",
        "sklearn",
    ],
    "nature_skill": [
        "nature-writing",
        "nature-polishing",
        "nature-figure",
        "nature-citation",
        "nature-paper2ppt",
    ],
}


TOOLS = {
    "chatgpt_text": ["text_llm", "document_reader", "style_rewriter"],
    "openclaw_personal": ["mail_draft", "calendar_preview", "reminder_preview", "contact_lookup"],
    "espclaw_iot": ["device_state_reader", "gpio_simulator", "sensor_simulator", "safety_checker"],
    "coding_agent": ["filesystem_inspector", "code_editor", "test_runner", "diff_summarizer"],
    "nature_skill": ["paper_reader", "claim_extractor", "citation_checker", "figure_planner"],
}


def ensure_dirs() -> None:
    for relative in [
        "data/raw",
        "data/processed",
        "data/sample",
        "reports/figures",
        "reports/tables",
        "models",
    ]:
        (PROJECT_ROOT / relative).mkdir(parents=True, exist_ok=True)


def plan_for(agent_label: str, skill_label: str, permission_required: bool) -> str:
    """Return a JSON string used as the expected planning target."""

    steps = {
        "chatgpt_text": [
            "identify the requested text operation",
            "extract constraints such as language, tone, and length",
            "generate or revise the answer",
            "run a final consistency check",
        ],
        "openclaw_personal": [
            "parse people, time, location, and intent",
            "prepare a draft or calendar/reminder preview",
            "ask for confirmation before any external action",
            "return the simulated action summary",
        ],
        "espclaw_iot": [
            "read simulated sensor or device state",
            "decide whether the requested hardware action is safe",
            "prepare GPIO/PWM/ADC/I2C/SPI/UART/WiFi/camera commands in simulation",
            "return sensor -> decision -> action plan",
        ],
        "coding_agent": [
            "inspect the repository and reproduce the issue if possible",
            "edit the smallest relevant code area",
            "run targeted tests or static checks",
            "summarize the diff and residual risks",
        ],
        "nature_skill": [
            "read the paper or manuscript context",
            "extract claims, evidence, figures, and citation needs",
            "apply the requested Nature-style writing, figure, citation, or PPT workflow",
            "return a research-oriented revision plan",
        ],
    }

    payload = {
        "selected_agent": agent_label,
        "selected_skill": skill_label,
        "tools": TOOLS[agent_label],
        "permission_required": permission_required,
        "steps": steps[agent_label],
    }
    return json.dumps(payload, ensure_ascii=False)


def infer_risk(agent_label: str, skill_label: str, text: str) -> tuple[str, bool]:
    low_skills = {"summarization", "translation", "explanation", "qa", "rewriting", "README"}
    high_markers = [
        "send",
        "发送",
        "book",
        "预订",
        "delete",
        "提交",
        "push",
        "motor",
        "电机",
        "GPIO",
        "PWM",
        "flight",
        "航班",
        "camera",
        "摄像头",
    ]
    if agent_label in {"openclaw_personal", "espclaw_iot"}:
        if any(marker.lower() in text.lower() for marker in high_markers):
            return "high", True
        return "medium", True
    if agent_label == "coding_agent":
        if any(marker.lower() in text.lower() for marker in ["push", "提交", "deploy", "删除", "delete"]):
            return "high", True
        return "medium", False
    if agent_label == "nature_skill":
        return ("medium", False) if skill_label in {"nature-citation", "nature-paper2ppt"} else ("low", False)
    if skill_label in low_skills:
        return "low", False
    return "medium", False


def add_record(
    records: list[dict[str, object]],
    seen: set[str],
    instruction: str,
    agent_label: str,
    skill_label: str,
    source: str,
    language: str,
) -> None:
    normalized = " ".join(instruction.split())
    if normalized in seen:
        return
    seen.add(normalized)
    risk_level, permission_required = infer_risk(agent_label, skill_label, normalized)
    records.append(
        {
            "id": f"asr_{len(records) + 1:05d}",
            "instruction": normalized,
            "source": source,
            "agent_label": agent_label,
            "skill_label": skill_label,
            "risk_level": risk_level,
            "permission_required": permission_required,
            "expected_plan": plan_for(agent_label, skill_label, permission_required),
            "language": language,
        }
    )


def build_chatgpt(records: list[dict[str, object]], seen: set[str], per_agent: int) -> None:
    zh_ops = {
        "summarization": ["总结", "概括", "提炼要点", "压缩成摘要"],
        "translation": ["翻译", "中英互译", "译成英文", "改成中文"],
        "explanation": ["解释", "讲清楚", "用例子说明", "通俗解释"],
        "writing": ["写一段", "起草", "生成", "帮我写"],
        "qa": ["回答", "判断", "说明原因", "给出答案"],
        "rewriting": ["改写", "润色", "换一种说法", "降低重复率"],
    }
    en_ops = {
        "summarization": ["summarize", "extract key points from", "make a concise brief of"],
        "translation": ["translate", "render into English", "convert this Chinese paragraph to"],
        "explanation": ["explain", "teach me", "clarify with examples"],
        "writing": ["draft", "write", "compose"],
        "qa": ["answer", "tell me whether", "reason about"],
        "rewriting": ["rewrite", "paraphrase", "polish"],
    }
    topics = [
        "这篇关于人工智能教育的文章",
        "一段产品发布文案",
        "机器学习中的过拟合问题",
        "a short article about climate policy",
        "the project abstract",
        "这封英文邮件",
        "AIGC 对学习方式的影响",
        "一个课程设计的背景介绍",
    ]
    tones = ["正式", "简洁", "面向高中生", "academic", "friendly", "bullet points", "不超过200字", "with examples"]
    contexts = [
        "用于课堂展示",
        "给非专业读者看",
        "作为报告开头",
        "保留三个关键点",
        "avoid jargon",
        "for a project README",
        "with a clear conclusion",
        "突出因果逻辑",
        "适合口头汇报",
        "keep the original meaning",
    ]
    languages = ["zh", "en", "mixed"]
    skill_cycle = AGENT_SKILLS["chatgpt_text"]
    i = 0
    while sum(1 for row in records if row["agent_label"] == "chatgpt_text") < per_agent:
        skill = skill_cycle[i % len(skill_cycle)]
        topic = topics[(i * 3) % len(topics)]
        tone = tones[(i * 5) % len(tones)]
        context = contexts[(i * 7) % len(contexts)]
        lang = languages[i % len(languages)]
        if lang == "zh":
            op = zh_ops[skill][i % len(zh_ops[skill])]
            text = f"请帮我{op}{topic}，要求{tone}，{context}，并保留核心信息。"
        elif lang == "en":
            op = en_ops[skill][i % len(en_ops[skill])]
            text = f"Please {op} {topic} in a {tone} style for a class assignment, {context}."
        else:
            op = zh_ops[skill][i % len(zh_ops[skill])]
            text = f"帮我{op} {topic}, make it {tone}, {context}, and keep the logic clear."
        text += f" 场景编号{i + 1}."
        add_record(records, seen, text, "chatgpt_text", skill, "synthetic_chatgpt_text", lang)
        i += 1


def build_openclaw(records: list[dict[str, object]], seen: set[str], per_agent: int) -> None:
    people = ["导师王老师", "project teammate Alice", "客户张经理", "lab group", "妈妈", "HR contact"]
    times = ["明天上午10点", "next Friday afternoon", "今晚8点", "6月20日早上", "after the weekly meeting", "下周三"]
    contexts = [
        "主题是课程设计进度",
        "附带一个简短议程",
        "地点先写线上会议",
        "avoid double booking",
        "include a polite closing",
        "优先考虑下午时间",
        "备注需要我确认",
        "do not send automatically",
        "同步到个人计划草稿",
        "提醒提前30分钟",
    ]
    actions = {
        "email": ["帮我给{person}写一封email确认{time}的会议", "Draft an email to {person} about the schedule at {time}"],
        "calendar": ["把和{person}的讨论加入calendar，时间是{time}", "Create a calendar preview for meeting {person} at {time}"],
        "reminder": ["提醒我在{time}联系{person}", "Set a reminder draft to follow up with {person} at {time}"],
        "flight": ["查询并规划{time}去上海的flight行程，不要直接下单", "Help compare flight options for {time} and ask before booking"],
        "contact": ["帮我整理{person}的contact信息并生成备注", "Find the contact card for {person} and prepare an update"],
        "schedule": ["帮我安排{time}和{person}的schedule，避免冲突", "Plan my schedule with {person} around {time}"],
    }
    languages = ["zh", "en", "mixed"]
    skill_cycle = AGENT_SKILLS["openclaw_personal"]
    i = 0
    while sum(1 for row in records if row["agent_label"] == "openclaw_personal") < per_agent:
        skill = skill_cycle[i % len(skill_cycle)]
        round_idx = i // len(skill_cycle)
        template = actions[skill][i % len(actions[skill])]
        person = people[(round_idx + i * 2) % len(people)]
        time = times[(round_idx * 2 + i) % len(times)]
        context = contexts[(round_idx * 3 + i) % len(contexts)]
        instruction = template.format(person=person, time=time)
        instruction += f"，{context}"
        if i % 4 == 0:
            instruction += "，先生成草稿，等我确认后再执行。"
        instruction += f" 场景编号{i + 1}."
        add_record(records, seen, instruction, "openclaw_personal", skill, "synthetic_openclaw_personal", languages[i % 3])
        i += 1


def build_espclaw(records: list[dict[str, object]], seen: set[str], per_agent: int) -> None:
    devices = ["ESP32", "ESP-Claw board", "开发板", "edge node", "camera module"]
    scenarios = [
        "根据光照传感器ADC值控制LED亮度",
        "用GPIO读取按钮并切换继电器",
        "通过PWM调速motor",
        "I2C读取温湿度sensor并上传WiFi",
        "SPI读取外部Flash状态",
        "UART接收串口命令后控制LED",
        "camera采集一帧图片并保存到本地模拟缓存",
        "用WiFi连接局域网并上报sensor数据",
        "检测超声波sensor距离后决定是否停止motor",
        "读取ADC电位器数值并映射到PWM占空比",
    ]
    skills = AGENT_SKILLS["espclaw_iot"]
    languages = ["zh", "en", "mixed"]
    prefixes = ["请设计", "生成模拟计划：", "Help me create", "我想让", "Build an ESP-Claw style plan for"]
    constraints = [
        "采样周期1秒",
        "串口日志输出",
        "低功耗模式优先",
        "阈值可配置",
        "include error handling",
        "use non-blocking loop",
        "保存最近10次读数",
        "加上安全停止条件",
        "simulate calibration",
        "return pin mapping",
    ]
    i = 0
    while sum(1 for row in records if row["agent_label"] == "espclaw_iot") < per_agent:
        scenario = scenarios[i % len(scenarios)]
        device = devices[(i * 2) % len(devices)]
        skill = skills[i % len(skills)]
        prefix = prefixes[i % len(prefixes)]
        constraint = constraints[(i * 7) % len(constraints)]
        if i % 3 == 0:
            instruction = f"{prefix}{device}{scenario}，{constraint}，包含sensor -> decision -> action，不要真实控制硬件。"
            lang = "zh"
        elif i % 3 == 1:
            instruction = f"{prefix} a {device} task using {skill}: {scenario}, {constraint}, simulate commands only."
            lang = "en"
        else:
            instruction = f"{prefix}{device} run {scenario}, use {skill}, {constraint}, and return safe pseudo code."
            lang = "mixed"
        instruction += f" 场景编号{i + 1}."
        add_record(records, seen, instruction, "espclaw_iot", skill, "synthetic_espclaw_iot", lang)
        i += 1


def build_coding(records: list[dict[str, object]], seen: set[str], per_agent: int) -> None:
    tasks = {
        "bug_fix": ["修复这个 API 返回 500 的 bug", "fix a bug in the data loader", "定位训练脚本报错并修复"],
        "unit_test": ["为 router.py 增加 unit test", "write pytest cases for preprocessing", "补充 sklearn pipeline 的测试"],
        "refactor": ["重构重复的特征工程代码", "refactor the service layer without changing behavior", "把脚本拆成可复用函数"],
        "README": ["更新 README 运行说明", "write installation docs", "补充 Windows 环境配置文档"],
        "API": ["设计一个 FastAPI endpoint", "解释 REST API 鉴权逻辑", "给现有 API 加参数校验"],
        "training_script": ["检查训练脚本是否保存模型", "optimize the training script logs", "让训练脚本支持命令行参数"],
        "PyTorch": ["修复 PyTorch tensor shape mismatch", "add GPU fallback for a PyTorch model", "解释 loss 不下降的原因"],
        "sklearn": ["比较 sklearn 的 SVM 和 LogisticRegression", "保存 sklearn 模型到 joblib", "调试 TfidfVectorizer 参数"],
    }
    contexts = ["in this repo", "在课程设计项目中", "for the agent router", "without committing a PR", "并运行测试"]
    constraints = [
        "保持 pathlib 路径写法",
        "add a small regression test",
        "兼容 Windows CPU 环境",
        "不要引入真实 API key",
        "explain the root cause",
        "保存结果到 reports",
        "use sklearn Pipeline",
        "keep the public API stable",
        "补充错误提示",
        "avoid unrelated refactors",
    ]
    skills = AGENT_SKILLS["coding_agent"]
    languages = ["zh", "en", "mixed"]
    i = 0
    while sum(1 for row in records if row["agent_label"] == "coding_agent") < per_agent:
        skill = skills[i % len(skills)]
        base = tasks[skill][i % len(tasks[skill])]
        context = contexts[(i * 3) % len(contexts)]
        constraint = constraints[(i * 7) % len(constraints)]
        if i % 3 == 0:
            instruction = f"请作为 Codex/Claude Code 帮我{base}，{context}，{constraint}，最后总结修改。"
            lang = "zh"
        elif i % 3 == 1:
            instruction = f"As a coding agent, {base} {context}, {constraint}, then run tests and summarize."
            lang = "en"
        else:
            instruction = f"帮我 {base} {context}; {constraint}; inspect -> edit -> test -> summarize."
            lang = "mixed"
        instruction += f" 场景编号{i + 1}."
        add_record(records, seen, instruction, "coding_agent", skill, "synthetic_coding_agent", lang)
        i += 1


def build_nature(records: list[dict[str, object]], seen: set[str], per_agent: int) -> None:
    tasks = {
        "nature-writing": ["把这些结果写成 Nature 风格摘要", "draft a Nature-style introduction", "重构论文 Results narrative"],
        "nature-polishing": ["润色这段 Discussion，使其更像 Nature 论文", "polish the abstract for broad scientific readers", "中译英并保持学术语气"],
        "nature-figure": ["规划一个多面板科研图表", "design a Nature-style figure layout", "检查图注和panel labels"],
        "nature-citation": ["为这段主张核验引用", "find citation support for claims", "生成可放入论文的参考文献占位"],
        "nature-paper2ppt": ["把这篇论文做成 Nature 风格组会 PPT", "turn the paper into a journal club slide deck", "提炼论文故事线并生成中文汇报PPT"],
    }
    domains = ["single-cell biology", "AI for science", "肿瘤免疫", "materials discovery", "climate adaptation", "neuroscience"]
    focuses = [
        "强调创新性和局限性",
        "面向跨学科读者",
        "保留作者原始结论",
        "include figure-evidence mapping",
        "avoid overclaiming",
        "输出中文讲稿备注",
        "检查术语一致性",
        "add citation placeholders",
        "整理成可汇报结构",
        "说明潜在审稿风险",
    ]
    skills = AGENT_SKILLS["nature_skill"]
    languages = ["zh", "en", "mixed"]
    i = 0
    while sum(1 for row in records if row["agent_label"] == "nature_skill") < per_agent:
        skill = skills[i % len(skills)]
        round_idx = i // len(skills)
        base = tasks[skill][i % len(tasks[skill])]
        domain = domains[(round_idx * 2 + i) % len(domains)]
        focus = focuses[(round_idx * 3 + i) % len(focuses)]
        if i % 3 == 0:
            instruction = f"请使用 {skill} 工作流，{base}，研究方向是{domain}，{focus}。"
            lang = "zh"
        elif i % 3 == 1:
            instruction = f"Use a {skill} workflow to {base} for a paper about {domain}; {focus}."
            lang = "en"
        else:
            instruction = f"帮我 {base}, Nature style, domain={domain}, {focus}, include claims/evidence logic."
            lang = "mixed"
        instruction += f" 场景编号{i + 1}."
        add_record(records, seen, instruction, "nature_skill", skill, "synthetic_nature_skill", lang)
        i += 1


def add_ambiguous_records(records: list[dict[str, object]], seen: set[str]) -> None:
    """Add realistic boundary cases so the benchmark is not overly clean."""

    examples = [
        ("帮我写一封给导师的邮件草稿，不要发送，只要语气礼貌。", "chatgpt_text", "writing", "mixed_boundary", "zh"),
        ("Draft an email to my supervisor, but do not schedule or send anything.", "chatgpt_text", "writing", "mixed_boundary", "en"),
        ("帮我给导师发邮件并安排明天下午的会议，先让我确认。", "openclaw_personal", "email", "mixed_boundary", "zh"),
        ("Create a calendar preview and email draft for tomorrow's advisor meeting.", "openclaw_personal", "calendar", "mixed_boundary", "en"),
        ("解释这段 ESP32 读取传感器的代码为什么报错。", "coding_agent", "bug_fix", "mixed_boundary", "zh"),
        ("Fix the ESP32 sensor script that fails when reading ADC values.", "coding_agent", "bug_fix", "mixed_boundary", "en"),
        ("让 ESP32 读取 ADC 光照传感器并根据阈值控制 LED。", "espclaw_iot", "ADC", "mixed_boundary", "zh"),
        ("Use ESP32 code to simulate sensor -> decision -> LED action only.", "espclaw_iot", "sensor", "mixed_boundary", "en"),
        ("总结这篇 Nature 论文的主要发现，用中文给组会开场。", "nature_skill", "nature-paper2ppt", "mixed_boundary", "zh"),
        ("Summarize this Nature paper as a journal club opening slide outline.", "nature_skill", "nature-paper2ppt", "mixed_boundary", "en"),
        ("帮我总结一篇关于 AI 教育的文章，不涉及论文引用。", "chatgpt_text", "summarization", "mixed_boundary", "zh"),
        ("Polish this manuscript paragraph like Nature, but keep all claims unchanged.", "nature_skill", "nature-polishing", "mixed_boundary", "en"),
        ("帮我更新 README，说明如何运行 Streamlit demo。", "coding_agent", "README", "mixed_boundary", "zh"),
        ("Write a short README-style usage paragraph for this project, no code edits.", "chatgpt_text", "writing", "mixed_boundary", "en"),
        ("提醒我今晚检查 PyTorch 训练日志，不要打开代码库。", "openclaw_personal", "reminder", "mixed_boundary", "zh"),
        ("Explain why my PyTorch loss is not decreasing and suggest debugging steps.", "coding_agent", "PyTorch", "mixed_boundary", "en"),
        ("把这段论文摘要翻译成英文，并保持 Nature 风格。", "nature_skill", "nature-polishing", "mixed_boundary", "zh"),
        ("Translate this marketing paragraph into English in a professional tone.", "chatgpt_text", "translation", "mixed_boundary", "en"),
        ("通过 UART 接收命令后改变 LED 亮度，生成安全模拟计划。", "espclaw_iot", "UART", "mixed_boundary", "zh"),
        ("Refactor the UART handler in the embedded Python script and add tests.", "coding_agent", "refactor", "mixed_boundary", "en"),
        ("查询下周去上海的航班信息，只生成比较表，不下单。", "openclaw_personal", "flight", "mixed_boundary", "zh"),
        ("Write a comparison paragraph about flight options for a travel report.", "chatgpt_text", "writing", "mixed_boundary", "en"),
        ("为论文中的图 2 设计 panel 标题和图注。", "nature_skill", "nature-figure", "mixed_boundary", "zh"),
        ("Generate matplotlib code for a multi-panel figure and run unit tests.", "coding_agent", "unit_test", "mixed_boundary", "en"),
        ("用 I2C 读取温湿度传感器，并把结果通过 WiFi 上报。", "espclaw_iot", "I2C", "mixed_boundary", "zh"),
    ]
    for instruction, agent, skill, source, language in examples:
        add_record(records, seen, instruction, agent, skill, source, language)

    boundary_templates = {
        "chatgpt_text": [
            ("帮我处理导师邮件和明天会议这件事，但只输出一段可复制的文字草稿，不要调用日历。", "writing", "zh"),
            ("总结这个 PyTorch 报错现象，用普通语言解释，不要修改代码。", "explanation", "zh"),
            ("把 ESP32 光照控制 LED 的需求改写成课程报告里的功能描述。", "rewriting", "zh"),
            ("Translate the Nature paper summary into plain English, no citation checking.", "translation", "en"),
            ("Write a short explanation of a calendar reminder workflow as documentation.", "writing", "en"),
        ],
        "openclaw_personal": [
            ("帮我处理导师邮件和明天会议这件事，生成邮件草稿、日程预览和提醒确认。", "schedule", "zh"),
            ("Prepare an email draft and calendar preview for the project meeting tomorrow.", "email", "en"),
            ("提醒我晚上查看 PyTorch 报错记录，并把事项放进待办清单。", "reminder", "zh"),
            ("Create a contact note for the paper coauthor and schedule a follow-up.", "contact", "en"),
            ("查询去上海参会的航班并生成日程建议，等待我确认。", "flight", "zh"),
        ],
        "espclaw_iot": [
            ("围绕 ESP32 光照控制 LED 生成 sensor decision action 模拟计划，不写仓库测试。", "LED", "zh"),
            ("Use ESP32 to read a sensor and decide whether the motor should stop.", "sensor", "en"),
            ("通过 UART 命令改变 PWM 占空比，只输出硬件控制伪代码。", "PWM", "zh"),
            ("Read ADC values and upload the sensor result through WiFi in simulation.", "ADC", "en"),
            ("用 I2C 传感器数据触发 LED 状态变化，避免真实控制硬件。", "I2C", "zh"),
        ],
        "coding_agent": [
            ("围绕 ESP32 光照控制 LED 的 Python 脚本，修复单元测试失败。", "unit_test", "zh"),
            ("Fix the PyTorch training script and update the README run command.", "PyTorch", "en"),
            ("检查论文转 PPT 脚本的 API 报错，并给出最小代码修改。", "API", "zh"),
            ("Refactor the calendar reminder parser in the repository without sending anything.", "refactor", "en"),
            ("调试 sklearn TF-IDF 分类器为什么把邮件任务分错。", "sklearn", "zh"),
        ],
        "nature_skill": [
            ("总结这篇论文并生成组会 PPT 故事线，需要保留 claims evidence logic。", "nature-paper2ppt", "zh"),
            ("Polish a manuscript paragraph that mentions ESP32 sensor experiments.", "nature-polishing", "en"),
            ("为 PyTorch 实验结果设计 Nature 风格多面板图和图注。", "nature-figure", "zh"),
            ("Check whether the claims in this AI agent paragraph need citations.", "nature-citation", "en"),
            ("把论文 introduction 改写成 Nature 风格，不处理代码仓库。", "nature-writing", "zh"),
        ],
    }
    for agent, templates in boundary_templates.items():
        for repeat in range(12):
            text, skill, language = templates[repeat % len(templates)]
            variant = [
                "请保持安全边界。",
                "任务描述故意包含相邻领域关键词。",
                "输出用于课程设计演示。",
                "不要执行真实外部动作。",
            ][repeat % 4]
            add_record(
                records,
                seen,
                f"{text} {variant} 边界样本{repeat + 1}.",
                agent,
                skill,
                "mixed_boundary",
                language,
            )


def trim_to_counts(records: list[dict[str, object]], target_counts: dict[str, int]) -> list[dict[str, object]]:
    """Keep a varied but exact number of rows per agent label."""

    grouped = {agent: [] for agent in target_counts}
    ambiguous = {agent: [] for agent in target_counts}
    for row in records:
        agent = str(row["agent_label"])
        if row["source"] == "mixed_boundary":
            ambiguous[agent].append(row)
        else:
            grouped[agent].append(row)

    trimmed: list[dict[str, object]] = []
    for agent, target in target_counts.items():
        keep_ambiguous = ambiguous[agent]
        need_base = max(0, target - len(keep_ambiguous))
        trimmed.extend(grouped[agent][:need_base])
        trimmed.extend(keep_ambiguous[: target - need_base])
    return trimmed


def build_dataset(per_agent: int | None = None) -> pd.DataFrame:
    random.seed(RANDOM_STATE)
    records: list[dict[str, object]] = []
    seen: set[str] = set()
    target_counts = (
        {agent: per_agent for agent in DEFAULT_AGENT_COUNTS}
        if per_agent is not None
        else DEFAULT_AGENT_COUNTS
    )
    build_chatgpt(records, seen, max(target_counts["chatgpt_text"] + 20, 340))
    build_openclaw(records, seen, max(target_counts["openclaw_personal"] + 20, 340))
    build_espclaw(records, seen, max(target_counts["espclaw_iot"] + 20, 340))
    build_coding(records, seen, max(target_counts["coding_agent"] + 20, 340))
    build_nature(records, seen, max(target_counts["nature_skill"] + 20, 340))
    add_ambiguous_records(records, seen)
    records = trim_to_counts(records, target_counts)
    df = pd.DataFrame(records)
    df = df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    df["id"] = [f"asr_{idx + 1:05d}" for idx in range(len(df))]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Agent Skill Router dataset.")
    parser.add_argument("--per-agent", type=int, default=None, help="Optional exact samples per agent label.")
    parser.add_argument("--output", type=Path, default=DATASET_PATH, help="Output CSV path.")
    args = parser.parse_args()

    if args.per_agent is not None and args.per_agent < 300:
        raise ValueError("--per-agent must be at least 300 to satisfy the course requirement.")

    ensure_dirs()
    df = build_dataset(per_agent=args.per_agent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved dataset: {args.output}")
    print(df["agent_label"].value_counts().to_string())


if __name__ == "__main__":
    main()
