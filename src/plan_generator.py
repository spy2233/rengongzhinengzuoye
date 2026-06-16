"""Generate simulated execution plans for routed agent skills."""

from __future__ import annotations

import json
from typing import Any


def generate_plan(
    instruction: str,
    agent_label: str,
    skill_label: str,
    risk_level: str,
    permission_required: bool,
) -> dict[str, Any]:
    """Create a safe simulated plan. No real external action is performed."""

    common = {
        "instruction": instruction,
        "selected_agent": agent_label,
        "selected_skill": skill_label,
        "risk_level": risk_level,
        "permission_required": permission_required,
        "safety_note": "This is a simulated plan only; it will not send messages, control hardware, modify calendars, or submit code.",
    }

    if agent_label == "chatgpt_text":
        steps = [
            "Detect text task type: summarize, translate, explain, write, answer, or rewrite.",
            "Extract target language, tone, length, and audience constraints.",
            "Generate a structured draft response.",
            "Review for factual consistency and style fit.",
        ]
        tools = ["text_llm", "style_controller", "quality_checker"]
    elif agent_label == "openclaw_personal":
        steps = [
            "Parse entities such as people, date, time, place, and personal-assistant intent.",
            "Prepare a draft email/calendar/reminder/flight/contact/schedule action.",
            "Show a confirmation preview before any external operation.",
            "Return the simulated personal-assistant action summary.",
        ]
        tools = ["mail_draft", "calendar_preview", "reminder_preview", "contact_lookup", "flight_search_mock"]
    elif agent_label == "espclaw_iot":
        steps = [
            "sensor: identify GPIO/PWM/ADC/I2C/SPI/UART/WiFi/camera/sensor inputs.",
            "decision: evaluate thresholds, timing, and safety constraints in simulation.",
            "action: produce pseudo commands for LED, motor, camera, or network behavior.",
            "Return pin mapping, pseudo code, and a hardware safety warning.",
        ]
        tools = ["sensor_simulator", "gpio_simulator", "pwm_planner", "device_safety_checker"]
    elif agent_label == "coding_agent":
        steps = [
            "inspect: read relevant files, errors, tests, and project conventions.",
            "edit: propose or apply the smallest necessary code change.",
            "test: run targeted unit tests or static checks.",
            "summarize: explain changed files, verification, and remaining risks.",
        ]
        tools = ["filesystem_inspector", "code_editor", "test_runner", "diff_summarizer"]
    elif agent_label == "nature_skill":
        steps = [
            "read paper: identify manuscript section, figures, claims, and audience.",
            "extract claims: map each claim to evidence, citations, and possible limitations.",
            "polish/figure/citation/ppt: apply the selected Nature-style workflow.",
            "Return a research-ready outline, revision plan, or slide/story structure.",
        ]
        tools = ["paper_reader", "claim_extractor", "nature_style_rewriter", "citation_checker", "figure_planner", "ppt_planner"]
    else:
        steps = ["Classify the request.", "Ask for clarification if the route is uncertain."]
        tools = ["router"]

    return {**common, "tools": tools, "steps": steps}


def generate_plan_json(
    instruction: str,
    agent_label: str,
    skill_label: str,
    risk_level: str,
    permission_required: bool,
) -> str:
    return json.dumps(
        generate_plan(instruction, agent_label, skill_label, risk_level, permission_required),
        ensure_ascii=False,
        indent=2,
    )
