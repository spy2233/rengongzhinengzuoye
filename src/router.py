"""Runtime router for mapping instructions to agents and skills."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np

try:
    from plan_generator import generate_plan
except ImportError:  # pragma: no cover - package import path
    from .plan_generator import generate_plan


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_ml_model.joblib"


AGENT_KEYWORDS = {
    "chatgpt_text": [
        "总结",
        "翻译",
        "解释",
        "写作",
        "改写",
        "问答",
        "summarize",
        "translate",
        "explain",
        "rewrite",
        "draft text",
    ],
    "openclaw_personal": [
        "email",
        "邮件",
        "calendar",
        "日历",
        "reminder",
        "提醒",
        "flight",
        "航班",
        "contact",
        "联系人",
        "schedule",
        "会议",
    ],
    "espclaw_iot": [
        "esp32",
        "esp-claw",
        "gpio",
        "pwm",
        "adc",
        "i2c",
        "spi",
        "uart",
        "wifi",
        "camera",
        "sensor",
        "led",
        "motor",
        "传感器",
        "摄像头",
        "电机",
    ],
    "coding_agent": [
        "bug",
        "修复",
        "代码",
        "unit test",
        "pytest",
        "refactor",
        "readme",
        "api",
        "训练脚本",
        "pytorch",
        "sklearn",
        "codex",
        "claude code",
    ],
    "nature_skill": [
        "nature",
        "论文",
        "润色",
        "科研图表",
        "引用",
        "citation",
        "paper",
        "figure",
        "组会",
        "ppt",
        "manuscript",
    ],
}


SKILL_KEYWORDS = {
    "chatgpt_text": {
        "summarization": ["总结", "摘要", "概括", "summarize", "brief", "key points"],
        "translation": ["翻译", "译", "translate", "translation"],
        "explanation": ["解释", "说明", "explain", "clarify", "teach"],
        "writing": ["写", "起草", "生成", "draft", "write", "compose"],
        "qa": ["回答", "问答", "answer", "whether", "why"],
        "rewriting": ["改写", "润色", "paraphrase", "rewrite", "polish"],
    },
    "openclaw_personal": {
        "email": ["email", "邮件", "发信", "写信"],
        "calendar": ["calendar", "日历", "加入日程"],
        "reminder": ["reminder", "提醒"],
        "flight": ["flight", "航班", "机票"],
        "contact": ["contact", "联系人", "通讯录"],
        "schedule": ["schedule", "安排", "会议", "meeting"],
    },
    "espclaw_iot": {
        "GPIO": ["gpio", "pin", "引脚", "按钮"],
        "PWM": ["pwm", "占空比", "调速", "亮度"],
        "ADC": ["adc", "模拟", "光照", "电位器"],
        "I2C": ["i2c", "温湿度"],
        "SPI": ["spi", "flash"],
        "UART": ["uart", "串口"],
        "WiFi": ["wifi", "网络", "上传"],
        "camera": ["camera", "摄像头", "采集"],
        "sensor": ["sensor", "传感器", "距离"],
        "LED": ["led", "灯"],
        "motor": ["motor", "电机"],
    },
    "coding_agent": {
        "bug_fix": ["bug", "报错", "修复", "fix", "error"],
        "unit_test": ["unit test", "pytest", "测试", "test"],
        "refactor": ["refactor", "重构"],
        "README": ["readme", "文档", "安装说明"],
        "API": ["api", "endpoint", "fastapi"],
        "training_script": ["训练脚本", "training script", "train.py"],
        "PyTorch": ["pytorch", "tensor", "loss", "gpu"],
        "sklearn": ["sklearn", "scikit", "tfidf", "svm"],
    },
    "nature_skill": {
        "nature-writing": ["写成", "摘要", "introduction", "results", "writing"],
        "nature-polishing": ["润色", "polish", "中译英", "discussion"],
        "nature-figure": ["图表", "figure", "panel", "图注"],
        "nature-citation": ["引用", "citation", "参考文献", "核验"],
        "nature-paper2ppt": ["ppt", "组会", "slide", "journal club"],
    },
}


def clean_text(text: str) -> str:
    value = re.sub(r"<[^>]+>", " ", str(text))
    value = re.sub(r"\s+", " ", value).strip().lower()
    return value


def keyword_score(text: str, keywords: list[str]) -> int:
    return sum(1 for keyword in keywords if keyword.lower() in text)


def softmax(values: np.ndarray) -> np.ndarray:
    values = values.astype(float)
    values = values - np.max(values)
    exp = np.exp(values)
    return exp / np.sum(exp)


class AgentSkillRouter:
    """Predict agent, skill, risk, permission flag, and confidence."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path or MODEL_PATH
        self.model: Any | None = None
        if self.model_path.exists():
            try:
                self.model = joblib.load(self.model_path)
            except Exception as exc:
                print(f"Warning: failed to load model {self.model_path}: {exc}")

    def predict_agent(self, instruction: str) -> tuple[str, float]:
        text = clean_text(instruction)
        if self.model is not None:
            try:
                pred = str(self.model.predict([text])[0])
                if hasattr(self.model, "predict_proba"):
                    proba = self.model.predict_proba([text])[0]
                    return pred, float(np.max(proba))
                clf = getattr(self.model, "named_steps", {}).get("clf") if hasattr(self.model, "named_steps") else None
                if clf is not None and hasattr(clf, "decision_function"):
                    scores = self.model.decision_function([text])[0]
                    return pred, float(np.max(softmax(np.asarray(scores))))
                return pred, 0.75
            except Exception as exc:
                print(f"Warning: model prediction failed, using keyword fallback. Reason: {exc}")

        scores = {agent: keyword_score(text, kws) for agent, kws in AGENT_KEYWORDS.items()}
        best_agent = max(scores, key=scores.get)
        best_score = scores[best_agent]
        confidence = 0.35 if best_score == 0 else min(0.95, 0.55 + 0.10 * best_score)
        return best_agent, confidence

    def predict_skill(self, instruction: str, agent_label: str) -> str:
        text = clean_text(instruction)
        skill_map = SKILL_KEYWORDS.get(agent_label, {})
        if not skill_map:
            return "unknown"
        scores = {skill: keyword_score(text, keywords) for skill, keywords in skill_map.items()}
        best_skill = max(scores, key=scores.get)
        if scores[best_skill] == 0:
            return next(iter(skill_map))
        return best_skill

    def infer_risk(self, instruction: str, agent_label: str, skill_label: str) -> tuple[str, bool]:
        text = clean_text(instruction)
        high_terms = ["send", "发送", "book", "预订", "delete", "删除", "push", "提交", "gpio", "pwm", "motor", "电机", "camera"]
        if agent_label in {"openclaw_personal", "espclaw_iot"}:
            return ("high", True) if any(term in text for term in high_terms) else ("medium", True)
        if agent_label == "coding_agent":
            return ("high", True) if any(term in text for term in ["push", "deploy", "提交", "删除", "delete"]) else ("medium", False)
        if agent_label == "nature_skill" and skill_label in {"nature-citation", "nature-paper2ppt"}:
            return "medium", False
        return "low", False

    def route(self, instruction: str) -> dict[str, Any]:
        agent_label, confidence = self.predict_agent(instruction)
        skill_label = self.predict_skill(instruction, agent_label)
        risk_level, permission_required = self.infer_risk(instruction, agent_label, skill_label)
        return {
            "agent_label": agent_label,
            "skill_label": skill_label,
            "risk_level": risk_level,
            "permission_required": permission_required,
            "confidence": round(float(confidence), 4) if math.isfinite(float(confidence)) else 0.0,
        }

    def route_with_plan(self, instruction: str) -> dict[str, Any]:
        result = self.route(instruction)
        result["execution_plan"] = generate_plan(
            instruction=instruction,
            agent_label=result["agent_label"],
            skill_label=result["skill_label"],
            risk_level=result["risk_level"],
            permission_required=result["permission_required"],
        )
        return result


if __name__ == "__main__":
    router = AgentSkillRouter()
    demo = "把这篇论文做成 Nature 风格组会 PPT"
    print(router.route_with_plan(demo))
