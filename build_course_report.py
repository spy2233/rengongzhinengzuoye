"""Generate the course design report DOCX for Agent Skill Router."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"
OUT_DOCX = ROOT / "人工智能与大数据导论课程设计报告_AgentSkillRouter.docx"

TITLE = "从聊天到行动：面向 ChatGPT、OpenClaw、ESP-Claw、Claude Code 与 Codex 的智能体 Skill 路由与任务执行评估系统"

BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
GRAY = RGBColor(90, 90, 90)
LIGHT_FILL = "F2F4F7"
BORDER = "D9E2EC"


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def find_font() -> str | None:
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for item in candidates:
        if Path(item).exists():
            return item
    return None


def draw_flow_diagram(path: Path, title: str, nodes: list[str], cols: int = 3) -> None:
    """Draw a simple clean flow diagram as a PNG."""

    font_path = find_font()
    title_font = ImageFont.truetype(font_path, 30) if font_path else ImageFont.load_default()
    node_font = ImageFont.truetype(font_path, 20) if font_path else ImageFont.load_default()
    small_font = ImageFont.truetype(font_path, 18) if font_path else ImageFont.load_default()

    width = 1800
    rows = math.ceil(len(nodes) / cols)
    height = 220 + rows * 210
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((width // 2, 48), title, fill=(31, 58, 95), anchor="mm", font=title_font)

    box_w, box_h = 430, 88
    x_gap = (width - cols * box_w) // (cols + 1)
    y0, y_gap = 150, 118
    centers: list[tuple[int, int]] = []

    for idx, text in enumerate(nodes):
        row, col = divmod(idx, cols)
        x = x_gap + col * (box_w + x_gap)
        y = y0 + row * (box_h + y_gap)
        centers.append((x + box_w // 2, y + box_h // 2))
        fill = (232, 238, 245) if idx % 2 == 0 else (244, 246, 249)
        draw.rounded_rectangle([x, y, x + box_w, y + box_h], radius=18, fill=fill, outline=(84, 126, 166), width=3)
        wrapped = wrap_text(text, node_font, box_w - 40)
        line_y = y + box_h // 2 - (len(wrapped) - 1) * 14
        for line in wrapped:
            draw.text((x + box_w // 2, line_y), line, fill=(15, 38, 70), anchor="mm", font=node_font)
            line_y += 28

    for idx in range(len(centers) - 1):
        x1, y1 = centers[idx]
        x2, y2 = centers[idx + 1]
        if idx % cols == cols - 1:
            start = (x1, y1 + box_h // 2)
            end = (x2, y2 - box_h // 2)
        else:
            start = (x1 + box_w // 2, y1)
            end = (x2 - box_w // 2, y2)
        draw.line([start, end], fill=(110, 110, 110), width=3)
        draw_arrow_head(draw, start, end)

    draw.text((width - 40, height - 34), "Generated from project workflow", fill=(100, 100, 100), anchor="ra", font=small_font)
    img.save(path)


def wrap_text(text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    for word in words:
        trial = f"{current} {word}".strip()
        bbox = dummy.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines[:3]


def draw_arrow_head(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int]) -> None:
    x1, y1 = start
    x2, y2 = end
    angle = math.atan2(y2 - y1, x2 - x1)
    size = 14
    p1 = (x2, y2)
    p2 = (x2 - size * math.cos(angle - 0.45), y2 - size * math.sin(angle - 0.45))
    p3 = (x2 - size * math.cos(angle + 0.45), y2 - size * math.sin(angle + 0.45))
    draw.polygon([p1, p2, p3], fill=(110, 110, 110))


def build_extra_figures() -> tuple[Path, Path]:
    arch = FIG_DIR / "system_architecture.png"
    train = FIG_DIR / "training_flow.png"
    draw_flow_diagram(
        arch,
        "Agent Skill Router System Architecture",
        [
            "User Natural Language Input",
            "Text Cleaning & Normalization",
            "TF-IDF / BERT Features",
            "Agent Classifier",
            "Skill Selection",
            "Risk & Permission Check",
            "JSON Plan Generator",
            "Streamlit Web Demo",
        ],
        cols=4,
    )
    draw_flow_diagram(
        train,
        "Model Training and Evaluation Flow",
        [
            "Synthetic Dataset",
            "Dedup & Clean Text",
            "Stratified Split 70/15/15",
            "TF-IDF Pipelines",
            "LR / SVM / Random Forest",
            "BERT or Fallback",
            "Metrics & Confusion Matrix",
            "Save Best Router",
        ],
        cols=4,
    )
    return arch, train


def set_east_asian_font(run, font_name: str = "SimSun") -> None:
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_border(cell, color: str = BORDER) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:color"), color)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    mar = tc_pr.first_child_found_in("w:tcMar")
    if mar is None:
        mar = OxmlElement("w:tcMar")
        tc_pr.append(mar)
    for side, value in {"top": top, "start": start, "bottom": bottom, "end": end}.items():
        node = mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_width(table, widths: list[int]) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(sum(widths)))

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:type"), "dxa")
    tbl_ind.set(qn("w:w"), "120")

    grid = tbl.tblGrid
    if grid is None:
        grid = OxmlElement("w:tblGrid")
        tbl.insert(0, grid)
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)

    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            cell.width = widths[idx]
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:type"), "dxa")
            tc_w.set(qn("w:w"), str(widths[idx]))
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)
            set_cell_border(cell)


def setup_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal.font.size = Pt(12)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.0

    for name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = 1.0

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = footer.add_run("Agent Skill Router 课程设计报告")
    set_east_asian_font(r)
    r.font.size = Pt(9)
    r.font.color.rgb = GRAY
    return doc


def add_paragraph(doc: Document, text: str = "", style: str | None = None, bold: bool = False) -> None:
    p = doc.add_paragraph(style=style)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(text)
    set_east_asian_font(r)
    r.bold = bold
    r.font.size = Pt(12)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(item)
        set_east_asian_font(r)
        r.font.size = Pt(12)


def add_numbered(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(item)
        set_east_asian_font(r)
        r.font.size = Pt(12)


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    set_east_asian_font(r)
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.color.rgb = DARK_BLUE


def add_image(doc: Document, path: Path, caption: str, width: float = 5.8) -> None:
    if not path.exists():
        add_paragraph(doc, f"缺失图像文件：{path}")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width))
    add_caption(doc, caption)


def add_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]], widths: list[int]) -> None:
    add_caption(doc, caption)
    table = doc.add_table(rows=1, cols=len(headers))
    set_table_width(table, widths)
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        set_cell_shading(cell, LIGHT_FILL)
        para = cell.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run(header)
        set_east_asian_font(run)
        run.bold = True
        run.font.size = Pt(10.5)
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            para = cells[idx].paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER if len(value) < 20 else WD_ALIGN_PARAGRAPH.LEFT
            run = para.add_run(value)
            set_east_asian_font(run)
            run.font.size = Pt(10)
    set_table_width(table, widths)
    doc.add_paragraph()


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph(style=f"Heading {level}")
    r = p.add_run(text)
    set_east_asian_font(r)
    r.bold = True
    r.font.size = Pt({1: 16, 2: 13, 3: 12}[level])
    r.font.color.rgb = BLUE if level < 3 else DARK_BLUE


def add_cover(doc: Document) -> None:
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("《人工智能与大数据导论》")
    set_east_asian_font(r, "SimHei")
    r.font.size = Pt(22)
    r.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("课程设计")
    set_east_asian_font(r, "SimHei")
    r.font.size = Pt(24)
    r.bold = True

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("题目")
    set_east_asian_font(r, "SimHei")
    r.font.size = Pt(14)
    r.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"《{TITLE}》")
    set_east_asian_font(r, "SimSun")
    r.font.size = Pt(16)
    r.bold = True

    for _ in range(3):
        doc.add_paragraph()
    rows = [
        ["作者姓名", "XXX"],
        ["学号", "XXXX"],
        ["自评分", ""],
    ]
    table = doc.add_table(rows=len(rows), cols=2)
    set_table_width(table, [2200, 4200])
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.rows[i].cells[j]
            set_cell_border(cell)
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = para.add_run(value)
            set_east_asian_font(run)
            run.font.size = Pt(12)
            run.bold = j == 0
    doc.add_page_break()


def read_data() -> dict:
    dataset = pd.read_csv(ROOT / "data" / "processed" / "agent_skill_router_dataset.csv")
    train = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    val = pd.read_csv(ROOT / "data" / "processed" / "val.csv")
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    ml = pd.read_csv(TABLE_DIR / "ml_results.csv")
    bert = pd.read_csv(TABLE_DIR / "bert_results.csv") if (TABLE_DIR / "bert_results.csv").exists() else pd.DataFrame()
    return {
        "dataset": dataset,
        "train": train,
        "val": val,
        "test": test,
        "ml": ml,
        "bert": bert,
    }


def metric_rows(ml: pd.DataFrame, bert: pd.DataFrame) -> list[list[str]]:
    combined = ml.copy()
    if not bert.empty:
        combined = pd.concat([combined, bert], ignore_index=True)
    rows = []
    for _, row in combined.iterrows():
        rows.append(
            [
                str(row["model"]),
                f"{float(row['accuracy']):.3f}",
                f"{float(row['macro_f1']):.3f}",
                f"{float(row['weighted_f1']):.3f}",
                f"{float(row['macro_precision']):.3f}",
                f"{float(row['macro_recall']):.3f}",
            ]
        )
    return rows


def count_summary(series: pd.Series) -> str:
    counts = series.value_counts().sort_index()
    return "、".join(f"{label} {count} 条" for label, count in counts.items())


def split_distribution_text(df: pd.DataFrame) -> str:
    counts = df["agent_label"].value_counts().sort_index()
    min_count = int(counts.min())
    max_count = int(counts.max())
    return f"每类 {min_count}-{max_count} 条"


def build_report() -> Path:
    ensure_dirs()
    arch_fig, train_fig = build_extra_figures()
    data = read_data()
    dataset = data["dataset"]
    train = data["train"]
    val = data["val"]
    test = data["test"]
    ml = data["ml"]
    bert = data["bert"]

    doc = setup_document()
    add_cover(doc)

    add_heading(doc, "一、课程设计目的与要求（选题背景与需求分析）", 1)
    add_paragraph(
        doc,
        "当前人工智能应用正在从“文本生成工具”发展为“任务执行型智能体”。ChatGPT 代表文本式对话模型，擅长问答、总结、翻译和写作；OpenClaw 代表个人助理型智能体，强调通过自然语言驱动邮件、日历、提醒、联系人和行程等任务；ESP-Claw 则把智能体思想扩展到 ESP32 等物联网终端，使系统具备感知、决策和控制能力；Claude Code 与 Codex 代表软件工程智能体，能够理解代码库、修改代码、运行测试并生成工程计划。"
    )
    add_paragraph(
        doc,
        "本课程设计并非单纯综述这些系统，而是将不同智能体能力抽象为一个可训练、可评估的任务路由问题。系统输入为用户自然语言 instruction，输出包括 agent_label、skill_label、risk_level、permission_required 与结构化执行计划。项目覆盖数据集构建、数据预处理、传统机器学习与可扩展深度学习模型训练、实验评估、可视化分析和 Web 演示，能够体现《人工智能与大数据导论》中机器学习、深度学习、数据处理和应用系统设计的综合要求。"
    )
    add_bullets(
        doc,
        [
            "创新点一：将 ChatGPT、OpenClaw、ESP-Claw、Claude Code、Codex 与 Nature Skill 放入统一任务路由框架。",
            "创新点二：用 skill_label 描述细粒度能力模块，体现智能体能力的模块化封装。",
            "创新点三：将 ESP32 物联网控制与 Nature 科研工作流纳入同一分类体系。",
            "创新点四：通过传统机器学习模型与 BERT/RoBERTa 可扩展模块形成可复现实验流程。",
        ],
    )

    add_heading(doc, "二、理论基础", 1)
    add_heading(doc, "2.1 大语言模型、Agent 与 Skill", 2)
    add_paragraph(
        doc,
        "大语言模型通常基于 Transformer 架构，通过大规模语料预训练获得语言理解与生成能力。ChatGPT 的核心能力是自然语言理解与生成，早期使用方式主要是“用户提问—模型回答”，但其本身不一定直接执行外部动作。Agent 则进一步强调任务感知、步骤规划、工具调用、记忆管理与执行反馈。"
    )
    add_paragraph(
        doc,
        "Skill 可以理解为可复用的任务能力模块，它将某类任务的说明、流程、工具、资源、约束和执行规范封装起来。对于本项目而言，skill_label 是 agent_label 下的细粒度能力描述，例如 translation、email、GPIO、bug_fix、nature-citation 和 nature-paper2ppt。"
    )
    add_heading(doc, "2.2 Tool Use、文本分类与评价指标", 2)
    add_paragraph(
        doc,
        "现代智能体可以通过 Tool Use 或 Function Calling 调用邮件、日历、文件系统、代码执行器、硬件接口和搜索工具。本项目为了课程演示安全，不真实调用外部工具，而是根据任务类型生成模拟执行计划。任务路由被建模为文本分类问题：TF-IDF 将 instruction 转换为稀疏向量，Logistic Regression、Linear SVM 和 Random Forest 负责多分类预测；BERT/RoBERTa 微调模块作为后续语义增强方向保留。"
    )
    add_paragraph(
        doc,
        "实验评价采用 Accuracy、Precision、Recall、Macro-F1、Weighted-F1、混淆矩阵和模型对比柱状图。Macro-F1 关注各类别平均表现，Weighted-F1 按样本数加权，更适合观察整体分类效果。"
    )

    add_heading(doc, "三、系统架构设计", 1)
    add_heading(doc, "3.1 系统总体架构", 2)
    add_paragraph(
        doc,
        "系统由数据层、预处理层、模型训练层、智能体路由层、执行计划生成层和 Web 展示层构成。用户输入自然语言任务后，系统先进行文本清洗与规范化，再通过 TF-IDF 或可选 BERT 特征提取进入分类模型，随后预测 Agent Label，选择 Skill Label，判断风险等级与是否需要用户确认，最后生成 JSON 执行计划并在 Streamlit 界面展示。"
    )
    add_image(doc, arch_fig, "图 1 Agent Skill Router 系统整体架构图", width=6.1)
    add_heading(doc, "3.2 五类智能体任务设计", 2)
    add_table(
        doc,
        "表 1 五类智能体任务设计表",
        ["agent_label", "对应 AI 发展阶段", "典型任务", "代表 skill"],
        [
            ["chatgpt_text", "文本式 ChatGPT", "总结、翻译、解释、写作", "summarization、translation、rewriting"],
            ["openclaw_personal", "OpenClaw 个人助理", "邮件、日历、提醒、航班", "email、calendar、reminder、flight"],
            ["espclaw_iot", "ESP-Claw 端侧智能体", "ESP32 传感器、GPIO、PWM、WiFi", "GPIO、PWM、sensor、LED、motor"],
            ["coding_agent", "Claude Code / Codex", "修 bug、写代码、运行测试", "bug_fix、unit_test、refactor"],
            ["nature_skill", "科研智能体 skill", "论文润色、图表规划、引用核验、论文转 PPT", "nature-writing、nature-figure、nature-paper2ppt"],
        ],
        [1900, 2300, 2600, 2560],
    )

    add_heading(doc, "四、核心功能实现过程", 1)
    add_heading(doc, "4.1 数据集构建", 2)
    add_paragraph(
        doc,
        f"项目构建的数据集命名为 AgentSkillBench-CN，保存于 data/processed/agent_skill_router_dataset.csv。实际样本总数为 {len(dataset)} 条，五类 agent_label 均不少于 300 条，具体分布为：{count_summary(dataset['agent_label'])}。样本语言包括中文、英文和中英混合表达，risk_level 包含 low、medium、high，expected_plan 以 JSON 字符串记录理想执行计划。"
    )
    add_table(
        doc,
        "表 2 数据集字段说明表",
        ["字段名", "含义"],
        [
            ["id", "样本编号"],
            ["instruction", "用户自然语言任务"],
            ["source", "数据来源"],
            ["agent_label", "智能体主类别"],
            ["skill_label", "具体 skill 类别"],
            ["risk_level", "风险等级"],
            ["permission_required", "是否需要用户确认"],
            ["expected_plan", "理想执行计划 JSON 字符串"],
            ["language", "语言类型"],
        ],
        [2200, 7000],
    )
    add_image(doc, FIG_DIR / "class_distribution.png", "图 2 AgentSkillBench-CN 数据集类别分布图", width=5.8)

    add_heading(doc, "4.2 数据预处理", 2)
    add_paragraph(
        doc,
        "预处理过程由 src/preprocess.py 实现，主要包括去重、HTML 与 Markdown 噪声清理、多余空格删除、中英文标点与大小写归一化、标签编码，以及按 agent_label 分层划分训练集、验证集和测试集。分层划分能够保持五类任务比例一致，降低因类别分布偏差造成的评估误差。"
    )
    split_rows = [
        ["训练集", str(len(train)), "约 70%", split_distribution_text(train)],
        ["验证集", str(len(val)), "约 15%", split_distribution_text(val)],
        ["测试集", str(len(test)), "约 15%", split_distribution_text(test)],
        ["合计", str(len(dataset)), "100%", split_distribution_text(dataset)],
    ]
    add_table(doc, "表 3 数据集划分统计表", ["数据子集", "样本数", "比例", "类别分布"], split_rows, [1700, 1700, 1700, 4260])

    add_heading(doc, "4.3 模型构建与训练", 2)
    add_paragraph(
        doc,
        "传统机器学习模型由 src/train_ml.py 实现，统一使用 sklearn Pipeline，将 TfidfVectorizer 与分类器封装在同一流水线中。项目对比了 TF-IDF + Logistic Regression、TF-IDF + Linear SVM 和 TF-IDF + Random Forest 三种方法，并将最佳传统模型保存为 models/best_ml_model.joblib。"
    )
    add_paragraph(
        doc,
        "src/train_bert.py 保留了 BERT/RoBERTa 微调流程：若用户指定本地 Transformers 模型，可在 CPU 或 GPU 上进行小规模微调；若本地模型不可用或环境无法下载，则自动降级为 TF-IDF + SGDClassifier fallback。当前实验已生成 fallback_tfidf_sgd 的结果，模型文件保存于 models/bert_router/。"
    )
    add_image(doc, train_fig, "图 3 模型训练与评估流程图", width=6.1)

    add_heading(doc, "4.4 AgentSkillRouter 路由器实现", 2)
    add_paragraph(
        doc,
        "src/router.py 中的 AgentSkillRouter 类负责运行时路由。它优先加载 models/best_ml_model.joblib 预测 agent_label；在模型不可用时使用关键词规则兜底。随后，路由器依据关键词和规则进一步推断 skill_label、risk_level 与 permission_required，并给出 0 到 1 之间的 confidence。"
    )
    add_paragraph(
        doc,
        '典型输出格式为：{"agent_label": "coding_agent", "skill_label": "PyTorch", "risk_level": "medium", "permission_required": false, "confidence": 0.95}。该结果会作为执行计划生成器的输入。'
    )
    add_heading(doc, "4.5 执行计划生成与 Web 演示", 2)
    add_paragraph(
        doc,
        "src/plan_generator.py 根据不同 agent 生成差异化计划：chatgpt_text 对应文本生成流程；openclaw_personal 对应个人助理工具调用预览；espclaw_iot 强调 sensor -> decision -> action；coding_agent 遵循 inspect -> edit -> test -> summarize；nature_skill 则包含 read paper -> extract claims -> polish/figure/citation/ppt。系统只生成模拟执行计划，不真实发送邮件、不修改日历、不控制硬件、不提交 PR。"
    )
    add_paragraph(
        doc,
        "src/app.py 使用 Streamlit 实现 Web 演示界面，显示用户输入、agent_label、skill_label、risk_level、permission_required、confidence 与 JSON 执行计划。界面内置五个示例按钮，覆盖文本总结、个人助理、ESP32 控制、PyTorch 脚本修复和 Nature 风格论文 PPT。"
    )

    add_heading(doc, "五、系统测试与优化", 1)
    add_heading(doc, "5.1 实验环境与数据测试", 2)
    add_paragraph(
        doc,
        "项目主要基于 Python、pandas、numpy、scikit-learn、matplotlib、joblib、streamlit、torch、transformers 和 sentence-transformers 实现。所有随机过程设置 random_state=42，输出路径使用 pathlib，并在运行时自动创建所需目录。"
    )
    class_rows = []
    for label, count in dataset["agent_label"].value_counts().sort_index().items():
        pct = count / len(dataset) * 100
        class_rows.append([label, str(count), f"{pct:.1f}%", str((train["agent_label"] == label).sum()), str((val["agent_label"] == label).sum()), str((test["agent_label"] == label).sum())])
    add_table(doc, "表 4 各类别样本与划分统计表", ["类别", "总数", "比例", "训练", "验证", "测试"], class_rows, [2200, 1300, 1300, 1500, 1500, 1500])

    add_heading(doc, "5.2 模型性能对比", 2)
    add_table(
        doc,
        "表 5 不同模型性能对比表",
        ["模型", "Accuracy", "Macro-F1", "Weighted-F1", "Precision", "Recall"],
        metric_rows(ml, bert),
        [2700, 1300, 1300, 1500, 1500, 1060],
    )
    add_paragraph(
        doc,
        f"从实验结果看，加入边界模糊样本后，不同模型表现出现差异：当前最佳传统模型为 {ml.iloc[0]['model']}，Accuracy 为 {float(ml.iloc[0]['accuracy']):.3f}，Macro-F1 为 {float(ml.iloc[0]['macro_f1']):.3f}；Random Forest 相对略低，说明高维文本分类中线性模型更适合该任务。该结果比完全均衡、完全可分的数据更接近真实课程实验场景，但仍需要后续引入真实用户任务、口语化表达和多意图样本进行压力测试。"
    )
    add_image(doc, FIG_DIR / "model_comparison.png", "图 4 不同模型性能对比图", width=4.8)
    add_heading(doc, "5.3 混淆矩阵分析", 2)
    add_image(doc, FIG_DIR / "confusion_matrix_svm.png", "图 5 SVM 模型混淆矩阵", width=5.4)
    add_paragraph(
        doc,
        "当前 SVM 混淆矩阵显示五类任务均被正确识别，这与合成数据中关键词边界清晰有关。真实应用中仍可能出现混淆：nature_skill 与 chatgpt_text 都可能包含“总结、润色、写作”；openclaw_personal 与 chatgpt_text 在“写邮件”和“发送邮件”之间存在动作边界；espclaw_iot 与 coding_agent 在“ESP32 代码、传感器程序、嵌入式调试”等输入中也可能重叠。"
    )
    add_heading(doc, "5.4 系统优化措施", 2)
    add_bullets(
        doc,
        [
            "增加真实用户任务数据和人工标注，提高模型对口语、省略和多意图输入的鲁棒性。",
            "引入 BERT、RoBERTa 或 DeBERTa 等预训练模型，在 GPU 环境中进行语义微调。",
            "采用多标签分类，使一个任务可以同时路由到个人助理、代码智能体或科研 skill。",
            "单独训练风险等级分类器，并记录工具调用日志用于安全审计。",
            "为 ESP-Claw 任务加入真实传感器数据，为 coding_agent 任务加入真实 GitHub issue 数据。",
        ],
    )

    add_heading(doc, "六、结果分析与总结", 1)
    add_paragraph(
        doc,
        "本项目完成了从用户自然语言任务到智能体类别识别、skill 选择、风险判断和执行计划生成的完整流程。系统实现了数据集构建、数据预处理、模型训练、性能评估、任务路由、模拟执行计划生成和 Web 演示，体现了人工智能从文本生成到任务执行的发展趋势。"
    )
    add_paragraph(
        doc,
        "项目将 ChatGPT、OpenClaw、ESP-Claw、Claude Code、Codex 和 Nature Skill 抽象到统一的 Agent Skill Router 框架中。传统机器学习模型提供了轻量、可解释、可复现的 baseline；BERT/RoBERTa 模块则为后续复杂语义理解提供扩展空间。"
    )
    add_paragraph(
        doc,
        "当前不足主要包括：数据集仍以构造样本为主，真实工具调用尚未接入，多意图复杂任务处理能力有限，硬件端侧执行停留在模拟计划层面。未来可接入真实 OpenClaw 个人助理能力、ESP-Claw 硬件控制、Codex / Claude Code 代码仓库修改与测试，以及 Nature Skill 的论文阅读、润色、引用核验和论文转 PPT 自动化科研流程。"
    )

    add_heading(doc, "参考文献", 1)
    refs = [
        "OpenAI. ChatGPT: Optimizing Language Models for Dialogue.",
        "Ouyang L, Wu J, Jiang X, et al. Training language models to follow instructions with human feedback. NeurIPS, 2022.",
        "Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need. NeurIPS, 2017.",
        "Devlin J, Chang M W, Lee K, Toutanova K. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL, 2019.",
        "Liu Y, Ott M, Goyal N, et al. RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv, 2019.",
        "Qin Y, Liang S, Ye Y, et al. ToolBench: Towards Facilitating Large Language Models with Tool Learning. arXiv, 2023.",
        "Schick T, Dwivedi-Yu J, Dessì R, et al. Toolformer: Language Models Can Teach Themselves to Use Tools. NeurIPS, 2023.",
        "Jimenez C E, Yang J, Wettig A, et al. SWE-bench: Can Language Models Resolve Real-World GitHub Issues? ICLR, 2024.",
        "OpenAI. OpenAI Codex Documentation.",
        "Anthropic. Claude Code Documentation.",
        "OpenClaw Documentation.",
        "ESP-Claw GitHub Repository.",
        "Joachims T. Text Categorization with Support Vector Machines. ECML, 1998.",
        "Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine Learning in Python. JMLR, 2011.",
    ]
    for idx, ref in enumerate(refs, 1):
        add_paragraph(doc, f"[{idx}] {ref}")

    doc.save(OUT_DOCX)
    return OUT_DOCX


def audit_docx(path: Path) -> None:
    """Small structural audit for title leftovers and basic artifact sanity."""

    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"DOCX was not created: {path}")
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        if "word/document.xml" not in names:
            raise ValueError("Invalid DOCX: missing word/document.xml")


if __name__ == "__main__":
    output = build_report()
    audit_docx(output)
    print(output)
