# Agent Skill Router

课程设计题目：

《从聊天到行动：面向 ChatGPT、OpenClaw、ESP-Claw、Claude Code 与 Codex 的智能体 Skill 路由与任务执行评估系统》

本项目构建一个本地可运行的 Agent Skill Router。用户输入一句自然语言任务后，系统判断任务应交给哪类智能体或 skill，并生成安全的模拟执行计划。项目不依赖外部 API，不包含真实 API key，也不会真的发送邮件、修改日历、控制硬件或提交 PR。

## 支持的 Agent 标签

- `chatgpt_text`：普通 ChatGPT 文本问答、总结、翻译、写作、改写。
- `openclaw_personal`：OpenClaw 风格个人助理任务，如 email、calendar、reminder、flight、contact、schedule。
- `espclaw_iot`：ESP-Claw / ESP32 物联网任务，如 GPIO、PWM、ADC、I2C、SPI、UART、WiFi、camera、sensor、LED、motor。
- `coding_agent`：Claude Code / Codex 风格软件工程任务，如 bug fix、unit test、refactor、README、API、训练脚本、PyTorch、sklearn。
- `nature_skill`：Nature Skill 风格科研任务，如 Nature 写作、润色、图表规划、引用核验、论文转组会 PPT。

## 项目结构

```text
agent_skill_router/
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample/
├── notebooks/
├── src/
│   ├── data_build.py
│   ├── preprocess.py
│   ├── train_ml.py
│   ├── train_bert.py
│   ├── evaluate.py
│   ├── router.py
│   ├── plan_generator.py
│   └── app.py
├── reports/
│   ├── figures/
│   ├── tables/
│   ├── dataset_description.md
│   └── experiment_report_outline.md
├── models/
├── requirements.txt
├── README.md
└── run_all.py
```

## 安装方法

建议使用 Python 3.10 或 3.11。

```bash
cd agent_skill_router
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

如果 Windows 电脑安装 `torch` 或 `transformers` 较慢，可以先安装核心依赖：

```bash
pip install pandas numpy scikit-learn matplotlib joblib streamlit
```

此时 `src/train_bert.py` 会自动使用 TF-IDF + SGD fallback 路线，仍然可以生成 `bert_results.csv`、loss 曲线、accuracy 曲线和模型目录。

## 一键运行

```bash
python run_all.py
```

该命令会完成：

1. 生成 `data/processed/agent_skill_router_dataset.csv`
2. 清洗、去重、标签编码和 70% / 15% / 15% 分层划分
3. 训练传统机器学习模型
4. 运行可选 BERT/RoBERTa 微调；若不可用则自动 fallback
5. 评估最佳传统模型
6. 输出图表、结果表和模型文件

## 单独运行脚本

```bash
python src/data_build.py
python src/preprocess.py
python src/train_ml.py
python src/train_bert.py
python src/evaluate.py
streamlit run src/app.py
```

如需尝试本地 Transformers 模型：

```bash
python src/train_bert.py --model-name path\to\local-model --epochs 2
```

默认不会下载模型。如确实需要联网下载，可增加：

```bash
python src/train_bert.py --model-name hfl/chinese-roberta-wwm-ext --allow-download
```

## Web 演示

```bash
streamlit run src/app.py
```

界面提供 5 个示例按钮：

- 帮我总结这篇文章
- 帮我给导师发邮件并安排明天会议
- 让 ESP32 根据光照控制 LED
- 修复这个 PyTorch 训练脚本的报错
- 把这篇论文做成 Nature 风格组会 PPT

## 每个脚本的作用

- `src/data_build.py`：生成不少于 1500 条的中英混合合成数据集，每类 agent 至少 300 条，并写入 JSON 字符串形式的期望计划。
- `src/preprocess.py`：去重、清洗 HTML/Markdown 噪声、归一化标点和大小写、编码标签、分层划分 train/val/test，并输出类别分布图。
- `src/train_ml.py`：训练 TF-IDF + Logistic Regression、TF-IDF + Linear SVM、TF-IDF + Random Forest，保存指标、混淆矩阵、模型对比图和最佳模型。
- `src/train_bert.py`：可选微调本地 Transformers 模型；失败或未指定本地模型时自动降级为 TF-IDF + SGDClassifier。
- `src/evaluate.py`：加载最佳传统模型，在 test split 上输出评估结果和分类报告。
- `src/router.py`：实现 `AgentSkillRouter`，输入 instruction，输出 agent、skill、risk、permission 和 confidence。
- `src/plan_generator.py`：根据路由结果生成安全的模拟执行计划。
- `src/app.py`：Streamlit Web 演示界面。
- `run_all.py`：一键运行完整实验流水线。

## 主要输出

- `data/processed/agent_skill_router_dataset.csv`
- `data/processed/train.csv`
- `data/processed/val.csv`
- `data/processed/test.csv`
- `reports/figures/class_distribution.png`
- `reports/figures/confusion_matrix_svm.png`
- `reports/figures/model_comparison.png`
- `reports/figures/bert_loss_curve.png`
- `reports/figures/bert_accuracy_curve.png`
- `reports/tables/ml_results.csv`
- `reports/tables/bert_results.csv`
- `reports/tables/evaluation_results.csv`
- `reports/tables/classification_report.txt`
- `models/best_ml_model.joblib`
- `models/bert_router/`

## 可扩展方向

- 接入真实 OpenClaw：将 `openclaw_personal` 的模拟工具替换为带确认机制的邮件、日历、联系人和航班查询工具。
- 接入真实 ESP-Claw：将 `espclaw_iot` 计划转换为 ESP32 MicroPython、Arduino 或 ESP-IDF 代码，并通过串口或 WiFi 在沙箱设备上执行。
- 接入 Codex / Claude Code：让 `coding_agent` 在仓库中执行 inspect、edit、test、summarize，并生成 PR 草稿。
- 扩展 Nature Skill：加入论文 PDF 解析、引用数据库核验、图表自动规划、PPTX 生成等真实科研工作流。
- 增加多标签路由：允许一个任务同时命中 personal assistant 和 coding agent 等多个执行器。
- 加入人类确认策略：根据 `risk_level` 自动决定是否必须二次确认。
