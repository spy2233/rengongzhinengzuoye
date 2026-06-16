# 课程设计报告提纲

## 1. 项目意义

1. 从“聊天”到“行动”的智能体系统正在成为 AI 应用的重要方向。
2. 不同任务需要不同执行器：文本模型、个人助理、物联网控制、代码智能体、科研 skill。
3. Skill Router 可以降低误调用风险，提高任务分发效率，并为高风险任务引入用户确认机制。

## 2. 技术路线

1. 构建包含五类智能体任务的自然语言指令数据集。
2. 对 instruction 进行清洗、去重、标签编码和分层划分。
3. 使用传统机器学习方法建立可解释、轻量级 baseline。
4. 设计可选 BERT/RoBERTa 微调流程，并提供 TF-IDF fallback。
5. 实现路由器和模拟执行计划生成器。
6. 使用 Streamlit 构建交互式演示系统。

## 3. 数据采集与预处理

1. 数据来源：本地合成，不依赖外部 API。
2. 数据字段：`id`、`instruction`、`source`、`agent_label`、`skill_label`、`risk_level`、`permission_required`、`expected_plan`、`language`。
3. 标签体系：五个 agent label 和多个 skill label。
4. 清洗流程：去除 HTML、Markdown 噪声、多余空格，统一中英文标点和大小写。
5. 划分方式：按 `agent_label` 分层划分为 70% 训练集、15% 验证集、15% 测试集。

## 4. 模型构建

### 4.1 传统机器学习模型

1. TF-IDF + Logistic Regression
2. TF-IDF + Linear SVM
3. TF-IDF + Random Forest

评价指标包括 Accuracy、Macro-F1、Weighted-F1、Precision 和 Recall。

### 4.2 深度学习模型

1. 优先使用本地 Transformers 模型进行 BERT/RoBERTa 微调。
2. 如果本地模型不可用或环境无法下载，则自动降级为 TF-IDF + SGDClassifier。
3. 输出 loss 曲线、accuracy 曲线和测试集结果。

## 5. 实验结果

1. 展示 `reports/tables/ml_results.csv` 中的三类传统模型对比。
2. 展示 `reports/figures/model_comparison.png`。
3. 展示 `reports/figures/confusion_matrix_svm.png` 并分析易混类别。
4. 展示 `reports/tables/bert_results.csv` 与曲线图。
5. 讨论传统模型与 fallback 模型在小规模合成数据上的表现差异。

## 6. 误差分析

1. `chatgpt_text` 与 `nature_skill` 可能在“润色”“写作”等词上混淆。
2. `openclaw_personal` 与 `chatgpt_text` 可能在“帮我写邮件”场景上混淆。
3. `coding_agent` 与 `chatgpt_text` 可能在“解释代码”任务上存在边界模糊。
4. `espclaw_iot` 的硬件关键词较强，分类通常较容易，但真实场景中缩写和设备型号会更多。
5. 合成数据分布较干净，真实用户输入会包含更多口语、省略和上下文依赖。

## 7. 改进方向

1. 使用真实匿名任务日志扩展数据集。
2. 引入多标签分类，使一个任务可以同时路由到多个 agent。
3. 增加拒答、安全审查和权限确认策略。
4. 使用大模型生成 rationale，提高路由解释性。
5. 接入真实工具前增加沙箱执行和审计日志。
6. 对 skill_label 进行层级分类建模。

## 8. 应用展望

1. AI 个人助理：自动识别邮件、日历、提醒和行程任务。
2. 物联网边缘智能：从自然语言生成硬件控制计划。
3. 软件工程自动化：将开发任务交给 Codex / Claude Code 风格代码智能体。
4. 科研工作流：论文润色、引用核验、图表规划和组会 PPT 自动化。
5. 企业智能体平台：通过统一路由层管理多类工具和权限。

## 9. 参考文献占位

1. Vaswani, A. et al. Attention Is All You Need. NeurIPS, 2017.
2. Devlin, J. et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL, 2019.
3. Liu, Y. et al. RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv, 2019.
4. Brown, T. et al. Language Models are Few-Shot Learners. NeurIPS, 2020.
5. Ouyang, L. et al. Training language models to follow instructions with human feedback. NeurIPS, 2022.
6. Lewis, P. et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS, 2020.
7. Schick, T. et al. Toolformer: Language Models Can Teach Themselves to Use Tools. NeurIPS, 2023.
8. Yao, S. et al. ReAct: Synergizing Reasoning and Acting in Language Models. ICLR, 2023.
9. Qin, Y. et al. Tool Learning with Foundation Models. arXiv, 2023.
10. Gao, L. et al. PAL: Program-aided Language Models. ICML, 2023.
11. Chen, M. et al. Evaluating Large Language Models Trained on Code. arXiv, 2021.
12. Pedregosa, F. et al. Scikit-learn: Machine Learning in Python. JMLR, 2011.
