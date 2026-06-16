# 数据集说明

## 数据来源

本项目数据集为本地合成示例数据，由 `src/data_build.py` 自动生成，不依赖外部 API。样本围绕 ChatGPT 文本任务、OpenClaw 个人助理任务、ESP-Claw 物联网任务、Codex/Claude Code 软件工程任务和 Nature Skill 科研任务构造。

## 数据规模

默认生成 1600 条样本，每个 `agent_label` 至少 320 条，满足每类不少于 300 条、总计不少于 1500 条的要求。

## 字段说明

- `id`：样本编号。
- `instruction`：用户自然语言任务，包含中文、英文和中英混合表达。
- `source`：数据来源标记，均为合成来源。
- `agent_label`：一级智能体类别。
- `skill_label`：二级 skill 类别。
- `risk_level`：风险等级，包含 `low`、`medium`、`high`。
- `permission_required`：是否需要用户确认。
- `expected_plan`：JSON 字符串，包含 `selected_agent`、`selected_skill`、`tools`、`permission_required`、`steps`。
- `language`：语言类型，包含 `zh`、`en`、`mixed`。

## 标签体系

### agent_label

- `chatgpt_text`
- `openclaw_personal`
- `espclaw_iot`
- `coding_agent`
- `nature_skill`

### skill_label

- `chatgpt_text`：`summarization`、`translation`、`explanation`、`writing`、`qa`、`rewriting`
- `openclaw_personal`：`email`、`calendar`、`reminder`、`flight`、`contact`、`schedule`
- `espclaw_iot`：`GPIO`、`PWM`、`ADC`、`I2C`、`SPI`、`UART`、`WiFi`、`camera`、`sensor`、`LED`、`motor`
- `coding_agent`：`bug_fix`、`unit_test`、`refactor`、`README`、`API`、`training_script`、`PyTorch`、`sklearn`
- `nature_skill`：`nature-writing`、`nature-polishing`、`nature-figure`、`nature-citation`、`nature-paper2ppt`

## 数据划分

`src/preprocess.py` 使用 `random_state=42` 进行分层划分：

- 训练集：70%
- 验证集：15%
- 测试集：15%

划分结果保存为：

- `data/processed/train.csv`
- `data/processed/val.csv`
- `data/processed/test.csv`

## 风险与权限设计

- 文本总结、翻译、解释等任务通常为 `low`，无需确认。
- 邮件、日历、提醒、航班、联系人等个人助理任务通常为 `medium` 或 `high`，需要用户确认。
- GPIO、PWM、motor、camera 等硬件控制任务通常需要确认。
- 代码修改任务默认为 `medium`；涉及提交、部署、删除等行为时为 `high`。
- Nature 科研任务多数为 `low` 或 `medium`，主要风险来自引用核验和对外汇报材料。
