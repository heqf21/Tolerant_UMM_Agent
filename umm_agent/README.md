# UMM Agent System 架构文档

## 概述

UMM Agent 是一个基于统一多模态模型 (UMM) 的 5-Action 状态机系统，通过交替进行文本推理和图像生成来实现多步视觉心理模拟。核心特性是**噪声容忍**——生成的中间图像可能包含噪声，系统通过宽容审查机制区分良性噪声和致命错误。

## 代码结构

```
umm_agent/
├── __init__.py           # 导出 AgentController, create_agent
├── agent.py              # AgentController - 状态机控制器
├── actions.py            # 5 个 Action 的实现 + 输出解析器
├── prompts.py            # System Prompt + 各 Action 的 Prompt 模板
├── memory.py             # WorkingMemory - 工作记忆数据结构
├── api_client.py         # UMMClient - OpenAI 兼容 API 封装
└── utils/
    ├── logger.py         # AgentLogger - 日志记录（文本+图像）
    └── image_utils.py    # 图像编解码工具
```

## 核心数据结构

### WorkingMemory（工作记忆）

贯穿整个推理流程的持久状态：

```
WorkingMemory
├── system_prompt: str              # 全局系统提示词
├── question_text: str              # 任务描述（来自 benchmark）
├── i_origin: PIL.Image             # 初始输入图像
├── rvh: List[RVHEntry]             # 成功的推理可视化历史
├── failed_attempts_log: List[FailedAttempt]  # 当前步骤的错题本
├── max_text_reasoning_steps: int = 2
└── max_visualize_retries: int = 3
```

**RVHEntry**（每次成功视觉模拟的记录）：
```
RVHEntry
├── step_index: int                 # 步骤序号 (0, 1, 2, ...)
├── reasoning_step: str             # Action 0 的文本推理
├── visualize_instruction: str      # Action 1 提纯后的指令
├── visualize_result: PIL.Image     # Action 2 生成的图像
└── visualize_review: Dict          # Action 3 的审查 JSON
```

**FailedAttempt**（被 Action 3 拒绝的记录）：
```
FailedAttempt
├── attempt_number: int             # 尝试序号
├── rejected_image: PIL.Image       # 被拒绝的图像
└── review_json: Dict               # 诊断 Review
```

### 图像索引约定

系统中通过字符串索引引用图像：
- `I_origin` → 初始输入图像
- `I_step_1`, `I_step_2`, ... → RVH 中第 1、2、... 步生成的图像

---

## 5 个 Action 详解

### Action 0: Planner（规划）

**职责**：分析当前视觉状态，规划下一步行动。

**输入**：
| 来源 | 内容 |
|------|------|
| system_prompt | SYSTEM_PROMPT（Agent 架构 + 噪声容忍哲学） |
| question_text | 任务描述 |
| I_origin | 初始输入图像 |
| RVH 历史 | 所有已完成步骤的 Reasoning + Instruction + Image + Review |
| Prompt 模板 | ACTION_0_PROMPT_TEMPLATE |

**API 调用**：`text_call_interleaved()`，图文交错模式

**输出 → Action0Result**：
```
Action0Result
├── action_type: "visualize" | "answer"
├── reasoning_text: str             # <thinking>...</thinking> 内容
├── reference_index: str | None     # "I_origin" 或 "I_step_N"
└── instruction: str | None         # 具体的图像操作指令
```

**解析逻辑**（`parse_action_0_output`）：
1. 从 `<thinking>...</thinking>` 提取推理文本
2. 从 `<visualize_next>...</visualize_next>` 提取 Reference_Index 和 Instruction
3. 根据最后一个 token 判断：`<action_answer>` → answer, `<action_visualize>` → visualize

---

### Action 1: Purifier（提纯）

**职责**：审查 Action 0 的指令，将其提纯为清晰的图像生成指令。REJECT 后被调用时做诊断和恢复。

**输入**：
| 来源 | 内容 |
|------|------|
| system_prompt | SYSTEM_PROMPT |
| question_text | 任务描述 |
| I_origin | 初始输入图像 |
| reference_index | 来自 Action 0 |
| instruction | 来自 Action 0 |
| rejected_image_review | None（首次）/ Review JSON（恢复） |

**API 调用**：`text_call_interleaved()`，图文交错模式

**输出 → Action1Result**：
```
Action1Result
├── reference_index: str            # 确认或修改后的参考图索引
├── instruction: str                # 提纯后的图像生成指令
└── analysis: str                   # "KEEP" 或 "MODIFIED + 原因"
```

**解析逻辑**（`parse_action_1_output`）：
1. 从 `<visualize_instruction>...</visualize_instruction>` 提取
2. 提取 Reference_Index、Instruction、Analysis 字段

---

### Action 2: Visualizer（图像生成）

**职责**：根据指令生成/编辑图像。纯图像生成 API 调用，无文本推理。

**输入**：
| 来源 | 内容 |
|------|------|
| instruction | 来自 Action 1 提纯后的指令 |
| reference_image | 由 reference_index 索引的参考图像 |
| question_text | 任务描述（作为 Task Context） |
| failed_attempts | 错题本（被拒绝的图像 + Review，如有） |

**API 调用**：`image_generate()`，返回图像

**Prompt 结构**（Python 端动态构建）：
```
Action: Image Edit / Generation

### Task Context:
{question_text}

### Target Instruction:
{instruction}

[如果错题本非空:]
### PREVIOUS FAILED ATTEMPTS (LEARN FROM MISTAKES):
--- Failed Attempt 1 ---
Failed Image: [Attached]
Diagnostic Review: {review_json}
...
### Correction Directive:
Generate a NEW image that AVOIDS the above errors.
```

**输出**：`PIL.Image`（生成的图像）

---

### Action 3: Reviewer（宽容审查）

**职责**：对比参考图像和新图像，用双标准噪声容忍哲学判断是否接受。

**输入**：
| 来源 | 内容 |
|------|------|
| system_prompt | SYSTEM_PROMPT |
| question_text | 任务描述 |
| I_origin | 初始输入图像 |
| RVH 历史 | 所有已完成步骤 |
| I_reference | 参考图像（修改前） |
| target_instruction | 被审查的指令 |
| I_new | 新生成的图像（修改后） |

**API 调用**：`text_call_interleaved()`，图文交错模式

**输出 → Action3Result**：
```
Action3Result
├── target_action_review: str       # 指令是否达成
├── noise_tracking: list            # 噪声列表 [{object_id, distortion, noise_type, impact}]
├── decision: "ACCEPT" | "REJECT"
└── raw_json: Dict                  # 完整的 Review JSON
```

**审查标准**（Dual-Criterion）：
- **ACCEPT**：指令达成 AND 所有噪声为 BENIGN
- **REJECT**：指令失败 OR 存在 FATAL 噪声

---

### Action 4: Answerer（输出答案）

**职责**：基于所有历史推理，输出最终答案。

**输入**：
| 来源 | 内容 |
|------|------|
| system_prompt | SYSTEM_PROMPT |
| question_text | 任务描述 |
| I_origin | 初始输入图像 |
| RVH 历史 | 所有已完成步骤（含图像） |
| Prompt | ACTION_4_PROMPT_TEMPLATE |

**API 调用**：`text_call_interleaved()`，图文交错模式

**输出**：`str`（从 `<answer>...</answer>` 提取的最终答案）

---

## 状态机流程

```
                    ┌──────────────┐
                    │   初始化      │
                    │ Memory, Logger│
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
              ┌─────│  Action 0    │◄────────────────────────┐
              │     │  Planner     │                          │
              │     └──────┬───────┘                          │
              │            │                                   │
              │     ┌──────▼───────┐                          │
              │     │ action_type? │                          │
              │     └──┬───────┬──┘                          │
              │        │       │                              │
              │  "visualize"  "answer"───► Action 4 ──► 返回答案
              │        │                     Answerer
              │ ┌──────▼───────┐
              │ │  Action 1    │◄────────┐
              │ │  Purifier    │         │
              │ └──────┬───────┘         │
              │        │                  │
              │ ┌──────▼───────┐         │
              │ │  Action 2    │         │
              │ │  Visualizer  │         │
              │ └──────┬───────┘         │
              │        │                  │
              │ ┌──────▼───────┐         │
              │ │  Action 3    │         │
              │ │  Reviewer    │         │
              │ └──┬───────┬──┘         │
              │    │       │              │
              │ ACCEPT   REJECT          │
              │    │       │              │
              │    │       ├─ 加入错题本   │
              │    │       ├─ retry < 3?  │
              │    │       │  Yes ────────┘
              │    │       │  No → 强制 ACCEPT
              │    │       │     或返回错误
              │    │       │
              │  ┌──▼──────────────────┐
              │  │ 加入 RVH            │
              │  │ 清空错题本           │
              │  │ 回到 Action 0 ──────┘
              │  └─────────────────────┘
              │
         超过 MAX_RETRIES
         且 generated_image 为 None
              │
              ▼
         返回错误信息
```

**关键配置**：
- `MAX_VISUALIZE_RETRIES = 3`：Action 2+3 循环最多 3 次
- `MAX_TEXT_STEPS = 2`：最大连续文本推理步数（强制视觉锚定）

**重试机制**：
1. Action 3 REJECT → 失败图像 + Review 加入 `failed_attempts_log`
2. 调用 Action 1（Recovery Pass），传入 `rejected_image_review`
3. Action 1 可能修改 instruction 或保持不变
4. 用新 instruction 重新执行 Action 2
5. Action 2 的 Prompt 会拼接错题本中的失败图像 + Review
6. 最多重试 3 次；超过则强制 ACCEPT 最后一个结果

---

## Prompt 分层架构

```
┌─────────────────────────────────────┐
│ System Prompt (SYSTEM_PROMPT)       │  ← 不变，所有 Action 共享
│ - Agent 架构（5-Action pipeline）   │
│ - 噪声容忍哲学                       │
│ - 动作约束                           │
├─────────────────────────────────────┤
│ Question Text (question_text)       │  ← 来自 benchmark，外部注入
│ - 任务规则（如 Rush Hour 方向说明）  │     领域特定，Agent 代码无领域内容
│ - 输出格式要求                       │
├─────────────────────────────────────┤
│ Action Prompt                       │  ← 每个 Action 独有
│ - 角色说明（Planner/Purifier/等）   │
│ - 输出格式                           │
│ - 上下文（RVH / image_ref）          │
└─────────────────────────────────────┘
```

## API 调用模式

| Action | API 方法 | 图像模式 |
|--------|----------|----------|
| Action 0 | `text_call_interleaved()` | 图文交错（I_origin + RVH 图像） |
| Action 1 | `text_call_interleaved()` | 图文交错（I_origin + RVH 图像） |
| Action 2 | `image_generate()` | 参考图 + 错题本图像 |
| Action 3 | `text_call_interleaved()` | 图文交错（I_origin + I_reference + I_new） |
| Action 4 | `text_call_interleaved()` | 图文交错（I_origin + RVH 图像） |

## 日志系统

每个 puzzle 的日志结构：
```
{log_dir}/{task}_level_{level}/{puzzle_id}/
├── metadata.json          # puzzle 元信息
├── execution_log.txt      # 完整执行日志（所有 Action 的输入输出）
├── final_answer.txt       # 最终答案
└── images/
    ├── input_image.png    # I_origin
    ├── {action}_input_0.png  # 输入图像
    └── {action}_output.png   # 输出图像
```
