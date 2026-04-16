"""
UMM Agent Prompt Templates
基于 overview.md 中定义的 5-Action 状态机 Prompt 设计

架构原则：
- System Prompt: Agent 身份与噪声容忍哲学（不变）
- Question Text: 来自 benchmark 的领域任务描述（外部注入）
- Action Prompt: 每个 Action 的通用角色说明（无领域内容）
"""


from typing import Dict, Any, Optional
import json
from PIL import Image


# ============================================================================
# 3.0 System Prompt (全局系统设定 - 描述 Agent 架构与噪声容忍哲学)
# ============================================================================
SYSTEM_PROMPT = """You are a Unified Multimodal Agent executing Multi-step Visual Mental Simulation via internal image generation.

## Agent Architecture
You are part of a 5-Action pipeline that alternates between text reasoning and visual verification:
- **Action 0 (Planner)**: Analyze current state, plan next step between visualize and finalize an answer and can only plan at most 1 atomic operations before triggering a visual simulation.When planning next moves, always consult your `noise_tracking` logs to bypass known hallucinations
- **Action 1 (Instruction Purifier)**: Refine visual instructions given by action 0  for clarity and add some hard constraints the image generation/editing should follow.
- **Action 2 (Visualizer)**: Execute image generation/editing
- **Action 3 (Reviewer)**: Tolerant review of generated images
- **Action 4 (Answerer)**: Produce the final answer

## Core Philosophy: Strategic Noise Tolerance
Generated images may contain unintended noise or hallucinations. You must evaluate new images using a strict Dual-Criterion:
1. ACCEPT if the primary instruction succeeded AND the noise is "Benign" (harmless to future reasoning steps). Explicitly track this noise to ignore it later.
2. REJECT if the primary instruction failed OR the noise is "Fatal" (alters critical visual information needed for upcoming steps).
"""


# ============================================================================
# 3.1 Action 0: Text Reasoning & Planning Prompt
# ============================================================================
ACTION_0_PROMPT_TEMPLATE = """[Task]
Question: {question_text}

<image_ref id="I_origin"/>

[Reasoning and Visualizing History (RVH)]
{rvh_history}

### Your Role: Planner
You are an iterative visual reasoning agent. You work by alternating between:
1. **THINK**: Brief analysis of the current state
2. **VISUALIZE**: Generate ONE visual change to progress toward the goal

**CRITICAL RULES**:
- You can only plan ONE visual step at a time
- After each visual step, you will see the updated image and continue reasoning
- Do NOT plan multiple steps in your head - verify each step visually
- When giving a visualize instruction, you should strictly obey the task's rule

### Decision Logic
- If the task is FULLY complete -> output `<action_answer>`
- If you need to make visual progress -> output `<action_visualize>` with a specific instruction

### Output Format for VISUALIZE (use when task is not complete)

<thinking>
Current State: [One sentence describing what you see in the latest image]
Progress: [One sentence on what has been achieved / what remains]
Next Step: [The specific visual change you want to make now]
</thinking>

<visualize_next>
Reference_Index: [MUST be the id from an <image_ref id="..."/> tag above.
  Use "I_origin" for the original image, or "I_step_N" (e.g. I_step_1, I_step_2) for a previous step result.
  Do NOT invent new IDs or use filenames like "image_0.png".]
Instruction: [Specific, concrete instruction for image modification]
</visualize_next>

<action_visualize>

### Output Format for ANSWER (use when task is complete)

<thinking>
Current State: [Description of final state]
Progress: Task completed successfully.
Conclusion: [Brief summary of the answer]
</thinking>

<answer>
[Your final answer in the required format]
</answer>

<action_answer>"""


# ============================================================================
# 3.2 Action 1: Instruction Review & Optimization Prompt
# ============================================================================
ACTION_1_PROMPT_TEMPLATE = """[Task]
Question: {question_text}

### Original Input Image:
<image_ref id="I_origin"/>

{reference_image_ref}

{rejected_image_ref}

[Current Instruction Context]
{context_info}

Reference_Index: {reference_index}
Instruction: {instruction}

### Your Role: Instruction Purifier
You are an instruction reviewer and optimizer for the image generation module.
Your job is to isolate the Planner's reasoning into a CLEAN, clear instruction for the image generation module and add some hard constraints the image generation module should strictly follow according to task requirement.

**When this is a FIRST PASS (no previous rejection)**:
- Review the instruction for clarity and precision and add the hard constraints.
- If the instruction is clear and correct and no hard constraints needed, output it as-is
- If the instruction needs improvement, provide a refined version

**When this is a RECOVERY PASS (after rejection)**:
- Analyze the rejection reason and diagnose the root cause:
  1. **Instruction Issue**: The instruction was ambiguous or incorrect -> Provide an improved instruction
  2. **Generation Issue**: The instruction was clear but the model hallucinated -> Add specific guidance to the instruction.
- If the failed image shows a specific error pattern, add explicit hard constraints to prevent it

**CRITICAL**: Reference_Index MUST be one of the `<image_ref id="..."/>` IDs shown above (I_origin or I_step_N). Do NOT use filenames like "image_0.png".

### Output Format
<visualize_instruction>
Reference_Index: {reference_index}
Instruction: [Your optimized instruction - keep original if no changes needed]
Analysis: [KEEP or MODIFIED with brief reason]
</visualize_instruction>"""


def build_action_1_prompt(
    question_text: str,
    reference_index: str,
    instruction: str,
    rejected_image_review: Optional[Dict] = None,
    rejected_image: Optional[Image.Image] = None,
    reference_image: Optional[Image.Image] = None
) -> str:
    """
    构建 Action 1 的完整 prompt

    Args:
        question_text: 全局任务描述（来自 benchmark）
        reference_index: 参考图像索引 (如 "I_origin" 或 "I_step_2")
        instruction: 当前指令
        rejected_image_review: REJECT 时的诊断信息 (None 表示首次审查)
        rejected_image: 失败图片对象 (用于 recovery pass)
        reference_image: 参考图片对象 (如果不是 I_origin)

    Returns:
        完整的 prompt 字符串
    """
    # 构建动态图片引用（这些引用会在 actions.py 中添加到 image_map）
    rejected_image_ref = ""
    if rejected_image is not None:
        rejected_image_ref = "### Previously Rejected Image:\n<image_ref id=\"I_rejected\"/>\n"

    reference_image_ref = ""
    if reference_image is not None:
        reference_image_ref = f"### Reference Image (to be modified, {reference_index}):\n<image_ref id=\"I_reference\"/>\n"

    # 构建 context_info
    if rejected_image_review:
        context_info_parts = [
            "Recovery pass - previous image was REJECTED",
            f"Rejection Reason: {rejected_image_review.get('target_action_review', 'Unknown')}",
            f"Noise Tracking: {json.dumps(rejected_image_review.get('noise_tracking', []), ensure_ascii=False)}",
            "Please analyze why the image was rejected and decide:",
            "1. Was the instruction unclear? -> Improve it",
            "2. Was it a generation hallucination? -> Add constraints to prevent it"
        ]
        context_info = "\n".join(context_info_parts)
    else:
        context_info = "First pass - reviewing Action 0 instruction for clarity and precision"

    return ACTION_1_PROMPT_TEMPLATE.format(
        question_text=question_text,
        reference_image_ref=reference_image_ref,
        rejected_image_ref=rejected_image_ref,
        context_info=context_info,
        reference_index=reference_index,
        instruction=instruction
    )


# ============================================================================
# 3.3 Action 2 API Payload (Python 端动态构建)
# ============================================================================
def build_action_2_payload(
    instruction: str,
    question_text: str = "",
    failed_attempts: Optional[list] = None
) -> str:
    """
    构建 Action 2 的图像生成指令

    Args:
        instruction: 从 Action 1 提取的指令
        question_text: 全局任务描述（提供上下文给图像生成模块）
        failed_attempts: 错题本列表 [(rejected_image, review_json), ...]

    Returns:
        完整的生成指令文本
    """
    payload = "Action: Image Edit / Generation\n"

    if question_text:
        payload += f"""
### Task Context:
{question_text}

"""

    payload += f"""### Target Instruction:
{instruction}
"""

    if failed_attempts and len(failed_attempts) > 0:
        payload += """
==================================================
### PREVIOUS FAILED ATTEMPTS (LEARN FROM MISTAKES):
We previously attempted this instruction, but the generated images contained fatal errors.
Please review the rejected images and their diagnostic reviews below to understand what went wrong:

"""
        for i, (img, review) in enumerate(failed_attempts, 1):
            payload += f"""--- Failed Attempt {i} ---
Failed Image: [Attached I_rejected_{i}]
Diagnostic Review: {json.dumps(review, ensure_ascii=False)}
--------------------------

"""

        payload += """
### Correction Directive:
Generate a NEW image that successfully executes the Target Instruction.
You MUST strictly AVOID repeating the fatal errors and hallucinations mentioned in the Diagnostic Reviews above.
==================================================
"""

    return payload


# ============================================================================
# 3.4 Action 3: Review Generated Image Prompt
# ============================================================================
ACTION_3_PROMPT_TEMPLATE = """[Task]
Question: {question_text}

### Original Input Image:
<image_ref id="I_origin"/>

[Reasoning and Visualizing History (RVH)]
{rvh_summary}

### Review Task
{reference_image_ref}
Instruction issued: "{target_instruction}"

### Newly Generated Image:
<image_ref id="I_new"/>

Review this newly generated image against the instruction using your Strategic Noise Tolerance philosophy.

**Comparison Checklist**:
1. Compare the reference image and the newly generated image - what changed?
2. Did the change match the instruction exactly?
3. Did the change obey the task's rule?
4. Are there any unintended changes or artifacts?

### Output Format (Strict JSON)
{{
  "target_action_review": "String. Did the image achieve the primary instruction? If not, explain what was supposed to happen vs what actually happened.",
  "noise_tracking": [
    {{
      "object_id": "String",
      "distortion_description": "String",
      "noise_type": "EXACTLY 'BENIGN' or 'FATAL'",
      "impact_reasoning": "String. Explain why harmless or why fatal."
    }}
  ],
  "decision": "EXACTLY 'ACCEPT' or 'REJECT'. ACCEPT ONLY IF primary instruction succeeded AND all noises are BENIGN."
}}"""


# ============================================================================
# 3.5 Action 4: Finalize Answer Prompt
# ============================================================================
ACTION_4_PROMPT_TEMPLATE = """You decided to proceed with <action_answer>.

### Your Role: Answerer
Based on the Original Image, the Question, and your entire RVH, provide the final answer.
You should follow the required format specified in the question.

### Output Format
<answer>
[Your final, direct answer to the question, following the required format]
</answer>"""


# ============================================================================
# Prompt 构建函数
# ============================================================================

def build_action_0_prompt(question_text: str, rvh_history: str) -> str:
    """构建 Action 0 的完整 prompt"""
    return ACTION_0_PROMPT_TEMPLATE.format(
        question_text=question_text,
        rvh_history=rvh_history
    )


def build_action_3_prompt(
    question_text: str,
    rvh_summary: str,
    target_instruction: str,
    reference_index: str = "I_origin"
) -> str:
    """构建 Action 3 的完整 prompt"""
    if reference_index == "I_origin":
        # I_reference 就是 I_origin（已在上方显示），不重复放
        reference_image_ref = "Reference Image (same as Original Input Image above):"
    else:
        reference_image_ref = f"Reference Image (the image before modification, {reference_index}):\n<image_ref id=\"I_reference\"/>"

    return ACTION_3_PROMPT_TEMPLATE.format(
        question_text=question_text,
        rvh_summary=rvh_summary,
        target_instruction=target_instruction,
        reference_image_ref=reference_image_ref
    )


def build_action_4_prompt() -> str:
    """构建 Action 4 的完整 prompt"""
    return ACTION_4_PROMPT_TEMPLATE
