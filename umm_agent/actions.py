"""
UMM Agent Actions - 5-Action 状态机的具体实现
"""

import json
import re
from typing import Tuple, Dict, Any, Optional, List
from dataclasses import dataclass

from PIL import Image

from .memory import WorkingMemory
from .api_client import UMMClient
from .prompts import (
    build_action_0_prompt,
    build_action_1_prompt,
    build_action_2_payload,
    build_action_3_prompt,
    build_action_4_prompt
)
from .utils.image_utils import load_image


@dataclass
class Action0Result:
    """Action 0 的返回结果"""
    action_type: str  # "visualize" 或 "answer"
    reasoning_text: str  # 思考过程
    reference_index: Optional[str] = None  # 从 <visualize_next> 提取
    instruction: Optional[str] = None  # 从 <visualize_next> 提取


@dataclass
class Action1Result:
    """Action 1 的返回结果"""
    reference_index: str  # 如 "I_origin" 或 "I_step_2"
    instruction: str  # 审查/优化后的指令
    analysis: str  # 分析说明 (KEEP 或 MODIFIED + 原因)


@dataclass
class Action3Result:
    """Action 3 的返回结果"""
    target_action_review: str
    noise_tracking: list
    decision: str  # "ACCEPT" 或 "REJECT"
    raw_json: Dict[str, Any]


def parse_action_0_output(response: str) -> Action0Result:
    """
    解析 Action 0 的输出

    从响应中提取 action token、reasoning 和 visualize_next 信息

    Args:
        response: LLM 的原始响应

    Returns:
        Action0Result
    """
    # 提取思考过程（在 <thinking> 标签内）
    reasoning_text = ""
    thinking_match = re.search(r'<thinking>(.*?)</thinking>', response, re.DOTALL)
    if thinking_match:
        reasoning_text = thinking_match.group(1).strip()

    # 提取 <visualize_next> 块
    reference_index = None
    instruction = None

    visualize_match = re.search(
        r'<visualize_next>(.*?)</visualize_next>',
        response, re.DOTALL
    )

    if visualize_match:
        block = visualize_match.group(1)
        ref_match = re.search(r'Reference_Index:\s*(\S+)', block)
        inst_match = re.search(r'Instruction:\s*(.+?)(?=\n\n|\Z)', block, re.DOTALL)

        if ref_match:
            reference_index = ref_match.group(1).strip()
        if inst_match:
            instruction = inst_match.group(1).strip()

    # 判断 action 类型
    if "<action_answer>" in response:
        action_type = "answer"
    elif "<action_visualize>" in response:
        action_type = "visualize"
    else:
        # 默认为 visualize
        action_type = "visualize"

    return Action0Result(
        action_type=action_type,
        reasoning_text=reasoning_text or response,
        reference_index=reference_index,
        instruction=instruction
    )


def parse_action_1_output(response: str) -> Action1Result:
    """
    解析 Action 1 的输出

    从响应中提取 Reference_Index、Instruction 和 Analysis

    Args:
        response: LLM 的原始响应

    Returns:
        Action1Result
    """
    # 提取 <visualize_instruction> 块
    instruction_match = re.search(
        r'<visualize_instruction>(.*?)</visualize_instruction>',
        response, re.DOTALL
    )

    if instruction_match:
        block = instruction_match.group(1)

        # 提取 Reference_Index
        ref_match = re.search(r'Reference_Index:\s*(\S+)', block)
        reference_index = ref_match.group(1) if ref_match else "I_origin"

        # 提取 Instruction (到 Direction_Check, Analysis 或块结束)
        inst_match = re.search(r'Instruction:\s*(.+?)(?=\nDirection_Check:|\nAnalysis:|\n\n|\Z)', block, re.DOTALL)
        instruction = inst_match.group(1).strip() if inst_match else ""

        # 提取 Analysis
        analysis_match = re.search(r'Analysis:\s*(.+?)(?=\n\n|\Z)', block, re.DOTALL)
        analysis = analysis_match.group(1).strip() if analysis_match else "KEEP"

    else:
        # 如果格式不匹配，使用默认值
        reference_index = "I_origin"
        instruction = response.strip()
        analysis = "KEEP"

    return Action1Result(
        reference_index=reference_index,
        instruction=instruction,
        analysis=analysis
    )


def parse_action_3_output(response: str) -> Action3Result:
    """
    解析 Action 3 的输出

    从响应中提取 JSON 格式的 Review

    Args:
        response: LLM 的原始响应

    Returns:
        Action3Result
    """
    # 尝试提取 JSON
    json_match = re.search(r'\{[\s\S]*\}', response)

    if json_match:
        try:
            review_json = json.loads(json_match.group())
        except json.JSONDecodeError:
            # 如果解析失败，构造默认值
            review_json = {
                "target_action_review": response,
                "noise_tracking": [],
                "decision": "ACCEPT"  # 默认接受
            }
    else:
        review_json = {
            "target_action_review": response,
            "noise_tracking": [],
            "decision": "ACCEPT"
        }

    return Action3Result(
        target_action_review=review_json.get("target_action_review", ""),
        noise_tracking=review_json.get("noise_tracking", []),
        decision=review_json.get("decision", "ACCEPT"),
        raw_json=review_json
    )


def parse_action_4_output(response: str) -> str:
    """
    解析 Action 4 的输出

    从响应中提取最终答案

    Args:
        response: LLM 的原始响应

    Returns:
        最终答案字符串
    """
    # 提取 <answer> 标签内的内容
    answer_match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)

    if answer_match:
        return answer_match.group(1).strip()

    # 如果没有标签，返回整个响应
    return response.strip()


def action_0_plan(
    memory: WorkingMemory,
    client: UMMClient,
    logger: Optional[Any] = None
) -> Action0Result:
    """
    Action 0: 文本推理与规划

    分析当前状态，决定下一步行动

    Args:
        memory: 工作记忆
        client: API 客户端

    Returns:
        Action0Result
    """
    # 构建提示词（已包含图像占位符）
    prompt = build_action_0_prompt(
        question_text=memory.question_text,
        rvh_history=memory.format_rvh_for_prompt()
    )

    # 构建图像映射
    image_map = {}
    if memory.i_origin:
        image_map["I_origin"] = memory.i_origin
    for entry in memory.rvh:
        if entry.visualize_result:
            image_map[f"I_step_{entry.step_index + 1}"] = entry.visualize_result

    # 使用图文交错模式调用 API
    response = client.text_call_interleaved(
        system_prompt=memory.system_prompt,
        user_text=prompt,
        image_map=image_map
    )

    # 记录完整的 API 输入和输出
    if logger:
        logger.log_action(
            action_name="action_0_result",
            api_method="text_call_interleaved",
            system_prompt=memory.system_prompt,
            user_prompt=prompt,
            image_map=image_map,
            output_text=response
        )

    # 解析输出
    return parse_action_0_output(response)


def action_1_purify(
    memory: WorkingMemory,
    action_0_result: Action0Result,
    client: UMMClient,
    rejected_image_review: Optional[Dict] = None,
    logger: Optional[Any] = None,
    rejected_image: Optional[Image.Image] = None,
    reference_image: Optional[Image.Image] = None
) -> Action1Result:
    """
    Action 1: 审查与提纯视觉化指令

    始终执行，审查 Action 0 的 instruction 质量
    在 REJECT 后被调用时，分析失败原因并决定是否修改 instruction

    Args:
        memory: 工作记忆
        action_0_result: Action 0 的完整结果
        client: API 客户端
        rejected_image_review: REJECT 时的诊断信息 (None 表示首次审查)

    Returns:
        Action1Result
    """
    # 从 Action0Result 提取初始信息
    reference_index = action_0_result.reference_index or "I_origin"
    instruction = action_0_result.instruction or ""

    # 构建 prompt（传入全局 question_text）
    prompt = build_action_1_prompt(
        question_text=memory.question_text,
        reference_index=reference_index,
        instruction=instruction,
        rejected_image_review=rejected_image_review,
        rejected_image=rejected_image,
        reference_image=reference_image if reference_index != "I_origin" else None
    )

    # 构建图像映射
    image_map = {}
    if memory.i_origin:
        image_map["I_origin"] = memory.i_origin
    for entry in memory.rvh:
        if entry.visualize_result:
            image_map[f"I_step_{entry.step_index + 1}"] = entry.visualize_result

    # 添加失败图片到 image_map（如果有）
    if rejected_image is not None:
        image_map["I_rejected"] = rejected_image

    # 添加参考图片到 image_map（如果有，且不是 I_origin）
    if reference_image is not None and reference_index != "I_origin":
        image_map["I_reference"] = reference_image

    # 使用图文交错模式调用 API
    response = client.text_call_interleaved(
        system_prompt=memory.system_prompt,
        user_text=prompt,
        image_map=image_map
    )

    # 记录完整的 API 输入和输出
    if logger:
        # 判断是首次调用还是恢复调用
        action_name = "action_1_recovery" if rejected_image_review else "action_1_result"
        logger.log_action(
            action_name=action_name,
            api_method="text_call_interleaved",
            system_prompt=memory.system_prompt,
            user_prompt=prompt,
            image_map=image_map,
            output_text=response
        )

    return parse_action_1_output(response)


def action_2_visualize(
    memory: WorkingMemory,
    instruction: str,
    reference_image: Image.Image,
    client: UMMClient,
    logger: Optional[Any] = None,
    attempt_number: int = 1,
    reference_index: str = "I_origin"
) -> Image.Image:
    """
    Action 2: 执行图像生成

    根据指令生成/编辑图像

    Args:
        memory: 工作记忆
        instruction: 提纯后的指令
        reference_image: 参考图像
        client: API 客户端
        logger: 日志记录器
        attempt_number: 尝试序号
        reference_index: 参考图像索引（如 "I_origin" 或 "I_step_2"）

    Returns:
        生成的图像
    """
    # 构建错题本（如果有）
    failed_attempts = None
    if memory.failed_attempts_log:
        failed_attempts = [
            (attempt.rejected_image, attempt.review_json)
            for attempt in memory.failed_attempts_log
        ]

    # 调用图像生成 API（传入全局 question_text 作为上下文）
    generated_image = client.image_generate(
        instruction=instruction,
        reference_image=reference_image,
        question_text=memory.question_text,
        failed_attempts=failed_attempts
    )

    # 记录完整的 API 输入和输出
    if logger:
        # 构建图文交错的 prompt_text（与 image_generate 内部逻辑一致）
        from .api_client import UMMClient
        temp_client = UMMClient.__new__(UMMClient)
        prompt_text = temp_client._build_interleaved_image_prompt(
            instruction=instruction,
            question_text=memory.question_text,
            failed_attempts=failed_attempts
        )

        # 构建 image_map 用于日志记录
        image_map = {}
        if reference_image:
            image_map["I_reference"] = reference_image
        if failed_attempts:
            for i, (img, _) in enumerate(failed_attempts, 1):
                image_map[f"I_rejected_{i}"] = img

        logger.log_action(
            action_name=f"action_2_attempt_{attempt_number}",
            api_method="image_generate",
            prompt_text=prompt_text,
            image_map=image_map,
            output_image=generated_image,
            extra_data={"reference_index": reference_index}
        )

    return generated_image


def action_3_review(
    memory: WorkingMemory,
    new_image: Image.Image,
    instruction: str,
    reference_image: Image.Image,
    client: UMMClient,
    logger: Optional[Any] = None,
    attempt_number: int = 1,
    reference_index: str = "I_origin"
) -> Action3Result:
    """
    Action 3: 宽容反思

    评估生成的图像是否满足要求

    Args:
        memory: 工作记忆
        new_image: 新生成的图像 (Action 2 的输出)
        instruction: 原始指令
        reference_image: 参考图像 (Action 2 的输入)
        client: API 客户端
        logger: 日志记录器
        attempt_number: 尝试序号
        reference_index: 参考图像索引（如 "I_origin" 或 "I_step_2"）

    Returns:
        Action3Result
    """
    # 构建 RVH 摘要
    rvh_summary = memory.format_rvh_for_prompt()

    prompt = build_action_3_prompt(
        question_text=memory.question_text,
        rvh_summary=rvh_summary,
        target_instruction=instruction,
        reference_index=reference_index
    )

    # 构建图像映射 - 始终包含 I_origin 和 I_new
    image_map = {
        "I_new": new_image,
    }
    if memory.i_origin:
        image_map["I_origin"] = memory.i_origin

    # 只有 reference_index != I_origin 时才加 I_reference（避免重复显示同一张图）
    if reference_index != "I_origin" and reference_image is not None:
        image_map["I_reference"] = reference_image

    # 使用图文交错模式调用 API
    response = client.text_call_interleaved(
        system_prompt=memory.system_prompt,
        user_text=prompt,
        image_map=image_map
    )

    # 解析结果
    result = parse_action_3_output(response)

    # 记录完整的 API 输入和输出
    if logger:
        log_extra = dict(result.raw_json)
        log_extra["reference_index"] = reference_index
        logger.log_action(
            action_name=f"action_3_attempt_{attempt_number}",
            api_method="text_call_interleaved",
            system_prompt=memory.system_prompt,
            user_prompt=prompt,
            image_map=image_map,
            output_text=response,
            extra_data=log_extra
        )

    return result


def action_4_answer(
    memory: WorkingMemory,
    client: UMMClient,
    logger: Optional[Any] = None
) -> str:
    """
    Action 4: 输出最终答案

    根据所有历史推理给出最终答案

    Args:
        memory: 工作记忆
        client: API 客户端

    Returns:
        最终答案
    """
    prompt = build_action_4_prompt()

    # 构建完整上下文（使用图像占位符）
    rvh_text = memory.format_rvh_for_prompt()
    full_prompt = f"""Question: {memory.question_text}

<image_ref id="I_origin"/>

Reasoning History:
{rvh_text}

{prompt}"""

    # 构建图像映射
    image_map = {}
    if memory.i_origin:
        image_map["I_origin"] = memory.i_origin
    for entry in memory.rvh:
        if entry.visualize_result:
            image_map[f"I_step_{entry.step_index + 1}"] = entry.visualize_result

    # 使用图文交错模式调用 API
    response = client.text_call_interleaved(
        system_prompt=memory.system_prompt,
        user_text=full_prompt,
        image_map=image_map
    )

    # 记录完整的 API 输入和输出
    if logger:
        logger.log_action(
            action_name="action_4_result",
            api_method="text_call_interleaved",
            system_prompt=memory.system_prompt,
            user_prompt=full_prompt,
            image_map=image_map,
            output_text=response
        )

    return parse_action_4_output(response)