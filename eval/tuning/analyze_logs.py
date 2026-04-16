"""
UMM Agent 自动化调优 - 分析代码

解析执行日志，精确还原每个 Action 的 API 输入，
调用强模型进行三维度分析，聚合跨 puzzle 的共性问题。
"""

import os
import sys
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import click

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from PIL import Image

from umm_agent.api_client import UMMClient, APIConfig
from umm_agent.prompts import (
    SYSTEM_PROMPT,
    build_action_0_prompt,
    build_action_1_prompt,
    build_action_2_payload,
    build_action_3_prompt,
    build_action_4_prompt,
)
from umm_agent.memory import WorkingMemory, RVHEntry
from umm_agent.utils.image_utils import load_image


# ============================================================================
# 数据结构：原始日志数据
# ============================================================================

@dataclass
class RawActionData:
    """从 execution_log.txt 提取的原始 Action 数据"""
    action_id: int
    action_name: str              # e.g., "action_0_result"
    input_text: str
    input_image_paths: List[str]  # 相对路径（如 "images/input_image.png"）
    output_text: str
    output_image_path: Optional[str]
    extra_data: Optional[Dict[str, Any]] = None


@dataclass
class ParsedLogContext:
    """解析后的日志上下文"""
    question_text: str
    input_image_path: str          # I_origin 的路径
    actions: List[RawActionData]   # 所有 Action 的原始数据
    metadata: Dict[str, Any]       # puzzle metadata（用于 ground truth）


# ============================================================================
# LogParser: 解析 execution_log.txt
# ============================================================================

class LogParser:
    """解析 AgentLogger 生成的 execution_log.txt"""

    # 分隔符：80 个 dashes
    DELIMITER = "─" * 80

    @classmethod
    def parse_file(cls, log_file: Path, metadata_file: Optional[Path] = None) -> ParsedLogContext:
        """
        解析 execution_log.txt 文件

        Args:
            log_file: execution_log.txt 路径
            metadata_file: metadata.json 路径（可选，用于 ground truth）

        Returns:
            ParsedLogContext
        """
        with open(log_file, "r", encoding="utf-8") as f:
            content = f.read()

        # 提取 question_text（从 header 部分）
        question_text = cls._extract_question_text(content)

        # 提取 input_image 路径
        input_image_path = cls._extract_input_image_path(content, log_file.parent)

        # 解析所有 Action
        actions = cls._parse_actions(content)

        # 加载 metadata（如果有）
        metadata = {}
        if metadata_file and metadata_file.exists():
            with open(metadata_file, "r", encoding="utf-8") as f:
                metadata = json.load(f)

        return ParsedLogContext(
            question_text=question_text,
            input_image_path=input_image_path,
            actions=actions,
            metadata=metadata
        )

    @classmethod
    def _extract_question_text(cls, content: str) -> str:
        """从日志中提取 question_text"""
        # 查找 "Question:" 后面的内容
        match = re.search(r'Question:\s*\n(.*?)(?=\n\n|\nInput Image:)', content, re.DOTALL)
        if match:
            return match.group(1).strip()
        return ""

    @classmethod
    def _extract_input_image_path(cls, content: str, log_dir: Path) -> str:
        """从日志中提取输入图像路径"""
        match = re.search(r'Input Image:\s*(\S+)', content)
        if match:
            path = match.group(1)
            # 如果是相对路径，转换为相对于日志文件父目录的路径
            if not path.startswith("/"):
                full_path = log_dir / path
                if full_path.exists():
                    return str(full_path)
            return path
        # 默认路径
        return str(log_dir / "images" / "input_image.png")

    @classmethod
    def _parse_actions(cls, content: str) -> List[RawActionData]:
        """解析所有 Action 块"""
        actions = []

        # 用分隔符分割
        blocks = content.split(cls.DELIMITER)

        action_count = 0
        for block in blocks:
            # 跳过空块
            if not block.strip():
                continue

            # 提取 action 名称
            action_match = re.search(r'\[ACTION\s+(\d+)\]\s+(\S+)', block)
            if not action_match:
                continue

            action_id = int(action_match.group(1))
            action_name = action_match.group(2)

            # 只记录关键 action
            if not cls._is_key_action(action_name):
                continue

            # 提取各部分
            input_text = cls._extract_section(block, "INPUT TEXT")
            input_images = cls._extract_input_images(block)
            output_text = cls._extract_section(block, "OUTPUT TEXT")
            output_image = cls._extract_output_image(block)
            extra_data = cls._extract_extra_data(block)

            actions.append(RawActionData(
                action_id=action_id,
                action_name=action_name,
                input_text=input_text,
                input_image_paths=input_images,
                output_text=output_text,
                output_image_path=output_image,
                extra_data=extra_data
            ))

            action_count += 1

        return actions

    @classmethod
    def _is_key_action(cls, action_name: str) -> bool:
        """判断是否是需要分析的关键 action"""
        # 关注这些 action:
        # - action_0_result: 规划结果
        # - action_1_result / action_1_recovery: 指令提纯
        # - action_2_attempt_N: 图像生成
        # - action_3_attempt_N: 审查
        # - action_4_result: 最终答案
        key_patterns = [
            "action_0_result",
            "action_1_result",
            "action_1_recovery",
            "action_2_attempt",
            "action_3_attempt",
            "action_4_result",
        ]
        return any(pattern in action_name for pattern in key_patterns)

    @classmethod
    def _extract_section(cls, block: str, section_name: str) -> str:
        """提取某个 section 的内容"""
        pattern = rf'{section_name}:\s*\n(.*?)(?=\n\n|\n[A-Z]{{2,}}:|$)'
        match = re.search(pattern, block, re.DOTALL)
        if match:
            return match.group(1).strip()
        return ""

    @classmethod
    def _extract_input_images(cls, block: str) -> List[str]:
        """提取 INPUT IMAGES 列表"""
        match = re.search(r'INPUT IMAGES:\s*(\[.*?\])', block)
        if match:
            try:
                paths = json.loads(match.group(1))
                return paths
            except:
                pass
        return []

    @classmethod
    def _extract_output_image(cls, block: str) -> Optional[str]:
        """提取 OUTPUT IMAGE 路径"""
        match = re.search(r'OUTPUT IMAGE:\s*(\S+)', block)
        if match:
            return match.group(1)
        return None

    @classmethod
    def _extract_extra_data(cls, block: str) -> Optional[Dict]:
        """提取 EXTRA DATA (JSON)"""
        match = re.search(r'EXTRA DATA:\s*\n(.*?)\n\n', block, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except:
                pass
        return None


# ============================================================================
# InputReconstructor: 精确还原 API 输入
# ============================================================================

class InputReconstructor:
    """
    精确还原每个 Action 的 API 输入

    核心原则：调用与 Agent System 相同的 build 函数，
    确保分析模型看到的输入和运行时完全一致。
    """

    def __init__(self, log_dir: Path, context: ParsedLogContext):
        """
        初始化重构器

        Args:
            log_dir: 日志目录（用于加载图像）
            context: 解析后的日志上下文
        """
        self.log_dir = Path(log_dir)
        self.context = context

        # 图像缓存
        self._image_cache: Dict[str, Image.Image] = {}

    def reconstruct_all(self) -> List[Dict[str, Any]]:
        """
        重构所有 Action 的 API 输入

        Returns:
            每个 Action 的重构数据列表（用于发送给分析模型）
        """
        reconstructed = []

        # 首先构建已接受步骤的 RVH（用于后续 Action）
        rvh_entries = self._build_rvh_from_log()

        for action in self.context.actions:
            if action.action_name == "action_0_result":
                reconstructed.append(self._reconstruct_action_0(action, rvh_entries))
            elif action.action_name == "action_1_result" or action.action_name == "action_1_recovery":
                reconstructed.append(self._reconstruct_action_1(action, rvh_entries))
            elif action.action_name.startswith("action_2_attempt"):
                reconstructed.append(self._reconstruct_action_2(action, rvh_entries))
            elif action.action_name.startswith("action_3_attempt"):
                reconstructed.append(self._reconstruct_action_3(action, rvh_entries))
            elif action.action_name == "action_4_result":
                reconstructed.append(self._reconstruct_action_4(action, rvh_entries))

        return reconstructed

    def _load_image(self, path: Optional[str]) -> Optional[Image.Image]:
        """加载图像（带缓存）"""
        if not path:
            return None
        if path not in self._image_cache:
            full_path = self.log_dir / path if not Path(path).is_absolute() else Path(path)
            if full_path.exists():
                self._image_cache[path] = load_image(str(full_path))
        return self._image_cache.get(path)

    def _build_rvh_from_log(self) -> List[RVHEntry]:
        """
        从日志中构建 RVH（只包含已接受的步骤）

        Returns:
            RVHEntry 列表
        """
        rvh = []

        # 找到所有 action_3_accept 的步骤
        # 通过检查 action_3 的 decision
        for action in self.context.actions:
            if action.action_name.startswith("action_3_attempt"):
                decision = self._extract_decision(action)
                if decision == "ACCEPT":
                    # 这是一个已接受的步骤，创建 RVHEntry
                    # 需要找到对应的 action_2 和之前的 action_0, action_1
                    entry = self._create_rvh_entry(action.action_id)
                    if entry:
                        rvh.append(entry)

        return rvh

    def _extract_decision(self, action: RawActionData) -> Optional[str]:
        """从 Action 3 的输出中提取 decision"""
        # 从 output_text 中提取
        match = re.search(r'Decision:\s*(ACCEPT|REJECT)', action.output_text, re.IGNORECASE)
        if match:
            return match.group(1).upper()
        # 从 extra_data 中提取
        if action.extra_data:
            return action.extra_data.get("decision", "")
        return None

    def _create_rvh_entry(self, action_3_id: int) -> Optional[RVHEntry]:
        """根据 Action 3 的 ID 创建对应的 RVHEntry"""
        # 找到对应的 action_2
        action_2 = None
        for action in self.context.actions:
            if action.action_name.startswith("action_2_attempt"):
                # action_2 应该在 action_3 之前
                if action.action_id < action_3_id:
                    action_2 = action

        if not action_2:
            return None

        # 找到对应的 action_0 和 action_1
        action_0 = None
        action_1 = None
        for action in self.context.actions:
            if action.action_id < action_2.action_id:
                if action.action_name == "action_0_result":
                    action_0 = action
                elif action.action_name in ("action_1_result", "action_1_recovery"):
                    action_1 = action

        # 构造 RVHEntry
        return RVHEntry(
            reasoning_step=action_0.output_text if action_0 else "",
            visualize_instruction=action_1.output_text if action_1 else "",
            visualize_result=self._load_image(action_2.output_image_path) if action_2 else None,
            visualize_review=action_3.extra_data if action_3 and action_3.extra_data else {},
            step_index=len(rvh)  # 这里只是近似，实际需要更精确的计数
        )

    def _reconstruct_action_0(self, action: RawActionData, rvh: List[RVHEntry]) -> Dict[str, Any]:
        """重构 Action 0 的 API 输入"""
        # 构建 RVH 文本
        rvh_text = self._format_rvh_for_prompt(rvh)

        # 调用 build 函数
        user_prompt = build_action_0_prompt(
            question_text=self.context.question_text,
            rvh_history=rvh_text
        )

        # 构建 image_map
        image_map = {"I_origin": self._load_image(self.context.input_image_path)}
        for i, entry in enumerate(rvh):
            if entry.visualize_result:
                image_map[f"I_step_{i+1}"] = entry.visualize_result

        return {
            "action_name": "action_0",
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "image_map": image_map,
            "model_output_text": action.output_text,
            "model_output_image": None,
            "build_params": {
                "question_text": self.context.question_text,
                "rvh_history": rvh_text,
            }
        }

    def _reconstruct_action_1(self, action: RawActionData, rvh: List[RVHEntry]) -> Dict[str, Any]:
        """重构 Action 1 的 API 输入"""
        # 从 output_text 中提取 reference_index 和 instruction
        ref_match = re.search(r'Reference:\s*(\S+)', action.output_text)
        inst_match = re.search(r'Instruction:\s*(.+?)(?=\n\n|\nAnalysis:|$)', action.output_text, re.DOTALL)

        reference_index = ref_match.group(1) if ref_match else "I_origin"
        instruction = inst_match.group(1).strip() if inst_match else ""

        # 判断是否是 recovery pass
        is_recovery = "recovery" in action.action_name
        rejected_review = None
        if is_recovery:
            # 从前面的 action_3_reject 找 review
            # 这里简化处理，实际可能需要更复杂的逻辑
            rejected_review = self._get_last_rejected_review(action.action_id)

        # 调用 build 函数
        user_prompt = build_action_1_prompt(
            question_text=self.context.question_text,
            reference_index=reference_index,
            instruction=instruction,
            rejected_image_review=rejected_review
        )

        # image_map 同 Action 0
        image_map = {"I_origin": self._load_image(self.context.input_image_path)}
        for i, entry in enumerate(rvh):
            if entry.visualize_result:
                image_map[f"I_step_{i+1}"] = entry.visualize_result

        return {
            "action_name": "action_1",
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "image_map": image_map,
            "model_output_text": action.output_text,
            "model_output_image": None,
            "build_params": {
                "question_text": self.context.question_text,
                "reference_index": reference_index,
                "instruction": instruction,
                "rejected_image_review": rejected_review is not None,
            }
        }

    def _reconstruct_action_2(self, action: RawActionData, rvh: List[RVHEntry]) -> Dict[str, Any]:
        """重构 Action 2 的 API 输入"""
        instruction = action.input_text

        # 获取参考图像
        reference_image = None
        if action.input_image_paths:
            reference_image = self._load_image(action.input_image_paths[0])

        # 获取失败的尝试（从之前的 action_2 + action_3_reject 构建）
        failed_attempts = self._get_failed_attempts(action.action_id)

        # 调用 build 函数
        user_prompt = build_action_2_payload(
            instruction=instruction,
            question_text=self.context.question_text,
            failed_attempts=failed_attempts
        )

        # Action 2 没有 system_prompt，图像在文本末尾（非交错）
        image_list = []
        if reference_image:
            image_list.append(reference_image)
        for failed_img, _ in failed_attempts:
            image_list.append(failed_img)

        return {
            "action_name": "action_2",
            "system_prompt": None,  # Action 2 没有 system_prompt
            "user_prompt": user_prompt,
            "image_map": {},  # Action 2 不用 image_map，图像列表在 image_list 中
            "image_list": image_list,  # 附加在文本末尾的图像
            "model_output_text": None,
            "model_output_image": self._load_image(action.output_image_path) if action.output_image_path else None,
            "build_params": {
                "instruction": instruction,
                "question_text": self.context.question_text,
                "failed_attempts_count": len(failed_attempts),
            }
        }

    def _reconstruct_action_3(self, action: RawActionData, rvh: List[RVHEntry]) -> Dict[str, Any]:
        """重构 Action 3 的 API 输入"""
        # 从 input_text 获取 instruction
        instruction = action.input_text

        # 获取新图像
        new_image = None
        if action.input_image_paths:
            new_image = self._load_image(action.input_image_paths[0])

        # 获取参考图像（从 action_2 的输出）
        reference_image = self._get_action_2_output_image(action.action_id)

        # 构建 RVH 摘要
        rvh_summary = self._format_rvh_for_prompt(rvh)

        # 调用 build 函数
        user_prompt = build_action_3_prompt(
            question_text=self.context.question_text,
            rvh_summary=rvh_summary,
            target_instruction=instruction
        )

        # 构建 image_map
        image_map = {
            "I_new": new_image,
            "I_reference": reference_image,
            "I_origin": self._load_image(self.context.input_image_path)
        }

        return {
            "action_name": "action_3",
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "image_map": image_map,
            "model_output_text": action.output_text,
            "model_output_image": None,
            "build_params": {
                "question_text": self.context.question_text,
                "rvh_summary": rvh_summary,
                "target_instruction": instruction,
            }
        }

    def _reconstruct_action_4(self, action: RawActionData, rvh: List[RVHEntry]) -> Dict[str, Any]:
        """重构 Action 4 的 API 输入"""
        # Action 4 的 prompt 构建（与 actions.py 中相同）
        action_4_prompt = build_action_4_prompt()

        rvh_text = self._format_rvh_for_prompt(rvh)
        full_prompt = f"""Question: {self.context.question_text}

<image_ref id="I_origin"/>

Reasoning History:
{rvh_text}

{action_4_prompt}"""

        # image_map 同 Action 0
        image_map = {"I_origin": self._load_image(self.context.input_image_path)}
        for i, entry in enumerate(rvh):
            if entry.visualize_result:
                image_map[f"I_step_{i+1}"] = entry.visualize_result

        return {
            "action_name": "action_4",
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": full_prompt,
            "image_map": image_map,
            "model_output_text": action.output_text,
            "model_output_image": None,
            "build_params": {
                "question_text": self.context.question_text,
                "rvh_history": rvh_text,
            }
        }

    # 辅助方法
    def _format_rvh_for_prompt(self, rvh: List[RVHEntry]) -> str:
        """将 RVH 格式化为 prompt 文本"""
        if not rvh:
            return "No previous reasoning history."

        formatted = []
        for entry in rvh:
            formatted.append(f"""--- Step {entry.step_index + 1} ---
Reasoning: {entry.reasoning_step}
Visualize Instruction: {entry.visualize_instruction}

<image_ref id="I_step_{entry.step_index + 1}"/>

Visualize Review: {json.dumps(entry.visualize_review, ensure_ascii=False)}
""")
        return "\n".join(formatted)

    def _get_last_rejected_review(self, current_action_id: int) -> Optional[Dict]:
        """获取最近一次拒绝的 review"""
        for action in reversed(self.context.actions):
            if action.action_id >= current_action_id:
                continue
            if action.action_name.startswith("action_3_attempt"):
                decision = self._extract_decision(action)
                if decision == "REJECT":
                    return action.extra_data
        return None

    def _get_failed_attempts(self, current_action_id: int) -> List[Tuple[Image.Image, Dict]]:
        """获取当前步骤的所有失败尝试"""
        failed = []

        for action in self.context.actions:
            if action.action_id >= current_action_id:
                break
            if action.action_name.startswith("action_2_attempt"):
                # 找到对应的 action_3
                action_3_id = action.action_id + 1
                for a3 in self.context.actions:
                    if a3.action_id == action_3_id and a3.action_name.startswith("action_3_attempt"):
                        decision = self._extract_decision(a3)
                        if decision == "REJECT":
                            rejected_image = self._load_image(action.output_image_path) if action.output_image_path else None
                            review = a3.extra_data
                            if rejected_image and review:
                                failed.append((rejected_image, review))

        return failed

    def _get_action_2_output_image(self, action_3_id: int) -> Optional[Image.Image]:
        """获取 Action 3 对应的 Action 2 输出图像"""
        # Action 2 应该在 Action 3 前面一个 ID
        action_2_id = action_3_id - 1
        for action in self.context.actions:
            if action.action_id == action_2_id and action.action_name.startswith("action_2_attempt"):
                return self._load_image(action.output_image_path) if action.output_image_path else None
        return None


# ============================================================================
# AnalysisAgent: 调用强模型分析
# ============================================================================

class AnalysisAgent:
    """调用强模型进行三维度分析"""

    def __init__(self, model_name: str = "gemini-3.1-pro-preview", api_key: Optional[str] = None):
        """
        初始化分析 Agent

        Args:
            model_name: 分析模型名称
            api_key: API 密钥
        """
        if api_key is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY 环境变量未设置")

        config = APIConfig(
            api_key=api_key,
            model_name=model_name
        )
        self.client = UMMClient(config)

    def analyze_puzzle(
        self,
        task: str,
        puzzle_id: str,
        reconstructed_inputs: List[Dict[str, Any]],
        ground_truth: Any
    ) -> Dict[str, Any]:
        """
        分析单个 puzzle 的执行链

        Args:
            task: 任务名称
            puzzle_id: puzzle ID
            reconstructed_inputs: 重构的 Action 输入列表
            ground_truth: 正确答案

        Returns:
            分析结果 (JSON 格式)
        """
        # 构建分析 prompt
        analysis_prompt = self._build_analysis_prompt(
            task, puzzle_id, reconstructed_inputs, ground_truth
        )

        # 收集所有图像（用于图文交错调用）
        all_images = {}
        for inp in reconstructed_inputs:
            if inp.get("image_map"):
                all_images.update(inp["image_map"])
            if inp.get("model_output_image"):
                all_images[f"output_{inp['action_name']}"] = inp["model_output_image"]

        # 调用分析模型
        response = self.client.text_call_interleaved(
            system_prompt="You are an expert in analyzing multi-modal agent systems.",
            user_text=analysis_prompt,
            image_map=all_images,
            max_tokens=8192
        )

        # 解析 JSON 响应
        return self._parse_analysis_response(response)

    def _build_analysis_prompt(
        self,
        task: str,
        puzzle_id: str,
        reconstructed_inputs: List[Dict[str, Any]],
        ground_truth: Any
    ) -> str:
        """构建分析 prompt"""
        # 格式化 ground truth
        gt_text = self._format_ground_truth(ground_truth)

        # 构建 Action 链描述
        actions_text = ""
        for inp in reconstructed_inputs:
            actions_text += self._format_action_input(inp)

        return f"""你是一个多模态 Agent 系统的分析专家。

## 背景
这是一个 5-Action 状态机 Agent 系统，通过文本推理和图像生成交替执行来解决视觉推理任务。
当前任务类型：{task}
Puzzle ID: {puzzle_id}
Ground Truth 答案：{gt_text}

## System Prompt（全局，所有 Text Action 共享）
{SYSTEM_PROMPT}

## 以下是一个 puzzle 的完整执行链
每个 Action 展示了【发送给模型的精确输入】和【模型的输出】。

{actions_text}

---

## 分析任务

请从以下三个维度分析这个 puzzle 的执行链：

### 维度 1：Action I/O 宏观规划
分析每个 Action 的输入和输出设计是否合理：
- Action 3（审查）的输入是否应该包含所有失败案例的图片？带图片是否造成视觉冗余？
- Action 1（提纯）的输出是否应该包含 hard rule？比如"绝对不能修改背景"或"必须保留网格线"？
- Action 2（生图）的输入是否需要 question_text 来约束生图范围？
- Action 0（规划）的 RVH 历史是否过多导致注意力分散？
- 每步图像传递是否有效？是否有信息损失或冗余？

### 维度 2：每个 Action 的 Role / Prompt / System Prompt
- Action 0 的角色定位是否清晰？规划约束（最多 1-2 步）是否被遵守？
- Action 1 是否有效提纯了指令？有没有遗漏关键约束？
- Action 3 的噪声容忍标准是否合理？有没有该 REJECT 但 ACCEPT 的情况？
- System Prompt 是否给每个 Action 足够的全局视角？
- 输出格式是否足够严格，导致解析困难？

### 维度 3：任务的 Domain Prompt (question_text)
- 任务规则是否足够清晰？（如 Rush Hour 的车辆移动方向说明）
- 答案格式要求是否无歧义？
- 是否缺少关键的视觉约定说明？（如"箭头表示前进方向"）

### 输出格式 (JSON)
{{
  "puzzle_summary": {{
    "total_actions": {len(reconstructed_inputs)},
    "final_answer_correct": true/false,
    "key_failure_point": "哪个 Action 出了问题，如果有的话"
  }},
  "dimension_1_io_planning": {{
    "issues": [
      {{
        "action": "action_3",
        "problem": "描述问题",
        "suggestion": "具体修改建议",
        "priority": "high|medium|low"
      }}
    ]
  }},
  "dimension_2_role_prompt": {{
    "issues": [
      {{
        "action": "action_1",
        "problem": "描述问题",
        "current_prompt_snippet": "当前 prompt 中的问题片段",
        "suggested_fix": "具体的修改建议",
        "priority": "high|medium|low"
      }}
    ]
  }},
  "dimension_3_domain_prompt": {{
    "issues": [
      {{
        "task": "{task}",
        "problem": "描述问题",
        "suggestion": "具体修改建议",
        "priority": "high|medium|low"
      }}
    ]
  }}
}}
"""

    def _format_ground_truth(self, ground_truth: Any) -> str:
        """格式化 ground truth"""
        if isinstance(ground_truth, list):
            return str(ground_truth)
        return str(ground_truth)

    def _format_action_input(self, inp: Dict[str, Any]) -> str:
        """格式化单个 Action 的输入"""
        action_name = inp["action_name"]
        system_prompt = inp.get("system_prompt") or "无（图像生成 Action 不使用 system prompt）"
        user_prompt = inp["user_prompt"][:500] + "..." if len(inp.get("user_prompt", "")) > 500 else inp.get("user_prompt", "")

        # 描述图像
        image_desc = ""
        if inp.get("image_map"):
            image_desc = ", ".join(inp["image_map"].keys())
        elif inp.get("image_list"):
            image_desc = f"[{len(inp['image_list'])} images attached to text]"

        # 输出
        output_text = inp.get("model_output_text", "")[:200] + "..." if len(inp.get("model_output_text", "")) > 200 else inp.get("model_output_text", "")
        output_image = "有" if inp.get("model_output_image") else "无"

        return f"""
### Action {action_name}
#### 发送给模型的 System Prompt:
{system_prompt}

#### 发送给模型的 User Prompt:
{user_prompt}

#### 发送给模型的图像:
{image_desc}

#### 模型输出文本:
{output_text}

#### 模型输出图像:
{output_image}

"""

    def _parse_analysis_response(self, response: str) -> Dict[str, Any]:
        """解析分析模型的 JSON 响应"""
        # 提取 JSON
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            try:
                return json.loads(json_match.group())
            except:
                pass

        # 如果解析失败，返回默认结构
        return {
            "puzzle_summary": {
                "total_actions": 0,
                "final_answer_correct": False,
                "key_failure_point": "Failed to parse analysis"
            },
            "dimension_1_io_planning": {"issues": []},
            "dimension_2_role_prompt": {"issues": []},
            "dimension_3_domain_prompt": {"issues": []},
            "raw_response": response
        }

    def aggregate_analyses(self, puzzle_analyses: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        聚合多个 puzzle 的分析结果

        Args:
            puzzle_analyses: 每个 puzzle 的分析结果

        Returns:
            聚合分析结果
        """
        # 构建聚合 prompt
        all_analyses_text = json.dumps(puzzle_analyses, ensure_ascii=False, indent=2)

        aggregate_prompt = f"""以下是 5 个不同任务 puzzle 的分析结果（每个都包含三个维度的问题）：
{all_analyses_text}

请汇总这些分析：
1. 提取跨任务的共性问题（在多个 puzzle 中反复出现的问题）
2. 按优先级排序（high > medium > low）
3. 对每个问题，给出具体的修改建议和目标文件

输出格式 (JSON):
{{
  "cross_task_patterns": [
    {{
      "pattern": "共性问题描述",
      "affected_actions": ["action_1", "action_3"],
      "evidence": "哪些 puzzle 体现了这个问题",
      "dimension": "1|2|3",
      "fix_target": "umm_agent/prompts.py 或 tasks/prompts/xxx",
      "suggested_change": "具体修改内容",
      "priority": "high|medium|low"
    }}
  ]
}}
"""

        # 纯文本调用
        response = self.client.text_call(
            system_prompt="You are an expert in aggregating analysis results from multi-modal agent systems.",
            user_text=aggregate_prompt,
            max_tokens=4096
        )

        # 解析响应
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            try:
                return json.loads(json_match.group())
            except:
                pass

        return {
            "cross_task_patterns": [],
            "raw_response": response
        }


# ============================================================================
# CLI 入口
# ============================================================================

@click.command()
@click.argument("round_dir", type=str)
@click.option("--analysis-model", default="gemini-3.1-pro-preview", type=str, help="分析模型名称")
def analyze_round(round_dir: str, analysis_model: str):
    """
    分析一轮测试的日志

    ROUND_DIR: 包含 test_results.json 和 puzzle 日志的目录
    """
    round_path = Path(round_dir)
    if not round_path.exists():
        print(f"错误: 目录不存在: {round_path}")
        return

    print("=" * 80)
    print("UMM Agent 自动化调优 - 日志分析")
    print("=" * 80)
    print(f"Round 目录: {round_path}")
    print(f"分析模型: {analysis_model}")
    print("=" * 80)

    # 读取 test_results.json
    results_file = round_path / "test_results.json"
    if not results_file.exists():
        print(f"错误: 找不到 test_results.json")
        return

    with open(results_file, "r", encoding="utf-8") as f:
        test_results = json.load(f)

    print(f"\n找到 {len(test_results['results'])} 个 puzzle 的测试结果")

    # 初始化分析 Agent
    analysis_agent = AnalysisAgent(model_name=analysis_model)

    # 分析每个 puzzle
    puzzle_analyses = []

    for result in test_results["results"]:
        task = result["task"]
        puzzle_id = result["puzzle_id"]
        log_dir = round_path / f"{task}_{puzzle_id}"

        print(f"\n分析 {task}/{puzzle_id}...")

        # 检查日志文件（可能在两个位置）
        log_file = log_dir / "execution_log.txt"
        if not log_file.exists():
            log_file = log_dir / puzzle_id / "execution_log.txt"

        metadata_file = log_dir / "metadata.json"
        if not metadata_file.exists():
            metadata_file = log_dir / puzzle_id / "metadata.json"

        if not log_file.exists():
            print(f"  跳过: 找不到 execution_log.txt")
            continue

        # 解析日志
        context = LogParser.parse_file(log_file, metadata_file)

        # 重构 API 输入
        reconstructor = InputReconstructor(log_dir, context)
        reconstructed = reconstructor.reconstruct_all()

        if not reconstructed:
            print(f"  ✗ 重构失败: 没有重构到任何 Action")
            continue

        print(f"  重构了 {len(reconstructed)} 个 Action")

        # 分析
        try:
            analysis = analysis_agent.analyze_puzzle(
                task=task,
                puzzle_id=puzzle_id,
                reconstructed_inputs=reconstructed,
                ground_truth=result.get("ground_truth", "")
            )
            puzzle_analyses.append(analysis)
            print(f"  ✓ 分析完成")

        except Exception as e:
            print(f"  ✗ 分析失败: {e}")
            import traceback
            traceback.print_exc()

    # 聚合分析
    print(f"\n聚合分析...")
    try:
        aggregated = analysis_agent.aggregate_analyses(puzzle_analyses)
        print(f"  找到 {len(aggregated.get('cross_task_patterns', []))} 个共性模式")
    except Exception as e:
        print(f"  ✗ 聚合失败: {e}")
        aggregated = {"cross_task_patterns": [], "error": str(e)}

    # 保存结果
    report_file = round_path / "analysis_report.json"
    report_data = {
        "round": test_results.get("round", 0),
        "timestamp": datetime.now().isoformat(),
        "config": test_results.get("config", {}),
        "puzzle_analyses": puzzle_analyses,
        "aggregated_analysis": aggregated
    }

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    print(f"\n报告已保存: {report_file}")

    # 打印摘要
    patterns = aggregated.get("cross_task_patterns", [])
    if patterns:
        print("\n" + "=" * 80)
        print("主要问题模式:")
        print("=" * 80)
        for i, pattern in enumerate(patterns[:5], 1):
            print(f"\n{i}. {pattern['pattern']}")
            print(f"   维度: {pattern['dimension']}")
            print(f"   影响 Actions: {', '.join(pattern['affected_actions'])}")
            print(f"   优先级: {pattern['priority']}")
            print(f"   修改建议: {pattern['suggested_change'][:100]}...")


if __name__ == "__main__":
    analyze_round()
