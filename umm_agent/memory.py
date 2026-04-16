"""
UMM Agent Working Memory - 工作记忆数据结构
包含 RVH (Reasoning and Visualizing History) 和 Failed_Attempts_Log
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path
import json

from PIL import Image


@dataclass
class RVHEntry:
    """
    推理与可视化历史条目 (RVH Entry)

    每个 entry 记录一次成功的视觉模拟步骤
    """
    reasoning_step: str                      # Action 0 的文本推理
    visualize_instruction: str               # Action 1 提纯后的指令
    visualize_result: Optional[Image.Image]  # Action 2 生成的图像
    step_index: int                          # 步骤序号
    visualize_review: Optional[Dict[str, Any]] = None  # Action 3 的反思 JSON（可选，4-step baseline 可能没有）

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式（用于序列化）"""
        return {
            "step_index": self.step_index,
            "reasoning_step": self.reasoning_step,
            "visualize_instruction": self.visualize_instruction,
            "visualize_review": self.visualize_review if self.visualize_review is not None else {},
            # visualize_result 需要单独处理图像
        }


@dataclass
class FailedAttempt:
    """
    失败尝试记录 (Failed Attempt)

    记录 Action 3 拒绝的图像及诊断 Review
    用于错题本机制，实现 in-context self-correction
    """
    rejected_image: Image.Image              # 被拒绝的图像
    review_json: Dict[str, Any]              # 诊断 Review
    attempt_number: int                      # 尝试序号

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "attempt_number": self.attempt_number,
            "review_json": self.review_json,
        }


@dataclass
class WorkingMemory:
    """
    工作记忆 (Working Memory)

    Agent 在推理过程中维护的核心数据结构
    """
    system_prompt: str                              # 系统提示词
    i_origin: Optional[Image.Image]                 # 初始输入图像
    question_text: str                              # 任务指令/问题
    rvh: List[RVHEntry] = field(default_factory=list)           # 成功的历史推理
    failed_attempts_log: List[FailedAttempt] = field(default_factory=list)  # 当前步骤的错题本

    # 配置参数
    max_text_reasoning_steps: int = 2               # 最大连续文本推理步数（强制视觉锚定）
    max_visualize_retries: int = 3                  # Action 2 最大重试次数

    def add_to_rvh(
        self,
        reasoning_step: str,
        visualize_instruction: str,
        visualize_result: Image.Image,
        visualize_review: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        将成功的步骤添加到 RVH

        Args:
            reasoning_step: Action 0 的推理
            visualize_instruction: Action 1 的指令
            visualize_result: Action 2 的图像
            visualize_review: Action 3 的 Review（可选，4-step baseline 可能没有）
        """
        entry = RVHEntry(
            reasoning_step=reasoning_step,
            visualize_instruction=visualize_instruction,
            visualize_result=visualize_result,
            step_index=len(self.rvh),
            visualize_review=visualize_review
        )
        self.rvh.append(entry)

        # 清空错题本
        self.failed_attempts_log.clear()

    def add_failed_attempt(
        self,
        rejected_image: Image.Image,
        review_json: Dict[str, Any]
    ) -> None:
        """
        将失败的尝试添加到错题本

        Args:
            rejected_image: 被拒绝的图像
            review_json: 诊断 Review
        """
        attempt = FailedAttempt(
            rejected_image=rejected_image,
            review_json=review_json,
            attempt_number=len(self.failed_attempts_log) + 1
        )
        self.failed_attempts_log.append(attempt)

    def clear_failed_attempts(self) -> None:
        """清空错题本（当 Action 3 ACCEPT 或新 Action 0 开始时）"""
        self.failed_attempts_log.clear()

    def get_reference_image(self, reference_index: str) -> Optional[Image.Image]:
        """
        根据 Reference_Index 获取参考图像

        Args:
            reference_index: 如 "I_origin" 或 "I_step_2"

        Returns:
            对应的图像，如果不存在返回 None
        """
        if reference_index == "I_origin":
            return self.i_origin

        # 解析 "I_step_N" 格式
        if reference_index.startswith("I_step_"):
            try:
                step_num = int(reference_index.split("_")[-1])
                if step_num <= len(self.rvh):
                    return self.rvh[step_num - 1].visualize_result
            except (ValueError, IndexError):
                pass

        return None

    def format_rvh_for_prompt(self) -> str:
        """
        将 RVH 格式化为 Prompt 中可用的文本

        使用 <image_ref id="I_step_N"/> 占位符标记图像位置，
        实现图文交错的上下文结构。

        Returns:
            格式化的历史记录文本
        """
        if not self.rvh:
            return "No previous reasoning history."

        formatted = []
        for entry in self.rvh:
            # 构建基础部分
            base_section = f"""--- Step {entry.step_index + 1} ---
Reasoning: {entry.reasoning_step}
Visualize Instruction: {entry.visualize_instruction}

<image_ref id="I_step_{entry.step_index + 1}"/>"""

            # 只有 visualize_review 非 None 时才添加 review 部分
            if entry.visualize_review is not None:
                base_section += f"\n\nVisualize Review: {json.dumps(entry.visualize_review, ensure_ascii=False)}"

            formatted.append(base_section)

        return "\n".join(formatted)

    def get_all_images(self) -> List[Image.Image]:
        """
        获取所有历史图像（用于日志记录）

        Returns:
            所有图像列表，包括原始图像和 RVH 中的图像
        """
        images = []
        if self.i_origin:
            images.append(self.i_origin)
        for entry in self.rvh:
            if entry.visualize_result:
                images.append(entry.visualize_result)
        return images

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式（用于日志）"""
        return {
            "system_prompt": self.system_prompt,
            "question_text": self.question_text,
            "max_text_reasoning_steps": self.max_text_reasoning_steps,
            "max_visualize_retries": self.max_visualize_retries,
            "rvh_entries": [e.to_dict() for e in self.rvh],
            "failed_attempts": [f.to_dict() for f in self.failed_attempts_log],
        }

    @classmethod
    def create(
        cls,
        system_prompt: str,
        question_text: str,
        origin_image: Optional[Image.Image] = None,
        max_text_reasoning_steps: int = 2,
        max_visualize_retries: int = 3
    ) -> "WorkingMemory":
        """
        创建新的工作记忆实例

        Args:
            system_prompt: 系统提示词
            question_text: 任务问题
            origin_image: 初始输入图像
            max_text_reasoning_steps: 最大文本推理步数
            max_visualize_retries: 最大可视化重试次数

        Returns:
            WorkingMemory 实例
        """
        return cls(
            system_prompt=system_prompt,
            i_origin=origin_image,
            question_text=question_text,
            max_text_reasoning_steps=max_text_reasoning_steps,
            max_visualize_retries=max_visualize_retries
        )