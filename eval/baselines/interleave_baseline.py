"""
Baseline: Interleave Reasoning (Action 0 + Action 2 + Action 4)

简化版 Agent：只有 规划→生图→规划 循环，无提纯和审查。
用于对比 Action 1 (提纯) 和 Action 3 (宽容审查) 的价值。

重构版本：使用 umm_agent 共享模块
"""

import os
import json
import re
import time
from typing import Optional, Dict, Any
from pathlib import Path

from PIL import Image

# 添加项目根目录
project_root = Path(__file__).parent.parent.parent
import sys
sys.path.insert(0, str(project_root))

from umm_agent.api_client import UMMClient, APIConfig
from umm_agent.prompts import SYSTEM_PROMPT, build_action_0_prompt, build_action_2_payload, build_action_4_prompt
from umm_agent.memory import WorkingMemory
from umm_agent.actions import (
    action_0_plan,
    action_2_visualize,
    action_4_answer,
    parse_action_0_output,
    parse_action_4_output,
    Action0Result
)
from umm_agent.utils.logger import AgentLogger


class InterleaveBaseline:
    """
    Baseline: Interleave Reasoning

    简化版 Agent - 只有 规划→生图 循环：
    - Action 0: 文本规划 + 决策（使用共享 prompt）
    - Action 2: 图像生成（无提纯、无审查，直接使用 Action 0 的 instruction）
    - Action 4: 最终输出

    与 5-Action 的差异：
    - 跳过 Action 1（指令提纯）
    - 跳过 Action 3（宽容审查）
    - RVH 不包含 visualize_review
    """

    MAX_STEPS = 10

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.chatanywhere.tech/v1",
        model_name: str = "gemini-3.1-flash-image-preview",
        log_dir: Optional[str] = None,
    ):
        if api_key is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY 环境变量未设置")

        config = APIConfig(api_key=api_key, base_url=base_url, model_name=model_name)
        self.client = UMMClient(config)
        self.log_dir = log_dir
        self.logger: Optional[AgentLogger] = None
        self.memory: Optional[WorkingMemory] = None

    def run(
        self,
        question: str,
        image: Image.Image,
        run_name: Optional[str] = None
    ) -> str:
        """
        运行 Interleave Baseline

        Args:
            question: 任务描述
            image: 输入图像
            run_name: 日志运行名称

        Returns:
            ���终答案
        """
        # 初始化日志（使用共享 AgentLogger）
        if self.log_dir:
            self.logger = AgentLogger(log_dir=self.log_dir, run_name=run_name)
            self.logger.log_start(
                question_text=question,
                input_image=image,
                config={
                    "model_name": self.client.config.model_name,
                    "baseline": "interleave"
                }
            )

        # 初始化工作记忆（使用共享 WorkingMemory）
        self.memory = WorkingMemory.create(
            system_prompt=SYSTEM_PROMPT,
            question_text=question,
            origin_image=image,
            max_visualize_retries=1  # 没有 Action 3，只需一次生成
        )

        try:
            answer = self._run_state_machine()
            if self.logger:
                self.logger.log_final_answer(answer, success=True)
            return answer

        except Exception as e:
            error_msg = f"Agent 运行出错: {str(e)}"
            if self.logger:
                self.logger.log_error(error_msg)
                self.logger.log_final_answer(error_msg, success=False)
            return error_msg

    def _run_state_machine(self) -> str:
        """
        执行 Interleave 状态机循环

        流程：Action 0 → Action 2 → Action 4
        （跳过 Action 1 和 Action 3）
        """
        step_count = 0

        while step_count < self.MAX_STEPS:
            step_count += 1

            # ========== Action 0: 规划（使用共享函数）==========
            action_0_result = action_0_plan(
                self.memory,
                self.client,
                logger=self.logger
            )

            # 判断下一步行动
            if action_0_result.action_type == "answer":
                return self._execute_action_4()

            # ========== Action 2: 图像生成（跳过 Action 1 提纯）==========
            # 直接使用 Action 0 的 instruction
            reference_index = action_0_result.reference_index or "I_origin"
            instruction = action_0_result.instruction or ""

            # 获取参考图像
            reference_image = self.memory.get_reference_image(reference_index)
            if reference_image is None:
                reference_image = self.memory.i_origin

            try:
                generated_image = action_2_visualize(
                    self.memory,
                    instruction,
                    reference_image,
                    self.client,
                    logger=self.logger,
                    attempt_number=1,
                    reference_index=reference_index
                )

                # 没有 Action 3 审查，需要手动调用 accept_latest_image 来正确处理图片命名
                if self.logger:
                    self.logger.accept_latest_image()

                # 添加到 RVH 时不传入 visualize_review
                self.memory.add_to_rvh(
                    reasoning_step=action_0_result.reasoning_text,
                    visualize_instruction=instruction,
                    visualize_result=generated_image,
                    visualize_review=None  # Interleave 没有 Action 3
                )

            except Exception as e:
                if self.logger:
                    self.logger.log_error(f"Action 2 failed: {str(e)}", "action_2")
                continue

        # 超过最大步数
        return self._execute_action_4()

    def _execute_action_4(self) -> str:
        """执行 Action 4: 输出最终答案"""
        answer = action_4_answer(
            self.memory,
            self.client,
            logger=self.logger
        )
        return answer

    def save_metadata(self, puzzle_id: str, task_type: str, level: int, **kwargs) -> None:
        """保存元数据"""
        if not self.log_dir:
            return
        log_path = Path(self.log_dir)
        log_path.mkdir(parents=True, exist_ok=True)

        if self.logger:
            run_dir = self.logger.run_dir
        else:
            run_dir = log_path

        metadata = {
            "puzzle_id": puzzle_id,
            "task_type": task_type,
            "level": level,
            "baseline": "interleave",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            **kwargs,
        }
        with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)