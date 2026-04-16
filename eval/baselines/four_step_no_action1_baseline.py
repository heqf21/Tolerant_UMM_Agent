"""
Baseline: 4-Step State Machine (Missing Action 1)

缺少 Action 1 (指令提纯) 的 4-step 状态机。
流程：Action 0 → Action 2 → Action 3 → loop → Action 4

用于对比 Action 1 (指令提纯) 的价值。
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
from umm_agent.prompts import SYSTEM_PROMPT, build_action_0_prompt, build_action_3_prompt, build_action_4_prompt
from umm_agent.memory import WorkingMemory
from umm_agent.actions import (
    action_0_plan,
    action_2_visualize,
    action_3_review,
    action_4_answer,
    parse_action_0_output,
    parse_action_3_output,
    parse_action_4_output,
    Action0Result,
    Action3Result
)
from umm_agent.utils.logger import AgentLogger


class FourStepNoAction1Baseline:
    """
    4-Step 状态机（缺少 Action 1）

    流程：
    - Action 0: 规划（使用 Action 0 的 instruction 直接作为 Action 2 的输入）
    - Action 2: 图像生成（跳过 Action 1 提纯）
    - Action 3: 宽容审查
    - Action 4: 最终输出

    用于对比 Action 1 (指令提纯) 的价值。
    """

    MAX_VISUALIZE_RETRIES = 3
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
        运行 4-Step 状态机（缺少 Action 1）

        Args:
            question: 任务描述
            image: 输入图像
            run_name: 日志运行名称

        Returns:
            最终答案
        """
        # 初始化日志
        if self.log_dir:
            self.logger = AgentLogger(log_dir=self.log_dir, run_name=run_name)
            self.logger.log_start(
                question_text=question,
                input_image=image,
                config={
                    "model_name": self.client.config.model_name,
                    "baseline": "four_step_no_action1",
                    "max_visualize_retries": self.MAX_VISUALIZE_RETRIES
                }
            )

        # 初始化工作记忆
        self.memory = WorkingMemory.create(
            system_prompt=SYSTEM_PROMPT,
            question_text=question,
            origin_image=image,
            max_visualize_retries=self.MAX_VISUALIZE_RETRIES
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
        执行 4-step 状态机循环

        流程：Action 0 → Action 2 → Action 3 → loop → Action 4
        （跳过 Action 1，直接使用 Action 0 的 instruction）
        """
        step_count = 0

        while step_count < self.MAX_STEPS:
            step_count += 1

            # ========== Action 0: 规划 ==========
            action_0_result = action_0_plan(
                self.memory,
                self.client,
                logger=self.logger
            )

            # 判断下一步行动
            if action_0_result.action_type == "answer":
                return self._execute_action_4()

            # ========== 直接使用 Action 0 的 instruction（跳过 Action 1）==========
            reference_index = action_0_result.reference_index or "I_origin"
            instruction = action_0_result.instruction or ""

            # 获取参考图像
            reference_image = self.memory.get_reference_image(reference_index)
            if reference_image is None:
                reference_image = self.memory.i_origin

            # ========== Action 2 & 3 循环 ==========
            retry_count = 0
            generated_image = None

            while retry_count < self.MAX_VISUALIZE_RETRIES:
                # Action 2: 执行图像生成
                try:
                    generated_image = action_2_visualize(
                        self.memory,
                        instruction,
                        reference_image,
                        self.client,
                        logger=self.logger,
                        attempt_number=retry_count + 1,
                        reference_index=reference_index
                    )

                except Exception as e:
                    if self.logger:
                        self.logger.log_error(f"Action 2 failed: {str(e)}", "action_2")
                    retry_count += 1
                    continue

                # Action 3: 宽容反思
                review_result = action_3_review(
                    self.memory,
                    generated_image,
                    instruction,
                    reference_image,
                    self.client,
                    logger=self.logger,
                    attempt_number=retry_count + 1,
                    reference_index=reference_index
                )

                # 判断是否接受
                if review_result.decision == "ACCEPT":
                    if self.logger:
                        self.logger.accept_latest_image()

                    self.memory.add_to_rvh(
                        reasoning_step=action_0_result.reasoning_text,
                        visualize_instruction=instruction,
                        visualize_result=generated_image,
                        visualize_review=review_result.raw_json
                    )
                    break

                else:
                    # REJECT: 加入错题本，重新生成
                    retry_count += 1

                    if self.logger:
                        self.logger.reject_latest_image()

                    self.memory.add_failed_attempt(generated_image, review_result.raw_json)

            # 检查是否超过最大重试次数
            if retry_count >= self.MAX_VISUALIZE_RETRIES:
                if self.logger:
                    self.logger.log_error("Max retries exceeded, forcing acceptance")

                if generated_image is None:
                    error_msg = "Failed to generate any image after max retries"
                    if self.logger:
                        self.logger.log_error(error_msg)
                    return error_msg

                # 强制加入 RVH
                self.memory.add_to_rvh(
                    reasoning_step=action_0_result.reasoning_text,
                    visualize_instruction=instruction,
                    visualize_result=generated_image,
                    visualize_review={"decision": "FORCED_ACCEPT", "reason": "Max retries exceeded"}
                )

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

        # 找到实际的 run_dir
        if self.logger:
            run_dir = self.logger.run_dir
        else:
            run_dir = log_path

        metadata = {
            "puzzle_id": puzzle_id,
            "task_type": task_type,
            "level": level,
            "baseline": "four_step_no_action1",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            **kwargs,
        }
        with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)