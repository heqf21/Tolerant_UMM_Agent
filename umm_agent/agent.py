"""
UMM Agent Controller - 5-Action 状态机核心控制逻辑
"""

import os
from typing import Optional, Tuple
from pathlib import Path

from PIL import Image

from .memory import WorkingMemory
from .api_client import UMMClient, APIConfig
from .actions import (
    action_0_plan,
    action_1_purify,
    action_2_visualize,
    action_3_review,
    action_4_answer,
    Action0Result,
    Action1Result,
    Action3Result
)
from .prompts import SYSTEM_PROMPT
from .utils.logger import AgentLogger
from .utils.image_utils import load_image


class AgentController:
    """
    UMM Agent 控制器

    实现 5-Action 状态机：
    - Action 0: 文本推理与规划
    - Action 1: 提纯视觉化指令
    - Action 2: 执行图像生成
    - Action 3: 宽容反思
    - Action 4: 输出最终答案

    核心特性：
    1. 强制视觉锚定：最多 2 步文本推理后必须生成图像
    2. 错题本机制：失败时携带错误信息重试
    3. 宽容反思：接受带良性噪声的图像
    """

    # 配置常量
    MAX_VISUALIZE_RETRIES = 3  # Action 2 最大重试次数
    MAX_TEXT_STEPS = 2  # 最大连续文本推理步数

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.chatanywhere.tech/v1",
        model_name: str = "gemini-2.5-flash-image-preview",
        log_dir: str = "logs",
        enable_logging: bool = True
    ):
        """
        初始化 Agent Controller

        Args:
            api_key: API 密钥，如果不提供则从环境变量读取
            base_url: API 基础 URL
            model_name: 模型名称
            log_dir: 日志目录
            enable_logging: 是否启用日志
        """
        # 初始化 API 客户端
        if api_key is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY 环境变量未设置")

        config = APIConfig(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name
        )
        self.client = UMMClient(config)

        # 日志配置
        self.log_dir = log_dir
        self.enable_logging = enable_logging
        self.logger: Optional[AgentLogger] = None

        # 运行时状态
        self.memory: Optional[WorkingMemory] = None

    def run(
        self,
        question: str,
        image_path: Optional[str] = None,
        image: Optional[Image.Image] = None,
        log_dir: Optional[str] = None,
        run_name: Optional[str] = None
    ) -> str:
        """
        运行 Agent 解决问题

        Args:
            question: 任务问题/指令
            image_path: 输入图像路径
            image: 输入图像 (PIL Image)，与 image_path 二选一
            log_dir: 覆盖日志目录（优先于 __init__ 中的 log_dir）
            run_name: 日志运行名称，默认自动生成时间戳

        Returns:
            最终答案
        """
        # 初始化日志
        effective_log_dir = log_dir or self.log_dir
        if self.enable_logging:
            self.logger = AgentLogger(log_dir=effective_log_dir, run_name=run_name)
        else:
            self.logger = None

        # 加载输入图像
        origin_image = None
        if image is not None:
            origin_image = image
        elif image_path is not None:
            origin_image = load_image(image_path)

        # 初始化工作记忆
        self.memory = WorkingMemory.create(
            system_prompt=SYSTEM_PROMPT,
            question_text=question,
            origin_image=origin_image,
            max_text_reasoning_steps=self.MAX_TEXT_STEPS,
            max_visualize_retries=self.MAX_VISUALIZE_RETRIES
        )

        # 记录开始
        if self.logger:
            self.logger.log_start(
                question_text=question,
                input_image=origin_image,
                config={
                    "model_name": self.client.config.model_name,
                    "base_url": self.client.config.base_url,
                    "max_visualize_retries": self.MAX_VISUALIZE_RETRIES
                }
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
        执行状态机循环

        改进后的流转：
        - Action 0 → Action 1 (始终执行)
        - Action 1 → Action 2 → Action 3
        - Action 3 ACCEPT → RVH → Action 0
        - Action 3 REJECT → Action 1 (诊断并可能修改 instruction)

        Returns:
            最终答案
        """
        while True:
            # ========== Action 0: 规划 ==========
            action_0_result = action_0_plan(
                self.memory,
                self.client,
                logger=self.logger  # 传入 logger 以记录完整的 API 输入
            )

            # 判断下一步行动
            if action_0_result.action_type == "answer":
                # 转到 Action 4
                return self._execute_action_4()

            # ========== Action 1: 审查与提纯 (始终执行) ==========
            action_1_result = action_1_purify(
                memory=self.memory,
                action_0_result=action_0_result,
                client=self.client,
                rejected_image_review=None,  # 首次调用
                logger=self.logger  # 传入 logger 以记录完整的 API 输入
            )

            reference_index = action_1_result.reference_index
            instruction = action_1_result.instruction

            # 获取参考图像
            reference_image = self.memory.get_reference_image(reference_index)
            if reference_image is None:
                reference_image = self.memory.i_origin

            # ========== Action 2 & 3 循环 ==========
            retry_count = 0
            generated_image = None  # 初始化，避免未定义错误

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
                    # 图像生成失败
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
                    # 成功！重命名图片为 step_N.png，加入 RVH，清空错题本，回到 Action 0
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
                    # REJECT: 重命名图片为 failed_N_retry.png，回到 Action 1 做诊断
                    retry_count += 1

                    if self.logger:
                        self.logger.reject_latest_image()

                    # 将失败的图像加入错题本
                    self.memory.add_failed_attempt(generated_image, review_result.raw_json)

                    # 调用 Action 1 进行诊断和可能的指令修改
                    action_1_result = action_1_purify(
                        memory=self.memory,
                        action_0_result=action_0_result,
                        client=self.client,
                        rejected_image_review=review_result.raw_json,  # 传递 REJECT 信息
                        logger=self.logger,  # 传入 logger 以记录完整的 API 输入
                        rejected_image=generated_image,  # 传入失败图片
                        reference_image=reference_image  # 传入参考图片
                    )

                    # 更新 instruction（Action 1 可能修改了它）
                    instruction = action_1_result.instruction
                    reference_index = action_1_result.reference_index

                    # 更新参考图像（如果 Reference_Index 改变了）
                    new_reference = self.memory.get_reference_image(reference_index)
                    if new_reference is not None:
                        reference_image = new_reference

            # 检查是否超过最大重试次数
            if retry_count >= self.MAX_VISUALIZE_RETRIES:
                # 强制接受最后一个结果或报错
                if self.logger:
                    self.logger.log_error("Max retries exceeded, forcing acceptance")

                # 如果没有任何成功生成的图像，返回错误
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

    def _execute_action_4(self) -> str:
        """
        执行 Action 4: 输出最终答案

        Returns:
            最终答案
        """
        answer = action_4_answer(
            self.memory,
            self.client,
            logger=self.logger  # 传入 logger 以记录完整的 API 输入
        )

        return answer


def create_agent(
    api_key: Optional[str] = None,
    base_url: str = "https://api.chatanywhere.tech/v1",
    model_name: str = "gemini-2.5-flash-image-preview",
    log_dir: str = "logs",
    enable_logging: bool = True
) -> AgentController:
    """
    创建 Agent 的便捷函数

    Args:
        api_key: API 密钥
        base_url: API 基础 URL
        model_name: 模型名称
        log_dir: 日志目录
        enable_logging: 是否启用日志

    Returns:
        AgentController 实例
    """
    return AgentController(
        api_key=api_key,
        base_url=base_url,
        model_name=model_name,
        log_dir=log_dir,
        enable_logging=enable_logging
    )