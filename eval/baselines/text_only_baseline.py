"""
Baseline: Text-only Reasoning

纯文本推理，不做图像生成。
用于对比视觉模拟的价值。

重构版本：使用 interleave_reasoning.txt 和 AgentLogger
"""

import os
import json
import re
import time
from typing import Optional
from pathlib import Path

from PIL import Image

project_root = Path(__file__).parent.parent.parent
import sys
sys.path.insert(0, str(project_root))

from umm_agent.api_client import UMMClient, APIConfig
from umm_agent.prompts import SYSTEM_PROMPT
from umm_agent.utils.logger import AgentLogger


TEXT_ONLY_SYSTEM_PROMPT = """You are an expert visual reasoning agent. Analyze the provided image carefully and answer the question. Think step by step before giving your final answer."""


class TextOnlyBaseline:
    """
    Baseline: Text-only Reasoning

    单次 text_call，不做图像生成：
    - 传入 question_text + I_origin
    - 模型一次性输出答案
    - max_tokens 设大以允许长文本推理

    与其他 baseline 的差异：
    - 不生成中间图像
    - 不使用状态机循环
    - 只记录完整输出（包含 reasoning）
    """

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

    def run(
        self,
        question: str,
        image: Image.Image,
        run_name: Optional[str] = None
    ) -> str:
        """
        运行 Text-only Baseline

        Args:
            question: 任务描述 (使用 interleave_reasoning.txt)
            image: 输入图像
            run_name: 日志运行名称

        Returns:
            模型的文本回答
        """
        # 初始化日志
        if self.log_dir:
            self.logger = AgentLogger(log_dir=self.log_dir, run_name=run_name)
            self.logger.log_start(
                question_text=question,
                input_image=image,
                config={
                    "model_name": self.client.config.model_name,
                    "baseline": "text_only"
                }
            )

        # 单次 API 调用
        response = self.client.text_call(
            system_prompt=TEXT_ONLY_SYSTEM_PROMPT,
            user_text=question,
            images=[image],
            max_tokens=8192,
        )

        # 记录完整输出（使用 AgentLogger）
        if self.logger:
            self.logger.log_action(
                action_name="text_only_call",
                api_method="text_call",
                system_prompt=TEXT_ONLY_SYSTEM_PROMPT,
                user_prompt=question,
                image_map={"I_origin": image},
                output_text=response
            )

        # 提取答案
        answer = self._extract_answer(response)

        if self.logger:
            self.logger.log_final_answer(answer, success=True)

        return answer

    def _extract_answer(self, response: str) -> str:
        """提取最终答案"""
        # 尝试提取 <answer> 标签
        answer_match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
        if answer_match:
            return answer_match.group(1).strip()

        # 尝试提取 JSON {"answer": "..."}
        json_match = re.search(r'\{[^}]*"answer"\s*:\s*"([^"]+)"[^}]*\}', response)
        if json_match:
            return json_match.group(1)

        # 返回完整响应
        return response.strip()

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
            "baseline": "text_only",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            **kwargs,
        }
        with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)