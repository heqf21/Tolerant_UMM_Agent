"""
UMM API Client - OpenAI 兼容接口封装
支持文本推理和图像生成，用于 gemini-2.5-flash-image-preview 模型
"""

import os
import base64
import json
import re
import time
from typing import Optional, List, Dict, Any, Tuple, Union
from dataclasses import dataclass
from pathlib import Path

# 清除代理设置以避免 SSL 问题（必须在导入 openai 之前）
# 针对 chatanywhere.tech API
os.environ["NO_PROXY"] = "api.chatanywhere.tech,127.0.0.1,localhost"
os.environ["no_proxy"] = "api.chatanywhere.tech,127.0.0.1,localhost"
os.environ["ALL_PROXY"] = ""

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image
import io

from .utils.image_utils import encode_image_to_base64, decode_base64_to_image

# 加载 .env 文件（自动查找项目根目录）
load_dotenv(Path(__file__).parent.parent / ".env")


@dataclass
class APIConfig:
    """API 配置"""
    api_key: str
    base_url: str = "https://api.chatanywhere.tech/v1"
    model_name: str = "gemini-2.5-flash-image-preview"
    max_retries: int = 3
    timeout: int = 180  # 图像生成需要较长超时时间
    temperature: float = 0.7


class UMMClient:
    """
    UMM API Client - 封装 OpenAI 兼容接口

    支持两种调用模式:
    1. text_call: 文本推理，支持多模态输入（图像+文本）
    2. image_generate: 图像生成/编辑，返回 PIL Image
    """

    def __init__(self, config: Optional[APIConfig] = None):
        """
        初始化 Client

        Args:
            config: API配置，如果不提供则从环境变量读取
        """
        if config is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY 环境变量未设置")
            config = APIConfig(api_key=api_key)

        self.config = config
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            max_retries=config.max_retries,
            timeout=config.timeout
        )

    def _build_text_content(
        self,
        text: str,
        images: Optional[List[Union[str, Path, Image.Image]]] = None
    ) -> List[Dict[str, Any]]:
        """
        构建多模态消息内容（文本在前，图像集中在末尾）

        Args:
            text: 文本内容
            images: 图像列表，可以是路径或 PIL Image

        Returns:
            OpenAI API 格式的 content 列表
        """
        content = [{"type": "text", "text": text}]

        if images:
            for img in images:
                base64_data = encode_image_to_base64(img)
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{base64_data}"
                    }
                })

        return content

    def _build_interleaved_content(
        self,
        text: str,
        image_map: Dict[str, Image.Image]
    ) -> List[Dict[str, Any]]:
        """
        构建图文交错的消息内容

        在文本中使用 <image_ref id="..."/> 占位符标记图像位置，
        然后解析这些占位符，将文本拆分成多个片段，在正确位置插入图像。

        Args:
            text: 包含图像占位符的文本
            image_map: 图像 ID 到 PIL Image 的映射 (如 {"I_origin": img, "I_step_1": img})

        Returns:
            OpenAI API 格式的 content 列表（图文交错）
        """
        # 占位符格式: <image_ref id="I_origin"/>
        pattern = r'<image_ref\s+id="([^"]+)"\s*/>'

        content = []
        last_end = 0

        for match in re.finditer(pattern, text):
            # 添加占位符前的文本
            if match.start() > last_end:
                text_segment = text[last_end:match.start()].strip()
                if text_segment:
                    content.append({"type": "text", "text": text_segment})

            # 获取图像 ID
            image_id = match.group(1)

            # 添加图像（如果存在于 image_map 中）
            if image_id in image_map:
                img = image_map[image_id]
                base64_data = encode_image_to_base64(img)
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{base64_data}"
                    }
                })

            last_end = match.end()

        # 添加剩余文本
        if last_end < len(text):
            remaining = text[last_end:].strip()
            if remaining:
                content.append({"type": "text", "text": remaining})

        return content

    def text_call(
        self,
        system_prompt: str,
        user_text: str,
        images: Optional[List[Union[str, Path, Image.Image]]] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 4096
    ) -> str:
        """
        调用文本推理 API

        Args:
            system_prompt: 系统提示词
            user_text: 用户文本
            images: 输入图像列表
            temperature: 温度参数
            max_tokens: 最大 token 数

        Returns:
            模型返回的文本
        """
        temp = temperature if temperature is not None else self.config.temperature

        user_content = self._build_text_content(user_text, images)

        try:
            response = self.client.chat.completions.create(
                model=self.config.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                temperature=temp,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"文本推理 API 调用失败: {e}")

    def text_call_interleaved(
        self,
        system_prompt: str,
        user_text: str,
        image_map: Dict[str, Image.Image],
        temperature: Optional[float] = None,
        max_tokens: int = 4096
    ) -> str:
        """
        调用文本推理 API（图文交错模式）

        图像会根据文本中的 <image_ref id="..."/> 占位符位置插入，
        而非集中在末尾。

        Args:
            system_prompt: 系统提示词
            user_text: 包含图像占位符的用户文本
            image_map: 图像 ID 到 PIL Image 的映射
            temperature: 温度参数
            max_tokens: 最大 token 数

        Returns:
            模型返回的文本
        """
        temp = temperature if temperature is not None else self.config.temperature

        # 使用图文交错构建
        user_content = self._build_interleaved_content(user_text, image_map)

        try:
            response = self.client.chat.completions.create(
                model=self.config.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                temperature=temp,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"文本推理 API 调用失败: {e}")

    def image_generate(
        self,
        instruction: str,
        reference_image: Optional[Union[str, Path, Image.Image]] = None,
        question_text: str = "",
        failed_attempts: Optional[List[Tuple[Image.Image, Dict]]] = None,
        temperature: Optional[float] = None
    ) -> Image.Image:
        """
        调用图像生成 API

        Args:
            instruction: 图像生成/编辑指令
            reference_image: 参考图像（用于编辑模式）
            question_text: 全局任务描述（提供上下文）
            failed_attempts: 之前失败的尝试列表（错题本）
            temperature: 温度参数

        Returns:
            生成的 PIL Image
        """
        temp = temperature if temperature is not None else self.config.temperature

        # 构建图文交错的生成指令（使用 <image_ref> 占位符）
        prompt_text = self._build_interleaved_image_prompt(instruction, question_text, failed_attempts)

        # 构建 image_map（图片与文本中的占位符对应）
        image_map = {}
        if reference_image:
            image_map["I_reference"] = reference_image
        if failed_attempts:
            for i, (img, _) in enumerate(failed_attempts, 1):
                image_map[f"I_rejected_{i}"] = img

        # 使用图文交错模式：图片插入到文本中对应位置
        content = self._build_interleaved_content(prompt_text, image_map)

        try:
            response = self.client.chat.completions.create(
                model=self.config.model_name,
                messages=[
                    {"role": "user", "content": content}
                ],
                temperature=temp,
                # 对于图像生成模型，可能需要特殊的响应格式设置
            )

            # 解析响应，提取图像
            response_content = response.choices[0].message.content

            # 检查是否包含图像数据（取决于模型的响应格式）
            # Gemini 图像生成模型通常会在响应中包含图像 URL 或 base64 数据
            generated_image = self._extract_image_from_response(response_content)

            return generated_image

        except Exception as e:
            raise RuntimeError(f"图像生成 API 调用失败: {e}")

    def _build_image_prompt(
        self,
        instruction: str,
        question_text: str = "",
        failed_attempts: Optional[List[Tuple[Image.Image, Dict]]] = None
    ) -> str:
        """
        构建图像生成的完整提示词

        Args:
            instruction: 原始指令
            question_text: 全局任务描述（提供上下文）
            failed_attempts: 错题本

        Returns:
            完整的提示词
        """
        prompt = "Action: Image Edit / Generation\n"

        if question_text:
            prompt += f"""
### Task Context:
{question_text}

"""

        prompt += f"""### Target Instruction:
{instruction}
"""

        if failed_attempts and len(failed_attempts) > 0:
            prompt += """
==================================================
### PREVIOUS FAILED ATTEMPTS (LEARN FROM MISTAKES):
We previously attempted this instruction, but the generated images contained fatal errors.
Please review the rejected images and their diagnostic reviews below to understand what went wrong:

"""
            for i, (img, review) in enumerate(failed_attempts, 1):
                prompt += f"""--- Failed Attempt {i} ---
Diagnostic Review: {json.dumps(review, ensure_ascii=False)}
--------------------------

"""

            prompt += """
### Correction Directive:
Generate a NEW image that successfully executes the Target Instruction.
You MUST strictly AVOID repeating the fatal errors and hallucinations mentioned in the Diagnostic Reviews above.
==================================================
"""

        return prompt

    @staticmethod
    def _strip_output_format(text: str) -> str:
        """移除 question_text 中的 Output Format 段落，避免误导图像生成模型"""
        cleaned = re.sub(r'\n## Output Format\b.*', '', text, flags=re.DOTALL)
        return cleaned.strip()

    def _build_interleaved_image_prompt(
        self,
        instruction: str,
        question_text: str = "",
        failed_attempts: Optional[List[Tuple[Image.Image, Dict]]] = None
    ) -> str:
        """
        构建图文交错的图像生成指令

        在指令文本中使用 <image_ref id="..."/> 占位符标记图像位置。
        开头和结尾都有强制图像生成的明确指令。

        Args:
            instruction: 生成指令
            question_text: 任务上下文（会自动移除 Output Format 段落）
            failed_attempts: 失败尝试列表

        Returns:
            包含 <image_ref> 占位符的完整指令
        """
        # 强制图像生成前缀
        prompt = (
            "You are an IMAGE GENERATION module. "
            "Your ONLY task is to GENERATE AN IMAGE that shows the requested visual change.\n"
            "DO NOT output text, JSON, or explanations. You MUST output an image.\n\n"
            "Action: Image Edit / Generation\n"
        )

        # Task Context（去掉 Output Format 部分避免误导模型输出文本）
        if question_text:
            clean_context = self._strip_output_format(question_text)
            prompt += f"""
### Task Context:
{clean_context}

"""

        prompt += f"""
### Target Instruction:
{instruction}

<image_ref id="I_reference"/>
"""

        if failed_attempts and len(failed_attempts) > 0:
            prompt += """
==================================================
### PREVIOUS FAILED ATTEMPTS (LEARN FROM MISTAKES):
"""
            for i, (img, review) in enumerate(failed_attempts, 1):
                prompt += f"""
--- Failed Attempt {i} ---
<image_ref id="I_rejected_{i}"/>
Diagnostic Review: {json.dumps(review, ensure_ascii=False)}
--------------------------
"""

            prompt += """
### Correction Directive:
Generate a NEW image that successfully executes the Target Instruction.
You MUST strictly AVOID repeating the fatal errors and hallucinations mentioned above.
==================================================
"""

        # 末尾强制提醒
        prompt += """
### CRITICAL REMINDER
Generate an IMAGE showing the result of applying the Target Instruction to the reference image.
DO NOT respond with text. DO NOT respond with JSON. OUTPUT AN IMAGE ONLY.
"""

        return prompt

    def _extract_image_from_response(self, response: str) -> Image.Image:
        """
        从响应中提取生成的图像

        Gemini 图像生成模型返回格式: ![image](data:image/png;base64,xxx)

        Args:
            response: API 响应内容

        Returns:
            PIL Image
        """
        # 匹配 markdown 格式的 base64 图像
        # 注意：这个正则匹配 data:image/format;base64,data 格式
        pattern = r'data:image/[a-zA-Z]+;base64,([A-Za-z0-9+/=]+)'
        match = re.search(pattern, response)

        if match:
            base64_data = match.group(1)
            return decode_base64_to_image(base64_data)

        # 如果无法提取图像，抛出异常
        raise ValueError(f"无法从响应中提取图像。响应内容: {response[:200]}...")


def create_client(
    api_key: Optional[str] = None,
    base_url: str = "https://api.chatanywhere.tech/v1",
    model_name: str = "gemini-2.5-flash-image-preview"
) -> UMMClient:
    """
    创建 UMM Client 的便捷函数

    Args:
        api_key: API密钥，如果不提供则从环境变量读取
        base_url: API基础URL
        model_name: 模型名称

    Returns:
        UMMClient 实例
    """
    if api_key is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY 环境变量未设置")

    config = APIConfig(
        api_key=api_key,
        base_url=base_url,
        model_name=model_name
    )

    return UMMClient(config)