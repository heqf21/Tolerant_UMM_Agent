"""
ProblemFinderAgent - 找出问题点，分析根因

使用 EVAL_MODEL 分析日志，找出问题并提出初步诊断
"""

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, Optional, List

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

from eval.log_analyzer.parser_agent import ParsedLog, ActionRecord, LogParserAgent
from umm_agent.utils.image_utils import encode_image_to_base64

# 加载环境变量
load_dotenv(project_root / ".env")


@dataclass
class ProblemPoint:
    """问题点"""
    action_number: int
    action_name: str
    problem_type: str  # "reject", "wrong_answer", "multi_retry", "error"
    description: str
    root_cause_analysis: str
    is_prompt_issue: bool
    related_images: List[str] = field(default_factory=list)


PROBLEM_FINDER_SYSTEM_PROMPT = """You are an expert at analyzing AI agent execution logs to find problems and diagnose root causes.

Your job is to:
1. Identify problematic actions (REJECT decisions, errors, wrong reasoning)
2. Analyze the root cause for each problem
3. Determine if the problem is likely caused by prompt issues

Focus on actionable insights that can help improve the agent's prompts."""


PROBLEM_FINDER_PROMPT_TEMPLATE = """## Log Summary
- Question: {question_text}
- Final Answer: {final_answer}
- Success: {success}
- Total Actions: {total_actions}
- Total Rejects: {reject_count}

## Action Sequence
{formatted_actions}

## Your Task
1. Identify ALL problematic actions (especially REJECT decisions and wrong reasoning)
2. For each problem, analyze the root cause:
   - Was the instruction unclear or ambiguous?
   - Did the model misunderstand the task requirements?
   - Was there a hallucination in image generation?
   - Was the reasoning logic flawed?
3. Determine if this is a prompt issue that can be fixed

## Important Focus Areas
- Look at Action 3 REJECT decisions - why was the image rejected?
- Look at the final answer - is it correct? If not, where did the reasoning go wrong?
- Look for patterns in multiple retries - what kept going wrong?

## Output Format (Strict JSON)
{{
  "problems": [
    {{
      "action_number": 3,
      "action_name": "action_3_attempt_1",
      "problem_type": "reject",
      "description": "Brief description of what went wrong",
      "root_cause_analysis": "Detailed analysis of why this happened",
      "is_prompt_issue": true,
      "suggested_focus": "Which prompt or aspect should be improved"
    }}
  ],
  "overall_assessment": "Brief summary of the main issues found"
}}"""


class ProblemFinderAgent:
    """
    问题发现 Agent

    分析日志找出问题点，使用 LLM 进行语义理解
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None
    ):
        """
        初始化

        Args:
            api_key: API 密钥，默认从环境变量读取
            base_url: API 基础 URL
            model_name: 模型名称，默认使用 EVAL_MODEL
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.chatanywhere.tech/v1")
        self.model_name = model_name or os.getenv("EVAL_MODEL", "gemini-3-flash-preview")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        self.parser = LogParserAgent()

    def analyze(
        self,
        parsed_log: ParsedLog,
        include_images: bool = True
    ) -> List[ProblemPoint]:
        """
        分析日志找出问题

        Args:
            parsed_log: 解析后的日志
            include_images: 是否包含图像进行分析

        Returns:
            问题列表
        """
        # 构建提示词
        prompt = self._build_prompt(parsed_log)

        # 构建图像列表
        images = []
        if include_images:
            images = self._collect_relevant_images(parsed_log)

        # 调用 LLM
        response = self._call_llm(prompt, images)

        # 解析结果
        problems = self._parse_response(response, parsed_log)

        return problems

    def _build_prompt(self, parsed_log: ParsedLog) -> str:
        """构建分析提示词"""
        # 格式化 actions - 适配新字段结构
        formatted_actions = []
        for action in parsed_log.actions:
            # 跳过 start 和 answer，只关注核心 action
            if action.action_name in ["start", "answer", "error"]:
                continue

            action_str = f"\n--- Action {action.action_number}: {action.action_name} ---"
            action_str += f"\nAPI Method: {action.api_method or 'N/A'}"

            # 根据不同 action 类型格式化关键信息
            if "action_0" in action.action_name:
                # Action 0: 关注 planning 和决策
                if action.user_prompt:
                    action_str += f"\nUser Prompt: {action.user_prompt[:300]}"
                if action.output_text:
                    action_str += f"\nModel Output: {action.output_text[:500]}"
            elif "action_1" in action.action_name:
                # Action 1: 关注指令提纯
                if action.output_text:
                    action_str += f"\nModel Output: {action.output_text[:400]}"
            elif "action_2" in action.action_name:
                # Action 2: 关注图像生成指令
                if action.prompt_text:
                    action_str += f"\nPrompt for Image Gen: {action.prompt_text[:300]}"
                if action.output_image:
                    action_str += f"\nGenerated Image: {action.output_image}"
            elif "action_3" in action.action_name:
                # Action 3: 关注 review 和 decision（重点分析）
                if action.output_text:
                    action_str += f"\nReview Output: {action.output_text[:500]}"
                if action.extra_data:
                    decision = action.extra_data.get("decision", "")
                    review = action.extra_data.get("target_action_review", "")
                    noise_tracking = action.extra_data.get("noise_tracking", [])
                    if decision:
                        action_str += f"\nDecision: {decision}"
                    if review:
                        action_str += f"\nTarget Action Review: {review[:200]}"
                    if noise_tracking:
                        action_str += f"\nNoise Tracking: {json.dumps(noise_tracking, ensure_ascii=False)[:200]}"
            elif "action_4" in action.action_name:
                # Action 4: 关注最终答案
                if action.output_text:
                    action_str += f"\nFinal Answer Output: {action.output_text[:300]}"

            formatted_actions.append(action_str)

        prompt = PROBLEM_FINDER_PROMPT_TEMPLATE.format(
            question_text=parsed_log.question_text[:500],
            final_answer=parsed_log.final_answer or "N/A",
            success=parsed_log.success,
            total_actions=len(parsed_log.actions),
            reject_count=len(self.parser.get_reject_actions(parsed_log)),
            formatted_actions="\n".join(formatted_actions)
        )

        return prompt

    def _collect_relevant_images(self, parsed_log: ParsedLog) -> List[Image.Image]:
        """收集相关图像"""
        images = []

        # 收集 input image
        if parsed_log.input_image:
            img_path = parsed_log.run_dir / parsed_log.input_image
            if img_path.exists():
                images.append(Image.open(img_path))

        # 收集 REJECT 相关的图像
        for action in parsed_log.actions:
            if action.extra_data and action.extra_data.get("decision") == "REJECT":
                # 添加输入图像
                for img_rel_path in action.input_images:
                    img_path = parsed_log.run_dir / img_rel_path
                    if img_path.exists():
                        images.append(Image.open(img_path))
                # 添加输出图像
                if action.output_image:
                    img_path = parsed_log.run_dir / action.output_image
                    if img_path.exists():
                        images.append(Image.open(img_path))

        return images[:10]  # 限制图像数量

    def _call_llm(self, prompt: str, images: List[Image.Image]) -> str:
        """调用 LLM"""
        content = [{"type": "text", "text": prompt}]

        for img in images:
            base64_data = encode_image_to_base64(img)
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{base64_data}"
                }
            })

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": PROBLEM_FINDER_SYSTEM_PROMPT},
                {"role": "user", "content": content}
            ],
            temperature=0.3,
            max_tokens=4096
        )

        return response.choices[0].message.content

    def _parse_response(self, response: str, parsed_log: ParsedLog) -> List[ProblemPoint]:
        """解析 LLM 响应"""
        # 尝试提取 JSON
        json_match = None
        # 尝试多种 JSON 提取方式
        json_patterns = [
            r'\{[\s\S]*"problems"[\s\S]*\}',  # 完整 JSON
            r'```json\s*(\{[\s\S]*?\})\s*```',  # markdown 代码块
            r'```\s*(\{[\s\S]*?\})\s*```',  # 普通代码块
        ]

        for pattern in json_patterns:
            json_match = re.search(pattern, response)
            if json_match:
                break

        if json_match:
            try:
                # 根据匹配模式决定取哪个组
                json_str = json_match.group(1) if json_match.lastindex else json_match.group(0)
                data = json.loads(json_str)
            except (json.JSONDecodeError, IndexError):
                data = {"problems": []}
        else:
            data = {"problems": []}

        # 构建 ProblemPoint 列表
        problems = []
        for item in data.get("problems", []):
            # 查找对应的 action
            action_number = item.get("action_number", 0)
            action_name = item.get("action_name", "")

            # 收集相关图像路径
            related_images = []
            for action in parsed_log.actions:
                if action.action_number == action_number:
                    related_images = action.input_images + ([action.output_image] if action.output_image else [])
                    action_name = action.action_name
                    break

            problems.append(ProblemPoint(
                action_number=action_number,
                action_name=action_name,
                problem_type=item.get("problem_type", "unknown"),
                description=item.get("description", ""),
                root_cause_analysis=item.get("root_cause_analysis", ""),
                is_prompt_issue=item.get("is_prompt_issue", True),
                related_images=related_images
            ))

        return problems