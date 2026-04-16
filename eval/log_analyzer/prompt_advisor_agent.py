"""
PromptAdvisorAgent - 基于 problem 分析提出 prompt 改进建议

使用 EVAL_MODEL 分析问题，提出具体的 prompt 改进方向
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

from eval.log_analyzer.parser_agent import ParsedLog
from eval.log_analyzer.problem_finder_agent import ProblemPoint
from umm_agent.prompts import (
    ACTION_0_PROMPT_TEMPLATE,
    ACTION_1_PROMPT_TEMPLATE,
    ACTION_3_PROMPT_TEMPLATE,
    SYSTEM_PROMPT
)

# 加载环境变量
load_dotenv(project_root / ".env")


@dataclass
class PromptSuggestion:
    """Prompt 改进建议"""
    target_action: str  # "action_0", "action_1", "action_3", etc.
    current_issue: str
    suggested_change: str
    rationale: str
    priority: str  # "high", "medium", "low"
    example_before: Optional[str] = None
    example_after: Optional[str] = None


PROMPT_ADVISOR_SYSTEM_PROMPT = """You are an expert prompt engineer specializing in multi-modal AI agents.

Your job is to:
1. Analyze problems found in agent execution
2. Suggest specific, actionable prompt improvements
3. Explain why each change will help

Focus on concrete changes to the prompt templates, not vague suggestions."""


PROMPT_ADVISOR_PROMPT_TEMPLATE = """## Task Overview
The UMM Agent had issues during execution. Your job is to suggest prompt improvements.

## Problem Summary
{problems_summary}

## Current Prompt Templates
### Action 0 (Planning):
{action_0_prompt}

### Action 1 (Instruction Review):
{action_1_prompt}

### Action 3 (Review):
{action_3_prompt}

## Your Task
Based on the problems found, suggest specific prompt improvements.

Guidelines:
1. Be specific - quote the exact text to change
2. Explain the rationale clearly
3. Prioritize by impact
4. Focus on prompt issues, not model limitations

## Output Format (Strict JSON)
{{
  "suggestions": [
    {{
      "target_action": "action_0",
      "current_issue": "What's wrong with current prompt",
      "suggested_change": "Specific change to make",
      "rationale": "Why this will help",
      "priority": "high"
    }}
  ],
  "summary": "Overall assessment and key recommendations"
}}"""


# 当前 prompt 模板 - 从 umm_agent/prompts.py 导入
CURRENT_PROMPTS = {
    "system": SYSTEM_PROMPT,
    "action_0": ACTION_0_PROMPT_TEMPLATE,
    "action_1": ACTION_1_PROMPT_TEMPLATE,
    "action_3": ACTION_3_PROMPT_TEMPLATE,
}


class PromptAdvisorAgent:
    """
    Prompt 改进建议 Agent

    基于问题分析，提出具体的 prompt 改进建议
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
            api_key: API 密钥
            base_url: API 基础 URL
            model_name: 模型名称
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.chatanywhere.tech/v1")
        self.model_name = model_name or os.getenv("EVAL_MODEL", "gemini-3-flash-preview")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

    def suggest(
        self,
        parsed_log: ParsedLog,
        problems: List[ProblemPoint]
    ) -> List[PromptSuggestion]:
        """
        基于问题分析提出 prompt 改进建议

        Args:
            parsed_log: 解析后的日志
            problems: 问题列表

        Returns:
            Prompt 改进建议列表
        """
        if not problems:
            return []

        # 构建提示词
        prompt = self._build_prompt(problems)

        # 调用 LLM
        response = self._call_llm(prompt)

        # 解析结果
        suggestions = self._parse_response(response)

        return suggestions

    def _build_prompt(self, problems: List[ProblemPoint]) -> str:
        """构建分析提示词"""
        # 格式化问题摘要
        problems_summary = []
        for p in problems:
            summary = f"""
- Action {p.action_number} ({p.action_name}):
  Type: {p.problem_type}
  Issue: {p.description}
  Root Cause: {p.root_cause_analysis}
  Is Prompt Issue: {p.is_prompt_issue}
"""
            problems_summary.append(summary)

        # 截取模板内容（保持可读性）
        action_0_snippet = CURRENT_PROMPTS["action_0"][:1500] + "\n... (truncated)"
        action_1_snippet = CURRENT_PROMPTS["action_1"][:1200] + "\n... (truncated)"
        action_3_snippet = CURRENT_PROMPTS["action_3"][:1200] + "\n... (truncated)"

        prompt = PROMPT_ADVISOR_PROMPT_TEMPLATE.format(
            problems_summary="\n".join(problems_summary),
            action_0_prompt=action_0_snippet,
            action_1_prompt=action_1_snippet,
            action_3_prompt=action_3_snippet
        )

        return prompt

    def _call_llm(self, prompt: str) -> str:
        """调用 LLM"""
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": PROMPT_ADVISOR_SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=4096
        )

        return response.choices[0].message.content

    def _parse_response(self, response: str) -> List[PromptSuggestion]:
        """解析 LLM 响应"""
        # 尝试提取 JSON
        json_patterns = [
            r'\{[\s\S]*"suggestions"[\s\S]*\}',
            r'```json\s*(\{[\s\S]*?\})\s*```',
            r'```\s*(\{[\s\S]*?\})\s*```',
        ]

        data = {"suggestions": []}
        for pattern in json_patterns:
            json_match = re.search(pattern, response)
            if json_match:
                try:
                    json_str = json_match.group(1) if json_match.lastindex else json_match.group(0)
                    data = json.loads(json_str)
                    break
                except (json.JSONDecodeError, IndexError):
                    continue

        # 构建 PromptSuggestion 列表
        suggestions = []
        for item in data.get("suggestions", []):
            suggestions.append(PromptSuggestion(
                target_action=item.get("target_action", "unknown"),
                current_issue=item.get("current_issue", ""),
                suggested_change=item.get("suggested_change", ""),
                rationale=item.get("rationale", ""),
                priority=item.get("priority", "medium")
            ))

        return suggestions

    def format_suggestions(self, suggestions: List[PromptSuggestion]) -> str:
        """格式化建议为可读文本"""
        lines = ["=" * 60, "PROMPT IMPROVEMENT SUGGESTIONS", "=" * 60]

        for i, s in enumerate(suggestions, 1):
            lines.append(f"\n[{i}] Target: {s.target_action.upper()} (Priority: {s.priority})")
            lines.append(f"    Issue: {s.current_issue}")
            lines.append(f"    Suggestion: {s.suggested_change}")
            lines.append(f"    Rationale: {s.rationale}")

        return "\n".join(lines)