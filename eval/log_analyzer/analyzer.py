"""
LogAnalyzerController - 主控制器，协调整个分析流程
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from eval.log_analyzer.parser_agent import LogParserAgent, ParsedLog
from eval.log_analyzer.problem_finder_agent import ProblemFinderAgent, ProblemPoint
from eval.log_analyzer.prompt_advisor_agent import PromptAdvisorAgent, PromptSuggestion


@dataclass
class AnalysisReport:
    """完整的分析报告"""
    run_name: str
    run_dir: str
    analysis_time: str
    parsed_log: ParsedLog
    problems: List[ProblemPoint] = field(default_factory=list)
    suggestions: List[PromptSuggestion] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "run_name": self.run_name,
            "run_dir": self.run_dir,
            "analysis_time": self.analysis_time,
            "problems": [
                {
                    "action_number": p.action_number,
                    "action_name": p.action_name,
                    "problem_type": p.problem_type,
                    "description": p.description,
                    "root_cause_analysis": p.root_cause_analysis,
                    "is_prompt_issue": p.is_prompt_issue
                }
                for p in self.problems
            ],
            "suggestions": [
                {
                    "target_action": s.target_action,
                    "current_issue": s.current_issue,
                    "suggested_change": s.suggested_change,
                    "rationale": s.rationale,
                    "priority": s.priority
                }
                for s in self.suggestions
            ],
            "summary": self.summary
        }

    def save(self, output_path: str) -> None:
        """保存报告到 JSON 文件"""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    def print_summary(self) -> None:
        """打印摘要"""
        print("\n" + "=" * 70)
        print("ANALYSIS REPORT")
        print("=" * 70)
        print(f"Run: {self.run_name}")
        print(f"Time: {self.analysis_time}")
        print(f"\nProblems Found: {len(self.problems)}")
        for i, p in enumerate(self.problems, 1):
            print(f"  [{i}] {p.action_name}: {p.problem_type}")
            print(f"      {p.description[:100]}...")

        print(f"\nSuggestions: {len(self.suggestions)}")
        for i, s in enumerate(self.suggestions, 1):
            print(f"  [{i}] {s.target_action.upper()} ({s.priority}): {s.suggested_change[:80]}...")

        if self.summary:
            print(f"\nSummary: {self.summary}")
        print("=" * 70)


class LogAnalyzerController:
    """
    日志分析主控制器

    协调 LogParserAgent, ProblemFinderAgent, PromptAdvisorAgent 的工作流程
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None
    ):
        """
        初始化控制器

        Args:
            api_key: API 密钥
            base_url: API 基础 URL
            model_name: 分析模型名称
        """
        self.parser_agent = LogParserAgent()
        self.problem_finder = ProblemFinderAgent(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name
        )
        self.prompt_advisor = PromptAdvisorAgent(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name
        )

    def analyze(
        self,
        log_dir: str,
        include_images: bool = True,
        verbose: bool = True
    ) -> AnalysisReport:
        """
        分析单次运行日志

        Args:
            log_dir: 日志目录路径
            include_images: 是否包含图像分析
            verbose: 是否打印详细输出

        Returns:
            AnalysisReport 完整分析报告
        """
        log_path = Path(log_dir)

        if verbose:
            print(f"\n[1/3] Parsing log files from: {log_dir}")

        # Step 1: 解析日志
        parsed_log = self.parser_agent.parse(log_dir)

        if verbose:
            print(f"      Found {len(parsed_log.actions)} actions")
            print(f"      Success: {parsed_log.success}")
            print(f"      Final Answer: {parsed_log.final_answer}")

        # Step 2: 找出问题
        if verbose:
            print(f"\n[2/3] Analyzing problems...")

        problems = self.problem_finder.analyze(parsed_log, include_images=include_images)

        if verbose:
            print(f"      Found {len(problems)} problems")
            for p in problems:
                print(f"      - {p.action_name}: {p.problem_type}")

        # Step 3: 提出建议
        if verbose:
            print(f"\n[3/3] Generating prompt suggestions...")

        suggestions = self.prompt_advisor.suggest(parsed_log, problems)

        if verbose:
            print(f"      Generated {len(suggestions)} suggestions")

        # 生成摘要
        summary = self._generate_summary(parsed_log, problems, suggestions)

        # 构建报告
        report = AnalysisReport(
            run_name=parsed_log.run_name,
            run_dir=str(parsed_log.run_dir),
            analysis_time=datetime.now().isoformat(),
            parsed_log=parsed_log,
            problems=problems,
            suggestions=suggestions,
            summary=summary
        )

        return report

    def analyze_multiple(
        self,
        log_dirs: List[str],
        include_images: bool = True,
        verbose: bool = True
    ) -> List[AnalysisReport]:
        """
        分析多次运行日志

        Args:
            log_dirs: 日志目录列表
            include_images: 是否包含图像
            verbose: 是否打印详细输出

        Returns:
            AnalysisReport 列表
        """
        reports = []
        for i, log_dir in enumerate(log_dirs, 1):
            if verbose:
                print(f"\n{'='*70}")
                print(f"Analyzing [{i}/{len(log_dirs)}]: {log_dir}")
                print("=" * 70)

            report = self.analyze(log_dir, include_images=include_images, verbose=verbose)
            reports.append(report)

        return reports

    def _generate_summary(
        self,
        parsed_log: ParsedLog,
        problems: List[ProblemPoint],
        suggestions: List[PromptSuggestion]
    ) -> str:
        """生成分析摘要"""
        # 统计问题类型
        problem_types = {}
        for p in problems:
            problem_types[p.problem_type] = problem_types.get(p.problem_type, 0) + 1

        # 统计建议优先级
        priority_count = {"high": 0, "medium": 0, "low": 0}
        for s in suggestions:
            priority_count[s.priority] = priority_count.get(s.priority, 0) + 1

        summary_parts = [
            f"Run {'succeeded' if parsed_log.success else 'failed'}",
            f"{len(problems)} problems found",
            f"Problem types: {problem_types}",
            f"{len(suggestions)} suggestions generated",
            f"High priority suggestions: {priority_count['high']}"
        ]

        return ". ".join(summary_parts)

    def aggregate_findings(
        self,
        reports: List[AnalysisReport]
    ) -> Dict[str, Any]:
        """
        汇总多次运行的分析结果

        Args:
            reports: 分析报告列表

        Returns:
            汇总结果
        """
        # 统计所有问题
        all_problems = []
        for r in reports:
            all_problems.extend(r.problems)

        # 按类型统计问题
        problem_by_type = {}
        for p in all_problems:
            problem_by_type[p.problem_type] = problem_by_type.get(p.problem_type, 0) + 1

        # 统计所有建议
        all_suggestions = []
        for r in reports:
            all_suggestions.extend(r.suggestions)

        # 按目标 action 统计建议
        suggestion_by_action = {}
        for s in all_suggestions:
            suggestion_by_action[s.target_action] = suggestion_by_action.get(s.target_action, 0) + 1

        # 找出最常见的建议
        high_priority_suggestions = [s for s in all_suggestions if s.priority == "high"]

        return {
            "total_runs": len(reports),
            "total_problems": len(all_problems),
            "problem_by_type": problem_by_type,
            "total_suggestions": len(all_suggestions),
            "suggestion_by_action": suggestion_by_action,
            "high_priority_suggestions": len(high_priority_suggestions),
            "common_issues": self._find_common_issues(all_problems),
            "top_recommendations": high_priority_suggestions[:5]
        }

    def _find_common_issues(self, problems: List[ProblemPoint]) -> List[str]:
        """找出常见问题"""
        # 简单统计问题描述中的关键词
        issue_keywords = {}
        for p in problems:
            words = p.description.lower().split()
            for word in words:
                if len(word) > 4:  # 忽略短词
                    issue_keywords[word] = issue_keywords.get(word, 0) + 1

        # 排序并返回前 5 个
        sorted_issues = sorted(issue_keywords.items(), key=lambda x: x[1], reverse=True)
        return [f"{word} ({count})" for word, count in sorted_issues[:5]]