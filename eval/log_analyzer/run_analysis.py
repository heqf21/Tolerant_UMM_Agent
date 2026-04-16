#!/usr/bin/env python
"""
UMM Agent Log Analyzer - 入口脚本

自动分析 Agent 运行日志，找出问题并提出 prompt 改进建议

使用方式:
    # 分析单次运行
    python eval/log_analyzer/run_analysis.py --log-dir "logs/rushhour_test/run_20260408_063002"

    # 分析多次运行（汇总问题）
    python eval/log_analyzer/run_analysis.py --log-dir "logs/rushhour_test" --aggregate

    # 指定输出文件
    python eval/log_analyzer/run_analysis.py --log-dir "logs/xxx" --output "report.json"
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from eval.log_analyzer.analyzer import LogAnalyzerController, AnalysisReport


def find_run_directories(log_dir: str) -> List[str]:
    """
    查找所有运行目录

    如果 log_dir 本身是运行目录（包含 execution_log.txt），则返回它
    如果 log_dir 包含多个运行目录，则返回所有子目录
    """
    log_path = Path(log_dir)

    # 检查是否是运行目录
    if (log_path / "execution_log.txt").exists():
        return [log_dir]

    # 查找子目录
    run_dirs = []
    for subdir in sorted(log_path.iterdir()):
        if subdir.is_dir() and (subdir / "execution_log.txt").exists():
            run_dirs.append(str(subdir))

    return run_dirs


def main():
    parser = argparse.ArgumentParser(
        description="Analyze UMM Agent logs and suggest prompt improvements"
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        required=True,
        help="Log directory path (single run or multiple runs)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path for the report"
    )
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Aggregate findings from multiple runs"
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Skip image analysis (text-only)"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce output verbosity"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name for analysis (default: from EVAL_MODEL env var)"
    )

    args = parser.parse_args()

    # 初始化控制器
    controller = LogAnalyzerController(model_name=args.model)

    # 查找运行目录
    run_dirs = find_run_directories(args.log_dir)

    if not run_dirs:
        print(f"No valid run directories found in: {args.log_dir}")
        return

    print(f"Found {len(run_dirs)} run(s) to analyze")

    # 执行分析
    if len(run_dirs) == 1:
        # 单次运行
        report = controller.analyze(
            run_dirs[0],
            include_images=not args.no_images,
            verbose=not args.quiet
        )
        report.print_summary()

        # 保存报告
        if args.output:
            report.save(args.output)
            print(f"\nReport saved to: {args.output}")

    else:
        # 多次运行
        reports = controller.analyze_multiple(
            run_dirs,
            include_images=not args.no_images,
            verbose=not args.quiet
        )

        # 打印每个报告的摘要
        for report in reports:
            report.print_summary()

        # 汇总分析
        if args.aggregate:
            print("\n" + "=" * 70)
            print("AGGREGATED FINDINGS")
            print("=" * 70)

            aggregated = controller.aggregate_findings(reports)
            print(json.dumps(aggregated, indent=2, ensure_ascii=False))

        # 保存报告
        if args.output:
            # 保存所有报告
            all_reports = {
                "runs": [r.to_dict() for r in reports],
                "aggregated": controller.aggregate_findings(reports) if args.aggregate else None
            }
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(all_reports, f, indent=2, ensure_ascii=False)
            print(f"\nReports saved to: {args.output}")


if __name__ == "__main__":
    main()