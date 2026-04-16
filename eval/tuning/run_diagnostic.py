"""
UMM Agent 自动化调优 - 测试代码

并行测试 5 种任务的 puzzle，收集执行日志用于分析。
支持固定 seed 保证可复现的 puzzle 选择。
"""

import os
import sys
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime
import click

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from PIL import Image

from umm_agent import AgentController, create_agent
from umm_agent.utils.image_utils import load_image

# 复用 test_mentis_oculi.py 中的函数
from eval.test_mentis_oculi import (
    TaskType,
    extract_task_type,
    load_puzzle,
    extract_solution,
    parse_agent_answer,
    evaluate_answer,
    normalize_rushhour_solution,
    parse_rushhour_moves,
)


# ============================================================================
# 数据结构
# ============================================================================

@dataclass
class TestResult:
    """单个 puzzle 的测试结果"""
    task: str                    # 任务名称
    puzzle_id: str               # puzzle ID
    puzzle_dir: str              # puzzle 目录路径
    log_dir: str                 # 日志目录
    question_text: str           # 问题文本（截断）

    # 执行结果
    agent_answer: str            # Agent 的原始输出
    parsed_answer: Any           # 解析后的答案
    ground_truth: Any            # 正确答案

    # 评估结果
    exact_match: bool = False    # 是否完全匹配
    evaluation: Dict[str, Any] = field(default_factory=dict)  # 详细评估

    # 错误信息
    error: Optional[str] = None  # 执行过程中的错误


# ============================================================================
# Puzzle 选择
# ============================================================================

def get_puzzle_dirs(
    dataset_base: Path,
    task: str,
    level: int
) -> List[Path]:
    """
    获取指定任务和 level 的所有 puzzle 目录

    Args:
        dataset_base: 数据集根目录
        task: 任务名称 (e.g., "rushhour")
        level: level 编号

    Returns:
        puzzle 目录列表
    """
    puzzle_dir = dataset_base / task / "output" / f"level_{level:02d}"
    if not puzzle_dir.exists():
        return []
    return sorted(puzzle_dir.glob("puzzle_*"))


def select_puzzles(
    dataset_base: Path,
    tasks: List[str],
    level: int,
    puzzles_per_task: int,
    seed: int = 42
) -> Dict[str, List[Path]]:
    """
    为每个任务选择 puzzle（固定 seed 保证可复现）

    Args:
        dataset_base: 数据集根目录
        tasks: 任务列表
        level: level 编号
        puzzles_per_task: 每个任务选几个 puzzle
        seed: 随机种子

    Returns:
        {task: [puzzle_dir1, ...]} 的映射
    """
    random.seed(seed)
    selected = {}

    for task in tasks:
        puzzle_dirs = get_puzzle_dirs(dataset_base, task, level)

        # 确保不超过可用数量
        count = min(puzzles_per_task, len(puzzle_dirs))

        if count > 0:
            chosen = random.sample(puzzle_dirs, count)
            selected[task] = chosen
        else:
            print(f"Warning: No puzzles found for {task} level {level}")
            selected[task] = []

    return selected


# ============================================================================
# 单个 Puzzle 运行
# ============================================================================

def run_single_puzzle(
    task: str,
    puzzle_dir: Path,
    log_dir: Path,
    model_name: str,
    api_key: Optional[str] = None
) -> TestResult:
    """
    运行单个 puzzle 的测试

    Args:
        task: 任务名称
        puzzle_dir: puzzle 目录
        log_dir: 日志输出目录
        model_name: 模型名称
        api_key: API 密钥

    Returns:
        TestResult
    """
    puzzle_id = puzzle_dir.name

    # 加载 puzzle 数据
    puzzle = load_puzzle(str(puzzle_dir))
    task_type = puzzle["task_type"]

    # 创建 Agent（使用独立的 log 目录）
    agent = create_agent(
        api_key=api_key,
        model_name=model_name,
        log_dir=str(log_dir),
        enable_logging=True
    )

    try:
        # 运行 Agent
        # 注意：这里传入 log_subdir 作为 run_name
        answer = agent.run(
            question=puzzle["question"],
            image=puzzle["image"],
            log_dir=str(log_dir),
            run_name=puzzle_id
        )

        # 解析答案
        parsed_answer = parse_agent_answer(answer, task_type)

        # 获取 ground truth
        ground_truth = puzzle["solution"]

        # 评估
        evaluation = evaluate_answer(parsed_answer, ground_truth, task_type)
        exact_match = evaluation.get("exact_match", False)

        # 构造结果
        question_preview = puzzle["question"][:200] + "..." if len(puzzle["question"]) > 200 else puzzle["question"]

        return TestResult(
            task=task,
            puzzle_id=puzzle_id,
            puzzle_dir=str(puzzle_dir),
            log_dir=str(log_dir / puzzle_id),
            question_text=question_preview,
            agent_answer=answer,
            parsed_answer=parsed_answer,
            ground_truth=ground_truth,
            exact_match=exact_match,
            evaluation=evaluation,
            error=None
        )

    except Exception as e:
        # 执行出错
        return TestResult(
            task=task,
            puzzle_id=puzzle_id,
            puzzle_dir=str(puzzle_dir),
            log_dir=str(log_dir / puzzle_id),
            question_text=puzzle["question"][:200],
            agent_answer="",
            parsed_answer=None,
            ground_truth=puzzle["solution"],
            exact_match=False,
            evaluation={},
            error=str(e)
        )


# ============================================================================
# 轮次管理
# ============================================================================

def get_next_round_number(output_dir: Path) -> int:
    """
    获取下一轮的编号

    Args:
        output_dir: 输出目录

    Returns:
        下一轮编号（从 1 开始）
    """
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return 1

    # 查找所有 round_* 目录
    round_dirs = list(output_dir.glob("round_*"))

    if not round_dirs:
        return 1

    # 提取编号并取最大值
    max_num = 0
    for rd in round_dirs:
        match = re.match(r"round_(\d+)", rd.name)
        if match:
            num = int(match.group(1))
            max_num = max(max_num, num)

    return max_num + 1


# ============================================================================
# CLI 入口
# ============================================================================

@click.command()
@click.option("--level", default=2, type=int, help="测试的 level 编号")
@click.option("--puzzles-per-task", default=1, type=int, help="每个任务选几个 puzzle")
@click.option("--model", default="gemini-2.5-flash-image-preview", type=str, help="Agent System 使用的模型")
@click.option("--analysis-model", default="gemini-3.1-pro-preview", type=str, help="分析使用的模型（用于记录）")
@click.option("--output-dir", default="eval/tuning_logs", type=str, help="输出根目录")
@click.option("--threads", default=5, type=int, help="并行线程数")
@click.option("--seed", default=42, type=int, help="随机种子（保证可复现）")
@click.option("--dataset-base", default="eval/mentis-oculi/datasets", type=str, help="数据集根目录")
def run_diagnostic(
    level: int,
    puzzles_per_task: int,
    model: str,
    analysis_model: str,
    output_dir: str,
    threads: int,
    seed: int,
    dataset_base: str
):
    """
    并行测试 5 种任务的 puzzle，收集执行日志。
    """
    print("=" * 80)
    print("UMM Agent 自动化调优 - 诊断测试")
    print("=" * 80)
    print(f"Level: {level}")
    print(f"Puzzles per task: {puzzles_per_task}")
    print(f"Agent model: {model}")
    print(f"Analysis model: {analysis_model}")
    print(f"Threads: {threads}")
    print(f"Seed: {seed}")
    print("=" * 80)

    # 5 种任务
    tasks = ["form-board", "rushhour", "paper-fold", "hinge-folding", "sliding-puzzle"]

    # 选择 puzzle
    print("\n选择 puzzle...")
    dataset_base_path = Path(dataset_base)
    selected_puzzles = select_puzzles(
        dataset_base_path,
        tasks,
        level,
        puzzles_per_task,
        seed
    )

    total_puzzles = sum(len(puzzles) for puzzles in selected_puzzles.values())
    print(f"共选择 {total_puzzles} 个 puzzle")
    for task, puzzles in selected_puzzles.items():
        print(f"  {task}: {len(puzzles)} 个")

    if total_puzzles == 0:
        print("错误: 没有找到任何 puzzle")
        return

    # 创建本轮输出目录
    output_dir_path = Path(output_dir)
    round_num = get_next_round_number(output_dir_path)
    round_dir = output_dir_path / f"round_{round_num:03d}"
    round_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n输出目录: {round_dir}")

    # 获取 API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("错误: OPENAI_API_KEY 环境变量未设置")
        return

    # 并行执行
    print(f"\n开始并行测试（{threads} 线程）...")
    results = []

    with ThreadPoolExecutor(max_workers=threads) as executor:
        futures = {}

        # 提交所有任务
        for task, puzzles in selected_puzzles.items():
            for puzzle_dir in puzzles:
                log_subdir = round_dir / f"{task}_{puzzle_dir.name}"
                log_subdir.mkdir(exist_ok=True)

                future = executor.submit(
                    run_single_puzzle,
                    task,
                    puzzle_dir,
                    log_subdir,
                    model,
                    api_key
                )
                futures[future] = (task, puzzle_dir.name)

        # 收集结果
        completed = 0
        for future in as_completed(futures):
            task, puzzle_id = futures[future]
            try:
                result = future.result()
                results.append(result)
                completed += 1

                status = "✓" if result.exact_match else "✗"
                error_mark = " [ERROR]" if result.error else ""
                print(f"  [{completed}/{total_puzzles}] {task}/{puzzle_id}: {status}{error_mark}")

            except Exception as e:
                print(f"  [{completed}/{total_puzzles}] {task}/{puzzle_id}: ERROR - {e}")

    # 保存结果
    print(f"\n保存结果...")

    # 转换为可序列化的字典
    results_dict = {
        "round": round_num,
        "timestamp": datetime.now().isoformat(),
        "config": {
            "level": level,
            "puzzles_per_task": puzzles_per_task,
            "model": model,
            "analysis_model": analysis_model,
            "seed": seed,
        },
        "results": []
    }

    for r in results:
        result_dict = asdict(r)
        # 处理不可序列化的字段
        result_dict["parsed_answer"] = str(result_dict.get("parsed_answer", ""))
        result_dict["ground_truth"] = str(result_dict.get("ground_truth", ""))
        results_dict["results"].append(result_dict)

    results_file = round_dir / "test_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results_dict, f, ensure_ascii=False, indent=2)

    # 打印摘要
    correct = sum(1 for r in results if r.exact_match)
    errors = sum(1 for r in results if r.error)

    print("\n" + "=" * 80)
    print("测试完成")
    print("=" * 80)
    print(f"总计: {len(results)} 个 puzzle")
    print(f"正确: {correct} ({100*correct/len(results):.1f}%)")
    print(f"错误: {errors}")
    print(f"结果文件: {results_file}")
    print("=" * 80)


if __name__ == "__main__":
    run_diagnostic()
