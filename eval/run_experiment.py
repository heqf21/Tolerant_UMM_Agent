"""
统一实验运行脚本 - 支持 5 种模式：
1. agent_system: 完整 5-Action Agent (Action 0-4 全部启用)
2. interleave_baseline: Action 0 + Action 2 + Action 4 简化循环 (无提纯、无审查)
3. text_only_baseline: 纯文本推理，不做图像生成
4. four_step_no_action1_baseline: Action 0 + Action 2 + Action 3 + Action 4 (无提纯)
5. four_step_no_action3_baseline: Action 0 + Action 1 + Action 2 + Action 4 (无审查)

特性：
- 多线程并发：使用 ThreadPoolExecutor 并行运行测例
- 断点续跑：每完成一个 puzzle 立即保存，重启后跳过已完成的
- 完整日志：每次模型调用的文本和图像都保存到 eval/logs/{mode}/
- 汇总结果：按 (task, level) 分组计算准确率
"""

import os
import sys
import json
import argparse
import time
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

# 添加项目根目录
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from PIL import Image

from umm_agent import AgentController, create_agent
from umm_agent.utils.image_utils import load_image
from eval.baselines.interleave_baseline import InterleaveBaseline
from eval.baselines.text_only_baseline import TextOnlyBaseline
from eval.baselines.four_step_no_action1_baseline import FourStepNoAction1Baseline
from eval.baselines.four_step_no_action3_baseline import FourStepNoAction3Baseline

# 线程锁：保护 checkpoint 写入
checkpoint_lock = threading.Lock()

# 复用 test_mentis_oculi.py 中的解析和评估逻辑
from test_mentis_oculi import (
    TaskType,
    TASK_IMAGE_FIELD_MAP,
    TASK_ANSWER_FIELD_MAP,
    extract_task_type,
    extract_solution,
    parse_agent_answer,
    evaluate_answer,
)


# ============================================================================
# Question Text 加载策略
# ============================================================================

def get_question_text(task_type: TaskType, mode: str) -> str:
    """
    根据任务类型和实验模式加载对应的 question_text

    - text_only_baseline: 优先 new_simple.txt / simple.txt
    - 其他模式 (agent_system, interleave, four_step): 优先 interleave_reasoning.txt, 回退 generate_images.txt
    """
    prompt_dir = Path("eval/mentis-oculi/datasets") / task_type.value / "prompts"

    if mode == "text_only_baseline":
        # Rush Hour 使用 new_simple.txt（包含方向说明）
        if task_type == TaskType.RUSHHOUR:
            simple_file = prompt_dir / "new_simple.txt"
        else:
            simple_file = prompt_dir / "simple.txt"

        if simple_file.exists():
            with open(simple_file, "r", encoding="utf-8") as f:
                return f.read()
        # 回退
        fallback = prompt_dir / "simple.txt"
        if fallback.exists():
            with open(fallback, "r", encoding="utf-8") as f:
                return f.read()
    else:
        # agent_system 和 interleave_baseline 使用 interleave_reasoning.txt
        interleave_file = prompt_dir / "interleave_reasoning.txt"
        generate_file = prompt_dir / "generate_images.txt"

        if interleave_file.exists():
            with open(interleave_file, "r", encoding="utf-8") as f:
                return f.read()
        elif generate_file.exists():
            with open(generate_file, "r", encoding="utf-8") as f:
                return f.read()

    raise FileNotFoundError(f"No prompt file found for {task_type.value} in mode {mode}")


# ============================================================================
# 数据加载
# ============================================================================

def load_puzzle(puzzle_dir: str, task_type: TaskType) -> Dict[str, Any]:
    """加载单个 puzzle 数据"""
    puzzle_path = Path(puzzle_dir)

    metadata_path = puzzle_path / "metadata.json"
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    image_field = TASK_IMAGE_FIELD_MAP[task_type]
    image_filename = metadata.get(image_field, "")
    image_path = puzzle_path / image_filename
    image = load_image(image_path)

    solution = extract_solution(metadata, task_type)

    return {
        "puzzle_id": metadata.get("puzzle_id", puzzle_path.name),
        "task_type": task_type,
        "image": image,
        "image_path": str(image_path),
        "solution": solution,
        "metadata": metadata,
    }


def get_puzzle_dirs(task: str, level: int) -> List[str]:
    """获取指定 task 和 level 的所有 puzzle 目录"""
    output_dir = Path(f"eval/mentis-oculi/datasets/{task}/output/level_{level:02d}")
    if not output_dir.exists():
        print(f"Warning: {output_dir} does not exist")
        return []

    puzzle_dirs = sorted([
        str(p) for p in output_dir.iterdir()
        if p.is_dir() and p.name.startswith("puzzle_")
    ])
    return puzzle_dirs


# ============================================================================
# 断点续跑
# ============================================================================

def load_checkpoint(result_path: Path) -> Dict[str, Any]:
    """加载已有结果（断点续跑）"""
    if result_path.exists():
        with open(result_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "experiment": "",
        "task": "",
        "level": 0,
        "model": "",
        "completed": [],
        "results": {},
        "summary": {"total": 0, "correct": 0, "accuracy": 0.0},
    }


def save_checkpoint(result_path: Path, data: Dict[str, Any]) -> None:
    """保存结果"""
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def update_summary(data: Dict[str, Any]) -> None:
    """更新汇总统计"""
    total = len(data["results"])
    correct = sum(
        1 for r in data["results"].values()
        if r.get("exact_match", False)
    )
    data["summary"] = {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total > 0 else 0.0,
    }


def is_valid_final_answer(raw_answer: str) -> bool:
    """
    判断 Agent 返回的原始答案是否为有效完成（而非错误消息）。

    有效答案的两种格式：
    - JSON 格式: {"answer": "..."} （agent_system / interleave / four_step 模式）
    - 纯文本格式: "A backward, R forward" （text_only_baseline 模式）

    错误模式：
    - "Agent 运行出错: ..."
    - "Failed to generate any image after max retries"
    - 空字符串
    """
    if not raw_answer or not raw_answer.strip():
        return False

    stripped = raw_answer.strip()

    # 已知的错误前缀（来自 umm_agent/agent.py 内部 catch）
    error_prefixes = [
        "Agent 运行出错:",
        "Failed to generate any image",
    ]
    for prefix in error_prefixes:
        if stripped.startswith(prefix):
            return False

    # JSON 格式：验证包含 "answer" 字段且非空
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
            answer_val = parsed.get("answer", "")
            return isinstance(answer_val, str) and len(answer_val.strip()) > 0
        except (json.JSONDecodeError, TypeError):
            return False

    # 纯文本格式（text_only_baseline）：有实质内容即视为有效
    # 到这里说明不是错误前缀、也不是 JSON，是正常的纯文本答案
    return len(stripped) > 0


# ============================================================================
# 断点校验 (Reconcile)
# ============================================================================

def _find_final_answer_path(log_dir: Path, puzzle_id: str) -> Optional[Path]:
    """
    查找 puzzle 的 final_answer.txt 文件路径。
    处理两种目录结构：
    - agent_system: {log_dir}/{puzzle_id}/final_answer.txt
    - baseline:     {log_dir}/{puzzle_id}/{puzzle_id}/final_answer.txt
    """
    flat_path = log_dir / puzzle_id / "final_answer.txt"
    if flat_path.exists():
        return flat_path

    nested_path = log_dir / puzzle_id / puzzle_id / "final_answer.txt"
    if nested_path.exists():
        return nested_path

    return None


def reconcile_checkpoint(
    checkpoint_data: Dict[str, Any],
    log_base_dir: str,
    task_type: TaskType,
    level: int,
) -> None:
    """
    扫描磁盘日志目录，校验 checkpoint 中标记为 completed 的测例是否真正完成。
    将含有错误信息的虚假完成从 completed 列表中移除，并在 results 中标记失败。

    Args:
        checkpoint_data: checkpoint 字典（会被原地修改）
        log_base_dir: 日志根目录 (e.g., "eval/logs_v2/agent_system")
        task_type: 任务类型
        level: 难度等级
    """
    task_name = task_type.value
    log_dir = Path(log_base_dir) / f"{task_name}_level_{level:02d}"

    if not log_dir.exists():
        return

    truly_completed: List[str] = []
    falsely_completed: List[str] = []

    for puzzle_id in checkpoint_data["completed"]:
        final_answer_path = _find_final_answer_path(log_dir, puzzle_id)

        # final_answer.txt 不存在 → 视为未完成
        if final_answer_path is None:
            falsely_completed.append(puzzle_id)
            continue

        try:
            raw_answer = final_answer_path.read_text(encoding="utf-8").strip()
        except (IOError, UnicodeDecodeError):
            falsely_completed.append(puzzle_id)
            continue

        if is_valid_final_answer(raw_answer):
            truly_completed.append(puzzle_id)
        else:
            falsely_completed.append(puzzle_id)

    if not falsely_completed:
        return

    # 修正虚假完成的记录
    print(f"  [RECONCILE] 发现 {len(falsely_completed)} 个虚假完成的测例: "
          f"{falsely_completed[:5]}{'...' if len(falsely_completed) > 5 else ''}")

    for puzzle_id in falsely_completed:
        if puzzle_id in checkpoint_data["results"]:
            old_result = checkpoint_data["results"][puzzle_id]
            if old_result.get("success", False):
                old_result["success"] = False
                old_result["reconciled_error"] = (
                    f"Reconciled: final_answer.txt contains error. "
                    f"raw_answer: {old_result.get('raw_answer', '')[:100]}"
                )

    checkpoint_data["completed"] = truly_completed
    update_summary(checkpoint_data)

    print(f"  [RECONCILE] 修正完成: {len(truly_completed)} 真正完成, "
          f"{len(falsely_completed)} 重置为待运行")


# ============================================================================
# 运行单个 Puzzle
# ============================================================================

def run_single_puzzle(
    puzzle_dir: str,
    mode: str,
    runner: Any,
    task_type: TaskType,
    level: int,
    question_text: str,
    log_base_dir: str,
    result_path: Path,
    checkpoint_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    运行单个 puzzle，保存结果和日志

    Args:
        puzzle_dir: puzzle 目录路径
        mode: 实验模式
        runner: Agent/Baseline 实例
        task_type: 任务类型
        level: 难度等级
        question_text: 任务描述
        log_base_dir: 日志根目录
        result_path: 结果 JSON 路径
        checkpoint_data: 断点数据

    Returns:
        结果字典
    """
    puzzle = load_puzzle(puzzle_dir, task_type)
    puzzle_id_str = f"puzzle_{puzzle['puzzle_id']:04d}" if isinstance(puzzle['puzzle_id'], int) else str(puzzle['puzzle_id'])

    # 检查是否已完成
    if puzzle_id_str in checkpoint_data["completed"]:
        return checkpoint_data["results"][puzzle_id_str]

    # 构建日志目录
    task_name = task_type.value
    log_dir = str(Path(log_base_dir) / f"{task_name}_level_{level:02d}" / puzzle_id_str)

    print(f"  [{puzzle_id_str}] ", end="", flush=True)
    start_time = time.time()

    try:
        # 根据模式设置 runner 的 log_dir
        if mode == "agent_system":
            # 直接把正确的 log_dir 和 run_name 传给 Agent
            # run_name=None 让 AgentLogger 直接用 log_dir，不创建 run_ 子目录
            answer = runner.run(
                question=question_text,
                image=puzzle["image"],
                log_dir=str(Path(log_dir).parent),  # parent 因为 AgentLogger 会加 run_name
                run_name=puzzle_id_str,               # 用 puzzle_id 作为目录名
            )
        elif mode == "interleave_baseline":
            runner.log_dir = log_dir
            answer = runner.run(question=question_text, image=puzzle["image"])
        elif mode == "text_only_baseline":
            runner.log_dir = log_dir
            answer = runner.run(question=question_text, image=puzzle["image"])

        # 解析答案
        predicted = parse_agent_answer(answer, task_type)
        eval_result = evaluate_answer(predicted, puzzle["solution"], task_type)

        elapsed = time.time() - start_time

        result = {
            "success": True,
            "raw_answer": answer,
            "predicted": str(predicted),
            "ground_truth": str(puzzle["solution"]),
            "exact_match": eval_result.get("exact_match", False),
            "elapsed_seconds": round(elapsed, 1),
            **eval_result,
        }

        status = "OK" if eval_result.get("exact_match") else "WRONG"
        print(f"{status} ({elapsed:.0f}s) pred={predicted}")

    except Exception as e:
        elapsed = time.time() - start_time
        result = {
            "success": False,
            "error": str(e),
            "elapsed_seconds": round(elapsed, 1),
        }
        print(f"ERROR ({elapsed:.0f}s) {e}")

    # 保存 metadata（覆盖 AgentLogger 写的 metadata）
    metadata_path = Path(log_dir) / "metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump({
            "puzzle_id": puzzle_id_str,
            "task_type": task_name,
            "level": level,
            "experiment": mode,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2, ensure_ascii=False)

    # 更新断点数据
    checkpoint_data["results"][puzzle_id_str] = result
    checkpoint_data["completed"].append(puzzle_id_str)
    update_summary(checkpoint_data)
    save_checkpoint(result_path, checkpoint_data)

    return result


# ============================================================================
# 创建 Runner
# ============================================================================

def create_runner(
    mode: str,
    api_key: Optional[str],
    base_url: str,
    model_name: str,
) -> Any:
    """根据模式创建对应的 runner"""
    if mode == "agent_system":
        return create_agent(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            log_dir="logs",  # 临时目录，会被移动
            enable_logging=True,
        )
    elif mode == "interleave_baseline":
        return InterleaveBaseline(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
        )
    elif mode == "text_only_baseline":
        return TextOnlyBaseline(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
        )
    elif mode == "four_step_no_action1_baseline":
        return FourStepNoAction1Baseline(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
        )
    elif mode == "four_step_no_action3_baseline":
        return FourStepNoAction3Baseline(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


# ============================================================================
# 多线程 Worker 函数
# ============================================================================

def get_puzzle_id_str(puzzle: Dict[str, Any]) -> str:
    """生成 puzzle_id 字符串"""
    puzzle_id = puzzle.get("puzzle_id")
    if isinstance(puzzle_id, int):
        return f"puzzle_{puzzle_id:04d}"
    return str(puzzle_id)


def worker_run_puzzle(
    puzzle_dir: str,
    mode: str,
    task_type: TaskType,
    level: int,
    question_text: str,
    log_base_dir: str,
    api_key: Optional[str],
    base_url: str,
    model_name: str,
) -> Dict[str, Any]:
    """
    Worker 函数：运行单个 puzzle（每个 worker 创建独立的 runner）

    Args:
        puzzle_dir: puzzle 目录路径
        mode: 实验模式
        task_type: 任务类型
        level: 难度等级
        question_text: 任务描述
        log_base_dir: 日志根目录
        api_key: API key
        base_url: API base URL
        model_name: 模型名称

    Returns:
        结果字典（包含 puzzle_id）
    """
    # 每个 worker 创建独立的 runner（避免状态共享）
    runner = create_runner(mode, api_key, base_url, model_name)

    puzzle = load_puzzle(puzzle_dir, task_type)
    puzzle_id_str = get_puzzle_id_str(puzzle)

    task_name = task_type.value
    log_dir = str(Path(log_base_dir) / f"{task_name}_level_{level:02d}" / puzzle_id_str)

    print(f"  [{puzzle_id_str}] ", end="", flush=True)
    start_time = time.time()

    try:
        # 根据模式运行
        if mode == "agent_system":
            answer = runner.run(
                question=question_text,
                image=puzzle["image"],
                log_dir=str(Path(log_dir).parent),
                run_name=puzzle_id_str,
            )
        elif mode in ["interleave_baseline", "text_only_baseline",
                      "four_step_no_action1_baseline", "four_step_no_action3_baseline"]:
            runner.log_dir = log_dir
            answer = runner.run(
                question=question_text,
                image=puzzle["image"],
                run_name=puzzle_id_str  # 传递 run_name 以避免自动生成 timestamp 目录
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # 运行时保护：检测 Agent 返回的错误消息
        if not is_valid_final_answer(answer):
            elapsed = time.time() - start_time
            result = {
                "puzzle_id": puzzle_id_str,
                "success": False,
                "error": f"Agent returned error: {answer[:200]}",
                "raw_answer": answer,
                "elapsed_seconds": round(elapsed, 1),
            }
            print(f"API_ERROR ({elapsed:.0f}s)")
        else:
            # 解析有效答案
            predicted = parse_agent_answer(answer, task_type)
            eval_result = evaluate_answer(predicted, puzzle["solution"], task_type)

            elapsed = time.time() - start_time

            result = {
                "puzzle_id": puzzle_id_str,
                "success": True,
                "raw_answer": answer,
                "predicted": str(predicted),
                "ground_truth": str(puzzle["solution"]),
                "exact_match": eval_result.get("exact_match", False),
                "elapsed_seconds": round(elapsed, 1),
                **eval_result,
            }

            status = "OK" if eval_result.get("exact_match") else "WRONG"
            print(f"{status} ({elapsed:.0f}s) pred={predicted}")

    except Exception as e:
        elapsed = time.time() - start_time
        result = {
            "puzzle_id": puzzle_id_str,
            "success": False,
            "error": str(e),
            "elapsed_seconds": round(elapsed, 1),
        }
        print(f"ERROR ({elapsed:.0f}s) {e}")

    # 保存 metadata
    metadata_path = Path(log_dir) / "metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump({
            "puzzle_id": puzzle_id_str,
            "task_type": task_name,
            "level": level,
            "experiment": mode,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2, ensure_ascii=False)

    return result


def run_puzzles_parallel(
    puzzle_dirs: List[str],
    mode: str,
    task_type: TaskType,
    level: int,
    question_text: str,
    log_base_dir: str,
    result_path: Path,
    checkpoint_data: Dict[str, Any],
    workers: int,
    api_key: Optional[str],
    base_url: str,
    model_name: str,
) -> None:
    """
    并行运行 puzzles

    Args:
        puzzle_dirs: 所有 puzzle 目录列表
        mode: 实验模式
        task_type: 任务类型
        level: 难度等级
        question_text: 任务描述
        log_base_dir: 日志根目录
        result_path: 结果 JSON 路径
        checkpoint_data: 断点数据
        workers: 并发 worker 数量
        api_key: API key
        base_url: API base URL
        model_name: 模型名称
    """
    # 过滤已完成的 puzzles
    completed_ids = set(checkpoint_data["completed"])
    pending = []
    for puzzle_dir in puzzle_dirs:
        puzzle_path = Path(puzzle_dir)
        metadata_path = puzzle_path / "metadata.json"
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        puzzle_id = metadata.get("puzzle_id", puzzle_path.name)
        puzzle_id_str = f"puzzle_{puzzle_id:04d}" if isinstance(puzzle_id, int) else str(puzzle_id)
        if puzzle_id_str not in completed_ids:
            pending.append(puzzle_dir)

    if not pending:
        print(f"  All puzzles already completed")
        return

    print(f"  Running {len(pending)} puzzles with {workers} workers")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        # 提交所有任务
        futures = {
            executor.submit(
                worker_run_puzzle,
                puzzle_dir,
                mode,
                task_type,
                level,
                question_text,
                log_base_dir,
                api_key,
                base_url,
                model_name,
            ): puzzle_dir
            for puzzle_dir in pending
        }

        # 收集结果
        for future in as_completed(futures):
            result = future.result()
            puzzle_id = result["puzzle_id"]

            # 线程安全更新 checkpoint
            with checkpoint_lock:
                checkpoint_data["results"][puzzle_id] = result
                # 仅真正成功时才标记为 completed（失败的保留在 results 中供调试）
                if result.get("success", False):
                    checkpoint_data["completed"].append(puzzle_id)
                update_summary(checkpoint_data)
                save_checkpoint(result_path, checkpoint_data)


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Run experiments: Agent System vs Baselines")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["agent_system", "interleave_baseline", "text_only_baseline",
                 "four_step_no_action1_baseline", "four_step_no_action3_baseline"],
        required=True,
        help="Experiment mode",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=["rushhour", "form-board"],
        help="Task types to test",
    )
    parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=[2, 3],
        help="Difficulty levels",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-3.1-flash-image-preview",
        help="Model name",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key (default: from OPENAI_API_KEY env var)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://api.chatanywhere.tech/v1",
        help="API base URL",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Results directory (default: eval/results/{mode})",
    )
    parser.add_argument(
        "--logs-dir",
        type=str,
        default=None,
        help="Logs directory (default: eval/logs/{mode})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel workers (default: 4)",
    )

    args = parser.parse_args()

    # 设置目录
    mode = args.mode
    results_dir = Path(args.results_dir) if args.results_dir else Path(f"eval/results/{mode}")
    logs_dir = Path(args.logs_dir) if args.logs_dir else Path(f"eval/logs/{mode}")
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # 创建 runner
    runner = create_runner(mode, args.api_key, args.base_url, args.model)

    print(f"\n{'='*70}")
    print(f"Experiment: {mode}")
    print(f"Model: {args.model}")
    print(f"Tasks: {args.tasks}")
    print(f"Levels: {args.levels}")
    print(f"Results: {results_dir}")
    print(f"Logs: {logs_dir}")
    print(f"{'='*70}\n")

    # 遍历每个 (task, level) 组合
    for task_str in args.tasks:
        task_type = TaskType(task_str)

        # 加载 question_text（按 mode 策略）
        question_text = get_question_text(task_type, mode)

        for level in args.levels:
            print(f"\n--- {task_str} level {level} ---")

            # 获取 puzzle 列表
            puzzle_dirs = get_puzzle_dirs(task_str, level)
            if not puzzle_dirs:
                print(f"  No puzzles found, skipping")
                continue

            print(f"  Found {len(puzzle_dirs)} puzzles")

            # 加载断点
            result_file = f"{task_str}_level_{level}.json"
            result_path = results_dir / result_file
            checkpoint = load_checkpoint(result_path)

            # 更新 checkpoint 元信息
            checkpoint["experiment"] = mode
            checkpoint["task"] = task_str
            checkpoint["level"] = level
            checkpoint["model"] = args.model

            # 自动校验：对比磁盘日志修正虚假完成
            if len(checkpoint["completed"]) > 0:
                reconcile_checkpoint(checkpoint, str(logs_dir), task_type, level)

            already_done = len(checkpoint["completed"])
            if already_done > 0:
                print(f"  Resuming: {already_done} truly completed")

            # 并行运行 puzzles（使用 ThreadPoolExecutor）
            run_puzzles_parallel(
                puzzle_dirs=puzzle_dirs,
                mode=mode,
                task_type=task_type,
                level=level,
                question_text=question_text,
                log_base_dir=str(logs_dir),
                result_path=result_path,
                checkpoint_data=checkpoint,
                workers=args.workers,
                api_key=args.api_key,
                base_url=args.base_url,
                model_name=args.model,
            )

            # 打印本组结果
            summary = checkpoint["summary"]
            print(f"\n  Result: {summary['correct']}/{summary['total']} = {summary['accuracy']:.1%}")

    # ========================================================================
    # 最终汇总
    # ========================================================================
    print(f"\n\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"{'Experiment':<25} {'Task':<15} {'Level':<8} {'Accuracy':<10}")
    print("-" * 60)

    for task_str in args.tasks:
        for level in args.levels:
            result_file = results_dir / f"{task_str}_level_{level}.json"
            if result_file.exists():
                with open(result_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                s = data["summary"]
                print(f"{mode:<25} {task_str:<15} {level:<8} {s['accuracy']:.1%} ({s['correct']}/{s['total']})")
            else:
                print(f"{mode:<25} {task_str:<15} {level:<8} N/A")

    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
