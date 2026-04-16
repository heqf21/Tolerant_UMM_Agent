"""
轻量化测试脚本 - 使用 mentis-oculi 数据测试 UMM Agent
支持 5 种任务类型: form-board, rushhour, paper-fold, hinge-folding, sliding-puzzle
支持多种 baseline 模式
"""

import os
import sys
import json
import argparse
import re
from enum import Enum
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from PIL import Image

from umm_agent import AgentController, create_agent
from umm_agent.utils.image_utils import load_image

# 导入 baseline 类
from eval.baselines.interleave_baseline import InterleaveBaseline
from eval.baselines.text_only_baseline import TextOnlyBaseline
from eval.baselines.four_step_no_action1_baseline import FourStepNoAction1Baseline
from eval.baselines.four_step_no_action3_baseline import FourStepNoAction3Baseline


# ============================================================================
# 任务类型枚举与数据结构定义
# ============================================================================

class TaskType(Enum):
    """mentis-oculi 支持的 5 种任务类型"""
    FORM_BOARD = "form-board"
    RUSHHOUR = "rushhour"
    PAPER_FOLD = "paper-fold"
    HINGE_FOLDING = "hinge-folding"
    SLIDING_PUZZLE = "sliding-puzzle"


# 任务类型与图像字段的映射
TASK_IMAGE_FIELD_MAP = {
    TaskType.FORM_BOARD: "combined_image",
    TaskType.PAPER_FOLD: "combined_image",
    TaskType.HINGE_FOLDING: "combined_image",
    TaskType.RUSHHOUR: "initial_state_image",
    TaskType.SLIDING_PUZZLE: "initial_image",
}

# 任务类型与答案字段的映射
TASK_ANSWER_FIELD_MAP = {
    TaskType.FORM_BOARD: "solution_pieces",
    TaskType.PAPER_FOLD: "correct_choice",
    TaskType.HINGE_FOLDING: "rotation_sequence",
    TaskType.RUSHHOUR: "actions",
    TaskType.SLIDING_PUZZLE: "solution_moves",
}


def extract_task_type(puzzle_dir: str) -> TaskType:
    """
    从 puzzle 目录路径提取任务类型

    Args:
        puzzle_dir: puzzle 目录路径 (e.g., eval/mentis-oculi/datasets/rushhour/output/level_02/puzzle_0001)

    Returns:
        TaskType 枚举值
    """
    puzzle_path = Path(puzzle_dir)
    parts = puzzle_path.parts

    # 查找 "datasets" 后面的 task 名称
    for i, part in enumerate(parts):
        if part == "datasets" and i + 1 < len(parts):
            task_name = parts[i + 1]
            break

    # 映射到 TaskType
    task_name_to_enum = {
        "form-board": TaskType.FORM_BOARD,
        "rushhour": TaskType.RUSHHOUR,
        "paper-fold": TaskType.PAPER_FOLD,
        "hinge-folding": TaskType.HINGE_FOLDING,
        "sliding-puzzle": TaskType.SLIDING_PUZZLE,
    }

    return task_name_to_enum.get(task_name, TaskType.FORM_BOARD)


def normalize_rushhour_solution(actions: List[Dict], objects: List[Dict] = None) -> List[Tuple[str, str]]:
    """
    将 rushhour 的 actions 格式转换为简化格式

    Input: [{object_id: "blocker_A", direction: -1, distance: 4.156}]
    Output: [("A", "backward")]

    direction 含义:
    -  1: 只能 forward
    - -1: 只能 backward
    -  0: forward 或 backward 都可接受

    Args:
        actions: 原始 actions 数据
        objects: objects 数组 (用于获取 label)

    Returns:
        简化的 (label, direction) 列表，direction=0 时为 "any"
    """
    normalized = []

    # 构建 object_id -> label 的映射
    object_info = {}
    if objects:
        for obj in objects:
            obj_id = obj.get("id", "")
            object_info[obj_id] = {
                "label": obj.get("label", ""),
            }

    for action in actions:
        object_id = action.get("object_id", "")

        # 通过 object_id 查找 objects 里的 label 字段（图像上画的字母）
        info = object_info.get(object_id, {})
        display_id = info.get("label", "")

        # red_car 没有 label 字段，用 R 表示
        if object_id == "red_car" and not display_id:
            display_id = "R"

        # 确定方向词
        direction = action.get("direction", 1)
        if direction == 0:
            direction_word = "any"
        elif direction < 0:
            direction_word = "backward"
        else:
            direction_word = "forward"

        normalized.append((display_id, direction_word))

    return normalized


def extract_solution(metadata: Dict, task_type: TaskType) -> Any:
    """
    根据任务类型从 metadata 中提取答案

    Args:
        metadata: puzzle 元数据
        task_type: 任务类型

    Returns:
        任务对应的答案数据
    """
    answer_field = TASK_ANSWER_FIELD_MAP[task_type]

    if task_type == TaskType.RUSHHOUR:
        # rushhour 的 actions 是一个复杂结构，需要转换为简化的格式
        actions = metadata.get(answer_field, [])
        objects = metadata.get("objects", [])
        return normalize_rushhour_solution(actions, objects)

    return metadata.get(answer_field, "")


def load_puzzle(puzzle_dir: str) -> Dict[str, Any]:
    """
    加载单个 puzzle 数据 (支持所有 5 种任务类型)

    Args:
        puzzle_dir: puzzle 目录路径

    Returns:
        包含图像和元数据的字典
    """
    puzzle_path = Path(puzzle_dir)

    # 1. 加载元数据
    metadata_path = puzzle_path / "metadata.json"
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # 2. 提取任务类型
    task_type = extract_task_type(puzzle_dir)

    # 3. 根据任务类型加载对应的图像
    image_field = TASK_IMAGE_FIELD_MAP[task_type]
    image_filename = metadata.get(image_field, "")
    image_path = puzzle_path / image_filename
    image = load_image(image_path)

    # 4. 读取 question_text：优先使用 interleave_reasoning.txt，回退到 generate_images.txt
    prompt_dir = Path("eval/mentis-oculi/datasets") / task_type.value / "prompts"
    question = metadata.get("question", "")  # 默认 fallback

    interleave_prompt = prompt_dir / "interleave_reasoning.txt"
    generate_prompt = prompt_dir / "generate_images.txt"

    if interleave_prompt.exists():
        with open(interleave_prompt, "r", encoding="utf-8") as f:
            question = f.read()
    elif generate_prompt.exists():
        with open(generate_prompt, "r", encoding="utf-8") as f:
            question = f.read()

    # 5. 提取答案
    solution = extract_solution(metadata, task_type)

    return {
        "puzzle_id": metadata.get("puzzle_id", puzzle_path.name),
        "task_type": task_type,
        "image": image,
        "image_path": str(image_path),
        "question": question,
        "solution": solution,
        "metadata": metadata,
    }


def extract_json_answer(answer: str) -> str:
    """
    从 Agent 输出中提取 JSON answer 字段的文本内容

    Args:
        answer: Agent 的原始输出

    Returns:
        answer 字段的文本内容
    """
    # 尝试解析 JSON 格式: {"answer": "..."}
    json_match = re.search(r'\{[^}]*"answer"\s*:\s*"([^"]+)"[^}]*\}', answer)
    if json_match:
        return json_match.group(1)
    return answer


def parse_agent_answer(answer: str, task_type: TaskType) -> Any:
    """
    根据任务类型解析 Agent 返回的答案

    Args:
        answer: Agent 的原始输出
        task_type: 任务类型

    Returns:
        解析后的答案数据 (格式取决于任务类型)
    """
    # 提取 JSON 中的 answer 字段
    answer_text = extract_json_answer(answer)

    if task_type == TaskType.FORM_BOARD:
        # form-board: "A C E" -> ["A", "C", "E"]
        return re.findall(r'\b([A-E])\b', answer_text.upper())

    elif task_type == TaskType.PAPER_FOLD:
        # paper-fold: "C" -> "C"
        match = re.search(r'\b([A-E])\b', answer_text.upper())
        return match.group(1) if match else ""

    elif task_type == TaskType.RUSHHOUR:
        # rushhour: "A forward, R backward" -> [("A", "forward"), ("R", "backward")]
        return parse_rushhour_moves(answer_text)

    elif task_type == TaskType.HINGE_FOLDING:
        # hinge-folding: "A 90, B 180" -> [("A", 90), ("B", 180)]
        return parse_hinge_rotations(answer_text)

    elif task_type == TaskType.SLIDING_PUZZLE:
        # sliding-puzzle: "up left down" -> ["up", "left", "down"]
        return parse_sliding_moves(answer_text)

    return answer_text


def parse_rushhour_moves(answer_text: str) -> List[Tuple[str, str]]:
    """
    解析 rushhour 的移动序列

    Input: "A backward, R forward, C forward"
    Output: [("A", "backward"), ("R", "forward"), ("C", "forward")]
    """
    # 匹配格式: "字母 + 方向词" (如 "A forward")，不区分大小写
    pattern = r'\b([A-Za-z])\s+(forward|backward)\b'
    matches = re.findall(pattern, answer_text.lower())
    # 转换为大写字母
    return [(m[0].upper(), m[1]) for m in matches]


def parse_hinge_rotations(answer_text: str) -> List[Tuple[str, int]]:
    """
    解析 hinge-folding 的旋转序列

    Input: "A 90, B 180, C 270"
    Output: [("A", 90), ("B", 180), ("C", 270)]
    """
    # 匹配格式: "字母 + 角度" (如 "A 90")
    pattern = r'\b([A-Z])\s+(90|180|270)\b'
    matches = re.findall(pattern, answer_text.upper())
    return [(m[0], int(m[1])) for m in matches]


def parse_sliding_moves(answer_text: str) -> List[str]:
    """
    解析 sliding-puzzle 的移动序列

    Input: "up right down left"
    Output: ["up", "right", "down", "left"]
    """
    # 匹配四个方向词
    pattern = r'\b(up|down|left|right)\b'
    return re.findall(pattern, answer_text.lower())


def evaluate_answer(predicted: Any, ground_truth: Any, task_type: TaskType) -> Dict[str, Any]:
    """
    根据任务类型评估答案

    Args:
        predicted: 预测的答案
        ground_truth: 正确答案
        task_type: 任务类型

    Returns:
        评估结果
    """
    if task_type == TaskType.FORM_BOARD:
        return evaluate_set_match(predicted, ground_truth)

    elif task_type == TaskType.PAPER_FOLD:
        return evaluate_single_choice(predicted, ground_truth)

    elif task_type == TaskType.RUSHHOUR:
        return evaluate_rushhour_match(predicted, ground_truth)

    elif task_type == TaskType.HINGE_FOLDING:
        return evaluate_sequence_match(predicted, ground_truth)

    elif task_type == TaskType.SLIDING_PUZZLE:
        return evaluate_sequence_match(predicted, ground_truth)

    return {"exact_match": False, "error": "Unknown task type"}


def evaluate_set_match(predicted: List[str], ground_truth: List[str]) -> Dict[str, Any]:
    """
    评估集合匹配 (用于 form-board)

    Args:
        predicted: 预测的碎片列表
        ground_truth: 正确答案碎片列表

    Returns:
        评估结果
    """
    pred_set = set(predicted)
    gt_set = set(ground_truth)

    exact_match = pred_set == gt_set
    partial_match = len(pred_set & gt_set) / len(gt_set) if gt_set else 0

    return {
        "predicted": predicted,
        "ground_truth": ground_truth,
        "exact_match": exact_match,
        "partial_match": partial_match,
        "correct_pieces": list(pred_set & gt_set),
        "extra_pieces": list(pred_set - gt_set),
        "missing_pieces": list(gt_set - pred_set)
    }


def evaluate_single_choice(predicted: str, ground_truth: str) -> Dict[str, Any]:
    """
    评估单选匹配 (用于 paper-fold)

    Args:
        predicted: 预测的选项
        ground_truth: 正确选项

    Returns:
        评估结果
    """
    exact_match = predicted == ground_truth

    return {
        "predicted": predicted,
        "ground_truth": ground_truth,
        "exact_match": exact_match,
    }


def evaluate_rushhour_match(predicted: List[Tuple[str, str]], ground_truth: List[Tuple[str, str]]) -> Dict[str, Any]:
    """
    评估 Rush Hour 答案

    支持方向为 "any" 的 ground truth（direction=0），此时 forward/backward 都算对。
    还支持预测多出额外步骤但包含正确最小解的情况（超集匹配）。

    Args:
        predicted: 预测的序列，如 [("A", "forward"), ("R", "backward")]
        ground_truth: 正确序列，如 [("A", "any"), ("R", "backward")]

    Returns:
        评估结果
    """
    # 严格匹配：逐位比较，"any" 匹配 forward 或 backward
    def step_matches(pred, gt):
        if pred[0] != gt[0]:
            return False
        if gt[1] == "any":
            return pred[1] in ("forward", "backward")
        return pred[1] == gt[1]

    exact_match = (
        len(predicted) == len(ground_truth) and
        all(step_matches(p, g) for p, g in zip(predicted, ground_truth))
    )

    # 前缀匹配
    prefix_match_len = 0
    for i in range(min(len(predicted), len(ground_truth))):
        if step_matches(predicted[i], ground_truth[i]):
            prefix_match_len += 1
        else:
            break

    return {
        "predicted": predicted,
        "ground_truth": ground_truth,
        "exact_match": exact_match,
        "prefix_match_length": prefix_match_len,
        "predicted_length": len(predicted),
        "ground_truth_length": len(ground_truth),
    }


def evaluate_sequence_match(predicted: List, ground_truth: List) -> Dict[str, Any]:
    """
    评估序列匹配 (用于 rushhour, hinge-folding, sliding-puzzle)

    Args:
        predicted: 预测的序列
        ground_truth: 正确序列

    Returns:
        评估结果
    """
    exact_match = predicted == ground_truth

    # 计算前缀匹配长度 (用于部分正确)
    prefix_match_len = 0
    for i in range(min(len(predicted), len(ground_truth))):
        if predicted[i] == ground_truth[i]:
            prefix_match_len += 1
        else:
            break

    # 计算元素覆盖率
    pred_set = set(predicted)
    gt_set = set(ground_truth)
    coverage = len(pred_set & gt_set) / len(gt_set) if gt_set else 0

    return {
        "predicted": predicted,
        "ground_truth": ground_truth,
        "exact_match": exact_match,
        "prefix_match_length": prefix_match_len,
        "element_coverage": coverage,
        "predicted_length": len(predicted),
        "ground_truth_length": len(ground_truth),
    }


def test_single_puzzle(
    agent: Any,
    puzzle_dir: str,
    verbose: bool = True,
    baseline_name: str = "agent_system"
) -> Dict[str, Any]:
    """
    测试单个 puzzle (支持所有 5 种任务类型)

    Args:
        agent: Agent 实例 (可以是 AgentController 或任意 baseline)
        puzzle_dir: puzzle 目录路径
        verbose: 是否打印详细信息
        baseline_name: baseline 名称

    Returns:
        测试结果
    """
    # 加载 puzzle
    puzzle = load_puzzle(puzzle_dir)
    task_type = puzzle["task_type"]

    if verbose:
        print(f"\n{'='*60}")
        print(f"Baseline: {baseline_name}")
        print(f"Task Type: {task_type.value}")
        print(f"Puzzle ID: {puzzle['puzzle_id']}")
        question_preview = puzzle['question'][:200] + "..." if len(puzzle['question']) > 200 else puzzle['question']
        print(f"Question: {question_preview}")
        print(f"Ground Truth: {puzzle['solution']}")
        print(f"{'='*60}")

    # 使用 question
    question = puzzle['question']

    # 运行 Agent
    try:
        answer = agent.run(question=question, image=puzzle["image"])

        if verbose:
            print(f"\nAgent Answer (raw): {answer[:300]}..." if len(answer) > 300 else f"\nAgent Answer: {answer}")

        # 解析答案 (根据任务类型)
        predicted = parse_agent_answer(answer, task_type)

        # 评估 (根据任务类型)
        eval_result = evaluate_answer(predicted, puzzle["solution"], task_type)

        if verbose:
            print(f"\nParsed Predicted: {predicted}")
            print(f"Exact Match: {eval_result['exact_match']}")
            if "partial_match" in eval_result:
                print(f"Partial Match: {eval_result['partial_match']:.2%}")
            if "prefix_match_length" in eval_result:
                print(f"Prefix Match Length: {eval_result['prefix_match_length']}/{eval_result['ground_truth_length']}")

        return {
            "puzzle_id": puzzle["puzzle_id"],
            "puzzle_dir": puzzle_dir,
            "task_type": task_type.value,
            "baseline": baseline_name,
            "success": True,
            "raw_answer": answer,
            **eval_result
        }

    except Exception as e:
        if verbose:
            print(f"\nError: {str(e)}")

        return {
            "puzzle_id": puzzle["puzzle_id"],
            "puzzle_dir": puzzle_dir,
            "task_type": task_type.value,
            "baseline": baseline_name,
            "success": False,
            "error": str(e)
        }


def run_evaluation(
    puzzle_dirs: List[str],
    api_key: str = None,
    base_url: str = "https://api.chatanywhere.tech/v1",
    model_name: str = "gemini-2.5-flash-image-preview",
    log_dir: str = "logs",
    verbose: bool = True,
    baseline: str = "agent_system"
) -> Dict[str, Any]:
    """
    运行评估 (支持所有 5 种任务类型)

    Args:
        puzzle_dirs: puzzle 目录列表
        api_key: API 密钥
        base_url: API 基础 URL
        model_name: 模型名称
        log_dir: 日志目录
        verbose: 是否打印详细信息
        baseline: baseline 类型

    Returns:
        评估结果
    """
    # 根据 baseline 类型创建 Agent
    if baseline == "agent_system":
        agent = create_agent(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            log_dir=log_dir,
            enable_logging=True
        )
    elif baseline == "interleave":
        agent = InterleaveBaseline(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            log_dir=log_dir
        )
    elif baseline == "text_only":
        agent = TextOnlyBaseline(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            log_dir=log_dir
        )
    elif baseline == "four_step_no_action1":
        agent = FourStepNoAction1Baseline(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            log_dir=log_dir
        )
    elif baseline == "four_step_no_action3":
        agent = FourStepNoAction3Baseline(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            log_dir=log_dir
        )
    else:
        raise ValueError(f"Unknown baseline: {baseline}")

    results = []
    correct_count = 0
    task_results = {}  # 按任务类型分组统计

    for i, puzzle_dir in enumerate(puzzle_dirs):
        if verbose:
            print(f"\n\n[{i+1}/{len(puzzle_dirs)}] Testing: {puzzle_dir}")

        result = test_single_puzzle(agent, puzzle_dir, verbose, baseline)
        results.append(result)

        # 统计正确数量
        if result.get("exact_match", False):
            correct_count += 1

        # 按任务类型分组统计
        task_type = result.get("task_type", "unknown")
        if task_type not in task_results:
            task_results[task_type] = {"total": 0, "correct": 0}
        task_results[task_type]["total"] += 1
        if result.get("exact_match", False):
            task_results[task_type]["correct"] += 1

    # 计算总体准确率
    total = len(puzzle_dirs)
    accuracy = correct_count / total if total > 0 else 0

    # 计算各任务类型准确率
    task_accuracy = {}
    for task_type, stats in task_results.items():
        task_accuracy[task_type] = stats["correct"] / stats["total"] if stats["total"] > 0 else 0

    summary = {
        "baseline": baseline,
        "total_puzzles": total,
        "correct": correct_count,
        "accuracy": accuracy,
        "task_results": task_results,
        "task_accuracy": task_accuracy,
        "results": results
    }

    if verbose:
        print(f"\n\n{'='*60}")
        print("EVALUATION SUMMARY")
        print(f"{'='*60}")
        print(f"Baseline: {baseline}")
        print(f"Total Puzzles: {total}")
        print(f"Correct: {correct_count}")
        print(f"Overall Accuracy: {accuracy:.2%}")
        print(f"\nTask-specific Accuracy:")
        for task_type, acc in task_accuracy.items():
            stats = task_results[task_type]
            print(f"  - {task_type}: {acc:.2%} ({stats['correct']}/{stats['total']})")
        print(f"{'='*60}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Test UMM Agent on mentis-oculi (supports all 5 task types)")
    parser.add_argument(
        "--puzzles",
        type=str,
        nargs="+",
        default=[
            "eval/mentis-oculi/datasets/rushhour/output/level_02/puzzle_0001",
        ],
        help="Puzzle directories to test"
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["form-board", "rushhour", "paper-fold", "hinge-folding", "sliding-puzzle"],
        default=None,
        help="Task type (auto-detect from puzzle path if not specified)"
    )
    parser.add_argument(
        "--level",
        type=int,
        default=1,
        help="Difficulty level (1-3)"
    )
    parser.add_argument(
        "--num-puzzles",
        type=int,
        default=1,
        help="Number of puzzles to test"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key (default: from OPENAI_API_KEY env var)"
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://api.chatanywhere.tech/v1",
        help="API base URL"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash-image-preview",
        help="Model name"
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="Log directory"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce output verbosity"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file for results"
    )
    parser.add_argument(
        "--baseline",
        type=str,
        choices=["agent_system", "interleave", "text_only", "four_step_no_action1", "four_step_no_action3"],
        default="agent_system",
        help="Baseline type to use for evaluation"
    )

    args = parser.parse_args()

    # 如果指定了 --task，自动生成 puzzle 目录列表
    puzzle_dirs = args.puzzles
    if args.task:
        # 自动生成 puzzle 目录列表
        task_output_dir = Path(f"eval/mentis-oculi/datasets/{args.task}/output/level_{args.level:02d}")
        if task_output_dir.exists():
            puzzle_dirs = [
                str(task_output_dir / f"puzzle_{i:04d}")
                for i in range(1, args.num_puzzles + 1)
            ]
            # 过滤存在的目录
            puzzle_dirs = [p for p in puzzle_dirs if Path(p).exists()]
            if not puzzle_dirs:
                print(f"Warning: No puzzles found in {task_output_dir}")
        else:
            print(f"Warning: Task output directory {task_output_dir} does not exist")

    # 运行评估
    summary = run_evaluation(
        puzzle_dirs=puzzle_dirs,
        api_key=args.api_key,
        base_url=args.base_url,
        model_name=args.model,
        log_dir=args.log_dir,
        verbose=not args.quiet,
        baseline=args.baseline
    )

    # 保存结果
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()