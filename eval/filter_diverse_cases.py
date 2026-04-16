#!/usr/bin/env python
"""
Rush Hour 数据多样性过滤脚本

使用 EVAL_MODEL 分析每个 Rush Hour 测试案例是否有多个有效解，
将有多样性的案例单独抽出供人工审核。

使用方式:
    # 分析所有 level
    python eval/filter_diverse_cases.py --output "eval/mentis-oculi/datasets/rushhour/diverse_cases.json"

    # 只分析某个 level
    python eval/filter_diverse_cases.py --level 2 --output "eval/mentis-oculi/datasets/rushhour/diverse_cases.json"
"""

import json
import os
import re
import sys
import base64
import argparse
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, List

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

from umm_agent.utils.image_utils import encode_image_to_base64

# 加载环境变量
load_dotenv(project_root / ".env")


@dataclass
class DiversityAnalysis:
    """单个测试案例的多样性分析结果"""
    puzzle_id: str
    level: int
    has_multiple_solutions: bool
    ground_truth: List[Dict[str, Any]]
    alternative_solutions: List[str]
    confidence: float
    reasoning: str


DIVERSITY_CHECK_SYSTEM_PROMPT = """You are an expert at analyzing Rush Hour puzzle solutions.

A Rush Hour puzzle involves moving vehicles on a grid to free the red car (R) so it can reach the exit.
Each vehicle has an arrow showing its forward direction. Vehicles can only move forward or backward along their axis.

Rules:
- FORWARD = move in the direction the arrow points
- BACKWARD = move in the opposite direction of the arrow
- A vehicle moves until it hits another vehicle, obstacle, or boundary
- Only one vehicle moves per action
- The goal is to move the red car (R) to the exit (green area)
"""


DIVERSITY_CHECK_PROMPT = """## Puzzle Information
- Exit location: {exit_info}
- Number of actions in ground truth: {num_actions}

## Vehicles
{vehicle_info}

## Ground Truth Solution
{ground_truth_formatted}

## Image of the initial puzzle state
See the attached image.

## Your Task
Analyze whether this puzzle has MULTIPLE valid solutions (i.e., different sequences of moves that all free the red car).

Key question: For each blocking vehicle in the ground truth, could it have moved in the OPPOSITE direction instead and still allowed the red car to exit?

Consider:
1. Can blocking vehicles move in different directions while still freeing the path?
2. Are there alternative vehicle orderings that work?
3. Is the ground truth the ONLY minimal solution?

## Output Format (Strict JSON)
{{
  "has_multiple_solutions": true/false,
  "alternative_solutions": ["description of alternative valid solutions, e.g., A forward instead of A backward"],
  "confidence": 0.0-1.0,
  "reasoning": "Brief explanation of why there are or aren't multiple solutions"
}}"""


def load_puzzle_metadata(puzzle_dir: Path) -> Optional[Dict[str, Any]]:
    """加载 puzzle 的 metadata.json"""
    metadata_path = puzzle_dir / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def format_exit_info(metadata: Dict) -> str:
    """格式化出口信息"""
    exits = metadata.get("board", {}).get("exits", [])
    if not exits:
        return "Unknown"
    exit_info = exits[0]
    return f"{exit_info.get('side', 'unknown')} side at position ({exit_info.get('x', 0):.1f}, {exit_info.get('y', 0):.1f})"


def format_vehicle_info(metadata: Dict) -> str:
    """格式化车辆信息"""
    objects = metadata.get("objects", [])
    lines = []
    for obj in objects:
        obj_id = obj.get("id", "unknown")
        label = obj.get("label", obj_id)
        color = obj.get("color_hex", "#FFF")
        pose = obj.get("pose", {})
        local_axis = obj.get("local_axis", [0, 0])
        drive = obj.get("drive_segment", {})

        # 计算可移动范围
        t_min = drive.get("t_min", 0)
        t_max = drive.get("t_max", 0)

        lines.append(
            f"- {label} ({obj_id}): color={color}, "
            f"pos=({pose.get('x', 0):.1f}, {pose.get('y', 0):.1f}), "
            f"forward_axis=({local_axis[0]:.2f}, {local_axis[1]:.2f}), "
            f"move_range=[{t_min:.1f}, {t_max:.1f}]"
        )
    return "\n".join(lines)


def format_ground_truth(metadata: Dict) -> str:
    """格式化 ground truth"""
    actions = metadata.get("actions", [])
    lines = []
    for i, action in enumerate(actions, 1):
        obj_id = action.get("object_id", "unknown")
        direction = action.get("direction", 0)
        distance = action.get("distance", 0)
        dir_word = "backward" if direction < 0 else "forward"
        lines.append(f"  Step {i}: {obj_id} {dir_word} (distance={distance:.2f})")
    return "\n".join(lines)


def normalize_ground_truth(actions: List[Dict]) -> List[Dict[str, Any]]:
    """将 ground truth 的 actions 标准化为简化的格式"""
    result = []
    for action in actions:
        obj_id = action.get("object_id", "")
        direction = action.get("direction", 1)
        dir_word = "backward" if direction < 0 else "forward"

        # 提取显示名
        if obj_id.startswith("blocker_"):
            display_id = obj_id.replace("blocker_", "").upper()
        elif obj_id == "red_car":
            display_id = "R"
        else:
            display_id = obj_id.upper()[:1]

        result.append({
            "object_id": obj_id,
            "display_id": display_id,
            "direction": dir_word,
            "distance": action.get("distance", 0)
        })
    return result


class DiversityFilter:
    """数据多样性过滤器"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.chatanywhere.tech/v1")
        self.model_name = model_name or os.getenv("EVAL_MODEL", "gemini-3-flash-preview")

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

    def analyze_puzzle(self, puzzle_dir: str) -> Optional[DiversityAnalysis]:
        """分析单个 puzzle 的多样性"""
        puzzle_path = Path(puzzle_dir)
        metadata = load_puzzle_metadata(puzzle_path)
        if not metadata:
            return None

        # 构建提示词
        prompt = DIVERSITY_CHECK_PROMPT.format(
            exit_info=format_exit_info(metadata),
            num_actions=metadata.get("num_actions", 0),
            vehicle_info=format_vehicle_info(metadata),
            ground_truth_formatted=format_ground_truth(metadata)
        )

        # 加载初始图像
        initial_image_path = puzzle_path / metadata.get("initial_state_image", "initial.png")
        images = []
        if initial_image_path.exists():
            img = Image.open(initial_image_path)
            base64_data = encode_image_to_base64(img)
            images.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{base64_data}"}
            })

        # 调用 LLM
        content = [{"type": "text", "text": prompt}] + images

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": DIVERSITY_CHECK_SYSTEM_PROMPT},
                    {"role": "user", "content": content}
                ],
                temperature=0.3,
                max_tokens=2048
            )
            response_text = response.choices[0].message.content
        except Exception as e:
            print(f"  API call failed: {e}")
            return None

        # 解析响应
        result = self._parse_response(response_text)

        return DiversityAnalysis(
            puzzle_id=str(metadata.get("puzzle_id", puzzle_path.name)),
            level=metadata.get("level", 0),
            has_multiple_solutions=result.get("has_multiple_solutions", False),
            ground_truth=normalize_ground_truth(metadata.get("actions", [])),
            alternative_solutions=result.get("alternative_solutions", []),
            confidence=result.get("confidence", 0.0),
            reasoning=result.get("reasoning", "")
        )

    def _parse_response(self, response: str) -> Dict:
        """解析 LLM 响应中的 JSON"""
        patterns = [
            r'\{[\s\S]*"has_multiple_solutions"[\s\S]*\}',
            r'```json\s*(\{[\s\S]*?\})\s*```',
            r'```\s*(\{[\s\S]*?\})\s*```',
        ]

        for pattern in patterns:
            match = re.search(pattern, response)
            if match:
                try:
                    json_str = match.group(1) if match.lastindex else match.group(0)
                    return json.loads(json_str)
                except (json.JSONDecodeError, IndexError):
                    continue
        return {"has_multiple_solutions": False, "alternative_solutions": [], "confidence": 0.0, "reasoning": "Failed to parse response"}

    def analyze_level(self, level_dir: str, verbose: bool = True) -> List[DiversityAnalysis]:
        """分析一个 level 的所有 puzzle"""
        level_path = Path(level_dir)
        puzzle_dirs = sorted([d for d in level_path.iterdir() if d.is_dir() and d.name.startswith("puzzle_")])

        results = []
        for i, puzzle_dir in enumerate(puzzle_dirs):
            if verbose:
                print(f"  [{i+1}/{len(puzzle_dirs)}] Analyzing {puzzle_dir.name}...")

            analysis = self.analyze_puzzle(str(puzzle_dir))
            if analysis:
                results.append(analysis)
                if verbose and analysis.has_multiple_solutions:
                    print(f"    -> DIVERSE: {analysis.reasoning[:80]}...")

        return results

    def analyze_all_levels(
        self,
        base_dir: str = "eval/mentis-oculi/datasets/rushhour/output",
        levels: Optional[List[int]] = None,
        verbose: bool = True
    ) -> List[DiversityAnalysis]:
        """分析所有 level"""
        base_path = Path(base_dir)
        all_results = []

        level_dirs = sorted([d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("level_")])

        for level_dir in level_dirs:
            level_num = int(level_dir.name.split("_")[1])
            if levels and level_num not in levels:
                continue

            if verbose:
                print(f"\nAnalyzing Level {level_num} ({level_dir.name})...")

            results = self.analyze_level(str(level_dir), verbose=verbose)
            all_results.extend(results)

        return all_results


def main():
    parser = argparse.ArgumentParser(description="Filter Rush Hour puzzles with diverse solutions")
    parser.add_argument(
        "--base-dir",
        type=str,
        default="eval/mentis-oculi/datasets/rushhour/output",
        help="Base directory for Rush Hour puzzle data"
    )
    parser.add_argument(
        "--level",
        type=int,
        nargs="+",
        default=None,
        help="Only analyze specific levels (e.g., --level 1 2 3)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval/mentis-oculi/datasets/rushhour/diverse_cases.json",
        help="Output file for diverse cases"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (default: from EVAL_MODEL env var)"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce output verbosity"
    )

    args = parser.parse_args()

    # 初始化过滤器
    filter_agent = DiversityFilter(model_name=args.model)

    # 执行分析
    results = filter_agent.analyze_all_levels(
        base_dir=args.base_dir,
        levels=args.level,
        verbose=not args.quiet
    )

    # 分离有多样性和无多样性的案例
    diverse_cases = [r for r in results if r.has_multiple_solutions]
    unique_cases = [r for r in results if not r.has_multiple_solutions]

    # 打印摘要
    print(f"\n{'='*60}")
    print("DIVERSITY ANALYSIS SUMMARY")
    print(f"{'='*60}")
    print(f"Total puzzles analyzed: {len(results)}")
    print(f"Puzzles with unique solution: {len(unique_cases)}")
    print(f"Puzzles with multiple solutions: {len(diverse_cases)}")

    if diverse_cases:
        print(f"\n--- Diverse Cases (need manual review) ---")
        for case in diverse_cases:
            gt_str = ", ".join([f"{a['display_id']} {a['direction']}" for a in case.ground_truth])
            print(f"  Level {case.level} Puzzle {case.puzzle_id}:")
            print(f"    Ground truth: {gt_str}")
            print(f"    Alternatives: {case.alternative_solutions}")
            print(f"    Reasoning: {case.reasoning[:100]}...")
            print()

    # 保存结果
    output = {
        "summary": {
            "total_analyzed": len(results),
            "unique_solution_count": len(unique_cases),
            "diverse_solution_count": len(diverse_cases),
        },
        "diverse_cases": [asdict(c) for c in diverse_cases],
        "unique_cases": [asdict(c) for c in unique_cases]
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()