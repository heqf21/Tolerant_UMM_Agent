"""
UMM Agent Logger - 多行可读格式记录 Agent 运行过程

每个 action 占多行，长文本按 chunk_size 字符分块显示，便于直接阅读。
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

from PIL import Image

from .image_utils import save_image

# 长文本分块的字符数
CHUNK_SIZE = 100


class AgentLogger:
    """
    Agent 日志记录器（多行可读格式）

    每次运行创建一个独立的日志目录，所有事件记录到 trace.log 文件中。
    """

    def __init__(self, log_dir: str = "logs", run_name: Optional[str] = None):
        """
        初始化日志记录器

        Args:
            log_dir: 日志根目录
            run_name: 运行名称，如果不提供则自动生成
        """
        self.log_dir = Path(log_dir)

        # 生成运行目录名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_name = run_name or f"run_{timestamp}"
        self.run_dir = self.log_dir / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # 创建图像子目录
        self.images_dir = self.run_dir / "images"
        self.images_dir.mkdir(exist_ok=True)

        # 日志文件路径
        self.trace_file = self.run_dir / "trace.log"
        self.metadata_file = self.run_dir / "metadata.json"
        self.final_answer_file = self.run_dir / "final_answer.txt"

        # 元数据
        self.metadata: Dict[str, Any] = {}
        self.action_count = 0
        self.step_count = 0  # RVH 步骤计数（用于图片命名）
        self.retry_count = 0  # 当前步骤的重试计数
        self.pending_image_path: Optional[str] = None  # 最新生成的图片路径（等待 action_3 决策）

        # 初始化 trace.log 文件
        self.trace_file.touch(exist_ok=True)

    # ================================================================
    # 文本分块辅助方法
    # ================================================================

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE) -> List[str]:
        """将长文本按 chunk_size 切分成多段（先将换行符转义以免破坏日志行结构）"""
        if not text:
            return []
        # 将换行符转义为 \\n，保持日志行结构
        text = text.replace("\n", "\\n")
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    def _format_chunks(self, label: str, text: str) -> str:
        """格式化一个长文本字段为多行 chunk"""
        chunks = self._chunk_text(text)
        if not chunks:
            return f"[{label}]\n  (empty)"
        lines = [f"[{label}]"]
        for i, chunk in enumerate(chunks, 1):
            lines.append(f"  chunk_{i}: {chunk}")
        return "\n".join(lines)

    # ================================================================
    # 事件格式化方法
    # ================================================================

    def _format_event(self, event: Dict[str, Any]) -> str:
        """将事件格式化为可读的多行文本"""
        event_type = event.get("type", "unknown")

        if event_type == "action":
            return self._format_action_event(event)
        elif event_type == "start":
            return self._format_start_event(event)
        elif event_type == "answer":
            return self._format_answer_event(event)
        elif event_type == "error":
            return self._format_error_event(event)
        else:
            return json.dumps(event, ensure_ascii=False, indent=2)

    def _format_start_event(self, event: Dict[str, Any]) -> str:
        """格式化 start 事件"""
        lines = ["========== start =========="]
        lines.append(f"[timestamp] {event.get('timestamp', '')}")
        if event.get("input_image"):
            lines.append(f"[input_image] {event['input_image']}")
        lines.append(self._format_chunks("question", event.get("question", "")))
        config = event.get("config", {})
        if config:
            lines.append(f"[config] {json.dumps(config, ensure_ascii=False)}")
        return "\n".join(lines)

    def _format_action_event(self, event: Dict[str, Any]) -> str:
        """格式化 action 事件（最核心的格式化）"""
        name = event.get("name", "unknown")
        lines = [f"========== {name} =========="]
        lines.append(f"[timestamp] {event.get('timestamp', '')}")

        # api_input
        api_input = event.get("api_input", {})
        method = api_input.get("method", "")
        lines.append(f"[api_method] {method}")

        # image_map
        image_map = api_input.get("image_map", {})
        if image_map:
            lines.append("[image_map]")
            for key, path in image_map.items():
                lines.append(f"  {key} -> {path}")

        # system_prompt
        if api_input.get("system_prompt"):
            lines.append(self._format_chunks("system_prompt", api_input["system_prompt"]))

        # user_prompt
        if api_input.get("user_prompt"):
            lines.append(self._format_chunks("user_prompt", api_input["user_prompt"]))

        # prompt_text (用于 image_generate)
        if api_input.get("prompt_text"):
            lines.append(self._format_chunks("prompt_text", api_input["prompt_text"]))

        # output_text
        if event.get("output_text"):
            lines.append(self._format_chunks("output_text", event["output_text"]))

        # output_image
        if event.get("output_image"):
            lines.append(f"[output_image] {event['output_image']}")

        # extra_data
        if event.get("extra_data"):
            extra_str = json.dumps(event["extra_data"], ensure_ascii=False)
            lines.append(self._format_chunks("extra_data", extra_str))

        return "\n".join(lines)

    def _format_answer_event(self, event: Dict[str, Any]) -> str:
        """格式化 answer 事件"""
        lines = ["========== answer =========="]
        lines.append(f"[timestamp] {event.get('timestamp', '')}")
        lines.append(f"[success] {event.get('success', '')}")
        lines.append(self._format_chunks("answer", event.get("answer", "")))
        return "\n".join(lines)

    def _format_error_event(self, event: Dict[str, Any]) -> str:
        """格式化 error 事件"""
        lines = ["========== error =========="]
        lines.append(f"[timestamp] {event.get('timestamp', '')}")
        if event.get("action_name"):
            lines.append(f"[action_name] {event['action_name']}")
        lines.append(self._format_chunks("error_message", event.get("error_message", "")))
        return "\n".join(lines)

    # ================================================================
    # 写入方法
    # ================================================================

    def _append_event(self, event: Dict[str, Any]) -> None:
        """格式化事件并追加到 trace.log"""
        lines = self._format_event(event)
        with open(self.trace_file, "a", encoding="utf-8") as f:
            f.write(lines + "\n\n")

    def _save_image(self, image: Image.Image, name: str) -> str:
        """
        保存图片并返回相对路径

        Args:
            image: PIL Image
            name: 图片文件名（如 "input.png", "step_1.png"）

        Returns:
            相对路径（如 "images/input.png"）
        """
        path = self.images_dir / name
        save_image(image, path)
        return f"images/{name}"

    # ================================================================
    # 公共接口
    # ================================================================

    def log_start(
        self,
        question_text: str,
        input_image: Optional[Image.Image] = None,
        config: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        记录运行开始

        Args:
            question_text: 任务问题
            input_image: 输入图像
            config: 配置信息
        """
        self.metadata = {
            "start_time": datetime.now().isoformat(),
            "question_text": question_text,
            "config": config or {}
        }

        # 保存输入图像（固定名称 input.png）
        input_image_path = None
        if input_image:
            input_image_path = self._save_image(input_image, "input.png")
            self.metadata["input_image"] = input_image_path

        # 记录 start 事件
        event = {
            "type": "start",
            "timestamp": datetime.now().isoformat(),
            "question": question_text,
            "input_image": input_image_path,
            "config": config or {}
        }
        self._append_event(event)
        self._save_metadata()

    def log_action(
        self,
        action_name: str,
        # API 输入（完整记录）
        api_method: str,
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
        image_map: Optional[Dict[str, Image.Image]] = None,
        prompt_text: Optional[str] = None,
        # 模型输出
        output_text: Optional[str] = None,
        output_image: Optional[Image.Image] = None,
        extra_data: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        记录一个 Action 的执行（包含完整的 API 输入）

        Args:
            action_name: Action 名称 (action_0, action_1, action_2_attempt_1, ...)
            api_method: API 方法 ("text_call_interleaved" 或 "image_generate")
            system_prompt: 系统提示（text_call_interleaved 需要）
            user_prompt: 用户提示（text_call_interleaved 需要）
            image_map: 图像映射（text_call_interleaved 需要）
            prompt_text: 完整指令（image_generate 需要）
            output_text: 模型输出文本
            output_image: 模型输出图像
            extra_data: 额外数据（如 Action 3 的 JSON）
        """
        self.action_count += 1
        timestamp = datetime.now().isoformat()

        # 构建 api_input 对象
        api_input = {"method": api_method}

        # 图片路径记录
        image_paths: Dict[str, str] = {}

        if api_method == "text_call_interleaved":
            # 记录 text_call_interleaved 的输入
            api_input["system_prompt"] = system_prompt
            api_input["user_prompt"] = user_prompt

            # 从 extra_data 获取 reference_index（用于 I_reference 路径映射）
            ref_index = (extra_data or {}).get("reference_index", None)

            # 保存 image_map 中的图片并记录路径
            if image_map:
                for key, img in image_map.items():
                    if key == "I_origin":
                        path = "images/input.png"
                    elif key.startswith("I_step_"):
                        path = f"images/step_{key.split('_')[2]}.png"
                    elif key == "I_new":
                        if self.pending_image_path:
                            path = self.pending_image_path
                        else:
                            continue
                    elif key == "I_reference":
                        # 根据 reference_index 映射到已保存的文件名
                        if ref_index == "I_origin":
                            path = "images/input.png"
                        elif ref_index and ref_index.startswith("I_step_"):
                            step_num = ref_index.split("_")[-1]
                            path = f"images/step_{step_num}.png"
                        else:
                            path = self._save_image(img, f"ref_{action_name}.png")
                    else:
                        path = self._save_image(img, f"{key}_{action_name}.png")
                    image_paths[key] = path

            api_input["image_map"] = image_paths

        elif api_method == "text_call":
            # 记录 text_call 的输入（用于 text_only baseline）
            api_input["system_prompt"] = system_prompt
            api_input["user_prompt"] = user_prompt

            # 保存 image_map 中的图片（只有 I_origin）
            if image_map:
                for key, img in image_map.items():
                    if key == "I_origin":
                        path = "images/input.png"
                    else:
                        path = self._save_image(img, f"{key}_{action_name}.png")
                    image_paths[key] = path
                api_input["image_map"] = image_paths

        elif api_method == "image_generate":
            # 记录 image_generate 的输入
            api_input["prompt_text"] = prompt_text

            # 从 extra_data 获取 reference_index，用于路径映射
            ref_index = (extra_data or {}).get("reference_index", "I_origin")

            # 保存 image_map 中的图片
            if image_map:
                for key, img in image_map.items():
                    if key == "I_reference":
                        # 根据 reference_index 映射到已保存的文件名
                        if ref_index == "I_origin":
                            path = "images/input.png"
                        elif ref_index.startswith("I_step_"):
                            step_num = ref_index.split("_")[-1]
                            path = f"images/step_{step_num}.png"
                        else:
                            path = self._save_image(img, f"{key}_{action_name}.png")
                    elif key.startswith("I_rejected_"):
                        # 错题本图片：failed_{step}_{retry}.png
                        retry_num = key.split("_")[-1]
                        path = f"images/failed_{self.step_count}_{retry_num}.png"
                        self._save_image(img, path.split("/")[-1])
                    else:
                        path = self._save_image(img, f"{key}_{action_name}.png")
                    image_paths[key] = path
                api_input["image_map"] = image_paths

        # 处理输出图片
        output_image_path = None
        if output_image:
            if "attempt" in action_name:
                temp_name = f"temp_{self.step_count + 1}.png"
                output_image_path = self._save_image(output_image, temp_name)
                self.pending_image_path = output_image_path
            elif action_name in ["action_2", "action_2_result"]:
                self.step_count += 1
                self.retry_count = 0
                output_image_path = self._save_image(output_image, f"step_{self.step_count}.png")
            else:
                output_image_path = self._save_image(output_image, f"{action_name}.png")

        # 记录 action 事件
        event = {
            "type": "action",
            "name": action_name,
            "timestamp": timestamp,
            "api_input": api_input,
            "output_text": output_text,
            "output_image": output_image_path
        }

        if extra_data:
            event["extra_data"] = extra_data

        self._append_event(event)

    def log_visualize_attempt(
        self,
        action_name: str,
        instruction: str,
        reference_image: Optional[Image.Image] = None,
        generated_image: Optional[Image.Image] = None,
        is_retry: bool = False
    ) -> None:
        """
        记录可视化尝试（Action 2）

        Args:
            action_name: Action 名称
            instruction: 生成指令
            reference_image: 参考图像
            generated_image: 生成的图像
            is_retry: 是否是重试
        """
        if is_retry:
            self.retry_count += 1

        api_input = {
            "method": "image_generate",
            "prompt_text": instruction,
        }

        # 处理生成的图片
        output_image_path = None
        if generated_image:
            if is_retry:
                output_image_path = self._save_image(generated_image, f"failed_{self.step_count}_{self.retry_count}.png")
            else:
                self.step_count += 1
                self.retry_count = 0
                output_image_path = self._save_image(generated_image, f"step_{self.step_count}.png")

        event = {
            "type": "action",
            "name": action_name,
            "timestamp": datetime.now().isoformat(),
            "api_input": api_input,
            "output_image": output_image_path
        }
        self._append_event(event)

    def accept_latest_image(self) -> None:
        """
        接受最新的图片（Action 3 决策为 ACCEPT）

        将待决策的图片重命名为 step_N.png
        """
        if self.pending_image_path:
            old_path = self.run_dir / self.pending_image_path
            if old_path.exists():
                self.step_count += 1
                self.retry_count = 0
                new_name = f"step_{self.step_count}.png"
                new_path = self.images_dir / new_name
                old_path.rename(new_path)
                self.pending_image_path = f"images/{new_name}"

    def reject_latest_image(self) -> None:
        """
        拒绝最新的图片（Action 3 决策为 REJECT）

        将待决策的图片重命名为 failed_N_retry.png
        """
        if self.pending_image_path:
            old_path = self.run_dir / self.pending_image_path
            if old_path.exists():
                self.retry_count += 1
                new_name = f"failed_{self.step_count}_{self.retry_count}.png"
                new_path = self.images_dir / new_name
                old_path.rename(new_path)
                self.pending_image_path = f"images/{new_name}"

    def get_latest_image_path(self) -> Optional[str]:
        """
        获取最新生成的图片路径（用于 Action 3 输入）

        Returns:
            图片的相对路径，如果没有待决策图片则返回 None
        """
        return self.pending_image_path

    def log_final_answer(self, answer: str, success: bool = True) -> None:
        """
        记录最终答案

        Args:
            answer: 最终答案
            success: 是否成功
        """
        self.metadata["end_time"] = datetime.now().isoformat()
        self.metadata["final_answer"] = answer
        self.metadata["success"] = success

        # 记录到 trace.log
        event = {
            "type": "answer",
            "timestamp": datetime.now().isoformat(),
            "answer": answer,
            "success": success
        }
        self._append_event(event)

        # 保存最终答案到单独文件
        with open(self.final_answer_file, "w", encoding="utf-8") as f:
            f.write(answer)

        self._save_metadata()

    def log_error(self, error_message: str, action_name: Optional[str] = None) -> None:
        """
        记录错误

        Args:
            error_message: 错误信息
            action_name: 发生错误的 Action
        """
        error_log = {
            "timestamp": datetime.now().isoformat(),
            "action_name": action_name,
            "error_message": error_message
        }

        if "errors" not in self.metadata:
            self.metadata["errors"] = []
        self.metadata["errors"].append(error_log)

        # 记录到 trace.log
        event = {
            "type": "error",
            "timestamp": error_log["timestamp"],
            "action_name": action_name,
            "error_message": error_message
        }
        self._append_event(event)
        self._save_metadata()

    def _save_metadata(self) -> None:
        """保存元数据到文件"""
        with open(self.metadata_file, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    def get_summary(self) -> Dict[str, Any]:
        """获取运行摘要"""
        return {
            "run_name": self.run_name,
            "run_dir": str(self.run_dir),
            "total_actions": self.action_count,
            "trace_file": str(self.trace_file),
            "metadata": self.metadata
        }


def create_logger(log_dir: str = "logs", run_name: Optional[str] = None) -> AgentLogger:
    """
    创建日志记录器的便捷函数

    Args:
        log_dir: 日志根目录
        run_name: 运行名称

    Returns:
        AgentLogger 实例
    """
    return AgentLogger(log_dir=log_dir, run_name=run_name)
