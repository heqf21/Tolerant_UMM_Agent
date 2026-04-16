"""
LogParserAgent - 解析日志文件，提取结构化信息

纯技术性工作，不涉及 LLM 调用

适配新的 trace.log 格式（多行 chunk 格式）
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, Optional, List


@dataclass
class ActionRecord:
    """单个 Action 的记录"""
    action_number: int
    action_name: str
    timestamp: str
    api_method: Optional[str] = None  # 新增：API 方法类型
    system_prompt: Optional[str] = None  # 新增：系统提示
    user_prompt: Optional[str] = None  # 新增：用户提示
    prompt_text: Optional[str] = None  # 新增：图像生成指令
    input_images: List[str] = field(default_factory=list)
    output_text: Optional[str] = None
    output_image: Optional[str] = None
    extra_data: Optional[Dict[str, Any]] = None


@dataclass
class ParsedLog:
    """解析后的完整日志"""
    run_name: str
    run_dir: Path
    question_text: str
    config: Dict[str, Any]
    actions: List[ActionRecord] = field(default_factory=list)
    final_answer: Optional[str] = None
    success: bool = False
    errors: List[Dict[str, Any]] = field(default_factory=list)
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    input_image: Optional[str] = None


class LogParserAgent:
    """
    日志解析 Agent

    解析 trace.log 和 metadata.json，提取结构化信息
    """

    def parse(self, log_dir: str) -> ParsedLog:
        """
        解析日志目录

        Args:
            log_dir: 日志目录路径

        Returns:
            ParsedLog 结构化数据
        """
        log_path = Path(log_dir)

        # 解析 metadata.json
        metadata = self._parse_metadata(log_path)

        # 解析 trace.log
        actions = self._parse_trace_log(log_path)

        return ParsedLog(
            run_name=metadata.get("run_name", log_path.name),
            run_dir=log_path,
            question_text=metadata.get("question_text", ""),
            config=metadata.get("config", {}),
            actions=actions,
            final_answer=metadata.get("final_answer"),
            success=metadata.get("success", False),
            errors=metadata.get("errors", []),
            start_time=metadata.get("start_time"),
            end_time=metadata.get("end_time"),
            input_image=metadata.get("input_image")
        )

    def _parse_metadata(self, log_path: Path) -> Dict[str, Any]:
        """解析 metadata.json"""
        metadata_file = log_path / "metadata.json"
        if metadata_file.exists():
            with open(metadata_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _parse_trace_log(self, log_path: Path) -> List[ActionRecord]:
        """解析 trace.log（新格式）"""
        log_file = log_path / "trace.log"
        if not log_file.exists():
            return []

        with open(log_file, "r", encoding="utf-8") as f:
            content = f.read()

        # 新的正则模式：匹配 ========== action_name ========== 分隔符
        # 支持: start, action_0_result, action_1_result, action_2_attempt_1, action_3_attempt_1, answer, error
        action_pattern = r'========== (\w+(?:_\w+)*(?:_attempt_\d+|_result)?|start|answer|error) ==========\n\[timestamp\] ([^\n]+)\n(.*?)(?=\n\n========== |\Z)'

        matches = re.finditer(action_pattern, content, re.DOTALL)
        actions = []

        for match in matches:
            action_name = match.group(1)
            timestamp = match.group(2)
            block_content = match.group(3)

            # 提取 action 序号
            action_number = self._extract_action_number(action_name)

            # 提取 api_method
            api_method = self._extract_single_line_field(block_content, "api_method")

            # 拼接 chunk 格式的文本字段
            system_prompt = self._reconstruct_chunks(block_content, "system_prompt")
            user_prompt = self._reconstruct_chunks(block_content, "user_prompt")
            prompt_text = self._reconstruct_chunks(block_content, "prompt_text")
            output_text = self._reconstruct_chunks(block_content, "output_text")

            # 提取 image_map
            input_images = self._extract_new_image_map(block_content)

            # 提取 output_image
            output_image = self._extract_single_line_field(block_content, "output_image")

            # 提取 extra_data
            extra_data_str = self._reconstruct_chunks(block_content, "extra_data")
            extra_data = None
            if extra_data_str:
                try:
                    extra_data = json.loads(extra_data_str)
                except json.JSONDecodeError:
                    pass

            actions.append(ActionRecord(
                action_number=action_number,
                action_name=action_name,
                timestamp=timestamp,
                api_method=api_method,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                prompt_text=prompt_text,
                input_images=input_images,
                output_text=output_text,
                output_image=output_image,
                extra_data=extra_data
            ))

        return actions

    def _reconstruct_chunks(self, content: str, field_name: str) -> str:
        """
        拼接 chunk 格式的文本字段

        Args:
            content: action block 内容
            field_name: 字段名（如 system_prompt, user_prompt, output_text）

        Returns:
            拼接后的完整文本
        """
        # 匹配 [field_name] 后的所有内容，直到：
        # - 下一个 [field] 字段开始
        # - 或两个换行符后出现 "=========="
        # - 或块结束（文件末尾）
        pattern = rf'\[{field_name}\]\n(.*?)(?=\n\[|\n\n========== |\Z)'
        match = re.search(pattern, content, re.DOTALL)

        if not match:
            return ""

        chunks_block = match.group(1)

        # 从匹配的内容中提取所有 chunk（支持最后一行无换行符）
        # chunk 格式: "  chunk_N: content"
        chunk_pattern = r'chunk_\d+: (.+?)(?:\n|$)'
        chunks = re.findall(chunk_pattern, chunks_block)

        # 拼接并反转义 \n
        text = "".join(chunks)
        text = text.replace("\\n", "\n")

        return text.strip()

    def _extract_new_image_map(self, content: str) -> List[str]:
        """
        从新格式的 [image_map] 中提取图像路径

        Args:
            content: action block 内容

        Returns:
            图像路径列表
        """
        pattern = r'\[image_map\]\n((?:  \S+ -> \S+\n)*)'
        match = re.search(pattern, content)

        if not match:
            return []

        map_block = match.group(1)
        # 提取路径部分
        path_pattern = r'-> (\S+)'
        return re.findall(path_pattern, map_block)

    def _extract_single_line_field(self, content: str, field_name: str) -> Optional[str]:
        """
        提取单行字段值

        Args:
            content: action block 内容
            field_name: 字段名（如 api_method, output_image）

        Returns:
            字段值
        """
        pattern = rf'\[{field_name}\] (\S+)'
        match = re.search(pattern, content)
        if match:
            return match.group(1)
        return None

    def _extract_action_number(self, action_name: str) -> int:
        """
        从 action_name 提取序号

        Args:
            action_name: 如 action_0_result, action_3_attempt_2, start, answer

        Returns:
            序号
        """
        if action_name == "start":
            return 0
        if action_name == "answer":
            return 99
        if action_name == "error":
            return -1

        match = re.search(r'action_(\d+)', action_name)
        if match:
            return int(match.group(1))

        return 0

    def get_action_by_name(self, parsed_log: ParsedLog, action_name: str) -> List[ActionRecord]:
        """根据名称获取 action 列表"""
        return [a for a in parsed_log.actions if action_name in a.action_name]

    def get_reject_actions(self, parsed_log: ParsedLog) -> List[ActionRecord]:
        """获取所有 REJECT 的 action"""
        rejects = []
        for action in parsed_log.actions:
            if action.extra_data and action.extra_data.get("decision") == "REJECT":
                rejects.append(action)
        return rejects

    def get_action_3_reviews(self, parsed_log: ParsedLog) -> List[ActionRecord]:
        """获取所有 Action 3 的 review 记录"""
        return [a for a in parsed_log.actions if "action_3" in a.action_name]

    def get_summary(self, parsed_log: ParsedLog) -> str:
        """生成日志摘要"""
        total_actions = len(parsed_log.actions)
        reject_count = len(self.get_reject_actions(parsed_log))
        action_3_count = len(self.get_action_3_reviews(parsed_log))

        summary = f"""
Run: {parsed_log.run_name}
Question: {parsed_log.question_text[:200]}...
Total Actions: {total_actions}
Action 3 Reviews: {action_3_count}
Rejects: {reject_count}
Final Answer: {parsed_log.final_answer}
Success: {parsed_log.success}
"""
        return summary