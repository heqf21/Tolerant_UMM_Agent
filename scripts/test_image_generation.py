"""
测试图像生成/编辑模型的连通性
使用 gemini-2.5-flash-image-preview 模型进行图像编辑测试
"""

import os
import json
import argparse
import re
from pathlib import Path

# 设置代理绕过（必须在导入其他库之前）
os.environ['NO_PROXY'] = 'api.chatanywhere.tech,127.0.0.1,localhost'
os.environ['ALL_PROXY'] = ''

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image
import io
import base64

# 加载 .env 文件
project_root = Path(__file__).parent.parent
load_dotenv(project_root / ".env")


def encode_image_to_base64(image_path: str) -> str:
    """将图像文件编码为 base64"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')


def decode_base64_to_image(base64_data: str) -> Image.Image:
    """将 base64 数据解码为 PIL Image"""
    image_bytes = base64.b64decode(base64_data)
    return Image.open(io.BytesIO(image_bytes))


def extract_image_from_response(response_content: str) -> tuple[Image.Image, str]:
    """
    从响应中提取生成的图像

    Gemini 图像生成模型返回格式: ![image](data:image/png;base64,xxx)

    Returns:
        tuple: (PIL Image, base64 string)
    """
    # 匹配 markdown 格式的 base64 图像
    pattern = r'data:image/([a-zA-Z]+);base64,([A-Za-z0-9+/=]+)'
    match = re.search(pattern, response_content)

    if match:
        base64_data = match.group(2)
        image = decode_base64_to_image(base64_data)
        return image, base64_data

    raise ValueError(f"无法从响应中提取图像。响应内容: {response_content[:200]}...")


def test_image_generation(
    input_image_path: str,
    instruction: str,
    output_path: str = None,
    save_response: bool = True
) -> dict:
    """
    测试图像生成 API

    Args:
        input_image_path: 输入图像路径
        instruction: 图像编辑指令
        output_path: 输出图像保存路径（可选）
        save_response: 是否保存完整响应

    Returns:
        测试结果字典
    """
    # 初始化客户端
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY 环境变量未设置")

    base_url = os.getenv("OPENAI_BASE_URL", "https://api.chatanywhere.tech/v1")
    model_name = os.getenv("OPENAI_IMAGE_MODEL", "gemini-2.5-flash-image-preview")

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=180  # 图像生成需要更长超时时间
    )

    # 加载并编码输入图像
    print(f"加载输入图像: {input_image_path}")
    base64_image = encode_image_to_base64(input_image_path)

    # 构建请求
    prompt = f"""Action: Image Edit / Generation

### Target Instruction:
{instruction}
"""

    print(f"发送请求到模型: {model_name}")
    print(f"指令: {instruction}")

    # 调用 API
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image}"
                        }
                    }
                ]
            }
        ]
    )

    # 解析响应
    response_content = response.choices[0].message.content
    print(f"\n响应内容 (前500字符):\n{response_content[:500]}")

    # 提取生成的图像
    try:
        generated_image, _ = extract_image_from_response(response_content)
        print(f"\n成功提取图像! 尺寸: {generated_image.size}, 格式: {generated_image.mode}")

        # 保存输出图像
        if output_path:
            generated_image.save(output_path)
            print(f"图像已保存到: {output_path}")
        else:
            # 默认保存路径
            default_output = project_root / "test_generated_image.png"
            generated_image.save(default_output)
            print(f"图像已保存到: {default_output}")

        # 保存完整响应
        if save_response:
            response_json = {
                "model": model_name,
                "instruction": instruction,
                "input_image": input_image_path,
                "response_content": response_content,
                "image_size": generated_image.size,
                "success": True
            }
            response_file = project_root / "test_image_response.json"
            with open(response_file, "w") as f:
                json.dump(response_json, f, indent=2)
            print(f"响应已保存到: {response_file}")

        return {
            "success": True,
            "image_size": generated_image.size,
            "response_content": response_content
        }

    except ValueError as e:
        print(f"\n错误: {e}")
        return {
            "success": False,
            "error": str(e),
            "response_content": response_content
        }


def main():
    parser = argparse.ArgumentParser(description="测试图像生成模型连通性")
    parser.add_argument(
        "--input",
        type=str,
        default="eval/mentis-oculi/datasets/rushhour/output/level_01/puzzle_0001/initial.png",
        help="输入图像路径"
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default="Please move the red car one step forward (upward) in this Rush Hour puzzle grid.",
        help="图像编辑指令"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出图像保存路径"
    )
    parser.add_argument(
        "--no-save-response",
        action="store_true",
        help="不保存完整响应"
    )

    args = parser.parse_args()

    # 运行测试
    print("="*60)
    print("图像生成模型连通性测试")
    print("="*60)

    result = test_image_generation(
        input_image_path=args.input,
        instruction=args.instruction,
        output_path=args.output,
        save_response=not args.no_save_response
    )

    print("\n" + "="*60)
    if result["success"]:
        print("✓ 测试成功!")
    else:
        print("✗ 测试失败!")
        print(f"错误: {result['error']}")
    print("="*60)


if __name__ == "__main__":
    main()