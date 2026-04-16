"""
图像编码/解码工具
"""

import base64
import io
from pathlib import Path
from typing import Union

from PIL import Image


def load_image(image_source: Union[str, Path, Image.Image]) -> Image.Image:
    """
    加载图像，支持多种输入格式

    Args:
        image_source: 图像路径或 PIL Image 对象

    Returns:
        PIL Image (RGB 格式)
    """
    if isinstance(image_source, Image.Image):
        if image_source.mode != "RGB":
            return image_source.convert("RGB")
        return image_source

    if isinstance(image_source, (str, Path)):
        path = Path(image_source)
        if not path.exists():
            raise FileNotFoundError(f"图像文件不存在: {path}")
        img = Image.open(path)
        if img.mode != "RGB":
            img = img.convert("RGB")
        return img

    raise TypeError(f"不支持的图像类型: {type(image_source)}")


def encode_image_to_base64(image: Union[str, Path, Image.Image]) -> str:
    """
    将图像编码为 base64 字符串

    Args:
        image: 图像路径或 PIL Image 对象

    Returns:
        base64 编码的字符串
    """
    img = load_image(image)

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)

    base64_data = base64.b64encode(buffer.read()).decode("utf-8")
    return base64_data


def decode_base64_to_image(base64_data: str) -> Image.Image:
    """
    将 base64 字符串解码为 PIL Image

    Args:
        base64_data: base64 编码的字符串

    Returns:
        PIL Image
    """
    image_data = base64.b64decode(base64_data)
    buffer = io.BytesIO(image_data)
    img = Image.open(buffer)

    if img.mode != "RGB":
        img = img.convert("RGB")

    return img


def save_image(image: Image.Image, path: Union[str, Path]) -> None:
    """
    保存图像到文件

    Args:
        image: PIL Image
        path: 保存路径
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if image.mode != "RGB":
        image = image.convert("RGB")

    image.save(path, format="PNG")