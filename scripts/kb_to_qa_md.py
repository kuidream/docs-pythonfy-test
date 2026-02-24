import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def build_qa_for_record(record: Dict[str, Any]) -> List[str]:
    product_name = (record.get("product_name") or "").strip()
    model = (record.get("model") or "").strip()
    params = record.get("parameters") or []
    source = record.get("source") or {}

    file_path = source.get("file") or ""
    page_from = source.get("page_from")
    page_to = source.get("page_to")

    qas: List[str] = []

    if not params:
        return qas

    if product_name and model:
        base_subject = f"{product_name}（型号 {model}）"
    elif product_name:
        base_subject = product_name
    elif model:
        base_subject = f"型号为 {model} 的产品"
    else:
        base_subject = "该产品"

    for param in params:
        name = (param.get("name") or "").strip()
        value = (param.get("value") or "").strip()
        unit = (param.get("unit") or "").strip()
        raw = (param.get("raw") or "").strip()

        if not name or not value:
            continue

        if unit:
            value_str = f"{value}{unit}"
        else:
            value_str = value

        question = f"{base_subject}的“{name}”是多少？"
        answer_lines = [value_str]
        if raw:
            answer_lines.append(f"原始描述：{raw}")

        if file_path and page_from is not None:
            if page_to and page_to != page_from:
                src = f"来源：{file_path} 第 {page_from}-{page_to} 页"
            else:
                src = f"来源：{file_path} 第 {page_from} 页"
            answer_lines.append(src)

        qa_block = []
        qa_block.append(f"**问**：{question}")
        qa_block.append(f"**答**：{'；'.join(answer_lines)}")
        qas.extend(qa_block)
        qas.append("")  # 空行分隔

    return qas


def convert_jsonl_to_md(input_path: Path, output_path: Path) -> None:
    all_lines: List[str] = []
    index = 1

    for record in iter_jsonl(input_path):
        qas = build_qa_for_record(record)
        if not qas:
            continue
        all_lines.append(f"### 问答 {index}")
        all_lines.append("")
        all_lines.extend(qas)
        all_lines.append("")
        index += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(all_lines))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="将 kb/parameters.jsonl 转换为一问一答形式的 Markdown 文档。",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="kb/parameters.jsonl",
        help="输入 JSONL 文件路径（默认: kb/parameters.jsonl）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="kb/qa.md",
        help="输出 Markdown 文件路径（默认: kb/qa.md）",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"输入文件不存在: {input_path}")

    output_path = Path(args.output)
    convert_jsonl_to_md(input_path, output_path)


if __name__ == "__main__":
    main()

