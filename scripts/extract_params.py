import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pdfplumber
import requests
from tqdm import tqdm


def iter_pdf_files(docs_dir: Path) -> Iterable[Path]:
    for path in docs_dir.rglob("*.pdf"):
        if path.is_file():
            yield path


def load_pdf_pages(path: Path) -> List[str]:
    pages: List[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            text = clean_page_text(text)
            pages.append(text)
    return pages


def load_preprocessed_pages(txt_path: Path) -> List[str]:
    """从预处理生成的 .txt 中按 ===== PAGE N ===== 分页读取，不再依赖 PDF。"""
    text = txt_path.read_text(encoding="utf-8")
    # 支持首行就是 PAGE 1 或前面有换行
    parts = re.split(r"(?:^|\n)=====\s*PAGE\s*\d+\s*=====\s*\n", text, flags=re.IGNORECASE)
    pages = [p.strip() for p in parts[1:] if p.strip()]
    return pages


def clean_page_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    # 去掉完全空行
    lines = [line for line in lines if line]

    merged: List[str] = []
    buffer = ""

    for line in lines:
        if not buffer:
            buffer = line
            continue

        # 如果上一行以句号/问号/感叹号/分号/冒号等结尾，则认为可以换行，否则尝试合并成一行
        if re.search(r"[。！？!?:：；;]$", buffer):
            merged.append(buffer)
            buffer = line
        else:
            buffer = buffer + " " + line

    if buffer:
        merged.append(buffer)

    return "\n".join(merged)


def chunk_pages(
    pages: List[str],
    pages_per_chunk: int = 3,
    max_chars: int = 8000,
) -> List[Tuple[int, int, str]]:
    chunks: List[Tuple[int, int, str]] = []
    start = 0
    n = len(pages)
    while start < n:
        end = min(start + pages_per_chunk, n)
        chunk_text = "\n\n".join(pages[start:end])
        # 简单控制一下长度，避免单次请求过大
        if len(chunk_text) > max_chars:
            chunk_text = chunk_text[:max_chars]
        chunks.append((start + 1, end, chunk_text))
        start = end
    return chunks


def build_prompt(
    text: str,
    file_path: str,
    page_from: int,
    page_to: int,
) -> str:
    instructions = (
        "你是一个家电产品说明书解析助手，负责从说明书文本中提取可用于问答系统的关键技术参数。\n\n"
        "要求：\n"
        "1. 只关心与产品型号、技术规格、性能参数、安全等级、使用环境、尺寸重量、电气参数等相关的信息。\n"
        "2. 忽略安装步骤、图示说明、广告文案等与参数无关的内容。\n"
        "3. 请严格按照指定的 JSON 结构输出，不要添加多余说明。\n"
        "4. 如果当前文本片段中找不到任何参数，可以让参数列表为空。\n\n"
        "输出 JSON 结构示例（注意这是结构示例，具体字段值请根据文本提取）：\n"
        "{\n"
        '  \"product_name\": \"\",\n'
        '  \"model\": \"\",\n'
        "  \"parameters\": [\n"
        "    {\n"
        '      \"name\": \"额定制冷量\",\n'
        '      \"value\": \"3500\",\n'
        '      \"unit\": \"W\",\n'
        '      \"category\": \"performance\",\n'
        '      \"raw\": \"额定制冷量：3500W\"\n'
        "    }\n"
        "  ],\n"
        "  \"notes\": \"可选的补充说明，例如参数表标题、适用系列等关键信息概述。\",\n"
        "  \"source\": {\n"
        f'    \"file\": \"{file_path}\",\n'
        f'    \"page_from\": {page_from},\n'
        f'    \"page_to\": {page_to}\n'
        "  }\n"
        "}\n\n"
        "现在请根据下方提供的说明书文本片段，按照上述结构返回一个严格合法的 JSON：\n\n"
        "【说明书文本开始】\n"
        f"{text}\n"
        "【说明书文本结束】\n"
    )
    return instructions


def extract_json_from_text(text: str) -> Dict[str, Any]:
    code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if code_block_match:
        candidate = code_block_match.group(1)
    else:
        candidate = text.strip()

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    first = candidate.find("{")
    last = candidate.rfind("}")
    if first != -1 and last != -1 and last > first:
        snippet = candidate[first : last + 1]
        try:
            return json.loads(snippet)
        except json.JSONDecodeError:
            pass

    raise ValueError("无法从模型返回中解析出合法 JSON")


class DeepseekClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise RuntimeError("缺少 DEEPSEEK_API_KEY 环境变量")
        self.base_url = (base_url or os.getenv("DEEPSEEK_API_BASE") or "https://api.deepseek.com").rstrip("/")
        self.model = model or os.getenv("DEEPSEEK_MODEL") or "deepseek-chat"

    def chat(self, prompt: str, temperature: float = 0.2) -> str:
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "你是一个严谨的技术文档信息抽取助手，只输出结构化 JSON，不添加解释性文字。",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            "temperature": temperature,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        if resp.status_code != 200:
            raise RuntimeError(f"DeepSeek API 错误: {resp.status_code} {resp.text}")
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise RuntimeError(f"无法读取 DeepSeek 返回内容: {data}") from exc


def process_pdf(
    client: DeepseekClient,
    pdf_path: Path,
    pages_per_chunk: int,
    max_chars: int,
) -> List[Dict[str, Any]]:
    pages = load_pdf_pages(pdf_path)
    if not pages:
        return []
    chunks = chunk_pages(pages, pages_per_chunk=pages_per_chunk, max_chars=max_chars)
    results: List[Dict[str, Any]] = []

    for page_from, page_to, text in chunks:
        if not text.strip():
            continue
        prompt = build_prompt(
            text=text,
            file_path=str(pdf_path).replace("\\", "/"),
            page_from=page_from,
            page_to=page_to,
        )
        try:
            raw = client.chat(prompt)
            parsed = extract_json_from_text(raw)
        except Exception as exc:
            print(f"[WARN] 处理 {pdf_path} 第 {page_from}-{page_to} 页时出错: {exc}", file=sys.stderr)
            continue

        if "source" not in parsed:
            parsed["source"] = {
                "file": str(pdf_path).replace("\\", "/"),
                "page_from": page_from,
                "page_to": page_to,
            }
        results.append(parsed)

    return results


def process_from_preprocessed(
    client: DeepseekClient,
    txt_path: Path,
    docs_dir: Path,
    pages_per_chunk: int,
    max_chars: int,
) -> List[Dict[str, Any]]:
    """从预处理好的 .txt 读入分页文本，调用大模型抽取参数，不打开 PDF。"""
    pages = load_preprocessed_pages(txt_path)
    if not pages:
        return []
    # 来源仍记为对应 PDF 路径，便于与 docs 对应
    source_file = str((docs_dir / f"{txt_path.stem}.pdf").as_posix())
    chunks = chunk_pages(pages, pages_per_chunk=pages_per_chunk, max_chars=max_chars)
    results: List[Dict[str, Any]] = []

    for page_from, page_to, chunk_text in chunks:
        if not chunk_text.strip():
            continue
        prompt = build_prompt(
            text=chunk_text,
            file_path=source_file,
            page_from=page_from,
            page_to=page_to,
        )
        try:
            raw = client.chat(prompt)
            parsed = extract_json_from_text(raw)
        except Exception as exc:
            print(
                f"[WARN] 处理 {txt_path} 第 {page_from}-{page_to} 页时出错: {exc}",
                file=sys.stderr,
            )
            continue
        if "source" not in parsed:
            parsed["source"] = {
                "file": source_file,
                "page_from": page_from,
                "page_to": page_to,
            }
        results.append(parsed)
    return results


def write_jsonl(records: Iterable[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False))
            f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="批量解析 docs 目录下的产品说明书 PDF，抽取关键参数并生成 JSONL 知识库。",
    )
    parser.add_argument(
        "--docs-dir",
        type=str,
        default="docs",
        help="PDF 说明书所在的目录（默认: docs）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="kb/parameters.jsonl",
        help="输出 JSONL 文件路径（默认: kb/parameters.jsonl）",
    )
    parser.add_argument(
        "--pages-per-chunk",
        type=int,
        default=3,
        help="每次调用模型时合并的页数（默认: 3）",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=8000,
        help="单次请求文本的最大字符数（默认: 8000）",
    )
    parser.add_argument(
        "--preprocess-only",
        action="store_true",
        help="仅执行 PDF 文本预处理，不调用大模型，会在 preprocess 目录下生成可读性更好的纯文本文件。",
    )
    parser.add_argument(
        "--preprocess-output-dir",
        type=str,
        default="preprocess",
        help="预处理纯文本输出目录（默认: preprocess）",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=3,
        help="并发处理 PDF 的最大线程数（默认: 3）",
    )
    parser.add_argument(
        "--use-preprocessed",
        type=str,
        default=None,
        metavar="DIR",
        help="第二步时从该目录读取已预处理好的 .txt，不再打开 PDF。例如: --use-preprocessed preprocess",
    )

    args = parser.parse_args()
    docs_dir = Path(args.docs_dir)
    if not docs_dir.exists():
        print(f"[ERROR] 指定的 docs 目录不存在: {docs_dir}", file=sys.stderr)
        sys.exit(1)

    # 仅做预处理，不调用大模型
    if args.preprocess_only:
        pdf_files = list(iter_pdf_files(docs_dir))
        if not pdf_files:
            print(f"[INFO] 在 {docs_dir} 下没有找到任何 PDF 文件", file=sys.stderr)
            sys.exit(0)
        out_dir = Path(args.preprocess_output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for pdf_path in tqdm(pdf_files, desc="Preprocessing PDFs"):
            pages = load_pdf_pages(pdf_path)
            if not pages:
                continue
            out_path = out_dir / f"{pdf_path.stem}.txt"
            with out_path.open("w", encoding="utf-8") as f:
                for idx, page in enumerate(pages, start=1):
                    f.write(f"===== PAGE {idx} =====\n")
                    f.write(page)
                    f.write("\n\n")
        pdf_files = list(iter_pdf_files(docs_dir))
        print(
            f"[INFO] 已预处理 {len(pdf_files)} 个 PDF，输出到目录: {out_dir}",
            file=sys.stderr,
        )
        return

    if args.use_preprocessed:
        preprocess_dir = Path(args.use_preprocessed)
        if not preprocess_dir.exists():
            print(f"[ERROR] 预处理目录不存在: {preprocess_dir}", file=sys.stderr)
            sys.exit(1)
        input_files = sorted(preprocess_dir.glob("*.txt"))
        desc = "Processing TXT"
    else:
        input_files = list(iter_pdf_files(docs_dir))
        desc = "Processing PDFs"

    if not input_files:
        print(
            f"[INFO] 未找到待处理文件（目录: {args.use_preprocessed or docs_dir}）",
            file=sys.stderr,
        )
        sys.exit(0)

    client = DeepseekClient()
    all_records: List[Dict[str, Any]] = []

    if args.use_preprocessed:
        def worker(path: Path) -> List[Dict[str, Any]]:
            return process_from_preprocessed(
                client=client,
                txt_path=path,
                docs_dir=docs_dir,
                pages_per_chunk=args.pages_per_chunk,
                max_chars=args.max_chars,
            )
    else:
        def worker(path: Path) -> List[Dict[str, Any]]:
            return process_pdf(
                client=client,
                pdf_path=path,
                pages_per_chunk=args.pages_per_chunk,
                max_chars=args.max_chars,
            )

    max_workers = max(1, int(args.max_workers))

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(worker, p): p for p in input_files}
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=desc,
            ):
                path = futures[future]
                try:
                    records = future.result()
                    all_records.extend(records)
                except Exception as exc:
                    print(f"[WARN] 并发处理 {path} 时出错: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print("[INFO] 检测到中断信号，停止后续 PDF 处理。", file=sys.stderr)

    output_path = Path(args.output)
    write_jsonl(all_records, output_path)
    print(f"[INFO] 已写出 {len(all_records)} 条记录到 {output_path}", file=sys.stderr)


if __name__ == "__main__":
    main()

