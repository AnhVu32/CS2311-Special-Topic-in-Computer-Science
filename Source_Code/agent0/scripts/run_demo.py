#!/usr/bin/env python3
"""Demo web (Gradio): nhập bài toán (tiếng Việt / Anh) -> code Python + giải thích, có few-shot RAG từ Knowledge Base.

Bản 21/11 bám đúng phương pháp đã đánh giá ở đợt 2 (cùng hàm với run_benchmark):
- KB `all_models_clean`, bỏ các mục có test từng bị sửa -> 391 mục (như `--exclude_test_repaired`).
- Câu tiếng Việt được dịch sang tiếng Anh; truy vấn là mô tả bài (bỏ dòng assert), nhúng bằng mxbai-embed-large,
  lấy top-k theo cosine (mặc định k = 2).
- Few-shot định dạng "tests" (đề + 1 assert + lời giải), prompt EvalPlus, sinh một lần với greedy
  (temperature 0, seed 0); tách code bằng `extract_solution` của run_benchmark.
- Phần giải thích tiếng Việt chỉ có ở demo.

Chạy từ thư mục Source_Code:
    python -m agent0.scripts.run_demo --provider ollama --model gemma3:4b          # model chạy trên máy (Ollama)
    python -m agent0.scripts.run_demo --provider ollama-cloud --model gemma3:4b    # Ollama Cloud (OLLAMA_API_KEY trong .env)
Embedding luôn qua Ollama trên máy (`ollama pull mxbai-embed-large`); lần đầu nhúng 391 mục KB rồi lưu cache
`knowledge_base.index.json` cạnh file KB. Mặc định chỉ mở ở 127.0.0.1; `--share` để có link công khai tạm thời.
"""
import argparse
import logging
import os
from pathlib import Path
from typing import List, Optional

from agent0.core.config import (
    DEFAULT_KB_PATH,
    DEFAULT_OUTPUT_DIR,
    SUPPORTED_PROVIDERS,
    RuntimeConfig,
    describe_runtime,
    resolve_runtime,
)
from agent0.core.llm_client import chat_completion, http_get_json
from agent0.core.utils import strip_think_blocks
from agent0.scripts.run_benchmark import build_messages, extract_solution, task_description

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("demo")

DEFAULT_DEMO_MODEL = os.getenv("AGENT0_DEMO_MODEL", "gemma3:12b")
DEMO_KB_PATH = DEFAULT_OUTPUT_DIR / "all_models_clean" / "knowledge_base.jsonl"  # KB của đợt 2
DEFAULT_N_EXAMPLES = 2          # đợt 2 dùng 2 ví dụ
FEWSHOT_FORMAT = "tests"        # đề + assert ví dụ + lời giải, cùng định dạng prompt MBPP+
FEWSHOT_ASSERTS = 1
GEN_TEMPERATURE, GEN_SEED, GEN_MAX_TOKENS = 0.0, 0, 1800   # greedy, như lúc chấm MBPP+

EXAMPLE_QUESTIONS = [
    ["Viết hàm kiểm tra một số nguyên dương có phải là số nguyên tố hay không."],
    ["Viết hàm đảo ngược thứ tự các từ trong một chuỗi, các từ cách nhau bởi dấu cách."],
    ["Viết hàm trả về độ dài chuỗi con chung dài nhất (không cần liên tiếp) của hai chuỗi."],
    ["Write a function to merge two sorted lists into a single sorted list."],
]


def find_kb_path(kb_path: Optional[str] = None) -> Optional[Path]:
    if kb_path:
        return Path(kb_path)
    for candidate in (DEMO_KB_PATH, DEFAULT_KB_PATH):
        if candidate.exists():
            return candidate
    return None


def load_retriever(kb_path: Optional[Path], embed_model: str, embed_base_url: str, exclude_test_repaired: bool = True):
    if kb_path is None or not kb_path.exists():
        logger.warning("Không tìm thấy knowledge base -> demo chạy không có KB")
        return None
    from agent0.retrieval.retriever import KnowledgeRetriever

    try:
        retriever = KnowledgeRetriever(kb_path=str(kb_path), embed_model=embed_model, embed_base_url=embed_base_url,
                                       exclude_test_repaired=exclude_test_repaired)
        retriever.build_index()
    except Exception as exc:
        logger.warning("Không dựng được index KB (%s) -> demo chạy không có KB. Cần Ollama đang chạy và: ollama pull %s",
                       exc, embed_model)
        return None
    stats = retriever.stats or {}
    logger.info("KB ready: %s mục từ %s (bỏ %s mục có test bị sửa, %s mục trùng)", len(retriever.entries), kb_path,
                stats.get("excluded_test_repaired", 0), stats.get("duplicates", 0))
    return retriever


def check_local_model(runtime: RuntimeConfig) -> None:
    """Với Ollama trên máy: báo sớm nếu chưa pull model (lỗi này nếu không sẽ chỉ hiện khi bấm nút)."""
    if runtime.provider != "ollama":
        return
    try:
        tags = http_get_json(f"{(runtime.base_url or 'http://localhost:11434').rstrip('/')}/api/tags", timeout=5)
    except Exception as exc:
        logger.warning("Không kết nối được Ollama tại %s (%s). Mở ứng dụng Ollama hoặc chạy `ollama serve`.",
                       runtime.base_url, exc)
        return
    names = [m.get("name", "") for m in tags.get("models", [])]
    wanted = runtime.model if ":" in runtime.model else runtime.model + ":latest"
    if names and wanted not in names:
        logger.warning("Ollama chưa có model %s -> chạy: ollama pull %s", runtime.model, runtime.model)


def translate_to_english(runtime: RuntimeConfig, text: str) -> str:
    non_ascii = sum(1 for c in text if ord(c) > 127)
    if non_ascii < 3:
        return text
    try:
        result = chat_completion(runtime, [
            {"role": "system", "content": "Translate the following to English. Return ONLY the translation, nothing else."},
            {"role": "user", "content": text},
        ], temperature=0.0, max_tokens=256, seed=GEN_SEED)
        return strip_think_blocks(result).strip() or text
    except Exception as exc:
        logger.warning("Translation failed: %s", exc)
        return text


def format_retrieved(examples: List[dict]) -> str:
    from agent0.retrieval.retriever import assert_example_lines

    parts = []
    for i, ex in enumerate(examples, 1):
        sim = ex.get("similarity")
        head = f"**Ví dụ {i}**" + (f" · cosine {sim:.3f}" if sim is not None else "")
        prompt = (ex.get("original_prompt") or "").strip()
        tests = "\n".join(assert_example_lines(ex.get("test_list") or [], n_asserts=FEWSHOT_ASSERTS))
        code = (ex.get("solution_code") or "").strip()
        block = f"{head}\n\n{prompt}" + (f"\n\n```python\n{tests}\n```" if tests else "")
        if code:
            block += f"\n\n**Lời giải trong KB** (phần này cũng được đưa vào prompt):\n\n```python\n{code}\n```"
        parts.append(block)
    return "\n\n---\n\n".join(parts)


def solve(runtime: RuntimeConfig, retriever, question: str, use_kb: bool, n_examples: int):
    """-> (code, giải thích, ví dụ truy hồi dạng markdown, câu hỏi tiếng Anh đã dùng)."""
    question = (question or "").strip()
    if not question:
        return "", "Vui lòng nhập câu hỏi.", "", ""

    query_en = translate_to_english(runtime, question)
    few_shot = ""
    retrieved_md = "Không dùng Knowledge Base."
    if use_kb and retriever is not None:
        try:
            examples = retriever.query(task_description(query_en), n=int(n_examples))
        except Exception as exc:  # vd Ollama tắt giữa chừng
            examples, retrieved_md = [], f"Lỗi truy hồi KB: {exc}"
        if examples:
            few_shot = retriever.format_few_shot(examples, style=FEWSHOT_FORMAT, n_asserts=FEWSHOT_ASSERTS)
            retrieved_md = format_retrieved(examples)
        elif not retrieved_md.startswith("Lỗi"):
            retrieved_md = "Không tìm thấy ví dụ nào trong KB."
    elif use_kb:
        retrieved_md = "KB chưa sẵn sàng (thiếu file KB, hoặc Ollama chưa chạy / chưa có mxbai-embed-large)."

    try:
        raw = chat_completion(runtime, build_messages({"prompt": query_en}, few_shot, "evalplus"),
                              temperature=GEN_TEMPERATURE, max_tokens=GEN_MAX_TOKENS, seed=GEN_SEED)
        code = extract_solution(raw)
    except Exception as exc:
        code = f"# Lỗi sinh code: {exc}"

    try:
        explanation = chat_completion(runtime, [
            {"role": "system", "content": "You are a coding tutor. Explain concisely in Vietnamese."},
            {"role": "user", "content": f"Explain this code briefly in Vietnamese:\n\n{code}"},
        ], temperature=0.1, max_tokens=500)
        explanation = strip_think_blocks(explanation)
    except Exception as exc:
        explanation = f"Lỗi sinh giải thích: {exc}"
    return code, explanation, retrieved_md, query_en


def build_app(runtime: RuntimeConfig, retriever, kb_label: str, n_default: int = DEFAULT_N_EXAMPLES):
    import gradio as gr

    def _solve(question, use_kb, n_examples):
        return solve(runtime, retriever, question, use_kb, n_examples)

    with gr.Blocks(title="Agent0 - Code Assistant") as app:
        gr.Markdown(
            "# 🤖 Agent0 Coding Assistant (Knowledge Base RAG)\n"
            f"Model: `{runtime.model}` ({runtime.backend}) · {kb_label} · few-shot: đề + 1 assert + lời giải · greedy"
        )
        with gr.Row():
            with gr.Column(scale=1):
                q_in = gr.Textbox(lines=5, label="Nhập bài toán (Tiếng Việt/Anh)")
                use_kb = gr.Checkbox(label="Sử dụng Knowledge Base (Few-shot RAG)", value=retriever is not None)
                n_ex = gr.Slider(1, 5, value=n_default, step=1, label="Số ví dụ truy hồi (đợt 2 dùng 2)")
                btn = gr.Button("Giải bài toán", variant="primary")
                gr.Examples(EXAMPLE_QUESTIONS, inputs=[q_in], label="Câu hỏi mẫu")
                en_out = gr.Textbox(lines=2, label="Câu hỏi tiếng Anh dùng để truy hồi và sinh code")
                gr.Markdown("### Các bài tương tự lấy từ KB")
                ret_out = gr.Markdown()
            with gr.Column(scale=2):
                code_out = gr.Code(language="python", label="Python Code")
                gr.Markdown("### Giải thích")
                exp_out = gr.Markdown()
        btn.click(fn=_solve, inputs=[q_in, use_kb, n_ex], outputs=[code_out, exp_out, ret_out, en_out], api_name="solve")
    return app


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Agent0 demo web (Gradio)")
    parser.add_argument("--provider", default="auto", choices=SUPPORTED_PROVIDERS)
    parser.add_argument("--model", default=DEFAULT_DEMO_MODEL)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--kb_path", default=None, help=f"Mặc định: {DEMO_KB_PATH}")
    parser.add_argument("--keep_test_repaired", action="store_true",
                        help="Giữ cả các mục KB có test từng bị sửa (mặc định bỏ, như đợt 2)")
    parser.add_argument("--n_examples", type=int, default=DEFAULT_N_EXAMPLES, help="Giá trị mặc định của thanh trượt")
    parser.add_argument("--embed_model", default="mxbai-embed-large")
    parser.add_argument("--embed_base_url", default="http://localhost:11434")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args(argv)

    runtime = resolve_runtime(args.provider, args.model, args.base_url, args.api_key)
    logger.info("Runtime: %s", describe_runtime(runtime))
    check_local_model(runtime)
    kb_path = find_kb_path(args.kb_path)
    retriever = load_retriever(kb_path, args.embed_model, args.embed_base_url,
                               exclude_test_repaired=not args.keep_test_repaired)
    kb_label = f"KB `{kb_path.parent.name}`: {len(retriever.entries)} mục" if retriever else "chưa có KB"
    n_default = max(1, min(5, args.n_examples))
    build_app(runtime, retriever, kb_label, n_default).launch(server_name=args.host, server_port=args.port,
                                                              share=args.share)


if __name__ == "__main__":
    main()
