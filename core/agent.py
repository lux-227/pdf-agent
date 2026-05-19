import os
import re

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from dotenv import load_dotenv
load_dotenv()

from typing import List, Tuple, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

from core.document_loader import (
    FAISS_INDEX_PATH, HF_EMBEDDING_MODEL,
    load_pdf_documents_from_folder, _faiss_index_dir_ready, _sync_new_pdfs
)
from core.vector_store import build_and_save_faiss, load_faiss_local
from core.tools import ToolExecutor
from core.llm_client import LlmClient
from REACT_PROMPT_TEMPLATE import REACT_PROMPT_TEMPLATE


class ReActAgent:
    """
    ReAct 智能体：思考-行动循环；session_history 保留多轮问答背景，self.history 仅单次 ReAct 轨迹。
    """

    def __init__(self, llm_client, tool_executor, max_steps: int = 5):
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        # 单次用户提问内的 Thought-Action-Observation 轨迹（每轮新问题开始时会清空）
        self.history: List[str] = []
        # 跨轮会话：已成功回答的 (用户, 助手) 文本，用于 prompt 中【之前的对话】
        self.session_history: List[Tuple[str, str]] = []

    def _format_prior_dialog(self) -> str:
        if not self.session_history:
            return "（无）"
        recent = self.session_history[-3:]  # 只取最近3轮
        blocks = []
        for u, a in recent:  # 遍历 recent
            blocks.append(f"用户：{u}\n助手：{a}")
        return "\n\n".join(blocks)

    def _parse_output(self, response_text: str) -> tuple[str, str]:
        thought = ""
        action = ""
        thought_match = re.search(r"Thought:\s*(.+?)(?=\nAction:|$)", response_text, re.DOTALL)
        action_match = re.search(r"Action:\s*(.+?)(?=\n|$)", response_text)
        if thought_match:
            thought = thought_match.group(1).strip()
        if action_match:
            action = action_match.group(1).strip()
        return thought, action

    def _parse_action(self, action: str) -> tuple[str, str]:
        tool_name = ""
        tool_input = ""
        if ":" in action:
            parts = action.split(":", 1)
            tool_name = parts[0].strip()
            tool_input = parts[1].strip()
        return tool_name, tool_input

    def _parse_action_input(self, action: str) -> str:
        return action.replace("Finish:", "").strip()

    def run(self, question: str):
        """
        执行 ReAct 循环。每次新问题清空 self.history，但保留 session_history；
        成功 Finish 后将 (question, answer) 写入 session_history。
        """
        self.history = []
        current_step = 0

        while current_step < self.max_steps:
            current_step += 1
            print(f"\n--- 第 {current_step} 步 ---")

            tools_desc = self.tool_executor.getAvailableTools()
            history_str = "\n".join(self.history)
            prior_dialog = self._format_prior_dialog()

            prompt = REACT_PROMPT_TEMPLATE.format(
                prior_dialog=prior_dialog,
                tools=tools_desc,
                question=question,
                history=history_str
            )

            messages = [{"role": "user", "content": prompt}]
            response_text = self.llm_client.think(messages=messages)

            if not response_text:
                print("❌ 错误：LLM 未能返回有效响应。")
                break

            thought, action = self._parse_output(response_text)
            if thought:
                print(f"🤔 思考: {thought}")

            if not action:
                print("⚠️ 警告：未能解析出有效的 Action，流程终止。")
                break

            if action.startswith("Finish"):
                final_answer = self._parse_action_input(action)
                print(f"🎉 最终答案: {final_answer}")
                self.session_history.append((question, final_answer))
                return final_answer

            tool_name, tool_input = self._parse_action(action)
            if not tool_name or not tool_input:
                self.history.append("Observation: 无效的 Action 格式，请检查。")
                continue

            print(f"🎬 行动: {tool_name}[{tool_input}]")

            tool_function = self.tool_executor.getTool(tool_name)
            observation = (
                tool_function(tool_input)
                if tool_function
                else f"❌ 错误：未找到名为 '{tool_name}' 的工具。"
            )

            print(f"👀 观察: {observation}")
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")

        print("⏹️ 已达到最大步数，流程终止。")
        return "抱歉，我在规定步数内未能找到满意答案，请换个方式提问。"


def run_pdf_agent(pdf_folder: str) -> Optional[ReActAgent]:
    """
    初始化 PDF 向量库 + ReActAgent，并返回可复用的 agent（多轮对话请勿重复建库）。

    变更摘要：
        - 仅使用 HuggingFaceEmbeddings + 多语言模型（无 OpenAI Embedding）
        - FAISS 持久化到 FAISS_INDEX_PATH
        - PDF 优先 pymupdf，失败回退 pypdf
    """
    # 无本地索引时才要求 PDF 目录存在且有内容；有索引则可直接启动（仅检索旧库）
    if not _faiss_index_dir_ready(FAISS_INDEX_PATH):
        if not os.path.exists(pdf_folder):
            print(f"❌ 错误：PDF 文件夹 '{pdf_folder}' 不存在")
            print("💡 提示：请创建 pdfs 文件夹并放入 PDF 文件")
            return None

    print("🔄 正在准备 Embedding 与向量库...")
    print(
        f"📥 首次运行将下载 HuggingFace 模型 `{HF_EMBEDDING_MODEL}`（约 1.2GB），请保持网络畅通，耗时取决于网速。"
    )
    embeddings = HuggingFaceEmbeddings(model_name=HF_EMBEDDING_MODEL)

    # 已有本地索引则跳过 PDF 加载与切分，直接 load_local（须与当前 embedding 模型一致）
    if _faiss_index_dir_ready(FAISS_INDEX_PATH):
        vector_db = load_faiss_local(embeddings, FAISS_INDEX_PATH)
        vector_db = _sync_new_pdfs(vector_db, pdf_folder, embeddings)
    else:
        print(f"📚 正在加载 PDF 文件夹: {pdf_folder}")
        docs = load_pdf_documents_from_folder(pdf_folder)
        if not docs:
            print("❌ 错误：未加载到任何 PDF 文档")
            print("💡 提示：请将 PDF 文件放入 pdfs 文件夹")
            return None
        print(f"✅ 已加载 {len(docs)} 个文档页面")
        # chunk_size=500：按字符长度切分；中文无空格，可能在词/句中间截断，后续可换语义切分或调小 overlap（本阶段仅注释说明）
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        split_docs = text_splitter.split_documents(docs)
        print(f"✅ 已切分为 {len(split_docs)} 个片段")
        vector_db = build_and_save_faiss(split_docs, embeddings, FAISS_INDEX_PATH)
        record_file = os.path.join(FAISS_INDEX_PATH, "indexed_files.txt")
        initial_files = [f for f in os.listdir(pdf_folder) if f.lower().endswith(".pdf")]
        with open(record_file, "w", encoding="utf-8") as f:
            f.write("\n".join(initial_files))

    retriever = vector_db.as_retriever(search_kwargs={"k": 5})
    print("✅ 向量库就绪")

    tool_executor = ToolExecutor(retriever,vector_db)

    try:
        llm_client = LlmClient(
            model_name="deepseek-chat",
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")
        )
    except ValueError as e:
        print(f"❌ {e}")
        print("💡 提示：请在 .env 文件中配置 DEEPSEEK_API_KEY")
        return None

    return ReActAgent(llm_client, tool_executor, max_steps=5)
