import os
from typing import Callable

from langchain_core.documents import Document

from core.document_loader import FAISS_INDEX_PATH


class ToolExecutor:
    """
    工具执行器：管理和执行所有可用工具

    作用：
        - 封装所有可用工具（目前只有 SearchPDF）
        - 提供工具描述供大模型选择使用
        - 执行指定工具并返回结果

    使用方式：
        tool_executor = ToolExecutor(retriever)
        tool_executor.getAvailableTools()  # 获取工具描述字符串
        tool_executor.getTool("SearchPDF")  # 获取工具函数
    """

    def __init__(self, retriever, vector_db):
        """
        初始化工具执行器

        :param retriever: 向量库检索器，用于搜索PDF文档
        :param vector_db: FAISS 向量库实例，用于 BM25 索引构建
        """
        self.retriever = retriever
        self.vector_db = vector_db
        self._build_bm25()
        self.tools = {
            "SearchPDF": self._search_pdf,
            "WebSearch": self._web_search,  # 新增
            "Calculator": self._calculator,  # 新增
            "AddPDF": self._add_pdf,
            "KnowledgeBaseInfo": self._kb_info
        }

    def _build_bm25(self):
        from rank_bm25 import BM25Okapi

        self.all_docs = list(self.vector_db.docstore._dict.values())
        tokenized_corpus = [list(doc.page_content) for doc in self.all_docs]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _search_pdf(self, query: str) -> str:
        """
        SearchPDF 工具实现：RRF 融合向量检索与 BM25 检索结果

        :param query: 用户查询的问题字符串
        :return: 返回检索到的文档片段，格式为"【序号】来源: xxx, 页码: xxx\n内容: xxx"
        """
        vector_docs = self.retriever.invoke(query)[:5]

        query_tokens = list(query)
        bm25_scores = self.bm25.get_scores(query_tokens)
        top_bm25_indices = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )[:5]
        bm25_docs = [self.all_docs[i] for i in top_bm25_indices]

        rrf_scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for rank, doc in enumerate(vector_docs):
            key = doc.page_content
            rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (60 + rank + 1)
            doc_map[key] = doc

        for rank, doc in enumerate(bm25_docs):
            key = doc.page_content
            rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (60 + rank + 1)
            doc_map.setdefault(key, doc)

        if not rrf_scores:
            return "知识库中无相关信息"

        # 按 RRF 分数降序排列所有候选
        all_sorted_keys = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

        # 多文件分散：优先从不同文件各取一条，再用剩余高分补足到3条
        seen_sources = set()
        diverse_keys = []
        fallback_keys = []

        for key in all_sorted_keys:
            doc = doc_map[key]
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            if source not in seen_sources:
                diverse_keys.append(key)
                seen_sources.add(source)
            else:
                fallback_keys.append(key)

        # 合并：先放多文件结果，再补高分结果，共取3条
        final_keys = (diverse_keys + fallback_keys)[:3]

        results = []
        for i, key in enumerate(final_keys, 1):
            doc = doc_map[key]
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            page = doc.metadata.get("page", "unknown")
            content = doc.page_content[:800]
            results.append(f"【{i}】来源: {source}, 页码: {page}\n内容: {content}")

        return "\n\n".join(results)

    def _web_search(self, query: str) -> str:
        from duckduckgo_search import DDGS
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=3))
            if not results:
                return "网络搜索无结果"
            return "\n\n".join([
                f"【{i + 1}】{r['title']}\n{r['body']}"
                for i, r in enumerate(results)
            ])
        except Exception as e:
            return f"网络搜索失败: {e}"



    def _calculator(self, expression: str) -> str:
        try:
            # 只允许数学表达式，过滤危险字符
            allowed = set("0123456789+-*/()., ")
            if any(c not in allowed for c in expression):
                return "只支持基本数学运算（+ - * /）"
            result = eval(expression)
            return f"计算结果: {result}"
        except Exception as e:
            return f"计算失败: {e}"



    def _add_pdf(self, pdf_path: str) -> str:
        """动态将新 PDF 加入已有向量库"""
        import os
        if not os.path.exists(pdf_path):
            return f"文件不存在: {pdf_path}"
        try:
            import fitz
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            from langchain_core.documents import Document

            pdf = fitz.open(pdf_path)
            new_docs = []
            for i in range(len(pdf)):
                text = pdf[i].get_text()
                if text.strip():
                    new_docs.append(Document(
                        page_content=text,
                        metadata={"source": pdf_path, "page": i}
                    ))
            pdf.close()
            if not new_docs:
                return "PDF 内无可提取文字"
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            split = splitter.split_documents(new_docs)
            self.vector_db.add_documents(split)
            self.vector_db.save_local(FAISS_INDEX_PATH)  # FAISS_INDEX_PATH 需要可见
            # 重建 BM25，让新文档也能被关键词检索到
            self._build_bm25()
            record_file = os.path.join(FAISS_INDEX_PATH, "indexed_files.txt")
            fname = os.path.basename(pdf_path)
            with open(record_file, "a", encoding="utf-8") as f:
                f.write(f"\n{fname}")
            return f"已成功添加 {len(split)} 个片段到知识库"
        except Exception as e:
            return f"添加失败: {e}"

    def _kb_info(self, _query: str) -> str:
        """返回当前知识库的元信息：已入库文件列表、文件数量、向量片段总数"""
        record_file = os.path.join(FAISS_INDEX_PATH, "indexed_files.txt")
        if os.path.exists(record_file):
            with open(record_file, "r", encoding="utf-8") as f:
                files = [line.strip() for line in f if line.strip()]
        else:
            files = []

        total_chunks = len(self.all_docs)
        file_list = "\n".join([f"  - {f}" for f in files]) if files else "  （暂无记录）"
        return (
            f"知识库状态：\n"
            f"已入库文件数：{len(files)} 个\n"
            f"文件列表：\n{file_list}\n"
            f"向量片段总数：{total_chunks} 个"
        )

    def getAvailableTools(self) -> str:
        return (
            "SearchPDF: 在私有PDF知识库中检索，输入：查询问题\n"
            "WebSearch: 搜索互联网获取实时信息（PDF无答案时使用），输入：查询关键词\n"
            "Calculator: 执行数学计算，输入：数学表达式（如 1024 * 0.15）\n"
            "AddPDF: 将新PDF加入知识库，输入：PDF文件的完整路径\n"
            "KnowledgeBaseInfo: 查询知识库状态（已入库文件列表、文件数量、片段数），输入：任意字符（如\"查询\"）"
        )

    def getTool(self, tool_name: str) -> Callable:
        return self.tools.get(tool_name)
