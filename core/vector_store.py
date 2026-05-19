from typing import List

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

from core.document_loader import FAISS_INDEX_PATH, HF_EMBEDDING_MODEL


def build_and_save_faiss(
    split_docs: List[Document],
    embeddings: HuggingFaceEmbeddings,
    index_path: str = FAISS_INDEX_PATH,
) -> FAISS:
    """从文档构建 FAISS 并 save_local（新建索引时使用）。"""
    print("🆕 构建新向量库并保存到本地...")
    vector_db = FAISS.from_documents(split_docs, embeddings)
    vector_db.save_local(index_path)
    print(f"💾 向量库已保存: {index_path}")
    return vector_db


def load_faiss_local(embeddings: HuggingFaceEmbeddings, index_path: str = FAISS_INDEX_PATH) -> FAISS:
    """
    仅加载本地 FAISS。新版反序列化需 allow_dangerous_deserialization=True（仅信任本机自建索引时开启）。
    """
    print(f"📂 从本地加载向量库: {index_path}")
    return FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )
