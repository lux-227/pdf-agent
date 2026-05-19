import os
from typing import List

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# 向量库持久化目录（与 embeddings 模型一致时才可加载；勿混用不同 embedding 建库）
FAISS_INDEX_PATH = "./faiss_index"

# 中文友好多语言句向量模型（首次运行自动下载，体积约 1.2GB，请耐心等待）
HF_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def load_pdf_documents_from_folder(pdf_folder: str) -> List[Document]:
    """
    更鲁棒的 PDF 批量加载：优先 pymupdf (fitz) 按页抽取；失败则回退 PyPDFDirectoryLoader (pypdf)。
    仍以文件夹为单位批量处理，不增加 CLI 参数。
    """
    docs: List[Document] = []
    try:
        import fitz  # pymupdf
        for root, _, files in os.walk(pdf_folder):
            for fname in files:
                if not fname.lower().endswith(".pdf"):
                    continue
                path = os.path.join(root, fname)
                try:
                    pdf = fitz.open(path)
                    for page_index in range(len(pdf)):
                        page = pdf[page_index]
                        text = page.get_text()
                        if text and text.strip():
                            docs.append(
                                Document(
                                    page_content=text,
                                    metadata={"source": path, "page": page_index},
                                )
                            )
                    pdf.close()
                except Exception as e:
                    print(f"⚠️ pymupdf 单文件失败，将尝试后续回退: {path} — {e}")
        if docs:
            print("ℹ️ 已使用 pymupdf (fitz) 加载 PDF")
            return docs
        print("⚠️ pymupdf 未得到有效页面，回退到 PyPDFDirectoryLoader")
    except ImportError:
        print("⚠️ 未安装 pymupdf，使用 PyPDFDirectoryLoader (pypdf)")
    except Exception as e:
        print(f"⚠️ pymupdf 批量加载异常: {e}，回退到 PyPDFDirectoryLoader")

    loader = PyPDFDirectoryLoader(pdf_folder)
    return loader.load()


def _faiss_index_dir_ready(index_path: str) -> bool:
    """目录存在且非空则认为已有可加载的本地索引。"""
    return os.path.isdir(index_path) and len(os.listdir(index_path)) > 0


def _sync_new_pdfs(vector_db: FAISS, pdf_folder: str, embeddings) -> FAISS:
    """
    检查 pdf_folder 里的 PDF，把还没入库的文件追加到 vector_db。
    已入库的文件名记录在 faiss_index/indexed_files.txt 里。
    """
    record_file = os.path.join(FAISS_INDEX_PATH, "indexed_files.txt")
    if os.path.exists(record_file):
        with open(record_file, "r", encoding="utf-8") as f:
            indexed = set(line.strip() for line in f if line.strip())
    else:
        indexed = set()

    new_pdfs = []
    if os.path.exists(pdf_folder):
        for fname in os.listdir(pdf_folder):
            if fname.lower().endswith(".pdf") and fname not in indexed:
                new_pdfs.append(fname)

    if not new_pdfs:
        print("✅ 所有 PDF 已入库，无需同步")
        return vector_db

    print(f"🆕 检测到 {len(new_pdfs)} 个新 PDF，正在追加入库：{new_pdfs}")

    import fitz
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    for fname in new_pdfs:
        path = os.path.join(pdf_folder, fname)
        try:
            pdf = fitz.open(path)
            new_docs = []
            for i in range(len(pdf)):
                text = pdf[i].get_text()
                if text.strip():
                    new_docs.append(Document(
                        page_content=text,
                        metadata={"source": path, "page": i}
                    ))
            pdf.close()
            if not new_docs:
                print(f"⚠️ {fname} 无可提取文字，跳过")
                continue
            split = splitter.split_documents(new_docs)
            vector_db.add_documents(split)
            indexed.add(fname)
            print(f"  ✅ 已追加：{fname}（{len(split)} 个片段）")
        except Exception as e:
            print(f"  ❌ 追加失败：{fname} — {e}")

    vector_db.save_local(FAISS_INDEX_PATH)
    with open(record_file, "w", encoding="utf-8") as f:
        f.write("\n".join(indexed))
    print("💾 增量同步完成，向量库已保存")
    return vector_db
