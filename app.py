import gradio as gr
import os
from core.agent import run_pdf_agent
from core.document_loader import FAISS_INDEX_PATH, _faiss_index_dir_ready
# ── 全局 agent（只初始化一次，避免重复建库）──
agent = None

def initialize_agent(pdf_folder: str = "./pdfs"):
    """启动时初始化 agent，返回状态信息"""
    global agent
    os.makedirs(pdf_folder, exist_ok=True)
    agent = run_pdf_agent(pdf_folder)
    if agent is None:
        return "❌ 初始化失败，请检查 PDF 文件夹和 API Key"
    return "✅ Agent 就绪，可以开始提问"


def chat(user_message: str, history: list):
    """
    Gradio ChatInterface 的回调函数
    history 格式：[{"role": "user", "content": ...}, {"role": "assistant", "content": ...}, ...]
    """
    global agent
    if agent is None:
        return "❌ Agent 未初始化，请先点击【初始化 Agent】按钮"
    if not user_message.strip():
        return "请输入问题"

    answer = agent.run(user_message)
    return answer


def upload_pdf(files):
    """处理上传的 PDF 文件，保存到 ./pdfs 文件夹"""
    if not files:
        return "未选择文件"
    os.makedirs("./pdfs", exist_ok=True)
    saved = []
    for f in files:
        filename = os.path.basename(f.name)
        dest = os.path.join("./pdfs", filename)
        with open(f.name, "rb") as src, open(dest, "wb") as dst:
            dst.write(src.read())
        saved.append(filename)

    lines = [f"✅ 已上传：{', '.join(saved)}"]
    if agent is not None:
        add_pdf = agent.tool_executor.getTool("AddPDF")
        for filename in saved:
            dest = os.path.join("./pdfs", filename)
            lines.append(f"{filename}: {add_pdf(dest)}")
    else:
        lines.append("点击【初始化 Agent】加载到知识库")
    return "\n".join(lines)


# ── 界面构建 ──
with gr.Blocks(theme=gr.themes.Soft(), title="PDF 智能问答 Agent") as demo:

    gr.Markdown(
        "# 📄 PDF 智能问答 Agent\n"
        "`ReAct` · `RAG` · `RRF混合检索` · `DeepSeek`"
    )

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Accordion("📁 文件管理", open=True):
                pdf_upload = gr.File(
                    label="上传 PDF 文件",
                    file_types=[".pdf"],
                    file_count="multiple",
                )
                upload_btn = gr.Button("📤 上传文件")
                upload_status = gr.Textbox(label="上传状态", interactive=False, lines=2)

            with gr.Accordion("⚙️ 系统控制", open=True):
                init_btn = gr.Button("🚀 初始化 Agent", variant="primary")
                init_status = gr.Textbox(label="初始化状态", interactive=False, lines=2)

            with gr.Accordion("📖 使用说明", open=False):
                gr.Markdown(
                    "**使用步骤：**\n"
                    "1. 上传 PDF 文件（可多选）\n"
                    "2. 点击「初始化 Agent」\n"
                    "3. 在右侧对话框提问\n\n"
                    "**支持的工具：**\n"
                    "- 🔍 **SearchPDF**：检索知识库\n"
                    "- 🌐 **WebSearch**：搜索网络\n"
                    "- 🧮 **Calculator**：数学计算\n"
                    "- ➕ **AddPDF**：动态添加文件\n"
                    "- 📊 **KnowledgeBaseInfo**：查询知识库状态"
                )

        with gr.Column(scale=3):
            gr.ChatInterface(
                fn=chat,
                chatbot=gr.Chatbot(height=600),
                textbox=gr.Textbox(
                    placeholder="请输入你的问题，支持中英文...",
                    scale=7,
                ),
                examples=[
                    "这份文档的主要内容是什么？",
                    "请帮我计算 1024 * 0.85",
                    "搜索一下最新的AI新闻",
                ],
            )

    upload_btn.click(fn=upload_pdf, inputs=[pdf_upload], outputs=[upload_status])
    init_btn.click(fn=initialize_agent, outputs=[init_status])


if __name__ == "__main__":
    # 如果已有向量库，自动初始化
    if _faiss_index_dir_ready(FAISS_INDEX_PATH):
        print("检测到本地向量库，自动初始化...")
        initialize_agent()

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False  # 改成 True 可以生成公网链接（演示用）
    )