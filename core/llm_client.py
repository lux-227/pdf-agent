import os
from typing import List

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


class LlmClient:
    """
    LLM 客户端：封装对大模型的调用

    说明：ChatOpenAI.predict_messages 已弃用，统一改为 invoke()（见 think）。
    """

    def __init__(self, model_name: str = "deepseek-chat", api_key: str = None, base_url: str = None):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.base_url = base_url or os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")

        if not self.api_key:
            raise ValueError("❌ 错误：DeepSeek API Key 未配置！请在 .env 文件中设置 DEEPSEEK_API_KEY")

        # langchain-openai：model / api_key / base_url（兼容 DeepSeek OpenAI 格式接口）
        self.client = ChatOpenAI(
            model=model_name,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=0.1
        )

    def think(self, messages: List[dict]) -> str:
        """
        调用大模型获取响应。将 dict 消息转为 LangChain Message 后 invoke。
        """
        lc_messages = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "user":
                lc_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_messages.append(AIMessage(content=content))
            elif role == "system":
                lc_messages.append(SystemMessage(content=content))
            else:
                lc_messages.append(HumanMessage(content=content))

        response = self.client.invoke(lc_messages)
        text = response.content
        if isinstance(text, str):
            return text.strip()
        return str(text).strip()
