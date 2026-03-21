# web_search_demo.py
import asyncio

from openai import base_url

from agent.web_search_agent_old import AdvancedBoChaAgent
from agentscope.message import Msg
from agentscope.model import DashScopeChatModel  # 或其他模型


async def demo():
    # 初始化模型实例（根据你的配置选择）
    # model = DashScopeChatModel(
    #     model_name="qwen-max",
    #     api_key=os.getenv("DASHSCOPE_API_KEY"),
    #     stream=True,
    # )

    # 或者使用其他模型
    from agentscope.model import OpenAIChatModel
    model = OpenAIChatModel(
        model_name="qwen3.5-27b",
        api_key="sk-utByui4YuDtHUb2pTVzGIwP5lw8mcfcdQnRXeE8Gy1RupxUk",
        client_args={
            "base_url": "https://aigc.x-see.cn/v1",
        },
        stream=True,  # 可选
    )

    # 创建智能体，传入 model 实例
    agent = AdvancedBoChaAgent(
        name="BoChaPro",
        model=model,  # 传入模型实例，不是字符串
        max_search_rounds=3
    )

    query = "2025年适合视频剪辑的笔记本电脑推荐，预算8000元左右"

    print(f"\n{'=' * 60}")
    print(f"问题：{query}")
    print(f"{'=' * 60}")

    msg = Msg(name="User", content=query, role="user")
    response = await agent(msg)

    print(f"\n【最终回答】\n{response.content}")
    print(f"\n【搜索报告】{agent.get_search_report()}")



if __name__ == "__main__":
    import os

    asyncio.run(demo())
