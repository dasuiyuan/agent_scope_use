# web_search_demo.py
import asyncio
from agentic.web_search_agent import WebSearchAgent
from agentscope.message import Msg
from agentscope.model import OpenAIChatModel
from agentscope.agent import AgentBase
from typing import Any


def create_jdy_qwen_model() -> OpenAIChatModel:
    """创建 OpenAIChatModel 实例。

    注意：对于 qwen3-32b 等模型，需要通过 generate_kwargs 传入
    extra_body 参数来禁用思考模式。

    Returns:
        OpenAIChatModel: 配置好的模型实例
    """
    return OpenAIChatModel(
        model_name="qwen3-32b",
        api_key="190ba3476f374e3b80beae2fbefcc13d",
        stream=True,
        client_kwargs={
            "base_url": "https://inference-jdaip-cn-north-1.jdcloud.com/queue-810da73db1834f935beab758983266a5/gwapi/predict/jmt-prod-qwen3-32b/v1"
        },
        # 通过 generate_kwargs 传入 extra_body 参数
        # 这样每次调用模型时都会自动带上这个参数
        generate_kwargs={
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
        },
    )


def create_xiaojing_model() -> OpenAIChatModel:
    return OpenAIChatModel(
        model_name="qwen3.5-27b",
        api_key="sk-utByui4YuDtHUb2pTVzGIwP5lw8mcfcdQnRXeE8Gy1RupxUk",
        client_args={
            "base_url": "https://aigc.x-see.cn/v1",
        },
        stream=True,  # 可选
    )


# 定义 post_print hook，用于流式打印消息
def post_print_hook(
        self: AgentBase,
        kwargs: dict,
        output: None,
) -> None:
    """流式打印 hook - 每次消息打印时调用"""
    msg = kwargs["msg"]
    last = kwargs["last"]

    for block in msg.get_content_blocks():
        if block["type"] == "text":
            print(block["text"], end="", flush=True)
        elif block["type"] == "thinking":
            print(f"[思考中...] {block['thinking']}", end="", flush=True)

    if last:
        print()  # 最后换行


# 定义 pre_print hook，用于流式打印消息
def pre_print_hook(
        self: AgentBase,
        kwargs: dict
) -> None:
    """流式打印 hook - 每次消息打印时调用"""
    msg = kwargs["msg"]
    messsage_data = msg.to_dict()
    # for block in msg.get_content_blocks():
    #     if block["type"] == "text":
    #         print(f"printer】{block['text']}", end="", flush=True)
    #     elif block["type"] == "thinking":
    #         print(f"[思考中...] {block['thinking']}", end="", flush=True)
    #     elif block["type"] == "tool_use":
    #         print(f"[工具调用] {block['name']}", end="", flush=True)


# 定义 pre_print hook，用于流式打印消息
def pre_reasoning_hook(
        self: AgentBase,
        kwargs: dict
) -> None:
    if "msg" in kwargs:
        msg = kwargs["msg"]
        for block in msg.get_content_blocks():
            if block["type"] == "text":
                print(f"printer】{block['text']}", end="", flush=True)
            elif block["type"] == "thinking":
                print(f"[思考中...] {block['text']}", end="", flush=True)
            elif block["type"] == "tool_use":
                print(f"[工具调用] {block['name']}", end="", flush=True)


def cls_pre_reply_hook(
        self: AgentBase,
        kwargs: dict[str, Any],
) -> dict[str, Any]:
    """修改消息内容的前置回复钩子。"""
    msg = kwargs["msg"]
    msg.content += "[cls-pre-reply]"
    # 返回修改后的 kwargs
    return {
        **kwargs,
        "msg": msg,
    }


def cls_post_reply_hook(
        self: AgentBase,
        kwargs: dict,
        output: None,
) -> dict[str, Any]:
    """修改消息内容的前置回复钩子。"""
    msg = kwargs["msg"]
    msg.content += "[cls-pre-reply]"
    # 返回修改后的 kwargs
    return {
        **kwargs,
        "msg": msg,
    }


async def demo():
    # 或者使用其他模型
    model = create_jdy_qwen_model()

    # 创建智能体，传入 model 实例
    agent = WebSearchAgent(
        name="BoChaPro",
        model=model,  # 传入模型实例，不是字符串
        max_search_rounds=3
    )

    # # 注册 post_print hook 实现流式打印
    agent.register_instance_hook(
        hook_type="pre_print",
        hook_name="streaming_print",
        hook=pre_print_hook,
    )
    agent.register_instance_hook(
        hook_type="post_print",
        hook_name="streaming_print",
        hook=post_print_hook
    )

    agent.register_instance_hook(
        hook_type="pre_reasoning",
        hook_name="pre_reasoning",
        hook=pre_reasoning_hook)

    while True:
        # 交互式输入查询
        query = input("\n请输入您的问题（输入 q 退出）：").strip()

        if not query:
            print("问题不能为空，请重新输入。")
            continue

        if query.lower() == "q":
            print("感谢使用，再见！")
            break

        print(f"\n{'=' * 60}")
        print(f"问题：{query}")
        print(f"{'=' * 60}")

        msg = Msg(name="User", content=query, role="user")
        response = await agent(msg)

        print(f"\n【最终回答】\n{response.content}")


if __name__ == "__main__":
    import os

    asyncio.run(demo())
