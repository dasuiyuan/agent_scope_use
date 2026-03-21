"""搜索工具模块"""

from agentscope.tool import Toolkit, ToolResponse
from agentscope.message import TextBlock
from typing import Optional
import os
import requests

BOCHA_API_KEY = "sk-5ec37a878b63430c8e76ab88cb78811f"
BOCHA_API_URL = "https://api.bochaai.com/v1/web-search"


def bocha_search(
        query: str,
        freshness: str = "noLimit",
        count: int = 10
) -> ToolResponse:
    """
    使用博查搜索网络信息。

    Args:
        query: 搜索查询词
        freshness: 时效性(oneDay/oneWeek/oneMonth/oneYear/noLimit)
        count: 返回数量

    Returns:
        ToolResponse: 搜索结果
    """
    api_key = BOCHA_API_KEY
    base_url = BOCHA_API_URL
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "query": query,
        "freshness": freshness,
        "count": count,
        "answer": True
    }

    try:
        resp = requests.post(
            base_url,
            headers=headers,
            json=payload,
            timeout=5
        )
        data = resp.json()

        # 解析 AI 摘要
        ai_answer = data.get("answer", {}).get("content", "")
        web_results = []

        search_data = data.get("data", {})

        # 解析网页结果
        if "webPages" in search_data and "value" in search_data["webPages"]:
            for item in search_data["webPages"]["value"]:
                pub_time = item.get("datePublished", "")
                if pub_time:
                    pub_time = pub_time[:10] if "T" in pub_time else pub_time

                web_results.append({
                    "title": item.get("name", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("snippet", ""),
                    "site": item.get("siteName", ""),
                    "time": pub_time,
                })

        # 格式化返回
        output = []
        if ai_answer:
            output.append(f"【AI摘要】{ai_answer}")

        output.append(f"【找到{len(web_results)}条结果】")
        for i, r in enumerate(web_results[:5], 1):
            output.append(
                f"{i}. {r['title']} | {r['site']} | {r['time']}\n"
                f"   {r['snippet'][:150]}..."
            )

        result_text = "\n".join(output)

    except Exception as e:
        result_text = f"搜索失败: {str(e)}"

    return ToolResponse(
        content=[TextBlock(type="text", text=result_text)],
        is_last=True
    )
