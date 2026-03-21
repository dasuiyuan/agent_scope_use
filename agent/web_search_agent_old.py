# agents/advanced_bocha_agent.py
import agentscope
from agentscope.agent import ReActAgent
from agentscope.tool import Toolkit, ToolResponse
from agentscope.message import Msg, TextBlock
from agentscope.formatter import OpenAIChatFormatter  # 或其他 formatter
from typing import List, Dict, Optional, Callable
import os
import requests
import json
from dataclasses import dataclass
from datetime import datetime


@dataclass
class SearchRound:
    """记录每轮搜索"""
    round_num: int
    query: str
    freshness: str
    results: List[Dict]
    summary: str
    timestamp: str


class BoChaSearchManager:
    """博查搜索管理器 - 支持多轮搜索和结果融合"""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("BOCHA_API_KEY")
        self.base_url = "https://api.bochaai.com/v1/web-search"
        self.search_history: List[SearchRound] = []
        self.max_rounds = 3

    def search(self, query: str, freshness: str = "noLimit",
               count: int = 10, round_num: int = 1) -> str:
        """
        执行单轮搜索，并记录历史
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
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
                self.base_url,
                headers=headers,
                json=payload,
                timeout=30
            )
            data = resp.json()

            # 解析结果
            ai_answer = data.get("answer", {}).get("content", "")
            web_results = []

            search_data = data.get("data", {})

            # 解析网页结果（适配真实字段名）
            if "webPages" in search_data and "value" in search_data["webPages"]:
                for item in search_data["webPages"]["value"]:
                    # 提取时间并格式化
                    pub_time = item.get("datePublished", "")
                    if pub_time:
                        # 简化时间显示：2026-03-19T12:17:02+08:00 -> 2026-03-19
                        pub_time = pub_time[:10] if "T" in pub_time else pub_time

                    web_results.append({
                        "title": item.get("name", ""),  # 博查用 name 不是 title
                        "url": item.get("url", ""),
                        "snippet": item.get("snippet", ""),  # 博查用 snippet
                        "site": item.get("siteName", ""),
                        "time": pub_time,
                        # 博查没有 score，用索引作为排序依据
                        "index": len(web_results)
                    })

            # 记录本轮
            round_data = SearchRound(
                round_num=round_num,
                query=query,
                freshness=freshness,
                results=web_results,
                summary=ai_answer,
                timestamp=datetime.now().isoformat()
            )
            self.search_history.append(round_data)

            # 格式化返回给ReAct
            output = []
            if ai_answer:
                output.append(f"【AI摘要】{ai_answer}")

            output.append(f"【找到{len(web_results)}条结果】")
            for i, r in enumerate(web_results[:5], 1):
                output.append(
                    f"{i}. {r['title']} | {r['site']} | {r['time']}\n"
                    f"   {r['snippet'][:150]}..."
                )

            return "\n".join(output)

        except Exception as e:
            return f"搜索失败: {str(e)}"

    def get_merged_context(self, max_items: int = 15) -> str:
        """
        融合多轮搜索结果，去重排序
        """
        all_results = []
        seen_urls = set()

        # 按轮次收集，去重
        for round_data in self.search_history:
            for r in round_data.results:
                if r["url"] not in seen_urls:
                    seen_urls.add(r["url"])
                    all_results.append({
                        **r,
                        "round": round_data.round_num,
                        "query": round_data.query
                    })

        # 按分数排序
        all_results.sort(key=lambda x: x.get("score", 0), reverse=True)

        # 格式化
        lines = [f"【融合搜索结果】共{len(all_results)}条（去重后）\n"]
        for i, r in enumerate(all_results[:max_items], 1):
            lines.append(
                f"[{i}] {r['title']}\n"
                f"    来源: {r['site']} | 时间: {r['time']} | 相关度: {r.get('score', 'N/A')}\n"
                f"    摘要: {r['snippet'][:200]}...\n"
                f"    链接: {r['url']}"
            )

        # 添加各轮AI摘要
        lines.append("\n【各轮分析】")
        for rd in self.search_history:
            if rd.summary:
                lines.append(f"轮次{rd.round_num}({rd.query}): {rd.summary[:200]}...")

        return "\n".join(lines)

    def get_search_stats(self) -> Dict:
        """获取搜索统计"""
        return {
            "total_rounds": len(self.search_history),
            "queries": [r.query for r in self.search_history],
            "total_results": sum(len(r.results) for r in self.search_history),
            "unique_results": len(set(
                r["url"]
                for rd in self.search_history
                for r in rd.results
            ))
        }


def create_search_tools(manager: BoChaSearchManager):
    """
    为每个实例创建独立的工具函数
    避免全局变量导致的串数据问题
    """

    def bocha_search(query: str, freshness: str = "noLimit",
                     count: int = 10, round_num: int = 1) -> ToolResponse:
        """
        使用博查搜索网络信息。

        Args:
            query: 优化后的搜索查询词
            freshness: 时效性(oneDay/oneWeek/oneMonth/oneYear/noLimit)
            count: 返回数量
            round_num: 当前轮次(1-3)

        Returns:
            ToolResponse: 搜索结果
        """
        # 使用传入的 manager 实例，不是全局变量！
        result_text = manager.search(
            query=query,
            freshness=freshness,
            count=count,
            round_num=round_num
        )

        return ToolResponse(
            content=[TextBlock(type="text", text=result_text)],
            is_last=True
        )

    def get_merged_results() -> ToolResponse:
        """
        获取融合后的多轮搜索结果。
        """
        merged_text = manager.get_merged_context()

        return ToolResponse(
            content=[TextBlock(type="text", text=merged_text)],
            is_last=True
        )

    return bocha_search, get_merged_results


class AdvancedBoChaAgent(ReActAgent):
    """
    高级博查搜索智能体 - 支持查询优化、多轮搜索、结果融合
    """

    def __init__(
            self,
            name: str,
            model,  # ChatModelBase 实例
            formatter=None,  # FormatterBase 实例
            max_search_rounds: int = 3,
            step_callback: Optional[Callable[[str, str, dict], None]] = None,
            **kwargs
    ):
        # 每个实例独立的搜索管理器！
        self.search_manager = BoChaSearchManager(api_key="sk-5ec37a878b63430c8e76ab88cb78811f")
        self.max_rounds = max_search_rounds


        # 为当前实例创建工具函数（闭包绑定）
        bocha_search, get_merged = create_search_tools(self.search_manager)

        # 初始化工具集
        toolkit = Toolkit()
        toolkit.register_tool_function(bocha_search)
        toolkit.register_tool_function(get_merged)

        # 如果没有提供 formatter，使用默认的 JsonFormatter
        if formatter is None:
            from agentscope.formatter import OpenAIChatFormatter
            formatter = OpenAIChatFormatter()

        sys_prompt = f"""你是高级博查搜索专家。你的目标是通过**多轮迭代搜索**获取最全面、准确的信息。

核心能力：
1. 查询优化：将用户口语化问题转化为精准搜索词
2. 多轮搜索：最多{max_search_rounds}轮，每轮针对不同维度
3. 结果融合：自动去重、排序、交叉验证
4. 自我评估：判断信息是否充足，决定继续搜索或生成答案

工作流（必须遵循）：
Step 1 - 首轮搜索
  • 分析用户问题，提取：核心实体、时间范围、地域、具体需求
  • 生成精准的搜索词（去除口语化，添加关键实体）
  • 调用 bocha_search，round_num=1
  • 根据问题类型选择 freshness：
    * 新闻/股价/天气/赛事 → oneDay/oneWeek
    * 产品评测/技术教程 → oneMonth
    * 历史资料/百科知识 → noLimit

Step 2 - 结果评估（自我反思）
  • 检查结果是否完整回答原问题
  • 判断维度：信息完整性、时效性、权威性、多角度性
  • 如果充足 → 调用 get_merged_results → 生成答案
  • 如果不充足 → 进入Step 3

Step 3 - 补充搜索（如需要）
  • 识别信息缺口：缺少什么？哪个角度没覆盖？
  • 生成补充查询词（更具体、更深入，或针对不同时间范围）
  • 调用 bocha_search，round_num=2 或 3
  • 重复Step 2评估

Step 4 - 综合输出
  • 调用 get_merged_results 获取融合结果
  • 生成结构化答案，标注来源和置信度

查询优化示例：
❌ "今天天气怎么样" → ✅ "北京 2026年3月19日 天气预报 实时"
❌ "这个公司怎么样" → ✅ "字节跳动 2025年财报 营收 员工评价"
❌ "怎么学Python" → ✅ "Python学习路线 2025 初学者 实战项目推荐"

输出格式：
【答案】综合多轮搜索的完整回答（分点陈述，引用来源编号如[1][2]）
【信息来源】标注主要参考的网站名称和发布时间
【搜索过程】简要说明进行了几轮搜索，覆盖了哪些角度
【置信度】高/中/低（基于来源权威性、时效性、多源一致性判断）"""

        # 调用父类初始化 - 使用正确的参数名
        super().__init__(
            name=name,
            sys_prompt=sys_prompt,
            model=model,  # 直接传入模型实例
            formatter=formatter,  # 传入 formatter 实例
            toolkit=toolkit,
            max_iters=15,
            print_hint_msg=True,
            **kwargs
        )

        self.max_rounds = max_search_rounds

    def forward(self, x: Msg) -> Msg:
        """每次调用重置当前实例的搜索状态"""
        # 重置当前实例的 manager，不影响其他实例！
        self.search_manager = BoChaSearchManager(api_key="sk-5ec37a878b63430c8e76ab88cb78811f")

        # 重新创建工具函数（绑定新的 manager）
        bocha_search, get_merged = create_search_tools(self.search_manager)
        self.toolkit = Toolkit()
        self.toolkit.register_tool_function(bocha_search)
        self.toolkit.register_tool_function(get_merged)

        if self.step_callback:
            self.step_callback("task_start", "开始搜索", {
                "query": x.content,
                "max_rounds": self.max_rounds
            })

        result = super().__call__(x)

        if self.step_callback:
            self.step_callback("task_end", "搜索完成", {
                "search_stats": self.search_manager.get_search_stats()
            })

        return result

    def get_search_report(self) -> Dict:
        """获取本次搜索的详细报告"""
        return self.search_manager.get_search_stats()
