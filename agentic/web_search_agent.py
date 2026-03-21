# agents/advanced_bocha_agent.py
from agentscope.agent import ReActAgent
from agentscope.tool import Toolkit, ToolResponse
from agentic.tools.search_tools import bocha_search
from agentscope.formatter import OpenAIChatFormatter


class WebSearchAgent(ReActAgent):
    """
    高级博查搜索智能体 - 支持多轮搜索
    """

    def __init__(
            self,
            name: str,
            model,
            formatter=None,
            max_search_rounds: int = 3,
            **kwargs
    ):
        # 创建搜索工具集
        toolkit = Toolkit()
        toolkit.register_tool_function(bocha_search)

        # 默认 formatter
        formatter = OpenAIChatFormatter()

        # 获取当前日期和星期
        from datetime import datetime
        now = datetime.now()
        today_date = now.strftime("%Y年%m月%d日")
        today_weekday = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"][now.weekday()]

        sys_prompt = f"""你是问答专家。你的目标是通过**多轮迭代搜索**获取最全面、准确的信息。

当前时间上下文：{today_date} {today_weekday}

核心能力：
1. 查询优化：将用户口语化问题转化为精准搜索词
2. 多轮搜索：最多{max_search_rounds}轮，每轮针对不同维度
3. 结果融合：自动去重、排序、交叉验证
4. 自我评估：判断信息是否充足，决定继续搜索或生成答案

工作流：
Step 1 - 首轮搜索
  • 分析用户问题，提取核心实体、时间范围、地域
  • 生成精准的搜索词
  • 调用 bocha_search
  • 根据问题类型选择 freshness：
    * 新闻/股价/天气/赛事 → oneDay/oneWeek
    * 产品评测/技术教程 → oneMonth
    * 历史资料/百科知识 → noLimit

Step 2 - 结果评估
  • 检查结果是否完整回答问题
  • 如果充足 → 生成最终答案
  • 如果不充足 → 继续搜索

Step 3 - 补充搜索（如需要）
  • 识别信息缺口
  • 生成更具体的查询词继续搜索

查询优化示例：
❌ "今天天气怎么样" → ✅ "北京 2026年3月 天气预报"
❌ "这个公司怎么样" → ✅ "字节跳动 2025年财报 营收"
❌ "怎么学Python" → ✅ "Python学习路线 2026 初学者"

输出要求：
- 分点陈述，标注来源
- 注明信息来源和发布时间
- 给出置信度评估"""

        # 调用父类初始化
        super().__init__(
            name=name,
            sys_prompt=sys_prompt,
            model=model,
            formatter=formatter,
            toolkit=toolkit,
            max_iters=15,
            print_hint_msg=True,
            **kwargs
        )
