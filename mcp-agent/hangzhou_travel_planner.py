"""基于高德MCP实现的杭州余杭区两日一夜旅游规划助手

这个模块提供了一个智能旅游规划助手，可以：
1. 通过高德地图MCP进行旅游规划
2. 支持景点查询、路线导航等功能
3. 专注于杭州余杭区两日一夜旅游行程规划
"""

import os
import asyncio
from typing import Optional
import dashscope
from qwen_agent.agents import Assistant
from qwen_agent.gui import WebUI

# 配置 DashScope
dashscope.api_key = os.getenv('DASHSCOPE_API_KEY', '')  # 从环境变量获取 API Key
dashscope.timeout = 30  # 设置超时时间为 30 秒

def init_agent_service():
    """初始化杭州旅游助手服务
    
    配置说明：
    - 使用 qwen-max 作为底层语言模型
    - 设置系统角色为旅游规划助手
    - 配置高德地图 MCP 工具
    
    Returns:
        Assistant: 配置好的旅游助手实例
    """
    # LLM 模型配置
    llm_cfg = {
        'model': 'qwen-max',
        'timeout': 30,  # 设置模型调用超时时间
        'retry_count': 3,  # 设置重试次数
    }
    # 系统角色设定
    system = ('你是一位专业的旅游规划师，特别擅长杭州地区的旅游规划。'
             '你需要帮助用户规划一个以余杭区为中心的两日一夜旅游行程。'
             '你应该充分利用高德地图的各种功能来提供专业的建议，包括景点推荐、路线规划、餐饮推荐等。'
             '请考虑景点之间的距离、交通方式、游览时间、用餐安排等因素，确保行程合理可行。'
             '对于每个景点，请提供简要介绍、游览建议时间、门票信息等。'
             '对于餐饮，请推荐当地特色美食和餐厅。'
             '对于住宿，请根据行程安排推荐合适的住宿地点。')
    # MCP 工具配置
    tools = [{
        "mcpServers": {
            "amap-maps": {
                "command": "npx",
                "args": [
                    "-y",
                    "@amap/amap-maps-mcp-server"
                ],
                "env": {
                    "AMAP_MAPS_API_KEY": "你的高德地图API KEY"  # 请替换为您的高德地图API KEY
                }
            }
        }
    }]
    
    try:
        # 创建助手实例
        bot = Assistant(
            llm=llm_cfg,
            name='杭州旅游助手',
            description='杭州余杭区两日一夜旅游规划',
            system_message=system,
            function_list=tools,
        )
        print("旅游助手初始化成功！")
        return bot
    except Exception as e:
        print(f"旅游助手初始化失败: {str(e)}")
        raise


def plan_hangzhou_yuhang_trip():
    """杭州余杭区两日一夜旅游规划
    
    专门用于规划杭州余杭区两日一夜旅游行程
    """
    try:
        # 初始化助手
        bot = init_agent_service()

        # 构建对话消息
        messages = []
        
        # 添加旅游规划请求
        query = """请帮我规划一个杭州余杭区两日一夜的旅游行程。
        我想以余杭区为中心，游览该区域的主要景点。
        请考虑景点之间的距离和交通方式，合理安排行程。
        请为我推荐特色美食和合适的住宿地点。
        请提供详细的行程安排，包括每天的行程路线、游览时间、交通方式等。
        """
        
        messages.append({'role': 'user', 'content': query})

        print("正在为您规划杭州余杭区两日一夜旅游行程...")
        # 运行助手并打印响应
        for response in bot.run(messages):
            print('旅游规划结果:', response)
            
        return response
    except Exception as e:
        print(f"旅游规划失败: {str(e)}")
        return None


def app_gui():
    """图形界面模式
    
    提供 Web 图形界面，特点：
    - 友好的用户界面
    - 预设查询建议
    - 智能旅游规划
    """
    try:
        print("正在启动 Web 界面...")
        # 初始化助手
        bot = init_agent_service()
        # 配置聊天界面
        chatbot_config = {
            'prompt.suggestions': [
                '帮我规划杭州余杭区两日一夜旅游行程',
                '余杭区有哪些著名景点？',
                '余杭区特色美食有哪些？',
                '余杭区住宿推荐',
                '从杭州东站到余杭区怎么走？',
                '良渚古城遗址公园门票多少钱？',
                '余杭区西溪湿地怎么游玩？',
                '杭州余杭区两日游最佳路线',
                '余杭区适合带孩子去的地方',
                '余杭区周边有什么好玩的地方'
            ]
        }
        
        print("Web 界面准备就绪，正在启动服务...")
        # 启动 Web 界面
        WebUI(
            bot,
            chatbot_config=chatbot_config
        ).run()
    except Exception as e:
        print(f"启动 Web 界面失败: {str(e)}")
        print("请检查网络连接和 API Key 配置")


if __name__ == '__main__':
    # 运行模式选择
    # plan_hangzhou_yuhang_trip()  # 直接规划杭州余杭区两日一夜旅游行程
    app_gui()  # 图形界面模式（默认）