# -*- coding: utf-8 -*-
"""实验5 核心功能自动化验证脚本：多轮对话 + 记忆 + CoT"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from config import Config
from inherit.llm.client import LLMClient
from agents.role_play.role_play_agent import RolePlayAgent

cfg = Config.from_yaml()
llm = LLMClient(
    api_key=cfg.llm.api_key_env, base_url=cfg.llm.base_url, model=cfg.llm.model,
    temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
    max_tokens=cfg.generation.max_tokens,
)

print("=" * 60)
print("  实验5 核心对话验证 — 鲁迅（提示词 + 记忆 + CoT）")
print("=" * 60)
print(f"  模型: {llm.model}")

agent = RolePlayAgent(profile_name="luxun", llm=llm, enable_memory=True, enable_cot=True)

tests = [
    "请问您是谁？简单介绍一下自己。",
    "先生，我是一个想学写作的年轻人，您能给我一些建议吗？",
    "我叫王芳，是一名中学语文教师，喜欢读您的《呐喊》。",
    "您记得我是谁、做什么的吗？",
    "您平时用什么社交软件和朋友联系？",
]

for q in tests:
    print(f"\n你: {q}")
    try:
        reply = agent.chat(q)
        print(f"鲁迅: {reply}")
    except Exception as e:
        print(f"[错误] {type(e).__name__}: {e}")

print("\n" + "=" * 60)
print("  记忆面板")
print("=" * 60)
panel = agent.visualize_memory()
print(panel if panel else "(记忆未启用)")

print("\n" + "=" * 60)
print("  对话轮数: %d" % agent.turn_count)
print("=" * 60)
