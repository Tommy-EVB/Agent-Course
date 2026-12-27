# -*- coding: utf-8 -*-
"""实验5 验证：与新发现角色（林徽因）对话"""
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
print("  实验5 验证：与新角色林徽因对话（--discover 产物）")
print("=" * 60)
print(f"  模型: {llm.model}")

agent = RolePlayAgent(profile_name="林徽因", llm=llm, enable_memory=True, enable_cot=True)

tests = [
    "林先生，您觉得建筑和诗歌有什么相通之处？",
    "您当年在宾大因为建筑系不收女生而改入美术系，会觉得遗憾吗？",
    "您参与设计了国徽，能谈谈感受吗？",
]
for q in tests:
    print(f"\n你: {q}")
    try:
        reply = agent.chat(q)
        print(f"林徽因: {reply}")
    except Exception as e:
        print(f"[错误] {type(e).__name__}: {e}")

print("\n" + "=" * 60)
print("  对话轮数: %d" % agent.turn_count)
print("=" * 60)
