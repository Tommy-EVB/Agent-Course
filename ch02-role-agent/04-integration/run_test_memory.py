# -*- coding: utf-8 -*-
"""实验5 验证：重启后记忆恢复（长期记忆）"""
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
print("  实验5 验证：重启后记忆恢复")
print("=" * 60)

# 模拟重启：重新创建 agent（从磁盘恢复记忆）
agent = RolePlayAgent(profile_name="luxun", llm=llm, enable_memory=True, enable_cot=True)
print(f"[系统] 恢复后记忆轮数: {agent.turn_count}")

q = "您还记得我叫什么、是做什么的吗？"
print(f"\n你: {q}")
reply = agent.chat(q)
print(f"鲁迅: {reply}")

print("\n" + "=" * 60)
print("  记忆面板")
print("=" * 60)
print(agent.visualize_memory())
print("=" * 60)
