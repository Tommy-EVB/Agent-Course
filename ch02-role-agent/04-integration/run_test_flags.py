# -*- coding: utf-8 -*-
"""实验5 验证：功能开关组合对比（记忆 / Few-shot / CoT）"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from config import Config
from inherit.llm.client import LLMClient
from agents.role_play.role_play_agent import RolePlayAgent
from inherit.memory.conversation_memory import ConversationMemory
import shutil, json
from inherit.utils.path import get_prj_root

cfg = Config.from_yaml()
mem_dir = get_prj_root() / "data" / "memories"
backup = mem_dir / "luxun_backup.json"
# 清理记忆文件，避免污染无记忆测试
for f in mem_dir.glob("*.json"):
    shutil.move(str(f), str(backup))

llm = LLMClient(
    api_key=cfg.llm.api_key_env, base_url=cfg.llm.base_url, model=cfg.llm.model,
    temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
    max_tokens=cfg.generation.max_tokens,
)

Q = "您觉得人活着的意义是什么？"

print("=" * 70)
print("  实验5 验证：四种功能开关组合对比")
print("  测试问题: " + Q)
print("=" * 70)

combos = [
    ("记忆ON + CoT + Few-shot", dict(enable_memory=True, enable_cot=True, enable_few_shot=True)),
    ("记忆ON + CoT  + 无Few-shot", dict(enable_memory=True, enable_cot=True, enable_few_shot=False)),
    ("记忆OFF + CoT  + Few-shot", dict(enable_memory=False, enable_cot=True, enable_few_shot=True)),
    ("记忆OFF + 无CoT + 无Few-shot", dict(enable_memory=False, enable_cot=False, enable_few_shot=False)),
]

for name, kw in combos:
    print("\n" + "-" * 70)
    print(f"  【{name}】")
    print("-" * 70)
    agent = RolePlayAgent(profile_name="luxun", llm=llm, **kw)
    try:
        reply = agent.chat(Q)
        print(f"  鲁迅: {reply}")
    except Exception as e:
        print(f"  [错误] {type(e).__name__}: {e}")
    print(f"  记忆可用: {agent.memory is not None}")
    # 清理记忆，避免后续测试污染
    if agent.memory is not None:
        agent.memory.reset()

# 恢复记忆文件
if backup.exists():
    shutil.move(str(backup), str(backup.with_name("luxun.json")))

print("\n" + "=" * 70)
print("  验证完成")
print("=" * 70)
