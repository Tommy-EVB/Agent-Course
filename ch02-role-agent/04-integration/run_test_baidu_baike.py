# -*- coding: utf-8 -*-
"""实验5 验证：百度百科兜底 — --discover 完整流程（搜索→提取→保存→对话）"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from config import Config
from inherit.llm.client import LLMClient
from inherit.llm.tool_client import ToolLLMClient
from inherit.prompt.prompt_manager import PromptManager
from inherit.tools.baidu_baike_search import BaiduBaikeSearch
from inherit.tools.save_yaml import SaveYaml
from inherit.tools.read_url import ReadUrl
from inherit.tools.wikipedia_search import WikipediaSearch
from agents.role_play.profile_extractor_agent import ExtractProfile
from agents.role_play.profile_extractor_agent import ProfileExtractorAgent
from agents.role_play.role_play_agent import RolePlayAgent
from inherit.utils.path import get_prj_root

cfg = Config.from_yaml()
pm = PromptManager(get_prj_root() / "prompts")
llm = LLMClient(
    api_key=cfg.llm.api_key_env, base_url=cfg.llm.base_url, model=cfg.llm.model,
    temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
    max_tokens=cfg.generation.max_tokens,
)
tool_llm = ToolLLMClient(
    api_key=cfg.llm.api_key_env, base_url=cfg.llm.base_url, model=cfg.llm.model,
    temperature=cfg.generation.temperature, top_p=cfg.generation.top_p,
    max_tokens=cfg.generation.max_tokens,
)

TARGET = "李白"
print("=" * 60)
print(f"  实验5 验证：--discover {TARGET}（百度百科兜底）")
print("=" * 60)

# 构造 Agent（含百度百科工具）
extractor = ExtractProfile(tool_llm, pm)
agent = ProfileExtractorAgent(
    llm=tool_llm,
    prompt_manager=pm,
    max_iterations=10,
    wikipedia_search=WikipediaSearch(),   # 维基（外网，预期失败）
    baidu_baike_search=BaiduBaikeSearch(),  # 百度百科（国内兜底）
    read_url=ReadUrl(),
    save_yaml=SaveYaml(get_prj_root() / "data" / "profiles"),
    extract_profile=extractor,
)

print(f"\n🔍 正在提炼 {TARGET} 的角色特征（维基失败→百度百科兜底）...")
result = agent.run(TARGET)
print(f"\n{result[:300]}")

# 确认生成文件
from pathlib import Path
profile_path = get_prj_root() / "data" / "profiles" / f"{TARGET}.yaml"
if profile_path.exists():
    print(f"\n✅ 已保存: {profile_path}")
    # 验证可加载
    from inherit.agents.role_play.models.profile import Profile
    p = Profile.from_yaml(profile_path)
    print(f"  name: {p.name}")
    print(f"  identity: {p.identity}")
    print(f"  personality: {len(p.personality)} 条")
    print(f"  few_shot: {len(p.few_shot_examples)} 组")

    # 进入对话
    print("\n" + "=" * 60)
    print("  与新角色对话")
    print("=" * 60)
    chat_agent = RolePlayAgent(profile_name=TARGET, llm=llm, enable_memory=True, enable_cot=True)
    q = "您是谁？"
    print(f"\n你: {q}")
    print(f"角色: {chat_agent.chat(q)}")
else:
    print(f"\n❌ 未生成 {profile_path}")
