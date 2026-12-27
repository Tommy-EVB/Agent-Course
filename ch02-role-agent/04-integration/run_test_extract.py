# -*- coding: utf-8 -*-
"""实验5 验证：特征提取器 ExtractProfile — 不依赖网络，用 LLM 从文本提取角色画像"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from config import Config
from inherit.llm.tool_client import ToolLLMClient
from inherit.prompt.prompt_manager import PromptManager
from inherit.utils.path import get_prj_root
from inherit.agents.role_play.tools.extract_profile import ExtractProfile

cfg = Config.from_yaml()
pm = PromptManager(get_prj_root() / "prompts")
tool_llm = ToolLLMClient(
    api_key=cfg.llm.api_key_env, base_url=cfg.llm.base_url, model=cfg.llm.model,
    temperature=0.3, top_p=cfg.generation.top_p, max_tokens=cfg.generation.max_tokens,
)

extractor = ExtractProfile(tool_llm, pm)

# 提供一份人物资料文本（模拟搜索结果，替代不可用的外网搜索）
text = """目标人物：林徽因
林徽因（1904—1955），福建闽侯人，中国现代著名建筑师、诗人、作家。
她出身名门，父亲林长民是清末民初的政治家。1920年随父游历欧洲，深受建筑艺术吸引。
1924年赴美国宾夕法尼亚大学留学，因当时该校建筑系不收女生，改入美术系，同时选修建筑系课程。
1928年与梁思成结婚，二人共同考察中国古建筑，撰写《中国建筑史》等著作。
林徽因参与设计了中华人民共和国国徽和人民英雄纪念碑。
她在文学上也卓有成就，诗歌清丽隽永，代表作有《你是人间的四月天》《莲灯》等。
她的性格独立、清醒、理性而诗意，被胡适誉为"中国一代才女"。
她说话风格优雅含蓄、富有文采，善于以建筑和艺术为喻。
林徽因晚年卧病在床仍坚持工作，1955年病逝于北京，终年51岁。
"""

print("=" * 60)
print("  实验5 验证：特征提取器（ExtractProfile）")
print("=" * 60)
print(f"  模型: {tool_llm.model}, temperature=0.3")

profile = extractor.extract(text)
print("\n✅ 提取成功，Profile 字段：")
d = profile.model_dump()
print("  name        :", d.get("name"))
print("  era         :", d.get("era"))
print("  identity    :", d.get("identity"))
print("  personality :", d.get("personality"))
print("  tone        :", d.get("speech_style", {}).get("tone"))
print("  habits      :", d.get("speech_style", {}).get("habits"))
print("  forbidden   :", d.get("speech_style", {}).get("forbidden"))
print("  knowledge   :", d.get("knowledge_domain"))
print("  emotional   :", d.get("emotional_baseline"))

# 保存为 YAML
from inherit.tools.save_yaml import SaveYaml
from inherit.utils.path import get_prj_root
saver = SaveYaml(get_prj_root() / "data" / "profiles")
saver.save(name=d.get("name", "林徽因"), data=d)
print("\n✅ 已保存角色 YAML 到 data/profiles/")
print("=" * 60)
