"""
百度百科查询工具（国内可直连兜底）。

背景：
  实验5 的 --discover 依赖外部搜索（Wikipedia / Tavily）。在无法访问外网
  （如 zh.wikipedia.org 超时、无 Tavily Key）的环境下，这两个源都会失败，
  导致 --discover 无法联网获取人物资料。

方案：
  本工具分两步获取百度百科资料（均不依赖外网，国内可直连）：
  1. **定位词条**：通过 Bing 中国（cn.bing.com）用**引号精确匹配**
     `site:baike.baidu.com "人物名"` 找到目标人物的百科词条 URL，
     避免长关键词被拆字匹配到错误的单字词条（如"李姓"）。
  2. **抓取正文**：词条页 /item/ 有反爬（403），但 **/minilemma/ 小词条接口**
     可直连（200），返回包含人物生平、贡献、作品等的完整正文。
     用 BeautifulSoup 提取正文文本，作为人物资料返回。

设计要点：
  - 不依赖任何 API Key，国内网络可直连（cn.bing.com / baike.baidu.com）
  - 引号精确匹配，避免 Bing 拆字误匹配单字词条
  - 搜索失败返回含 error/message 键的字典列表（不抛异常），便于 Agent 处理
  - 与 WikipediaSearch 接口对齐：search(query, max_results) -> list[dict]
"""

from __future__ import annotations

import re

import requests
from bs4 import BeautifulSoup

from inherit.llm.tool_registry import ToolDef
from inherit.utils.retry import retry

BING_API_URL: str = "https://cn.bing.com/search"
BAIKE_HOST: str = "https://baike.baidu.com"

_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}


class BaiduBaikeSearch:
    """百度百科查询工具 — 通过 Bing 引号精确匹配定位词条，再抓小词条正文。

    用法：
        tool = BaiduBaikeSearch()
        results = tool.search("李白")
    """

    def __init__(self, timeout: int = 15) -> None:
        """
        Args:
            timeout: 请求超时秒数。
        """
        self._timeout: int = timeout

    def search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        """搜索百度百科词条并返回资料列表。

        使用引号精确匹配定位人物词条，抓取 /minilemma/ 正文。

        Args:
            query: 目标人物姓名（如 '李白'）。
            max_results: 最大返回条目数（上限 10）。

        Returns:
            条目列表，每项含 title / content / url。
            失败或无结果时返回含 error 或 message 键的单元素列表。
        """
        try:
            return self._query_api(query, min(max_results, 10))
        except Exception as e:
            return [{"error": f"百度百科查询失败：{e}"}]

    @retry(max_retries=3, delay_s=2.0)
    def _query_api(self, query: str, limit: int) -> list[dict[str, str]]:
        """纯网络调用：Bing 引号精确匹配定位词条 → 抓 minilemma 正文。

        用 `site:baike.baidu.com "人物名"` 精确匹配，避免长关键词被拆字
        匹配到错误的单字词条（如"李姓"），确保命中目标人物词条。
        """
        # 用引号包裹查询词，强制 Bing 精确匹配人物名
        bing_query: str = f'site:baike.baidu.com "{query}"'
        resp = requests.get(
            BING_API_URL, params={"q": bing_query},
            headers=_HEADERS, timeout=self._timeout,
        )
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        results: list[dict[str, str]] = []
        seen_urls: set[str] = set()

        for item in soup.select("li.b_algo"):
            if len(results) >= limit:
                break
            h2 = item.find("h2")
            if not h2 or not h2.find("a"):
                continue
            link = h2.find("a")
            url = link.get("href", "")
            # 只保留百度百科词条链接
            if "/item/" not in url or "baike.baidu.com" not in url:
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)

            title = h2.get_text(strip=True)
            content = self._fetch_minilemma_content(url)
            if not content:
                # 小词条抓取失败，回退用 Bing 摘要
                p = item.find("p") or item.find("div", class_="b_caption")
                content = p.get_text(strip=True) if p else ""

            results.append({
                "title": title,
                "content": content,
                "url": url,
            })

        if not results:
            return [{"message": f"百度百科未找到与 '{query}' 相关的结果"}]
        return results

    def _fetch_minilemma_content(self, url: str) -> str:
        """从词条 URL 构造 /minilemma/ 小词条接口并抓取正文。

        词条页 /item/ 有反爬（403），/minilemma/ 可直连（200），
        返回包含人物生平、贡献、作品等的完整正文。

        Args:
            url: 百度百科词条 URL，如 https://baike.baidu.com/item/李白/1043

        Returns:
            提取到的正文文本；失败或无内容时返回空字符串。
        """
        m = re.search(r"/item/([^/]+)/(\d+)", url)
        if not m:
            return ""
        name_enc, cid = m.group(1), m.group(2)
        mini_url = f"{BAIKE_HOST}/minilemma/{name_enc}/{cid}/1"
        try:
            resp = requests.get(mini_url, headers=_HEADERS, timeout=self._timeout)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            text = soup.get_text(" ", strip=True)
            text = re.sub(r"\s+", " ", text)
            # 去掉页眉页脚噪声（"百度百科·小词条" 等）
            text = re.sub(r"百度百科·小词条|_百度百科", "", text)
            return text.strip()
        except Exception:
            return ""

    def to_tool_def(self) -> ToolDef:
        """生成此工具的 ToolDef 注册描述。"""
        return ToolDef(
            name="baidu_baike_query",
            description="搜索百度百科词条（国内可直连），返回标题、正文和 URL。适合在无法访问外网时获取人物的权威生平资料。query 请只传人物姓名。",
            parameters={
                "query": {
                    "type": "string",
                    "description": "目标人物姓名（如 '李白'），请勿附加'生平''作品'等关键词",
                },
                "max_results": {
                    "type": "integer",
                    "description": "最大返回条目数（默认 5）",
                    "default": 5,
                },
            },
            required=["query"],
            func=self.search,
        )


if __name__ == "__main__":
    print("=" * 60)
    print("  BaiduBaikeSearch 演示")
    print("=" * 60)

    tool = BaiduBaikeSearch()

    for query in ["李白", "林徽因"]:
        print(f"\n🔍 search(\"{query}\", max_results=3)")
        results = tool.search(query, max_results=3)
        total = 0
        for i, r in enumerate(results, 1):
            if "error" in r:
                print(f"  ❌ {r['error']}")
            elif "message" in r:
                print(f"  ℹ️ {r['message']}")
            else:
                total += len(r["content"])
                print(f"  [{i}] {r.get('title', '')} | {len(r.get('content', ''))}字")
                print(f"      {r.get('content', '')[:120]}...")
        print(f"  共 {len(results)} 条，正文总长 {total} 字")

    print("\n" + "=" * 60)
    print("  演示完成")
    print("=" * 60)
