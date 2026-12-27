from openai import OpenAI

client = OpenAI(
    api_key="sk-75cd6f5481284ce6bc1355a225bb3ca9",
    base_url="https://api.deepseek.com",
)

resp = client.chat.completions.create(
    model="deepseek-v4-flash",
    messages=[{"role": "user", "content": "你好，请用一句话介绍你自己。"}],
)
print(resp.choices[0].message.content)