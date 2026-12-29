import os, json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("PROXYAPI_KEY"), base_url=os.getenv("OPENAI_BASE_URL"), timeout=60)
MODEL = os.getenv("CHAT_MODEL")
QUESTION = "Какая сейчас дата и какие главные новости за последние сутки? Дай 1-2 ссылки."

for tool_type in ("web_search", "web_search_preview"):
    print("=" * 60)
    print("tool type:", tool_type)
    try:
        r = client.responses.create(
            model=MODEL,
            input=QUESTION,
            tools=[{"type": tool_type}],
            max_output_tokens=300,
        )
        types = [getattr(it, "type", None) for it in r.output]
        print("status:", r.status, "| output types:", types)
        print("usage:", r.usage)
        print("text:", (r.output_text or "")[:500])
        print("web_search_call present:", any(t == "web_search_call" for t in types))
    except Exception as e:
        code = getattr(e, "status_code", None)
        body = getattr(e, "body", None)
        print("ERROR:", type(e).__name__, "status:", code)
        print("body:", json.dumps(body, ensure_ascii=False)[:500] if body else str(e)[:500])
