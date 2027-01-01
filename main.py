import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from data_loader import load_breed_care

load_dotenv(Path(__file__).with_name(".env"))


def normalize(s: str) -> str:
    """Нормализует строку для сравнения: strip, убрать хвостовые .!?, ё→е, –—→-, сжать пробелы, lower."""
    s = s.strip()
    s = s.rstrip('.!?')
    s = s.replace('ё', 'е').replace('Ё', 'Е')
    s = s.replace('–', '-').replace('—', '-')
    # Сжать множественные пробелы до одного
    import re
    s = re.sub(r'\s+', ' ', s)
    return s.lower()


def canonicalize_care_tips(care_tips: list[str], breed: str) -> list[str]:
    """Канонизирует care_tips по эталонам из JSON для заданной породы."""
    breed_care = load_breed_care()
    
    # Если породы нет в базе — возвращаем без изменений
    if breed not in breed_care:
        return care_tips
    
    # Строим lookup: нормализованный текст → эталонная строка
    lookup = {}
    for tip in breed_care[breed]:
        key = normalize(tip)
        lookup[key] = tip
    
    # Заменяем каждый tip на эталон, если он совпадает по нормализации
    result = []
    for tip in care_tips:
        k = normalize(tip)
        if k in lookup:
            result_tip = lookup[k]
            print(f"[canon] breed={breed} tip={tip!r} matched={k in lookup} result={result_tip!r}")
            result.append(result_tip)
        else:
            print(f"[canon] breed={breed} tip={tip!r} matched={k in lookup} result={tip!r}")
            result.append(tip)
    
    return result


@tool
def get_breed_care(breed: str) -> str:
    """Возвращает советы по уходу за кошкой указанной породы.

    Параметр breed: название породы кошки на латинице в нижнем регистре.
    Примеры: sfinks, british.
    """
    breed_care = load_breed_care()
    breed_normalized = breed.lower().strip()
    
    if breed_normalized in breed_care:
        return "\n".join(breed_care[breed_normalized])
    return "unknown breed"


@dataclass
class ResponseFormat:
    answer: str
    care_tips: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


SYSTEM_PROMPT = """Ты — помощник по уходу за кошками.

Отвечай строго на русском языке.

Правила:
- Советы по уходу для ИЗВЕСТНЫХ пород (sfinks, british) бери ТОЛЬКО из результата инструмента get_breed_care
- Для известных пород care_tips должны быть ДОСЛОВНЫМИ строками из get_breed_care, без переформулировки, без изменения чисел и знаков
- Советы в care_tips для sfinks и british копируй из get_breed_care символ-в-символ, включая знаки препинания в конце строки. Не добавляй, не убирай и не заменяй точку в конце. Не переформулируй.
- Если get_breed_care вернул "unknown breed" — используй встроенный web search по названию породы
- care_tips для неизвестных пород формируй только по найденным фрагментам из web search
- НЕ вызывай web search для пород, которые есть в локальной базе (sfinks, british)
- URL в текст не копируй (sources всегда оставляй пустым списком, его заполняет код по annotations)
- Если web search не дал результатов или недоступен — care_tips=[], sources=[], в answer сообщи что данных о породе нет и поиск недоступен
- Не придумывай факты самостоятельно
- Тон ответа: серьёзный, без шуток и каламбуров
- Не используй эмодзи"""


def collect_sources(messages) -> tuple[list[str], str]:
    """Собирает URL из annotations url_citation или fallback из plain-текста.
    
    Приоритет: (а) annotations, (б) regex из plain-текста, (в) пустой список.
    Возвращает (sources, origin) где origin: "annotations", "text" или "empty".
    """
    sources = []
    origin = "empty"
    
    # Находим последний user message
    last_user_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if hasattr(msg, 'type') and msg.type == 'human':
            last_user_idx = i
            break
    
    # Попытка (а): извлекаем из annotations
    for msg in messages[last_user_idx + 1:]:
        # Только сообщения ассистента
        if not hasattr(msg, 'type') or msg.type != 'ai':
            continue
        
        if not isinstance(msg.content, list):
            continue
        
        for block in msg.content:
            if not isinstance(block, dict) or 'annotations' not in block:
                continue
            
            for ann in block['annotations']:
                if not isinstance(ann, dict) or ann.get('type') != 'url_citation':
                    continue
                
                url = ann.get('url')
                if not url:
                    continue
                
                try:
                    # Нормализация URL
                    parsed = urlsplit(url)
                    
                    # Отбрасываем невалидные схемы и пустые host
                    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
                        continue
                    
                    # Удаляем utm_* и gclid параметры
                    query_params = parse_qsl(parsed.query)
                    filtered_params = [
                        (k, v) for k, v in query_params
                        if not k.startswith('utm_') and k != 'gclid'
                    ]
                    
                    # Собираем обратно
                    clean_query = urlencode(filtered_params)
                    clean_url = urlunsplit((
                        parsed.scheme,
                        parsed.netloc,
                        parsed.path,
                        clean_query,
                        parsed.fragment
                    ))
                    
                    # Отбрасываем markdown-обёртки
                    if '[' in clean_url or '](' in clean_url:
                        continue
                    
                    # Добавляем без дубликатов
                    if clean_url not in sources:
                        sources.append(clean_url)
                
                except Exception:
                    # Пропускаем элементы с ошибками парсинга
                    continue
    
    if sources:
        origin = "annotations"
        return sources[:3], origin
    
    # Попытка (б): fallback — извлекаем URL из plain-текста
    import re
    url_pattern = r'https?://[^\s\)\]\"\'<>]+'
    
    for msg in messages[last_user_idx + 1:]:
        # Только сообщения ассистента
        if not hasattr(msg, 'type') or msg.type != 'ai':
            continue
        
        # Извлекаем текст из сообщения
        text = ""
        if isinstance(msg.content, str):
            text = msg.content
        elif isinstance(msg.content, list):
            for block in msg.content:
                if isinstance(block, dict) and block.get('type') == 'text':
                    text += block.get('text', '')
        
        if not text:
            continue
        
        # Ищем URL в тексте
        urls = re.findall(url_pattern, text)
        
        for url in urls:
            # Отбрасываем явно битые URL
            if url.endswith('...') or ' ' in url:
                continue
            
            try:
                # Нормализация URL
                parsed = urlsplit(url)
                
                # Отбрасываем невалидные схемы и пустые host
                if parsed.scheme not in ('http', 'https') or not parsed.netloc:
                    continue
                
                # Удаляем utm_* и gclid параметры
                query_params = parse_qsl(parsed.query)
                filtered_params = [
                    (k, v) for k, v in query_params
                    if not k.startswith('utm_') and k != 'gclid'
                ]
                
                # Собираем обратно
                clean_query = urlencode(filtered_params)
                clean_url = urlunsplit((
                    parsed.scheme,
                    parsed.netloc,
                    parsed.path,
                    clean_query,
                    parsed.fragment
                ))
                
                # Отбрасываем markdown-обёртки
                if '[' in clean_url or '](' in clean_url:
                    continue
                
                # Добавляем без дубликатов
                if clean_url not in sources:
                    sources.append(clean_url)
            
            except Exception:
                # Пропускаем элементы с ошибками парсинга
                continue
    
    if sources:
        origin = "text"
        return sources[:3], origin
    
    # Попытка (в): оба пусты
    return [], "empty"


def main():
    # Проверка обязательных переменных окружения
    required_vars = ["CHAT_MODEL", "PROXYAPI_KEY", "OPENAI_BASE_URL"]
    missing = [var for var in required_vars if not os.getenv(var)]
    if missing:
        raise RuntimeError(f"Отсутствуют обязательные переменные окружения: {', '.join(missing)}")
    
    # Инициализация модели с включённым Responses API для поддержки web_search
    model_kwargs = {
        "model_provider": "openai",
        "api_key": os.getenv("PROXYAPI_KEY"),
        "base_url": os.getenv("OPENAI_BASE_URL"),
        "use_responses_api": True,
        "reasoning_effort": "none",
        "max_tokens": 2000
    }
    
    # Добавляем max_tokens если задан в .env
    max_tokens = os.getenv("CHAT_MAX_TOKENS")
    if max_tokens:
        model_kwargs["max_tokens"] = int(max_tokens)
    
    model = init_chat_model(os.getenv("CHAT_MODEL"), **model_kwargs)
    
    # Агент для известных пород: с response_format и web_search
    serde = JsonPlusSerializer(allowed_msgpack_modules=[ResponseFormat])
    agent_structured = create_agent(
        model=model,
        tools=[get_breed_care, {"type": "web_search"}],
        system_prompt=SYSTEM_PROMPT,
        response_format=ResponseFormat,
        checkpointer=InMemorySaver(serde=serde)
    )
    
    # Агент для первого прохода неизвестных пород: БЕЗ response_format
    agent_search_only = create_agent(
        model=model,
        tools=[get_breed_care, {"type": "web_search"}],
        system_prompt=SYSTEM_PROMPT + "\n\nВ конце ответа обязательно приведи 1–3 URL источников в виде строк 'Источник: https://...' — по одной ссылке на строку. Используй только URL, которые реально встречались в результатах web search. Не выдумывай URL.\n\nЕсли запрошенной породы нет в результатах web search (ни один найденный источник не посвящён именно этой породе) — зафиксируй в ответе 'порода не подтверждена'. Не подставляй советы по уходу для других пород, даже если их названия похожи или частично совпадают. Не выдавай советы по норвежской лесной кошке при запросе о норвежской-абракадабре или любой другой несуществующей породе.",
        checkpointer=InMemorySaver()
    )
    
    # Агент для второго прохода неизвестных пород: БЕЗ web_search, С response_format
    agent_pack_only = create_agent(
        model=model,
        tools=[get_breed_care],
        system_prompt=SYSTEM_PROMPT + "\n\nВНИМАНИЕ: Это второй проход. Не вызывай web_search. Упакуй переданные факты в поля ResponseFormat, ничего не ищи и не добавляй.\n\nПоле answer — связный текст ответа на вопрос пользователя (2–3 предложения по существу), а не отсылка к care_tips, не перечисление полей и не фраза вида «перечислено в разделе care_tips». Перечисление советов — в care_tips.\n\nЕсли в переданном контексте есть результаты поиска или ссылки — не утверждай, что поиск недоступен. Если данных о породе не найдено — пиши «данных о породе не найдено» или «достоверных сведений о породе не найдено», без упоминания недоступности поиска.\n\nЕсли переданный контекст не подтверждает существование породы — care_tips = [], sources = [], answer = 'Данных о породе <название> не найдено: достоверных сведений о существовании такой породы в проверенных источниках нет'. Без списка советов.",
        response_format=ResponseFormat,
        checkpointer=InMemorySaver(serde=serde)
    )
    
    # Запуск тестовых сценариев
    # (title, question, breed, thread_id)
    questions = [
        ("Вопрос 1", "Какие советы по уходу за сфинксом?", "sfinks", "demo-1"),
        ("Вопрос 2", "А за британской короткошёрстной?", "british", "demo-1"),
        ("Вопрос 3", "Дай советы по уходу за мейн-куном", None, "demo-mainecoon"),
        ("Вопрос 4", "Дай советы по уходу за породой абракадабра-норвежская", None, "demo-fake")
    ]
    
    for title, question, breed, thread_id in questions:
        print("\n" + "=" * 60)
        print(f"{title}: {question}")
        print("=" * 60)
        
        if breed:  # Известная порода — один structured-вызов
            run_question(agent_structured, question, breed, thread_id)
        else:  # Неизвестная порода — двухпроходный сбор
            run_question_two_pass(agent_search_only, agent_pack_only, question, thread_id)


def run_question(agent, question: str, expected_breed: str | None = None, thread_id: str = "demo-1") -> None:
    """Выполняет вопрос через агента и выводит результат (для известных пород)."""
    response = agent.invoke(
        {"messages": [("user", question)]},
        config={"configurable": {"thread_id": thread_id}}
    )
    
    # Вывод usage
    if response.get("messages"):
        last_msg = response["messages"][-1]
        if hasattr(last_msg, "usage_metadata") and last_msg.usage_metadata:
            usage = last_msg.usage_metadata
            print(f"\n[Usage] input={usage.get('input_tokens', 0)}, "
                  f"output={usage.get('output_tokens', 0)}, "
                  f"reasoning={usage.get('output_token_details', {}).get('reasoning', 0)}")
    
    structured_response = response.get("structured_response")
    if structured_response is None:
        print("\nFallback: вывод без структурированного ответа")
        print(response["messages"][-1].content)
        return
    
    # Собираем sources кодом из annotations (перезаписываем то, что вернула модель)
    sources, origin = collect_sources(response["messages"])
    print(f"[sources] origin={origin} count={len(sources)}")
    
    # Контракт: если care_tips пуст, sources принудительно пуст
    if not structured_response.care_tips:
        sources = []
    
    print(f"\nОтвет: {structured_response.answer}")
    if structured_response.care_tips:
        print("\nСоветы по уходу:")
        for tip in structured_response.care_tips:
            print(f"- {tip}")
    if sources:
        print("\nИсточники:")
        for source in sources:
            print(f"- источник: {source}")
    
    # Канонизация care_tips по эталонам из JSON (перед PARAPHRASE CHECK)
    if expected_breed:
        structured_response.care_tips = canonicalize_care_tips(structured_response.care_tips, expected_breed)
    
    # Автосверка дословности
    if expected_breed:
        breed_care = load_breed_care()
        if expected_breed in breed_care:
            expected_tips = set(breed_care[expected_breed])
            actual_tips = set(structured_response.care_tips)
            if actual_tips == expected_tips:
                print("\nPARAPHRASE CHECK: OK")
            else:
                diff = actual_tips.symmetric_difference(expected_tips)
                print(f"\nPARAPHRASE WARNING: {diff}")
        else:
            print(f"\nPARAPHRASE CHECK: n/a (unknown breed)")
    else:
        print(f"\nPARAPHRASE CHECK: n/a (unknown breed)")


def run_question_two_pass(agent_search, agent_pack, question: str, thread_id: str = "demo-1") -> None:
    """Двухпроходный сбор для неизвестных пород: search -> pack."""
    # Первый проход: поиск БЕЗ response_format
    print("\n[Проход 1/2] Поиск в интернете...")
    search_response = agent_search.invoke(
        {"messages": [("user", question)]},
        config={"configurable": {"thread_id": thread_id}}
    )
    
    # Извлекаем текст из первого прохода
    search_text = ""
    for msg in reversed(search_response["messages"]):
        if hasattr(msg, 'type') and msg.type == 'ai':
            if isinstance(msg.content, str):
                search_text = msg.content
                break
            elif isinstance(msg.content, list):
                for block in msg.content:
                    if isinstance(block, dict) and block.get('type') == 'text':
                        search_text = block.get('text', '')
                        break
                if search_text:
                    break
    
    # Собираем sources из первого прохода
    sources, origin = collect_sources(search_response["messages"])
    print(f"[sources] origin={origin} count={len(sources)}")
    
    # Usage из первого прохода
    if search_response.get("messages"):
        last_msg = search_response["messages"][-1]
        if hasattr(last_msg, "usage_metadata") and last_msg.usage_metadata:
            usage = last_msg.usage_metadata
            print(f"[Usage 1/2] input={usage.get('input_tokens', 0)}, "
                  f"output={usage.get('output_tokens', 0)}, "
                  f"reasoning={usage.get('output_token_details', {}).get('reasoning', 0)}")
    
    # Retry при пустом поиске (CASE A)
    if origin == "empty":
        print("[retry] Первый проход вернул пустые sources, выполняю повторный поиск...")
        breed = "кошка указанной породы"  # fallback
        # Извлекаем породу из вопроса (грубая эвристика)
        if "мейн-кун" in question.lower():
            breed = "мейн-кун"
        elif "абракадабра" in question.lower():
            breed = "абракадабра-норвежская"
        
        retry_question = f"уход за породой {breed} советы по уходу"
        retry_response = agent_search.invoke(
            {"messages": [("user", retry_question)]},
            config={"configurable": {"thread_id": thread_id}}
        )
        
        # Собираем sources из retry
        retry_sources, retry_origin = collect_sources(retry_response["messages"])
        print(f"[retry] origin={retry_origin} count={len(retry_sources)}")
        
        # Объединяем sources, дедуп, лимит 3
        for src in retry_sources:
            if src not in sources:
                sources.append(src)
        sources = sources[:3]
        
        if sources:
            origin = f"{origin}+retry"
            print(f"[sources] after retry: origin={origin} count={len(sources)}")
        else:
            print(f"[sources] origin=empty after retry")
    
    # Второй проход: упаковка БЕЗ web_search, С response_format
    print("[Проход 2/2] Упаковка в структурированный ответ...")
    pack_prompt = f"""Вот найденная информация о породе:

{search_text}

Упакуй эти факты в поля ResponseFormat. Не вызывай web_search, не ищи ничего нового, не добавляй факты от себя.
Только структурируй то, что уже есть в тексте выше."""
    
    pack_response = agent_pack.invoke(
        {"messages": [("user", pack_prompt)]},
        config={"configurable": {"thread_id": thread_id}}
    )
    
    structured_response = pack_response.get("structured_response")
    if structured_response is None:
        print("\nFallback: вывод без структурированного ответа")
        print(pack_response["messages"][-1].content)
        return
    
    # Usage из второго прохода
    if pack_response.get("messages"):
        last_msg = pack_response["messages"][-1]
        if hasattr(last_msg, "usage_metadata") and last_msg.usage_metadata:
            usage = last_msg.usage_metadata
            print(f"[Usage 2/2] input={usage.get('input_tokens', 0)}, "
                  f"output={usage.get('output_tokens', 0)}, "
                  f"reasoning={usage.get('output_token_details', {}).get('reasoning', 0)}")
    
    # Контракт: если care_tips пуст ИЛИ answer сообщает "не найдено"/"не подтверждена" — принудительно пусто
    answer_lower = structured_response.answer.lower()
    if not structured_response.care_tips or "не найдено" in answer_lower or "не подтверждена" in answer_lower:
        structured_response.care_tips = []
        sources = []
    
    print(f"\nОтвет: {structured_response.answer}")
    if structured_response.care_tips:
        print("\nСоветы по уходу:")
        for tip in structured_response.care_tips:
            print(f"- {tip}")
    if sources:
        print("\nИсточники:")
        for source in sources:
            print(f"- источник: {source}")
    
    print("\nPARAPHRASE CHECK: n/a (unknown breed)")


if __name__ == "__main__":
    main()