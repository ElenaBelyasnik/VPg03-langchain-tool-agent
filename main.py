import os
from dataclasses import dataclass, field
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from data_loader import load_breed_care
from search_tools import search_breed_care

load_dotenv()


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
- Советы по уходу для ИЗВЕСТНЫХ пород бери ТОЛЬКО из результата инструмента get_breed_care
- Если get_breed_care вернул "unknown breed", вызови инструмент search_breed_care с названием породы
- Формируй care_tips только на основе фрагментов из результатов поиска
- В sources укажи URL использованных результатов поиска (не более 3)
- Если поиск недоступен, вернул ошибку или пустые результаты — care_tips=[], sources=[], в answer сообщи что данных о породе нет и поиск недоступен
- НЕ вызывай search_breed_care для пород, которые есть в локальной базе (sfinks, british)
- Не придумывай факты самостоятельно
- Тон ответа: серьёзный, без шуток и каламбуров
- Не используй эмодзи"""


def main():
    # Проверка обязательных переменных окружения
    required_vars = ["CHAT_MODEL", "PROXYAPI_KEY", "OPENAI_BASE_URL"]
    missing = [var for var in required_vars if not os.getenv(var)]
    if missing:
        raise RuntimeError(f"Отсутствуют обязательные переменные окружения: {', '.join(missing)}")
    
    # Инициализация модели
    model_kwargs = {
        "model_provider": "openai",
        "api_key": os.getenv("PROXYAPI_KEY"),
        "base_url": os.getenv("OPENAI_BASE_URL"),
        "reasoning_effort": "none"
    }
    
    # Добавляем max_tokens если задан
    max_tokens = os.getenv("CHAT_MAX_TOKENS")
    if max_tokens:
        model_kwargs["max_tokens"] = int(max_tokens)
    
    model = init_chat_model(os.getenv("CHAT_MODEL"), **model_kwargs)
    
    # Создание агента
    # JsonPlusSerializer с явной регистрацией ResponseFormat в allowed_msgpack_modules,
    # чтобы избежать предупреждения о десериализации незарегистрированного типа из checkpoint
    serde = JsonPlusSerializer(allowed_msgpack_modules=[ResponseFormat])
    agent = create_agent(
        model=model,  # type: ignore[arg-type]
        tools=[get_breed_care, search_breed_care],
        system_prompt=SYSTEM_PROMPT,
        response_format=ResponseFormat,
        checkpointer=InMemorySaver(serde=serde)
    )
    
    # Запуск тестовых сценариев
    questions = [
        ("Вопрос 1", "Какие советы по уходу за сфинксом?"),
        ("Вопрос 2", "А за британской короткошёрстной?"),
        ("Вопрос 3", "Дай советы по уходу за мейн-куном"),
        ("Вопрос 4", "Дай советы по уходу за породой абракадабра-норвежская")
    ]
    
    for title, question in questions:
        print("\n" + "=" * 60)
        print(f"{title}: {question}")
        print("=" * 60)
        run_question(agent, question)


def run_question(agent, question: str) -> None:
    """Выполняет вопрос через агента и выводит результат."""
    response = agent.invoke(
        {"messages": [("user", question)]},
        config={"configurable": {"thread_id": "demo-1"}}
    )
    
    structured_response = response.get("structured_response")
    if structured_response is None:
        print("\nFallback: вывод без структурированного ответа")
        print(response["messages"][-1].content)
    else:
        print(f"\nОтвет: {structured_response.answer}")
        if structured_response.care_tips:
            print("\nСоветы по уходу:")
            for tip in structured_response.care_tips:
                print(f"- {tip}")
        if structured_response.sources:
            print("\nИсточники:")
            for source in structured_response.sources:
                print(f"- источник: {source}")


if __name__ == "__main__":
    main()