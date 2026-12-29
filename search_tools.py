import os
import json
from typing import Any
from langchain_core.tools import tool


# Кэш результатов поиска по нормализованному названию породы
_search_cache: dict[str, str] = {}


@tool
def search_breed_care(breed: str) -> str:
    """Ищет в интернете советы по уходу за кошкой указанной породы.
    
    Параметр breed: название породы кошки (на русском или латинском языке).
    Вызывать ТОЛЬКО если get_breed_care вернул "unknown breed".
    
    Returns:
        JSON-строку со списком результатов поиска или сообщение об ошибке.
    """
    breed_normalized = breed.lower().strip()
    
    # Проверяем кэш
    if breed_normalized in _search_cache:
        return _search_cache[breed_normalized]
    
    # Проверяем наличие API ключа
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "search unavailable: TAVILY_API_KEY is missing"
    
    try:
        from tavily import TavilyClient
        
        client = TavilyClient(api_key=api_key)
        query = f"уход за кошкой породы {breed} советы ветеринаров"
        
        response = client.search(
            query=query,
            max_results=3,
            search_depth="basic",
            include_answer=False,
            timeout=15
        )
        
        # Извлекаем результаты
        results = []
        for item in response.get("results", []):
            result = {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content", "")[:500]
            }
            results.append(result)
        
        result_json = json.dumps(results, ensure_ascii=False)
        _search_cache[breed_normalized] = result_json
        return result_json
        
    except Exception as e:
        error_msg = f"search error: {str(e)[:100]}"
        return error_msg