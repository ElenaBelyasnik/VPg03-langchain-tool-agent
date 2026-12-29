import json
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=1)
def load_breed_care() -> dict[str, list[str]]:
    """Загружает советы по уходу за породами из JSON-файла.
    
    Returns:
        Словарь с ключами - названия пород, значениями - списки советов.
    
    Raises:
        RuntimeError: Если файл не найден, содержит невалидный JSON 
                      или неверный тип значений.
    """
    json_path = Path(__file__).resolve().parent / "data" / "breed_care.json"
    
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise RuntimeError(f"Файл с данными о породах не найден: {json_path}")
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Ошибка чтения JSON из {json_path}: {e}")
    
    if not isinstance(data, dict):
        raise RuntimeError(f"Ожидался словарь в {json_path}, получен {type(data).__name__}")
    
    result: dict[str, list[str]] = {}
    for breed, tips in data.items():
        if not isinstance(breed, str):
            raise RuntimeError(f"Ключ породы должен быть строкой в {json_path}, получен {type(breed).__name__}")
        if not isinstance(tips, list):
            raise RuntimeError(f"Значение для породы '{breed}' должно быть списком в {json_path}, получен {type(tips).__name__}")
        for i, tip in enumerate(tips):
            if not isinstance(tip, str):
                raise RuntimeError(f"Совет #{i} для породы '{breed}' должен быть строкой в {json_path}, получен {type(tip).__name__}")
        result[breed] = tips
    
    return result