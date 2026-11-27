"""Сменяемый адаптер языковой модели. Не зависит от ChromaDB и Gradio."""
import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, APIError


class LLMRequestError(Exception):
    """Общий тип ошибки обращения к любой LLM."""
    def __init__(self, provider_error, status_code=None):
        super().__init__(provider_error)
        self.provider_error = provider_error
        self.status_code = status_code


    def user_message(self):
        """Не смешиваем технические ошибки с отсутствием знаний."""
        if self.provider_error == "APITimeoutError":
            return "Языковая модель не ответила вовремя. Попробуйте повторить запрос позже."
        if self.status_code == 401:
            return "Ошибка авторизации API. Проверьте API-ключ."
        if self.status_code == 402:
            return "API сообщил об ошибке оплаты. Проверьте баланс."
        if self.status_code == 403:
            return "API отказал в доступе. Проверьте права доступа к модели."
        if self.status_code == 429:
            return "API ограничил запросы. Проверьте лимиты и квоту."
        if self.provider_error == "APIConnectionError":
            return "Не удалось подключиться к API. Проверьте сеть и прокси."
        return "Ошибка сервиса языковой модели. Подробности в консоли."


class LLMAdapter:
    """
    Базовый интерфейс для языковых моделей.

    В дальнейшем можно создать адаптер другой модели,
    сохранив такой же метод generate().
    """

    def generate(self, system_prompt, user_prompt):

        raise NotImplementedError(
            "Метод generate должен быть реализован."
        )



class OpenAIAdapter(LLMAdapter):
    """
    Адаптер для взаимодействия с языковыми моделями
    через OpenAI-совместимый API.

    В текущем проекте используется Selectel AI Gateway.

    При необходимости можно заменить поставщика
    или языковую модель без изменения основной
    логики RAG-агента.
    """

    def __init__(self, api_key, model_name, base_url):

        # Проверяем наличие API-ключа.
        if not api_key:
            raise ValueError(
                "API-ключ не найден. "
                "Проверьте файл .env."
            )

        # Проверяем наличие адреса сервера.
        if not base_url:
            raise ValueError(
                "Адрес API не найден. "
                "Проверьте OPENAI_BASE_URL в файле .env."
            )

        # Проверяем название модели.
        if not model_name:
            raise ValueError(
                "Название модели не указано. "
                "Проверьте OPENAI_MODEL в файле .env."
            )

        # Создаём клиент для подключения к Selectel.
        # Несмотря на название библиотеки OpenAI,
        # запросы направляются на сервер Selectel.
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=min(float(os.getenv("LLM_TIMEOUT", "60")), 60.0),
            max_retries=0
        )

        self.model_name = model_name

        # Выводим информацию о подключении.
        # API-ключ в консоль не выводим.
        print(f"Сервер LLM: {base_url}")
        print(f"Языковая модель: {self.model_name}")

    def _request(self, **kwargs):
        # Преобразуем ошибки конкретного SDK в общий тип ошибки адаптера.
        started = time.monotonic()
        print("LLM: начало вызова; символов входа:", sum(len(m["content"]) for m in kwargs.get("messages", [])), flush=True)
        try:
            return self.client.chat.completions.create(**kwargs)
        except APIError as error:
            raise LLMRequestError(type(error).__name__, getattr(error, "status_code", None)) from error
        finally:
            print(f"LLM: вызов завершён за {time.monotonic()-started:.2f} сек.", flush=True)

    def _generate_once(self, system_prompt, user_prompt):
        """
        Отправляет языковой модели системную инструкцию,
        вопрос пользователя и найденные фрагменты
        корпоративных регламентов.

        Возвращает Python-словарь, полученный
        из JSON-ответа языковой модели.
        """

        # Используем Chat Completions API.
        # Этот интерфейс проверялся в test_api.py.
        response = self._request(

            model=self.model_name,

            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],

            # Снижаем случайность генерации.
            # Это не гарантирует отсутствие галлюцинаций,
            # поэтому сохраняем проверку цитат в Python.
            temperature=0,

            # Требуем вернуть JSON-объект.
            response_format={
                "type": "json_object"
            },

            # Максимальная длина ответа модели.
            max_tokens=2500
        )

        # Проверяем наличие результата.
        if not response.choices:
            raise ValueError(
                "Языковая модель не вернула ответ."
            )

        choice = response.choices[0]

        # Проверяем, что генерация завершилась нормально.
        # Например, length означает, что модель достигла
        # установленного ограничения длины ответа.
        if choice.finish_reason != "stop":
            raise ValueError(
                "Генерация ответа не завершена: "
                f"{choice.finish_reason}"
            )

        # Получаем текст ответа.
        content = choice.message.content

        # Проверяем, что ответ не пустой.
        if not content:
            raise ValueError(
                "Языковая модель вернула пустой ответ."
            )

        # Преобразуем JSON-строку в Python-словарь.
        result = json.loads(content)

        # Проверяем тип полученных данных.
        if not isinstance(result, dict):
            raise ValueError(
                "Модель вернула некорректный JSON."
            )

        return result

    def generate(self, system_prompt, user_prompt):
        for attempt in range(2):
            try:
                return self._generate_once(system_prompt, user_prompt)
            except (ValueError, TypeError) as error:
                print('Некорректный ответ LLM:', type(error).__name__)
                if attempt: raise
                system_prompt += '\nВерни только полный корректный JSON-объект без Markdown.'


def create_llm_adapter():
    """Создаёт адаптер по настройкам .env. При смене API меняется только этот модуль."""
    load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
    return OpenAIAdapter(
        api_key=os.getenv("OPENAI_API_KEY"),
        model_name=os.getenv("OPENAI_MODEL"),
        base_url=os.getenv("OPENAI_BASE_URL"),
    )
