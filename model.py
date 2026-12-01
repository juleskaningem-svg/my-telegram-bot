import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import dotenv
import openai

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Загружаем переменные окружения из файла .env
try:
    env = dotenv.dotenv_values(".env")
    YA_API_KEY = env["YA_API_KEY"]
    YA_FOLDER_ID = env["YA_FOLDER_ID"]
except FileNotFoundError:
    raise FileNotFoundError("Файл .env не найден. Убедитесь, что он существует в корневой директории проекта.")
except KeyError as e:
    raise KeyError(f"Переменная окружения {str(e)} не найдена в файле .env. Проверьте его содержимое.")
if not YA_FOLDER_ID:
    raise ValueError("Заполните YA_FOLDER_ID в .env – ID каталога Yandex Cloud (начинается с b1g...).")

YA_MODEL = env.get("YA_MODEL") or "yandexgpt"
# Сайты, по которым модели разрешено искать расписание
SEARCH_DOMAINS = [d.strip() for d in (env.get("SEARCH_DOMAINS") or "orenday.ru").split(",") if d.strip()]
# Файл с системным промптом
PROMPT_FILE = env.get("PROMPT_FILE") or "prompts/prompt_news.txt"
WEEKDAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]


class LLMService:
    """
    Сервис YandexGPT с инструментом web_search.
    Модель сама ищет и читает страницы сайта (по умолчанию новостной портал orenday.ru):
    web scraping выполняет модель, а не код бота. Отвечает по системному промпту.
    """
    def __init__(self, prompt_file):
        with open(prompt_file, encoding='utf-8') as f:
            self.sys_prompt = f.read()
        # Responses API Yandex AI Studio, совместимый с библиотекой openai
        self.client = openai.OpenAI(
            api_key=YA_API_KEY,
            base_url="https://ai.api.cloud.yandex.net/v1",
            project=YA_FOLDER_ID,
        )
        self.model = f"gpt://{YA_FOLDER_ID}/{YA_MODEL}"
        self.tools = [{
            "type": "web_search",
            "filters": {"allowed_domains": SEARCH_DOMAINS},  # искать только на этих сайтах
            "user_location": {"region": "48"},              # 48 – Оренбург в регионах Яндекса
        }]

    def chat(self, message, history):
        # Подставляем текущую дату, чтобы модель понимала «сегодня» и «завтра»
        now = datetime.now(ZoneInfo("Asia/Yekaterinburg"))
        instructions = self.sys_prompt.replace(
            "{date}", f"{now:%d.%m.%Y}, {WEEKDAYS[now.weekday()]}, {now:%H:%M}"
        )
        # Берем последние 4 сообщения из истории, чтобы не перегружать запрос
        input_messages = history[-4:] + [{"role": "user", "content": message}]
        logger.debug(f"Input: {input_messages}")
        try:
            response = self.client.responses.create(
                model=self.model,
                instructions=instructions,
                input=input_messages,
                tools=self.tools,
                temperature=0.2,
                max_output_tokens=1500,
            )
            logger.debug(f"Response: {response}")
            return response.output_text or "По вашему запросу ничего не нашлось. Попробуйте переформулировать вопрос."
        except Exception as e:
            logger.error(f"YandexGPT error: {str(e)}")
            return "Не получилось получить ответ от нейросети. Попробуйте ещё раз чуть позже."


llm_1 = LLMService(PROMPT_FILE)


def chat_with_llm(user_message, history):
    """
    Чат с использованием сервиса LLM.
    К переменной history добавляется сообщение пользователя и ответ LLM.
    """
    llm_response = llm_1.chat(user_message, history)
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": llm_response})
    return llm_response