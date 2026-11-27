# -*- coding: utf-8 -*-
"""Локальный веб-интерфейс ИИКузницы. Запуск: python app.py."""
import os
# Локальный сервер не должен обращаться через прокси.
os.environ["NO_PROXY"] = ",".join(filter(None, [os.environ.get("NO_PROXY", ""), "localhost,127.0.0.1,::1"]))
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import logging
import gradio as gr
from agent import ask_agent, get_agent, RAGAgent, is_disallowed_request
import quality_service as qs
import knowledge_service as ks
import hmac
from dotenv import load_dotenv
load_dotenv()

def admin(request):
    if os.getenv("APP_PUBLIC") == "1" and request.username != "admin":
        raise gr.Error("Требуются права администратора")

def login(username,password):
    expected = os.getenv("APP_ADMIN_PASSWORD" if username == "admin" else "APP_USER_PASSWORD", "")
    return username in ("admin", "employee") and bool(expected) and hmac.compare_digest(password, expected)

def manage(action, request, *args):
    admin(request)
    return action(*args)

def upload_doc(path,scope,confirmed,request: gr.Request):
    return manage(ks.publish_file,request,path,scope,get_agent(),confirmed)

def add_scope(name,request: gr.Request):
    return manage(ks.add_department,request,name)

def list_docs(request: gr.Request):
    return manage(ks.documents,request,get_agent())

def remove_doc(source,confirmed,request: gr.Request):
    return manage(ks.delete_document,request,source,get_agent(),confirmed)

# Не выводим технические ошибки и секреты в браузер.
logging.basicConfig(level=logging.INFO)

STATUSES = {
    'answer': 'Ответ по регламенту',
    'clarification': 'Требуется уточнение',
    'not_found': 'Информация не найдена',
    'refused': 'Запрос отклонён',
    'error': 'Ошибка обработки',
}


def respond(question, messages, pending, last_question):
    """Видимая история и контекст поиска хранятся отдельно для каждой сессии."""
    question = (question or '').strip()
    messages = list(messages or [])
    pending = list(pending or [])
    if not question:
        yield '', messages, pending, last_question, 'Введите вопрос.'
        return
    if question.lower() == '/clear':
        yield clear_chat()
        return
    _, pending = RAGAgent.prepare_context(question, pending)
    full_question = "\n".join([m["content"] for m in pending if m["role"] == "user"] + [question])
    messages.append({'role': 'user', 'content': question})
    # Сразу показываем вопрос, пока выполняется поиск и запрос к Selectel.
    yield '', messages, pending, full_question, '⏳ Поиск и анализ регламентов…'
    result_coverage = None
    try:
        result = ask_agent(question, pending)
        answer = result['answer']
        status = result['status']
        result_coverage = result.get('coverage')
        if not isinstance(answer, str) or status not in STATUSES:
            raise ValueError('Неизвестный формат ответа агента')
    except Exception as exc:
        logging.error('Ошибка агента: %s', type(exc).__name__)
        answer = 'Не удалось обработать запрос. Проверьте подключение и повторите попытку.'
        status = 'error'
    # Не изменяем проверенные цитаты и источники из agent.py.
    messages = messages + [{'role': 'assistant', 'content': answer}]
    # Повторяем логику консольной версии: контекст нужен только для уточнений.
    if status == 'clarification':
        pending = pending + [
            {'role': 'user', 'content': question},
            {'role': 'assistant', 'content': answer, 'status': 'clarification'},
        ]
    elif status in ('answer', 'not_found', 'refused'):
        pending = []
    # При технической ошибке сохраняем незавершённое уточнение для повтора.
    label = 'Частичный ответ — требуется уточнение в службе качества' if result_coverage == 'partial' else STATUSES[status]
    yield '', messages, pending, full_question, label


def clear_chat():
    """Очищаем и экран, и контекст агента, и последний вопрос."""
    return '', [], [], '', 'Готов к работе'


def quality_draft(question):
    """Только черновик: адрес службы качества неизвестен, отправки нет."""
    return ('Здравствуйте!\nПрошу уточнить информацию по корпоративным регламентам.\n\n'
            f'Вопрос: {question or "[укажите вопрос]"}\n\n'
            'Прошу указать применимый регламент, раздел и пункт.\nСпасибо!')


CSS = """
.gradio-container {max-width: 1200px !important; margin: auto !important;}
#hero {background: #142b45; color: white; padding: 24px; border-radius: 16px;}
#hero h1, #hero p {color: white !important; margin: 4px 0;}
#chat {border-radius: 14px;}
#chat .message {white-space: pre-wrap; overflow-wrap: anywhere;}
#status {font-weight: 600;}
"""


def submit_ticket(question, scope):
    try:
        if is_disallowed_request(question or ''):
            raise ValueError('Недопустимый запрос.')
        return f'Обращение №{qs.create_ticket(question, scope)} сохранено.'
    except Exception as exc:
        return f'Не удалось создать обращение: {exc}' if isinstance(exc, ValueError) else 'Ошибка сохранения обращения.'


def refresh_tickets(request: gr.Request):
    admin(request)
    rows = qs.list_tickets()
    return [[r['id'], r['scope'], r['question'], r['status'], r['answer'] or ''] for r in rows], gr.update(choices=[(f"№{r['id']} — {r['question'][:80]}", str(r['id'])) for r in rows if r['status']=='new'], value=None)


def publish_ticket(ticket, answer, reviewer, reference, confirmed, request: gr.Request):
    admin(request)
    try:
        if not confirmed or not ticket:
            raise ValueError('Выберите обращение и подтвердите проверку ответа.')
        if is_disallowed_request(answer or ''):
            raise ValueError('Ответ содержит недопустимые инструкции.')
        return qs.publish(ticket, answer, reviewer, reference, get_agent())
    except ValueError as exc:
        return str(exc)
    except Exception:
        logging.exception('Ошибка публикации')
        return 'Ошибка публикации. Проверьте CMD и повторите попытку.'


def build_app():
    # gr.State создаёт отдельное состояние для каждой браузерной сессии.
    with gr.Blocks(title='ИИКузница — помощник по регламентам',
                   theme=gr.themes.Soft(primary_hue='blue'), css=CSS) as demo:
        gr.Markdown('# ИИКузница\nИнтеллектуальный помощник по корпоративным регламентам', elem_id='hero')
        pending = gr.State([])
        last_question = gr.State('')
        with gr.Tab('Сотрудник'):
            with gr.Row():
                with gr.Column(scale=3):
                    chat = gr.Chatbot(type='messages', label='Диалог с агентом', height=510,
                                      elem_id='chat', sanitize_html=True)
                    status = gr.Markdown('Готов к работе', elem_id='status')
                    with gr.Row():
                        question = gr.Textbox(placeholder='Введите вопрос по регламентам…',
                                              show_label=False, lines=2, scale=5)
                        send = gr.Button('Отправить', variant='primary', scale=1)
                    clear = gr.Button('Очистить диалог')
                with gr.Column(scale=1):
                    gr.Markdown('### База знаний\nChromaDB · локальная векторизация\n\n'
                                '### Как работает помощник\n'
                                'Поиск по регламентам, уточнение подразделения и проверка цитат.\n\n'
                                'Ответы содержат источники, если они найдены.')
                    gr.Examples(examples=[
                        ['За сколько времени необходимо инициировать заявку на пресейл?'],
                        ['В какой срок координатор департамента назначает РП в Дирекции ИБ при наличии полной информации?'],
                        ['Какие документы обязательно должны быть вложены в карточку проекта при инициации проекта Дирекции ИБ?'],
                    ], inputs=question)
                    gr.Markdown('### Служба качества\nЕсли ответ не найден, подготовьте обращение.')
                    quality = gr.Button('Подготовить обращение')
                    draft = gr.Textbox(label='Вопрос для службы качества', lines=5, interactive=True)
                    scope = gr.Dropdown(ks.departments(), label='Подразделение')
                    submit = gr.Button('Создать обращение', variant='primary')
                    ticket_status = gr.Textbox(label='Статус обращения', interactive=False)
        inputs = [question, chat, pending, last_question]
        outputs = [question, chat, pending, last_question, status]
        # Одна очередь для отправки, Enter и очистки: не допускаем одновременной
        # обработки двух запросов к общему экземпляру агента.
        for trigger in (send.click, question.submit):
            trigger(respond, inputs, outputs, concurrency_id='agent', concurrency_limit=1,
                    trigger_mode='once', show_progress='minimal')
        clear.click(lambda: (*clear_chat(), ''), None, outputs + [draft],
                    concurrency_id='agent', concurrency_limit=1)
        quality.click(lambda q: q, last_question, draft,
                      concurrency_id='agent', concurrency_limit=1)
        submit.click(submit_ticket, [draft, scope], ticket_status, concurrency_id='tickets', concurrency_limit=1)
        with gr.Tab('Служба качества (демо)'):
            gr.Markdown('Публикуйте только проверенные сведения. В публичном режиме требуется роль администратора.')
            refresh = gr.Button('Обновить список обращений')
            table = gr.Dataframe(headers=['№','Подразделение','Вопрос','Статус','Ответ'], interactive=False)
            ticket = gr.Dropdown(label='Обращение для обработки', choices=[])
            answer = gr.Textbox(label='Подтверждённый ответ', lines=5)
            reviewer = gr.Textbox(label='Специалист службы качества')
            reference = gr.Textbox(label='Основание ответа / документ')
            confirmed = gr.Checkbox(label='Ответ проверен и разрешён к публикации')
            publish = gr.Button('Опубликовать в базе знаний', variant='primary')
            publication_status = gr.Textbox(label='Результат', interactive=False)
            refresh.click(refresh_tickets, None, [table,ticket], concurrency_id='tickets', concurrency_limit=1)

            publish.click(publish_ticket, [ticket,answer,reviewer,reference,confirmed], publication_status, concurrency_id='agent', concurrency_limit=1).then(refresh_tickets, None, [table,ticket])
        with gr.Tab('База знаний'):
            gr.Markdown('Добавление и замена документов по имени файла и подразделению. Публикуйте только разрешённые всем пользователям документы.')
            name = gr.Textbox(label='Новое подразделение')
            add = gr.Button('Добавить подразделение')
            upload_scope = gr.Dropdown(ks.departments(), label='Подразделение документа')
            file = gr.File(file_types=['.pdf','.docx'], type='filepath')
            approved = gr.Checkbox(label='Разрешаю публикацию / замену документа')
            upload = gr.Button('Опубликовать документ')
            info = gr.Textbox(label='Результат', interactive=False)
            docs = gr.Dataframe(headers=['Источник','Тип','Фрагменты'],interactive=False)
            refresh_docs = gr.Button('Обновить список')
            source = gr.Textbox(label='Точное название источника для удаления')
            confirm_delete = gr.Checkbox(label='Подтверждаю удаление')
            remove = gr.Button('Удалить загруженный документ')
            add.click(add_scope,name,info,concurrency_id='agent',concurrency_limit=1).then(lambda: (gr.update(choices=ks.departments()),gr.update(choices=ks.departments())),None,[scope,upload_scope])
            upload.click(upload_doc,[file,upload_scope,approved],info,concurrency_id='agent',concurrency_limit=1)
            refresh_docs.click(list_docs,None,docs,concurrency_id='agent',concurrency_limit=1)
            remove.click(remove_doc,[source,confirm_delete],info,concurrency_id='agent',concurrency_limit=1)
    return demo


if __name__ == '__main__':
    # Инициализируем модель один раз. Если база недоступна, увидим ошибку в CMD.
    print('Инициализация агента…')
    get_agent()
    print('Запуск локального веб-интерфейса…')
    # Не включаем share=True: корпоративные документы не должны быть публичными.
    public = os.getenv('APP_PUBLIC') == '1'
    if public and (not os.getenv('APP_ADMIN_PASSWORD') or not os.getenv('APP_USER_PASSWORD')):
        raise RuntimeError('Установите оба пароля приложения')
    build_app().queue().launch(server_name='0.0.0.0' if public else '127.0.0.1', server_port=7860,
                               auth=login if public else None, share=False, inbrowser=not public, show_error=False)
