"""Локальное хранение обращений и публикация подтверждённых ответов."""
import sqlite3
from pathlib import Path
from contextlib import closing
from datetime import datetime, timezone

DB = Path(__file__).resolve().parent / 'quality.sqlite3'
from knowledge_service import departments
SCOPES = departments()

def connect():
    db = sqlite3.connect(DB, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute('''CREATE TABLE IF NOT EXISTS tickets (
        id INTEGER PRIMARY KEY, question TEXT NOT NULL, scope TEXT NOT NULL,
        created TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'new',
        answer TEXT, reviewer TEXT, reference TEXT, approved TEXT)''')
    db.commit()
    return db

def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def create_ticket(question, scope):
    question = (question or '').strip()
    if not question or len(question)>4000 or scope not in departments():
        raise ValueError('Введите вопрос (до 4000 символов) и выберите подразделение.')
    with closing(connect()) as db, db:
        return db.execute('INSERT INTO tickets(question,scope,created) VALUES(?,?,?)',
                          (question,scope,now())).lastrowid

def list_tickets():
    with closing(connect()) as db:
        return [dict(r) for r in db.execute('SELECT * FROM tickets ORDER BY id DESC')]

def publish(ticket_id, answer, reviewer, reference, agent):
    """Повторная публикация после сбоя использует тот же ID ChromaDB."""
    answer, reviewer, reference = [(x or '').strip() for x in (answer,reviewer,reference)]
    if not all((answer,reviewer,reference)) or len(answer)>6000:
        raise ValueError('Укажите ответ (до 6000 символов), специалиста и основание.')
    with closing(connect()) as db, db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT * FROM tickets WHERE id=?',(int(ticket_id),)).fetchone()
        if row is None or row['status']!='new':
            raise ValueError('Обращение не найдено или уже опубликовано.')
        source = f"Служба качества — {row['scope']} — обращение {row['id']}"
        section = 'Подтверждённый ответ службы качества'
        text = f"Вопрос: {row['question']}\nПодтверждённый ответ: {answer}\nОснование: {reference}\nСпециалист: {reviewer}"
        embedding = agent.embedding_model.encode(['passage: '+source+'\n'+section+'\n'+text], normalize_embeddings=True, show_progress_bar=False).tolist()
        agent.collection.upsert(ids=[f"quality-{row['id']}"], documents=[text], embeddings=embedding,
            metadatas=[dict(source=source, section=section, section_title=section, point='Без номера', page=0,page_end=0,part=1,source_type='quality_answer')])
        db.execute("UPDATE tickets SET status='published',answer=?,reviewer=?,reference=?,approved=? WHERE id=?",(answer,reviewer,reference,now(),row['id']))
    return f'Обращение №{ticket_id}: ответ опубликован в базе знаний.'
