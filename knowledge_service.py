"""Реестр подразделений и инкрементальная публикация документов."""
import sqlite3
from pathlib import Path
from contextlib import closing
import re
DB=Path(__file__).with_name('departments.sqlite3')
DEFAULT=('ДБРЦТ','Дирекция ИБ','Техническая дирекция')
def departments():
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS departments(name TEXT PRIMARY KEY COLLATE NOCASE)')
        db.executemany('INSERT OR IGNORE INTO departments VALUES(?)',[(n,) for n in DEFAULT])
        return [r[0] for r in db.execute('SELECT name FROM departments ORDER BY name')]
def add_department(name):
    name=(name or '').strip()
    if not re.fullmatch(r'[\w][\w .()\-]{1,79}',name): raise ValueError('Некорректное название подразделения')
    departments()
    with closing(sqlite3.connect(DB)) as db, db:
        if any(n.casefold()==name.casefold() for n in departments()): raise ValueError('Подразделение уже существует')
        db.execute('INSERT INTO departments VALUES(?)',(name,))
    return name
def extra_patterns():
    return {n:r'(?<!\w)'+re.escape(n)+r'(?!\w)' for n in departments() if n not in DEFAULT}
def publish_file(path, scope, agent, confirmed):
    from ingest import read_docx, read_pdf, split_into_points, create_chunks
    if not confirmed or scope not in departments() or not path: raise ValueError('Выберите файл, подразделение и подтвердите публикацию')
    p=Path(path)
    if p.stat().st_size>20*1024**2: raise ValueError('Максимальный размер 20 МиБ')
    if p.suffix.lower() not in ('.pdf','.docx'): raise ValueError('Только PDF и DOCX')
    source=f'{scope} — {p.name}'
    blocks=(read_pdf if p.suffix.lower()=='.pdf' else read_docx)(p)
    chunks=create_chunks(split_into_points(blocks,source),agent.embedding_model.tokenizer)
    if not chunks: raise ValueError('Текст не найден')
    old=agent.collection.get(where={'source':source},include=['metadatas'])
    if any(m.get('source_type')!='managed_regulation' for m in old['metadatas']): raise ValueError('Конфликт с существующим источником')
    ids=[c['id'] for c in chunks]
    texts=[c['text'] for c in chunks]
    metas=[dict(c['metadata'],source_type='managed_regulation') for c in chunks]
    embeddings=agent.embedding_model.encode(['passage: '+source+'\n'+m['section_title']+'\n'+t for m,t in zip(metas,texts)],batch_size=4,normalize_embeddings=True,show_progress_bar=False).tolist()
    for i in range(0,len(ids),64):
        s=slice(i,i+64); agent.collection.upsert(ids=ids[s],documents=texts[s],metadatas=metas[s],embeddings=embeddings[s])
    stale=list(set(old['ids'])-set(ids))
    if stale: agent.collection.delete(ids=stale)
    return f'Опубликовано: {len(ids)} фрагментов. {source}'
def documents(agent):
    from collections import Counter
    rows=agent.collection.get(include=['metadatas'])['metadatas']
    return [[s,t,n] for (s,t),n in sorted(Counter((m['source'],m.get('source_type','regulation')) for m in rows).items())]
def delete_document(source,agent,confirmed):
    if not confirmed: raise ValueError('Подтвердите удаление')
    agent.collection.delete(where={'$and':[{'source':source},{'source_type':'managed_regulation'}]})
    return 'Удаление завершено (только загруженные через интерфейс документы).'
