"""Импорт явно разрешённых страниц Confluence REST API v1.
Запуск отдельно от веб-приложения. Демо не изменяет рабочую базу.
"""
import argparse
import os
from html.parser import HTMLParser
from urllib.parse import quote, urlsplit
import httpx

from knowledge_service import departments
SCOPES = departments()

class StorageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0
    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style', 'ac:structured-macro'):
            self.hidden += 1
        if tag in ('p','br','li','tr','h1','h2','h3','h4','td','th'):
            self.parts.append('\n')
    def handle_endtag(self, tag):
        if tag in ('script','style','ac:structured-macro'):
            self.hidden = max(0,self.hidden-1)
        if tag in ('p','li','tr','h1','h2','h3','h4','td','th'):
            self.parts.append('\n')
    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def parse_page(page, scope, base):
    if scope not in departments():
        raise ValueError('Неизвестное подразделение')
    parser = StorageParser()
    parser.feed(page['body']['storage']['value'])
    text = '\n'.join(line.strip() for line in ''.join(parser.parts).splitlines() if line.strip())
    if not text:
        raise ValueError('Страница не содержит доступного текста')
    pid = str(page['id'])
    if not pid.isdigit():
        raise ValueError('Некорректный ID страницы')
    return dict(id=pid, title=page['title'], version=int(page['version']['number']), text=text,
                scope=scope, url=base.rstrip('/')+'/pages/viewpage.action?pageId='+pid)


def fetch_page(base, page_id, scope, client):
    response = client.get(base.rstrip('/')+'/rest/api/content/'+quote(str(page_id),safe=''),
                          params={'expand':'body.storage,version'})
    response.raise_for_status()
    return parse_page(response.json(), scope, base)


def publish_page(page, agent):
    from ingest import split_long_text
    # Используем тот же токенизатор и формат эмбеддингов, что и основной индекс.
    source = f"Confluence — {page['scope']} — {page['title']} — {page['url']}"
    section = page['title']
    parts = split_long_text(page['text'], agent.embedding_model.tokenizer)
    prefix = 'confluence-'+page['id']+'-'
    ids = [prefix+str(i) for i in range(1,len(parts)+1)]
    old = agent.collection.get(where={'confluence_page_id':page['id']},include=['metadatas'])['ids']
    embeddings = agent.embedding_model.encode(['passage: '+source+'\n'+section+'\n'+p for p in parts],normalize_embeddings=True,show_progress_bar=False).tolist()
    agent.collection.upsert(ids=ids,documents=parts,embeddings=embeddings,metadatas=[dict(source=source,section=section,section_title=section,point='Без номера',page=0,page_end=0,part=i,source_type='confluence',confluence_page_id=page['id'],confluence_version=page['version'],url=page['url']) for i in range(1,len(parts)+1)])
    stale = list(set(old)-set(ids))
    if stale:
        agent.collection.delete(ids=stale)
    return len(ids)


def demo():
    payload = {'id':'123','title':'Демонстрационная страница','version':{'number':1},'body':{'storage':{'value':'<h2>Тест REST API</h2><p>Это синтетический пример, не корпоративный регламент.</p>'}}}
    def handler(request):
        assert request.url.path == '/wiki/rest/api/content/123'
        return httpx.Response(200,json=payload)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        page = fetch_page('https://example.invalid/wiki','123','ДБРЦТ',client)
    assert 'синтетический пример' in page['text']
    print('Демо REST API: успешно. Страница:',page['title'])
    print(page['text'])
    print('Рабочая база не изменена.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo',action='store_true')
    parser.add_argument('--page-id')
    parser.add_argument('--scope',choices=SCOPES)
    parser.add_argument('--publish',action='store_true',help='Подтверждение: страница разрешена всем пользователям прототипа')
    args=parser.parse_args()
    if args.demo:
        demo(); return
    from dotenv import load_dotenv
    load_dotenv()
    base=os.getenv('CONFLUENCE_URL','').rstrip('/')
    token=os.getenv('CONFLUENCE_TOKEN','')
    user=os.getenv('CONFLUENCE_USER','')
    if urlsplit(base).scheme!='https' or not token or not args.page_id or not args.page_id.isdigit() or not args.scope:
        parser.error('Нужны HTTPS CONFLUENCE_URL, CONFLUENCE_TOKEN, --page-id и --scope')
    headers={} if user else {'Authorization':'Bearer '+token}
    with httpx.Client(auth=(user,token) if user else None,headers=headers,timeout=30,follow_redirects=False) as client:
        page=fetch_page(base,args.page_id,args.scope,client)
    print('Получена страница:',page['title'],'версия',page['version'])
    if args.publish:
        from agent import get_agent
        print('Фрагментов опубликовано:',publish_page(page,get_agent()))
    else:
        print('Предпросмотр: публикация не выполнена. Используйте --publish только для общедоступной разрешённой страницы.')

if __name__=='__main__':
    main()
