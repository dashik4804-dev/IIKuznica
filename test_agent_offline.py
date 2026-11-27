"""Offline unit tests: no API, no ChromaDB, no model loading."""
import ast
import re
import unittest
from pathlib import Path

# Extract pure methods from the actual agent, without importing ML dependencies.
tree = ast.parse(Path(__file__).with_name('agent.py').read_text(encoding='utf-8'))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RAGAgent')
names = {'prepare_context','scopes','document_list_request','discovery_queries','direct_evidence_guard','normalize_text','verify_evidence','scope_guard','add_neighbors','make_source','context_sources','assessed_evidence'}
cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'SCOPE_PATTERNS' for t in n.targets)]
mod = ast.Module(body=[cls], type_ignores=[])
ns = {'re': re, 'FALLBACK_MESSAGE': 'fallback', 'MAX_RETRY_SOURCES': 24, 'extra_patterns': lambda: {}}
exec(compile(mod, 'agent.py', 'exec'), ns)
Agent = ns['RAGAgent']

class Regression(unittest.TestCase):
    def setUp(self):
        self.a = Agent()
        self.history = [{'role':'user','content':'За сколько дней назначают РП?'},{'role':'assistant','status':'clarification','content':'Какое подразделение?'}]
    def test_new_question(self):
        self.assertEqual(self.a.prepare_context('В какой срок назначают РП в Дирекции ИБ?',self.history)[1],[])
    def test_short_reply(self):
        self.assertEqual(self.a.prepare_context('ДБРЦТ',self.history)[1],self.history)
    def test_stage_reply(self):
        self.assertEqual(self.a.prepare_context('На этапе инициации проекта.',self.history)[1],self.history)
    def test_old_branch(self):
        h=self.history+[{'role':'user','content':'Какие документы нужны?'},{'role':'assistant','status':'clarification','content':'Какой этап?'}]
        self.assertEqual(self.a.prepare_context('Инициация',h)[1],h[2:])
    def test_discovery(self):
        self.assertTrue(self.a.discovery_queries('Какие документы нужны в Дирекции ИБ?'))
        self.assertFalse(self.a.discovery_queries('Какие документы перечислены в пункте 1.2?'))
        self.assertFalse(self.a.discovery_queries('Какой размер премии?'))
    def test_list_guard(self):
        q='Какие документы нужны?'
        self.assertFalse(self.a.direct_evidence_guard(q,[{'quote':'В течение трех дней.'}]))
        self.assertTrue(self.a.direct_evidence_guard(q,[{'quote':'Проект договора.'}]))
    def test_quote(self):
        sources=[{'source_id':1,'text':'Срок — один день.'}]
        self.assertTrue(self.a.verify_evidence([{'source_id':1,'quote':'Срок — один день.'}],sources))
        self.assertFalse(self.a.verify_evidence([{'source_id':1,'quote':'Срок — два дня.'}],sources))
    def test_scope(self):
        e=[{'source_id':1}]; s=[{'source_id':1,'document':'Проектная деятельность ДБРЦТ.docx'}]
        self.assertEqual(self.a.scope_guard(e,s,'Дирекция ИБ')[0],'not_found')
        self.assertEqual(self.a.scope_guard(e,s,'Какой срок?')[0],'clarification')
        self.assertIsNone(self.a.scope_guard(e,s,'ДБРЦТ'))
class Hierarchy(unittest.TestCase):
    def setUp(self):
        self.a = Agent()
        self.doc = 'Проектная деятельность ДБРЦТ.docx'
        rows = [(self.doc, '3.3', 'parent'), (self.doc, '3.3.1', 'child'),
                (self.doc, '3.3.1', 'second part'), (self.doc, '3.3.2.1', 'descendant'),
                (self.doc, '3.30', 'unrelated'), ('Проектная деятельность Дирекции ИБ.docx', '3.3.1', 'foreign')]
        data = {'metadatas':[{'source':d,'point':n,'section_title':'3. РТЗ'} for d,n,t in rows], 'documents':[t for d,n,t in rows]}
        self.a.collection = type('Collection', (), {'get':lambda self, **kw:data})()
        self.seed = self.a.make_source(data['metadatas'][0], 'parent', None)
    def test_children(self):
        rows = self.a.add_neighbors('ДБРЦТ', [self.seed])
        self.assertEqual({r['text'] for r in rows}, {'parent','child','second part','descendant'})
    def test_parent(self):
        child = self.a.add_neighbors('ДБРЦТ',[self.seed])[1]
        self.assertIn('parent', [r['text'] for r in self.a.add_neighbors('ДБРЦТ',[child])])
    def test_context_ids(self):
        rows = self.a.context_sources('ДБРЦТ',[self.seed])
        self.assertEqual([r['source_id'] for r in rows], list(range(1,len(rows)+1)))
    def test_no_duplicates(self):
        rows = self.a.add_neighbors('ДБРЦТ',[self.seed])
        self.assertEqual(len(rows),len(self.a.add_neighbors('ДБРЦТ',rows)))

class Applicability(unittest.TestCase):
    def test_reject_other_stage(self):
        e=[{'source_id':1,'quote':'presale'},{'source_id':2,'quote':'execution'}]
        kept, status=Agent.assessed_evidence(e, {'decision':'valid','assessments':[{'index':0,'kind':'direct'},{'index':1,'kind':'reject'}]})
        self.assertEqual(status,'partial')
        self.assertEqual([x['source_id'] for x in kept],[1])
    def test_missing_assessment(self):
        self.assertEqual(Agent.assessed_evidence([{}],{'decision':'valid'}),([], 'retry'))
    def test_related(self):
        self.assertEqual(Agent.assessed_evidence([{}],{'decision':'valid','assessments':[{'index':0,'kind':'related'}]})[1],'partial')
    def test_duplicate_index(self):
        self.assertEqual(Agent.assessed_evidence([{},{}],{'decision':'valid','assessments':[{'index':0,'kind':'direct'}]*2}),([], 'retry'))
    def test_direct(self):
        self.assertEqual(Agent.assessed_evidence([{}],{'decision':'valid','assessments':[{'index':0,'kind':'direct'}]})[1],'valid')
    def test_sixth_seed(self):
        h=Hierarchy(); h.setUp()
        rows=[dict(h.seed,point=str(i+10),text=str(i)) for i in range(5)]+[h.seed]
        self.assertIn('child',[r['text'] for r in h.a.add_neighbors('ДБРЦТ',rows)])

if __name__=='__main__': unittest.main(verbosity=2)
