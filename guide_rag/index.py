"""Local ONNX embeddings + persistent SQLite vectors and lexical index."""
import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing

import numpy as np

from .download import DATA, ROOT

MODEL = 'BAAI/bge-small-en-v1.5'
DB = DATA/'guides.sqlite'


def embedding_model():
    # All application queries are offline; download the model explicitly at setup.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    from fastembed import TextEmbedding
    return TextEmbedding(MODEL, cache_dir=str(ROOT/'data/models'), threads=4, local_files_only=True)


def chunks(document, tokenizer, limit=380, overlap=45):
    text = document['text']
    tokenizer.no_truncation()
    enc = tokenizer.encode(text, add_special_tokens=False)
    offsets = enc.offsets
    for start in range(0, len(offsets), limit-overlap):
        end = min(start+limit, len(offsets))
        yield text[offsets[start][0]:offsets[end-1][1]]
        if end == len(offsets):
            break


def build():
    from .mod_names import build_names
    build_names()
    model = embedding_model()
    docs_path = DATA/'documents.jsonl'
    docs = [json.loads(line) for line in docs_path.read_text(encoding='utf8').splitlines()]
    rows = []
    for doc in docs:
        for i, text in enumerate(chunks(doc, model.model.tokenizer)):
            rows.append(dict(doc, chunk=i, text=text))
    # Restore the encoder's limit after token-aware splitting.
    model.model.tokenizer.enable_truncation(max_length=512)
    temp = DB.with_suffix('.building.sqlite')
    if temp.exists():
        temp.unlink()
    with closing(sqlite3.connect(temp)) as db:
        db.executescript('''
            CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);
            CREATE TABLE chunks(id INTEGER PRIMARY KEY,doc_id TEXT,mod TEXT,title TEXT,text TEXT,source TEXT,path TEXT,raw TEXT,format TEXT,vector BLOB);
            CREATE VIRTUAL TABLE words USING fts5(title,text,tokenize='unicode61');
        ''')
        texts = [f'{d["mod"]}: {d["title"][:180]}\n{d["text"]}' for d in rows]
        for i, (d, vector) in enumerate(zip(rows, model.embed(texts, batch_size=32)), 1):
            vector = np.asarray(vector, dtype=np.float32)
            vector /= max(float(np.linalg.norm(vector)), 1e-12)
            db.execute('INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)',
                       (i,d['id'],d['mod'],d['title'],d['text'],d['source'],d['path'],d['raw'],d['format'],vector.tobytes()))
            db.execute('INSERT INTO words(rowid,title,text) VALUES (?,?,?)',(i,d['title'],d['text']))
            if i % 300 == 0:
                print(f'Embedded {i}/{len(rows)}', flush=True)
        metadata = dict(model=MODEL, dimensions='384', pack_version='1.13.0',
                        documents=str(len(docs)), chunks=str(len(rows)),
                        corpus_sha256=hashlib.sha256(docs_path.read_bytes()).hexdigest())
        db.executemany('INSERT INTO metadata VALUES (?,?)', metadata.items())
        db.commit()
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    temp.replace(DB)
    print(f'Built {DB}: {len(docs)} documents, {len(rows)} vectors')


class Retriever:
    def __init__(self, path=DB):
        self.path = path
        with closing(sqlite3.connect(f'file:{path.as_posix()}?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            self.meta = dict(db.execute('SELECT key,value FROM metadata').fetchall())
            self.rows = [dict(r) for r in db.execute('SELECT * FROM chunks ORDER BY id')]
        if self.meta['model'] != MODEL:
            raise ValueError('Embedding model mismatch; rebuild the DB')
        self.matrix = np.stack([np.frombuffer(r.pop('vector'), dtype=np.float32) for r in self.rows])
        self.model = embedding_model()
        self.mods = sorted({r['mod'] for r in self.rows})
        self.id_to_index = {r['id']:i for i,r in enumerate(self.rows)}

    def search(self, query, mod=None, k=6):
        if not query.strip():
            return []
        eligible = [i for i,r in enumerate(self.rows) if not mod or r['mod']==mod]
        if not eligible:
            return []
        q = np.asarray(next(self.model.query_embed([query])), dtype=np.float32)
        q /= max(float(np.linalg.norm(q)),1e-12)
        scores = self.matrix @ q
        dense = sorted(eligible, key=lambda i: float(scores[i]), reverse=True)[:60]
        tokens = re.findall(r'[A-Za-z0-9_]+', query)[:30]
        lexical = []
        if tokens:
            with closing(sqlite3.connect(f'file:{self.path.as_posix()}?mode=ro', uri=True)) as db:
                sql = 'SELECT c.id FROM words JOIN chunks c ON c.id=words.rowid WHERE words MATCH ?'
                args = [' OR '.join('"'+t+'"' for t in tokens)]
                if mod:
                    sql += ' AND c.mod=?'; args.append(mod)
                sql += ' ORDER BY bm25(words,3,1) LIMIT 60'
                lexical = [self.id_to_index[r[0]] for r in db.execute(sql,args)]
        fused = collections_score(dense, lexical)
        result, per_doc = [], {}
        for i in sorted(fused, key=fused.get, reverse=True):
            r = self.rows[i]
            if per_doc.get(r['doc_id'],0)>=2:
                continue
            per_doc[r['doc_id']] = per_doc.get(r['doc_id'],0)+1
            result.append(dict(r, similarity=round(float(scores[i]),4)))
            if len(result)>=k:
                break
        return result


def collections_score(dense, lexical):
    scores = {}
    for ranking in (dense, lexical):
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i,0)+1/(60+rank)
    return scores


if __name__ == '__main__':
    build()
