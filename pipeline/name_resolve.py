"""질문 속 이름 -> 노드 (2026-10-22 사용자 규칙).

1. 이름 사전: 모든 Item·Block 노드의 name_en (게임에 표기되는 영어 이름, DB 값 그대로), 모든 모드.
   모드 사전: Mod 노드의 name (덤프 mod.json 그대로).
2. 정확 일치 (대소문자만 무시) -> 노드.
3. 정확 일치가 없을 때만 임베딩 검색 (이름 문자열끼리). 최고 점수가 임계값 이상이면 그 이름, 아니면 인식 실패.
4. 후보가 2개 이상 모드에 걸치면 (예: Crusher = Mekanism / Actually Additions / Excessive Utilities) 되묻기.
   같은 ID 의 Item·Block 은 한 후보로 센다.

임계값 THETA_NAME, THETA_MOD 는 실험으로 정한다 (pipeline/name_experiment.py).

실행 (시험): python -m pipeline.name_resolve "Crusher" "Osmum Ore"
"""
import json
import sys

import numpy as np

from pipeline.common import BUILD
from pipeline.neo4j_http import run

THETA_NAME = 0.90   # name_experiment 28문항: 맞는 이름 최저 0.901, 없는 이름 최고 0.889 (2026-10-22)
THETA_MOD = 0.90    # 모드 이름은 실험에서 전부 정확 일치라 임베딩 표본 없음. 이름과 같은 값으로 둠
NAME_VECTORS = BUILD / "names_qwen3"


def namespace(node_id):
    local = node_id.split("|", 1)[-1]                 # v2 팩 접두어 떼기
    kind, _, rest = local.partition(":")
    if kind == "registry_entry":                       # registry_entry:<레지스트리>#<ns>:<path>
        rest = rest.split("#", 1)[-1]
    return rest.split(":", 1)[0] if ":" in rest else kind


class Names:
    def __init__(self, model=None):
        rows = run("MATCH (n:Node) WHERE (n:Item OR n:Block) AND n.name_en IS NOT NULL "
                   "RETURN n.node_id AS id, n.name_en AS name")
        self.items = {}                       # 소문자 이름 -> [node_id]
        self.display = {}                     # 소문자 이름 -> 표기 그대로
        for r in rows:
            k = r["name"].strip().lower()
            self.items.setdefault(k, []).append(r["id"])
            self.display.setdefault(k, r["name"].strip())
        mods = run("MATCH (m:Mod) RETURN m.node_id AS id, m.name AS name")
        self.mods = {}                        # 소문자 모드 이름·모드 ID -> [mod node_id]
        self.mod_display = {}
        for m in mods:
            mid = m["id"].removeprefix("mod:")
            for k in filter(None, [(m["name"] or "").strip().lower(), mid]):
                self.mods.setdefault(k, []).append(m["id"])
                self.mod_display.setdefault(k, m["name"] or mid)
        self._model = model
        self._vec = None

    # ---------------------------------------------------------- 임베딩 (정확 일치 실패 때만)
    def model(self):
        if self._model is None:
            from pipeline.step4_embed import load_model
            self._model = load_model("Qwen/Qwen3-Embedding-0.6B")
        return self._model

    def vectors(self):
        """이름 문자열 벡터. 이름 목록이 바뀌면 다시 계산한다."""
        if self._vec is None:
            item_keys, mod_keys = sorted(self.items), sorted(self.mods)
            meta_p, npy_p = NAME_VECTORS.with_suffix(".json"), NAME_VECTORS.with_suffix(".npy")
            old = {}
            if meta_p.exists() and npy_p.exists():
                meta = json.load(open(meta_p, encoding="utf-8"))
                OV = np.load(npy_p)
                if meta["items"] == item_keys and meta["mods"] == mod_keys:
                    self._vec = (item_keys, OV[:len(item_keys)], mod_keys, OV[len(item_keys):])
                    return self._vec
                # 목록이 바뀌었으면 새로 들어온 이름만 계산한다 (예전 벡터는 이름 단위로 재사용)
                old = {("item", k): OV[i] for i, k in enumerate(meta["items"])}
                old.update({("mod", k): OV[len(meta["items"]) + i] for i, k in enumerate(meta["mods"])})
            want = [("item", k, self.display[k]) for k in item_keys] + \
                   [("mod", k, self.mod_display[k]) for k in mod_keys]
            todo = [w for w in want if (w[0], w[1]) not in old]
            if todo:
                NV = self.model().encode([w[2] for w in todo], batch_size=256, normalize_embeddings=True,
                                         convert_to_numpy=True)
                old.update({(w[0], w[1]): v for w, v in zip(todo, NV)})
            V = np.stack([old[(w[0], w[1])] for w in want])
            np.save(npy_p, V)
            json.dump({"items": item_keys, "mods": mod_keys}, open(meta_p, "w", encoding="utf-8"))
            self._vec = (item_keys, V[:len(item_keys)], mod_keys, V[len(item_keys):])
        return self._vec

    def nearest(self, text, kind, k=5):
        item_keys, IV, mod_keys, MV = self.vectors()
        keys, V = (item_keys, IV) if kind == "item" else (mod_keys, MV)
        q = self.model().encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
        s = V @ q
        order = np.argsort(-s)[:k]
        return [(keys[i], round(float(s[i]), 3)) for i in order]

    # ---------------------------------------------------------- 해석
    def resolve_mod(self, name):
        """-> {"status": "ok"|"ambiguous"|"unrecognized", "mods": [mod node_id], "how", "near"}"""
        k = name.strip().lower()
        if k in self.mods:
            ids = sorted(set(self.mods[k]))
            return {"name": name, "status": "ok" if len(ids) == 1 else "ambiguous", "mods": ids, "how": "exact"}
        near = self.nearest(name, "mod")
        if near and near[0][1] >= THETA_MOD:
            ids = sorted(set(self.mods[near[0][0]]))
            return {"name": name, "status": "ok" if len(ids) == 1 else "ambiguous", "mods": ids,
                    "how": f"embedding:{near[0][0]}", "near": near}
        return {"name": name, "status": "unrecognized", "mods": [], "how": "embedding", "near": near}

    def resolve_item(self, name, mod_ids=()):
        """mod_ids 가 있으면 그 모드 네임스페이스의 노드만 후보.
        -> {"status": "ok"|"ambiguous"|"unrecognized", "nodes": [...], "candidates": {ns: [node_id]}, "how", "near"}"""
        nss = {m.split("mod:", 1)[-1] for m in mod_ids}   # v2 는 "<팩>|mod:<id>" 형식
        k = name.strip().lower()
        how, near = "exact", None
        keys = [k] if k in self.items else []
        if not keys:
            near = self.nearest(name, "item", k=50 if nss else 5)
            if nss:   # 모드가 정해졌으면 그 모드에 있는 이름 중에서 가장 가까운 것
                near = [(key, sc) for key, sc in near
                        if any(namespace(n) in nss for n in self.items[key])][:5]
            if near and near[0][1] >= THETA_NAME:
                keys, how = [near[0][0]], f"embedding:{near[0][0]}"
            else:
                how = "embedding"
        nodes = sorted({n for key in keys for n in self.items[key] if not nss or namespace(n) in nss})
        cands = {}
        for n in nodes:
            cands.setdefault(namespace(n), []).append(n)
        if not nodes:
            status = "unrecognized"
        elif len(cands) > 1:
            status = "ambiguous"
        else:
            status = "ok"
        out = {"name": name, "status": status, "nodes": nodes, "candidates": cands, "how": how}
        if near is not None:
            out["near"] = near
        if keys:
            out["matched"] = self.display[keys[0]]
        return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    N = Names()
    for a in sys.argv[1:]:
        print(json.dumps(N.resolve_item(a), ensure_ascii=False))
