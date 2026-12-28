"""업무 설명과 온톨로지 쌍을 만든다 (09-3).

1. LLM이 업무 분야마다 객체, 속성, 관계, 행동, 제약의 후보를 만들고 코드가 검사한다
2. 코드가 후보에서 일부를 뽑아 정답 온톨로지를 정한다
3. LLM이 그 내용만 담은 업무 설명을 쓰고, 코드와 다른 LLM이 빠지거나 더해진 내용이 없는지 확인한다
평가 분야는 학습 분야와 겹치지 않는다.
사용 예: python scripts/generate_ontology_data.py --train 400 --test 100 --out datasets/ontology
"""
import argparse
import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ontology import OPS, RELATIONS, SPEC, SYSTEM, parse, problems

DOMAINS = {"train": ["도서관", "헬스장", "꽃집", "자동차 정비소", "학원", "중고 물품 매장", "캠핑장", "미용실", "사진관", "세탁소", "공유 주방", "반려동물 호텔", "물류 창고", "인쇄소", "구내식당",
                     "전시관", "주차장", "농산물 직거래", "택배 대리점", "시설 관리", "회의실 예약", "사내 교육", "비품 관리", "행사 대행", "악기 대여", "수영장", "번역 회사", "가구 제작", "빵집", "스터디 카페"],
           "test": ["병원 예약", "여행사", "자전거 대여", "영화관", "채용 관리", "아파트 관리", "소프트웨어 장애 접수", "결혼식장", "부품 구매", "보험 접수"]}

POOL = """'{domain}' 업무의 온톨로지 후보를 만드세요. 이름은 업무에서 실제로 쓰는 짧은 한국어 명사구로 쓰고 서로 헷갈리지 않게 하세요. 개인정보(이름, 전화번호 등) 속성은 넣지 마세요.
- objects 6개: name과 properties 4개. 그중 2개는 숫자로 잴 수 있는 속성
- relations 8개: from, type, to. type은 {relations} 중에서 뜻이 분명하게 맞는 것만
- actions 6개: name("예약 취소"처럼 명사로 끝나는 구)과 그 행동으로 상태가 바뀌는 object
- constraints 8개: object, property(그 객체의 숫자 속성), op({ops}), value(업무에서 정할 법한 2 이상의 정수), unit(단위)
JSON만 출력하세요: {{"items":[{{"번호":0,"objects":[{{"name":"","properties":[]}}],"relations":[{{"from":"","type":"","to":""}}],"actions":[{{"name":"","object":""}}],"constraints":[{{"object":"","property":"","op":"","value":0,"unit":""}}]}}]}}"""
WRITE = """업무 내용을 담당자가 신입에게 설명하는 한국어 글로 쓰세요. {style}
- 아래 내용을 하나도 빠뜨리지 말고, 아래에 없는 객체·속성·관계·행동·숫자 기준은 더하지 마세요.
- 객체, 속성, 행동의 이름은 적힌 그대로 쓰되 문장 속에 자연스럽게 녹이세요. 목록이나 표, 영어 기호(OWNS, <= 등)는 쓰지 마세요.
- "A에는 B가 있습니다" 같은 틀을 되풀이하지 말고, 관계도 담당한다, 보유한다, 소속이다, 신청한다처럼 상황에 맞는 말로 바꿔 쓰세요. 순서도 섞으세요.
- 그래도 속성은 어느 객체의 속성인지, 행동은 어느 객체에 하는 일인지 알 수 있어야 합니다. 비교는 이하, 이상, 미만, 초과로 씁니다.
- 관계의 뜻: {relations}
JSON만 출력하세요: {{"items":[{{"번호":0,"text":"..."}}]}}

내용:
{facts}"""
CHECK = """업무 설명에 온톨로지의 내용이 모두 들어 있고, 온톨로지에 없는 객체·속성·관계·행동·숫자 기준이 더 들어 있지 않은지 확인하세요. 관계의 뜻: {relations}
JSON만 출력하세요: {{"items":[{{"번호":0,"missing":["빠졌거나 다르게 쓴 내용"],"extra":["더 들어간 내용"]}}]}}

업무 설명:
{text}

온톨로지:
{facts}"""
STYLES = ["업무 순서를 따라 이야기하듯 쓰세요.", "짧은 문장을 이어 간결하게 쓰세요.", "규정 안내문처럼 정중하게 쓰세요.", "자주 하는 실수를 막으려는 말투로 쓰세요."]
REL = ", ".join(f"{k}=from이 to를(에) {v}" for k, v in RELATIONS.items())


def clean(p):
    """후보에서 앞뒤가 맞는 것만 남긴다."""
    objs = {o["name"]: [x for x in dict.fromkeys(o["properties"]) if isinstance(x, str)] for o in p["objects"]}
    rel, seen = [], set()
    for r in p["relations"]:
        pair = frozenset((r["from"], r["to"]))
        if r["from"] in objs and r["to"] in objs and len(pair) == 2 and r["type"] in RELATIONS and pair not in seen:
            seen.add(pair)
            rel.append({k: r[k] for k in ("from", "type", "to")})
    act = [{k: a[k] for k in ("name", "object")} for a in p["actions"] if a["object"] in objs]
    con = {(c["object"], c["property"]): c for c in p["constraints"] if c["property"] in objs.get(c["object"], []) and c["op"] in OPS and type(c["value"]) is int and c["value"] >= 2}
    return {"objects": objs, "relations": rel, "actions": act, "constraints": list(con.values())}


def pick(rng, pool):
    """후보에서 객체 2~4개와 그 객체에만 딸린 내용을 뽑는다."""
    names = rng.sample(list(pool["objects"]), rng.randrange(2, 5))
    take = {k: [x for x in pool[k] if all(x[f] in names for f in keys)] for k, keys in (("relations", ("from", "to")), ("actions", ("object",)), ("constraints", ("object",)))}
    take = {k: rng.sample(v, min(len(v), rng.randrange(1, 4))) for k, v in take.items()}
    objects = []
    for n in names:
        must = [c["property"] for c in take["constraints"] if c["object"] == n]
        rest = [p for p in pool["objects"][n] if p not in must]
        objects.append({"name": n, "properties": must + rng.sample(rest, min(len(rest), rng.randrange(0 if must else 1, 3)))})
    units = [{"object": c["object"], "property": c["property"], "기준": f"{c['value']}{c['unit']} {OPS[c['op']]}"} for c in take["constraints"]]
    gold = {"objects": objects, "relations": take["relations"], "actions": take["actions"], "constraints": [{k: c[k] for k in ("object", "property", "op", "value")} for c in take["constraints"]]}
    return gold, {**gold, "constraints": units}


def main():
    from openai import OpenAI

    from generate_support_data import PII, ask
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=400)
    ap.add_argument("--test", type=int, default=100)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    client, model = OpenAI(timeout=120, max_retries=0), os.environ["OPENAI_MODEL"]
    checker = os.getenv("OPENAI_CHECK_MODEL", model)

    def pool_of(domain):
        for _ in range(3):
            try:
                got = clean(ask(client, model, POOL.format(domain=domain, relations=REL, ops=", ".join(OPS)), 1)[0])
                if len(got["objects"]) >= 5 and min(len(got[k]) for k in ("relations", "actions", "constraints")) >= 3:
                    return got
            except (KeyError, TypeError, AttributeError):
                continue

    def make(job):
        split, i = job
        rng = random.Random(f"{split}-{i}")
        domain = DOMAINS[split][i % len(DOMAINS[split])]
        if not pools[domain]:
            return {"split": split, "why": "no_pool"}
        gold, brief = pick(rng, pools[domain])
        facts = json.dumps(brief, ensure_ascii=False)
        text = str(ask(client, model, WRITE.format(style=rng.choice(STYLES), relations=REL, facts=facts), 1).get(0, {}).get("text", "")).strip()
        row = {"split": split, "id": f"onto-{split}-{i:04d}", "domain": domain, "text": text, "gold": gold}
        if not text or PII.search(text) or parse(json.dumps(gold)) is None or problems(gold, text):
            return {**row, "why": "code"}
        seen = ask(client, checker, CHECK.format(relations=REL, text=text, facts=facts), 1).get(0)
        return {**row, "why": "" if seen and not seen.get("missing") and not seen.get("extra") else "checker", "note": seen}

    with ThreadPoolExecutor(a.workers) as ex:
        names = [d for v in DOMAINS.values() for d in v]
        saved = a.out / "pools.json"
        pools = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else dict(zip(names, ex.map(pool_of, names)))
        a.out.mkdir(parents=True, exist_ok=True)
        saved.write_text(json.dumps(pools, ensure_ascii=False, indent=1), encoding="utf-8")
        rows = list(ex.map(make, [(s, i) for s, n in (("train", a.train), ("test", a.test)) for i in range(n)]))
    kept = {s: [r for r in rows if r["split"] == s and not r["why"]] for s in DOMAINS}
    test = [{k: r[k] for k in ("id", "domain", "text", "gold")} for r in kept["test"]]
    train = [{"id": r["id"], "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["text"]},
                                          {"role": "assistant", "content": json.dumps(r["gold"], ensure_ascii=False, separators=(",", ":"))}]} for r in kept["train"]]
    for name, data in (("train", train), ("test", test), ("rejected", [r for r in rows if r["why"]])):
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")
    print(json.dumps({"model": model, "check_model": checker, "asked": len(rows), "kept": {k: len(v) for k, v in kept.items()}, "why": dict(Counter(r["why"] for r in rows if r["why"])),
                      "test_domains": dict(Counter(r["domain"] for r in kept["test"]))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
