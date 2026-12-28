"""고객 상담 JSON 과제의 기본 모델 성능 측정 (vLLM 오프라인 추론).

조건
  minimal     학습 데이터와 같은 시스템 프롬프트만 사용 (출력 형식 설명 없음)
  spec        필드 정의와 업무 규칙을 모두 설명
  fewshot     spec + 예시 5개 (평가 데이터와 겹치지 않는 1차 시범 데이터에서 추출)
  constrained fewshot + JSON Schema 제약 디코딩
  thinking    spec + Thinking 모드
  minimal·spec·fewshot 뒤에 _schema를 붙이면 제약 디코딩을, _loose를 붙이면 주문번호의 자릿수만 강제하지 않는 제약 디코딩을 쓴다

사용 예: CUDA_VISIBLE_DEVICES=0 python eval_support.py --conditions minimal,spec,fewshot,constrained
"""
import argparse, json, re, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENUMS = {
    "intent": ["ORDER_CANCEL", "RETURN", "EXCHANGE", "ADDRESS_CHANGE", "DELIVERY_STATUS", "REFUND_STATUS", "PRODUCT_QUESTION"],
    "payment_status": ["PAID", "UNPAID", None],
    "delivery_status": ["NOT_SHIPPED", "SHIPPED", "DELIVERED", None],
    "required_action": ["REQUEST_ORDER_ID", "ANSWER_PRODUCT", "CHECK_DELIVERY", "CHECK_REFUND", "ACCEPT_RETURN",
                        "ACCEPT_EXCHANGE", "WAIT_FOR_DELIVERY", "CHECK_ORDER_STATUS", "CANCEL_ORDER", "GUIDE_RETURN",
                        "CHANGE_ADDRESS", "CONTACT_CARRIER"],
}
FIELDS = ["intent", "payment_status", "delivery_status", "order_id", "required_action", "human_review"]


def prop(f):
    if f == "human_review":
        return {"type": "boolean"}
    if f == "order_id":
        return {"anyOf": [{"type": "string", "pattern": "^ORD-[0-9]{7}$"}, {"type": "null"}]}
    vals = [v for v in ENUMS[f] if v is not None]
    s = {"type": "string", "enum": vals}
    return {"anyOf": [s, {"type": "null"}]} if None in ENUMS[f] else s


SCHEMA = {"type": "object", "properties": {f: prop(f) for f in FIELDS}, "required": FIELDS, "additionalProperties": False}

# 주문번호를 아무 문자열이나 쓸 수 있게 둔 스키마. 자릿수는 출력 뒤에 코드로 검사한다
LOOSE = {**SCHEMA, "properties": {**SCHEMA["properties"], "order_id": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}

SPEC = """

[출력 필드] 아래 여섯 필드를 이 순서로 가진 JSON 객체 하나만 출력하고, 설명이나 코드 블록은 붙이지 마세요.
- intent: ORDER_CANCEL(주문 취소) / RETURN(반품) / EXCHANGE(교환) / ADDRESS_CHANGE(배송지 변경) / DELIVERY_STATUS(배송 위치·도착 시점 문의) / REFUND_STATUS(신청한 환불의 처리 시점 문의) / PRODUCT_QUESTION(구매 전 상품 문의)
- payment_status: PAID(결제했다고 밝힘) / UNPAID(결제 전이라고 밝힘) / null(결제 언급 없음). 물건을 받았다거나 환불을 기다린다는 말만으로 판단하지 않습니다.
- delivery_status: NOT_SHIPPED(발송 전) / SHIPPED(발송됨·배송 중) / DELIVERED(이미 받음) / null(언급 없음)
- order_id: 온전한 주문번호 문자열 또는 null
- required_action: 아래 업무 규칙에 따른 값
- human_review: 부상, 신고·법적 조치 언급, 사람 상담원 연결 요구 중 하나라도 있으면 true, 아니면 false

[업무 규칙] 위에서부터 먼저 맞는 규칙을 적용합니다.
1. PRODUCT_QUESTION이면 ANSWER_PRODUCT
2. order_id가 null이면 REQUEST_ORDER_ID
3. DELIVERY_STATUS면 CHECK_DELIVERY
4. REFUND_STATUS면 CHECK_REFUND
5. RETURN이고 DELIVERED면 ACCEPT_RETURN, EXCHANGE이고 DELIVERED면 ACCEPT_EXCHANGE, 둘 다 DELIVERED가 아니면 WAIT_FOR_DELIVERY
6. ORDER_CANCEL 또는 ADDRESS_CHANGE인데 delivery_status가 null이면 CHECK_ORDER_STATUS
7. ORDER_CANCEL이고 NOT_SHIPPED면 CANCEL_ORDER, SHIPPED면 GUIDE_RETURN
8. ADDRESS_CHANGE이고 NOT_SHIPPED면 CHANGE_ADDRESS, SHIPPED면 CONTACT_CARRIER"""


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def fewshots(path, k=5):
    """용건과 처리 유형이 서로 다른 예시를 앞에서부터 고른다."""
    out, seen = [], set()
    for r in load(path):
        y = json.loads(r["messages"][2]["content"])
        if y["intent"] not in seen and y["required_action"] not in seen:
            seen |= {y["intent"], y["required_action"]}
            out += r["messages"][1:]
        if len(out) == 2 * k:
            break
    return out


def parse(text):
    """(엄격한 JSON 여부, 채점용 객체). 코드 블록이나 앞뒤 설명이 있으면 엄격 판정만 실패한다."""
    body = text.split("</think>")[-1].strip()
    try:
        o = json.loads(body)
        return isinstance(o, dict), o if isinstance(o, dict) else None
    except ValueError:
        m = re.search(r"\{.*\}", body, re.S)
        try:
            o = json.loads(m.group(0)) if m else None
        except ValueError:
            o = None
        return False, o if isinstance(o, dict) else None


def schema_ok(o):
    if o is None or set(o) != set(FIELDS) or not isinstance(o["human_review"], bool):
        return False
    oid = o["order_id"]
    return (oid is None or (isinstance(oid, str) and re.fullmatch(r"ORD-\d{7}", oid) is not None)) and \
        all(o[f] in ENUMS[f] for f in ENUMS if not isinstance(o[f], (list, dict))) and \
        not any(isinstance(o[f], (list, dict)) for f in ENUMS)


def score(rows, outs, fill_null=False):
    n, tot, by = len(rows), Counter(), defaultdict(lambda: [0, 0])
    details = []
    for r, (text, finish) in zip(rows, outs):
        y = r["label"]
        strict, o = parse(text)
        if fill_null and o is not None:
            o = {**{f: None for f in FIELDS if None in ENUMS.get(f, [None]) and f != "human_review"}, **o}
        hit = {f: o is not None and f in o and type(o[f]) is type(y[f]) and o[f] == y[f] for f in FIELDS}
        exact = strict and schema_ok(o) and all(hit.values())
        tot["json_strict"] += strict
        tot["schema"] += strict and schema_ok(o)
        tot["exact"] += exact
        tot["truncated"] += finish == "length"
        # 문의에 온전한 번호가 없는데 번호를 채운 경우
        if y["order_id"] is None:
            tot["null_id_total"] += 1
            tot["invented_id"] += bool(o and o.get("order_id"))
        for f in FIELDS:
            tot["field:" + f] += hit[f]
        k = r["hard_case"] or "normal"
        by[k][0] += exact
        by[k][1] += 1
        details.append({"id": r["id"], "hard_case": r["hard_case"], "text": r["text"], "label": y, "output": text,
                        "wrong": [f for f in FIELDS if not hit[f]], "exact": bool(exact)})
    m = {k: round(tot[k] / n, 3) for k in ["json_strict", "schema", "exact"] + ["field:" + f for f in FIELDS]}
    m |= {"invented_id": f"{tot['invented_id']}/{tot['null_id_total']}", "truncated": tot["truncated"],
          "exact_by_case": {k: f"{a}/{b}" for k, (a, b) in sorted(by.items())}}
    return m, details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", default=ROOT / "datasets/support/pilot_v2/scenarios.jsonl")
    ap.add_argument("--shots", default=ROOT / "datasets/support/pilot/sft.jsonl")
    ap.add_argument("--conditions", default="minimal,spec,fewshot,constrained")
    ap.add_argument("--shard", default="0/1", help="i/k: 데이터를 k개로 나눈 i번째만 실행 (GPU별 분할용)")
    ap.add_argument("--fill-null", action="store_true", help="출력에서 빠진 필드를 null로 채운 뒤 채점한다")
    ap.add_argument("--exclude", type=Path, help="train_info.json. 여기 적힌 학습 데이터를 빼고 평가한다")
    ap.add_argument("--max-num-seqs", type=int, default=256, help="동시에 처리할 요청 수. 큰 모델에서 메모리가 모자라면 줄인다")
    ap.add_argument("--only", type=Path, help="train_info.json. 여기 적힌 학습 데이터만 채점한다 (암기 확인용)")
    ap.add_argument("--audio-model", action="store_true", help="음성 입력까지 받는 모델일 때 켠다 (Gemma 4 E4B 등)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sampling", help="temperature,top_p,top_k,presence_penalty. 비우면 항상 확률이 가장 높은 토큰을 고른다")
    ap.add_argument("--gpus", type=int, default=1, help="모델을 GPU 몇 장에 나눠 올릴지")
    ap.add_argument("--quantization", help="불러오면서 줄이는 방법. 예: fp8 (10-3)")
    ap.add_argument("--think-tokens", type=int, default=4096, help="thinking 조건의 최대 출력 토큰 수")
    ap.add_argument("--out", type=Path, default=ROOT / "results/baseline")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    i, k = map(int, a.shard.split('/'))
    rows = load(a.data)[:a.limit or None][i::k]
    if a.exclude:
        used = set(json.loads(a.exclude.read_text(encoding="utf-8"))["train_ids"])
        rows = [r for r in rows if r["id"] not in used]
    if a.only:
        used = set(json.loads(a.only.read_text(encoding="utf-8"))["train_ids"])
        rows = [r for r in rows if r["id"] in used]
    system = load(Path(a.data).with_name("sft.jsonl"))[0]["messages"][0]["content"]
    shots = fewshots(a.shots)
    # 이미지·영상·음성 입력은 쓰지 않으므로 그만큼의 메모리를 잡지 않게 한다
    mm = {"image": 0, "video": 0} | ({"audio": 0} if a.audio_model else {})
    llm = LLM(a.model, tensor_parallel_size=a.gpus, quantization=a.quantization, max_model_len=max(8192, a.think_tokens + 2048), gpu_memory_utilization=0.85, seed=0, max_num_seqs=a.max_num_seqs, limit_mm_per_prompt=mm)
    a.out.mkdir(parents=True, exist_ok=True)
    for c in a.conditions.split(","):
        prompt, _, mode = ("fewshot_schema" if c == "constrained" else c).partition("_")
        schema = {"": None, "schema": SCHEMA, "loose": LOOSE}[mode]
        sys_text = system if prompt == "minimal" else system + SPEC
        ex = shots if prompt == "fewshot" else []
        msgs = [[{"role": "system", "content": sys_text}, *ex, {"role": "user", "content": r["text"]}] for r in rows]
        pick = dict(zip(["temperature", "top_p", "top_k", "presence_penalty"], map(float, a.sampling.split(",")))) if a.sampling else {"temperature": 0}
        if "top_k" in pick:
            pick["top_k"] = int(pick["top_k"])
        sp = SamplingParams(**pick, max_tokens=a.think_tokens if c == "thinking" else 300,
                            structured_outputs=StructuredOutputsParams(json=schema) if schema else None)
        t = time.time()
        res = llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": c == "thinking"}, use_tqdm=False)
        m, details = score(rows, [(x.outputs[0].text, x.outputs[0].finish_reason) for x in res], a.fill_null)
        m["mean_output_tokens"] = round(sum(len(x.outputs[0].token_ids) for x in res) / len(res), 1)
        m = {"model": a.model, "condition": c, "n": len(rows), "seconds": round(time.time() - t, 1), **m}
        name = f"{a.model.split('/')[-1]}_{c}" + (f"_shard{i}of{k}" if k > 1 else "")
        (a.out / f"{name}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        (a.out / f"{name}.details.jsonl").write_text(
            "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details), encoding="utf-8")
        print("RESULT", json.dumps(m, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
