"""온톨로지의 형식 검증, 의미 검증, 채점 (09-3)."""
import json
import re

RELATIONS = {"OWNS": "가지고 있다", "HANDLES": "맡아서 처리한다", "REQUESTS": "신청하거나 예약한다", "PART_OF": "속해 있다"}
OPS = {"<=": "이하", ">=": "이상", "<": "미만", ">": "초과"}
SYSTEM = "업무 설명을 읽고 온톨로지를 지정된 JSON으로만 답하세요."
SPEC = f"""

[형식]
{{"objects":[{{"name":"객체 이름","properties":["속성 이름"]}}],"relations":[{{"from":"객체 이름","type":"관계 종류","to":"객체 이름"}}],"actions":[{{"name":"행동 이름","object":"객체 이름"}}],"constraints":[{{"object":"객체 이름","property":"속성 이름","op":"비교","value":숫자}}]}}
[규칙]
- 이름은 업무 설명에 나온 표현을 그대로 쓰고, 설명에 없는 것은 넣지 마세요. 해당하는 것이 없으면 빈 목록을 쓰세요.
- 관계 종류: {", ".join(f"{k}(from이 to를 {v})" if k != "PART_OF" else f"{k}(from이 to에 {v})" for k, v in RELATIONS.items())}
- 행동의 object는 그 행동으로 바뀌는 객체입니다.
- 제약은 숫자로 정한 기준만 씁니다. op는 {", ".join(f"{k}({v})" for k, v in OPS.items())} 중 하나이고, 그 속성은 객체의 properties에도 있어야 합니다."""


def string():
    return {"type": "string", "maxLength": 30}


def record(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def many(item, n):
    return {"type": "array", "items": item, "maxItems": n}


SCHEMA = record(objects=many(record(name=string(), properties=many(string(), 8)), 8), relations=many(record(**{"from": string(), "type": {"enum": list(RELATIONS)}, "to": string()}), 10),
                actions=many(record(name=string(), object=string()), 8), constraints=many(record(object=string(), property=string(), op={"enum": list(OPS)}, value={"type": "number"}), 8))


def parse(text):
    """형식 검증. 온톨로지로 읽을 수 없으면 None을 돌려준다."""
    from jsonschema import Draft202012Validator
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if Draft202012Validator(SCHEMA).is_valid(data) else None


def problems(onto, text):
    """의미 검증. 정답을 몰라도 찾을 수 있는 문제를 모두 돌려준다."""
    props, bad = {o["name"]: o["properties"] for o in onto["objects"]}, []
    squeezed = re.sub(r"\s", "", text)
    if len(props) < len(onto["objects"]):
        bad.append("같은 객체가 두 번 나옴")
    for r in onto["relations"]:
        bad += [f"관계가 없는 객체를 가리킴: {r[k]}" for k in ("from", "to") if r[k] not in props]
    bad += [f"행동이 없는 객체를 가리킴: {a['object']}" for a in onto["actions"] if a["object"] not in props]
    for c in onto["constraints"]:
        if c["property"] not in props.get(c["object"], []):
            bad.append(f"제약이 없는 속성을 가리킴: {c['object']}.{c['property']}")
        if str(int(c["value"])) not in re.sub(r"[,\s]", "", text):
            bad.append(f"설명에 없는 숫자: {c['value']}")
    names = [*props, *(p for ps in props.values() for p in ps), *(a["name"] for a in onto["actions"])]
    return bad + [f"설명에 없는 이름: {n}" for n in names if re.sub(r"\s", "", n) not in squeezed]


def facts(onto):
    """온톨로지를 비교할 수 있는 낱낱의 사실로 나눈다."""
    def n(x):
        return re.sub(r"\s", "", x)
    return ({("object", n(o["name"])) for o in onto["objects"]} | {("property", n(o["name"]), n(p)) for o in onto["objects"] for p in o["properties"]}
            | {("relation", n(r["from"]), r["type"], n(r["to"])) for r in onto["relations"]} | {("action", n(a["name"]), n(a["object"])) for a in onto["actions"]}
            | {("constraint", n(c["object"]), n(c["property"]), c["op"], float(c["value"])) for c in onto["constraints"]})
