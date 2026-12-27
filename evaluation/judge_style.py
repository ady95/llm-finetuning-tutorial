"""말투를 바꾼 글이 안내문의 뜻을 지켰는지 다른 모델에게 묻는다 (04-2). 코드로 셀 수 없는 오류를 찾는 용도다.

사용 예: OPENAI_API_KEY=... OPENAI_CHECK_MODEL=... python evaluation/judge_style.py results/style/n300/test_plain.details.jsonl
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPT = """안내문과, 그것을 다른 말투로 바꾼 글입니다. 바꾼 글만 읽은 고객이 조건, 대상, 기간, 금액, 할 일을 안내문과 다르게 이해하게 되는지 판단하세요.
말투가 다르거나, 인사말이 붙거나, 뜻에 영향이 없는 말을 줄인 것은 괜찮습니다.
JSON만 출력하세요: {"same":true,"reason":"다르면 무엇이 달라졌는지 한 문장"}

"""


def main():
    from openai import OpenAI

    client, model = OpenAI(timeout=90, max_retries=3), os.environ["OPENAI_CHECK_MODEL"]

    def judge(d):
        t = client.chat.completions.create(model=model, messages=[
            {"role": "user", "content": f"{PROMPT}안내문: {d['source']}\n바꾼 글: {d['output']}"}]).choices[0].message.content
        return d | {"meaning": json.loads(t[t.index("{"):t.rindex("}") + 1])}

    for path in map(Path, sys.argv[1:]):
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        with ThreadPoolExecutor(24) as ex:
            rows = list(ex.map(judge, rows))
        path.with_name(path.name.replace(".details", ".judged")).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        same = [r["meaning"]["same"] for r in rows]
        print(path.parent.name, path.name, f"뜻 유지 {sum(same)}/{len(rows)}, 규칙과 뜻 모두 {sum(s and not r['broken'] for s, r in zip(same, rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
