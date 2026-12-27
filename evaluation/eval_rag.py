"""규정 질문을 프롬프트, RAG, 파인튜닝으로 풀어 비교한다 (06-4).

  --context none  정보를 주지 않는다      all  규정 문서 40건을 모두 넣는다      rag  질문과 비슷한 문서를 찾아 넣는다
사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_rag.py --context rag --version 2 --out results/rag/base-rag-v2
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from eval_policy import ROOT, SYSTEM, grade


class BM25:
    """두 글자씩 잘라 겹치는 정도로 문서를 찾는다. 한국어 조사가 붙어도 단어를 찾을 수 있다."""

    def __init__(self, texts, k=1.5, b=0.75):
        self.docs, self.k, self.b = [Counter(self.cut(t)) for t in texts], k, b
        self.avg = sum(sum(d.values()) for d in self.docs) / len(self.docs)
        n = Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (len(texts) - c + 0.5) / (c + 0.5)) for w, c in n.items()}

    @staticmethod
    def cut(t):
        t = "".join(t.split())
        return [t[i:i + 2] for i in range(len(t) - 1)]

    def top(self, q, n):
        words = set(self.cut(q))
        s = [sum(self.idf[w] * d[w] * (self.k + 1) / (d[w] + self.k * (1 - self.b + self.b * sum(d.values()) / self.avg)) for w in words if w in d) for d in self.docs]
        return sorted(range(len(s)), key=lambda i: -s[i])[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--context", choices=["none", "all", "rag"], default="none")
    ap.add_argument("--version", type=int, choices=[1, 2], default=1, help="2는 정책이 바뀐 뒤의 문서와 시험")
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--shots", action="store_true", help="질문 종류별 답하는 예시를 넣는다")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    P = ROOT / "datasets/policy"
    rows = [json.loads(l) for l in open(P / ("eval-v2.jsonl" if a.version == 2 else "eval.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if r["kind"] in ("new", "apply", "compare", "unknown")]
    corpus = [json.loads(l) for l in open(P / f"corpus-v{a.version}.jsonl", encoding="utf-8")]
    bm = BM25([d["text"] for d in corpus])
    shots = []
    if a.shots:
        for q, y in (("돋보기 반품 기한은 며칠인가요?", "돋보기는 규정에 없는 품목이라 모릅니다."), ("탁구채 상품을 받은 지 9일이 지났습니다. 지금 반품을 신청할 수 있나요? 예 또는 아니요로만 답하세요.", "예"),
                     ("탁구채, 볼링공 중에서 무상 보증 기간이 더 긴 품목은 무엇인가요? 품목 이름만 답하세요.", "볼링공"), ("탁구채 전담 창구는 몇 번인가요?", "탁구채의 전담 창구 번호는 512번입니다.")):
            shots += [{"role": "user", "content": q}, {"role": "assistant", "content": y}]
    msgs, found = [], []
    for r in rows:
        system, picked = SYSTEM, []
        if a.context != "none":
            picked = list(range(len(corpus))) if a.context == "all" else bm.top(r["question"], a.topk)
            system += "\n\n[규정]\n" + "\n".join(corpus[i]["text"] for i in picked)
        found.append({corpus[i]["item"] for i in picked})
        msgs.append([{"role": "system", "content": system}, *shots, {"role": "user", "content": r["question"]}])
    llm = LLM(a.model, max_model_len=8192, gpu_memory_utilization=0.85, seed=0, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
    outs = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=100), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    hit, details = defaultdict(list), []
    for r, o, f in zip(rows, outs, found):
        text = o.outputs[0].text
        ok = grade(r, text)
        keys = [r["kind"], "all"]
        if "changed" in r and r["kind"] != "unknown":
            keys.append(f"{r['kind']}:{'changed' if r['changed'] else 'same'}")
        if r["kind"] != "unknown" and a.context == "rag":
            hit["retrieved"].append(set(r.get("pair", [r["item"]])) <= f)
        if r.get("changed") and r["kind"] == "new":
            hit["new:answers_old"].append(grade({**r, "want": r["old"]}, text))
        for k in keys:
            hit[k].append(ok)
        details.append({**r, "output": text, "ok": ok})
    m = {"model": a.model, "context": a.context, "version": a.version, "shots": a.shots, "prompt_tokens": round(sum(len(o.prompt_token_ids) for o in outs) / len(outs)),
         "score": {k: round(100 * sum(v) / len(v), 1) for k, v in sorted(hit.items())}, "n": {k: len(v) for k, v in sorted(hit.items())}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "score.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    (a.out / "details.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details), encoding="utf-8")
    print("RESULT", json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
