"""파인튜닝한 모델이 원래 능력을 얼마나 지켰는지 잰다 (06-5).

  kmmlu  한국어 객관식 시험 KMMLU에서 과목마다 앞의 40문제 (데이터는 저장소에 넣지 않고 Hugging Face에서 받는다)
  chat   업무와 상관없는 질문 30개. 배운 업무 문장이 튀어나오거나 답이 지나치게 짧은지 본다
사용 예: CUDA_VISIBLE_DEVICES=0 python evaluation/eval_general.py --model outputs/policy/sft-w20/merged --out results/general/sft-w20
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

SUBJECTS = ["Korean-History", "Law", "Economics", "Biology", "Chemistry", "Computer-Science", "Education", "Health", "Marketing", "Psychology", "Patent", "Food-Processing"]
CHAT = ["무지개는 왜 생기나요?", "된장찌개 끓이는 법을 알려 주세요.", "주말에 읽을 만한 책의 종류를 추천해 주세요.", "이 문장을 영어로 옮겨 주세요. 내일은 비가 올 것 같습니다.", "파이썬에서 리스트를 뒤집는 방법은?", "운동을 꾸준히 하려면 어떻게 해야 할까요?",
        "사과와 배의 차이를 설명해 주세요.", "친구 생일에 보낼 짧은 축하 문장을 써 주세요.", "지구에서 달까지의 거리는 얼마나 되나요?", "면접에서 긴장하지 않는 방법은?", "커피를 많이 마시면 어떤 영향이 있나요?", "세종대왕은 어떤 업적을 남겼나요?",
        "고양이가 가르랑거리는 이유는?", "겨울철 난방비를 아끼는 방법을 알려 주세요.", "좋은 발표를 하려면 무엇이 중요한가요?", "바다가 파랗게 보이는 까닭은?", "초보자가 기를 만한 식물을 추천해 주세요.", "이메일 제목을 잘 쓰는 방법은?", "인공지능과 머신러닝은 무엇이 다른가요?", "잠이 오지 않을 때 어떻게 하면 좋을까요?",
        "제주도 여행 일정을 간단히 짜 주세요.", "봄에 대한 짧은 시를 써 주세요.", "물가가 오르면 금리는 왜 오르나요?", "비타민 C가 많은 음식은?", "회의 시간을 줄이는 방법을 알려 주세요.", "자전거 타이어에 바람을 넣는 방법은?", "소크라테스는 어떤 사람인가요?", "외국어를 빨리 배우는 방법이 있나요?", "번개가 친 뒤에 천둥이 늦게 들리는 이유는?", "아이에게 용돈을 언제부터 주면 좋을까요?"]
LEAK = re.compile(r"반품|보증 기간|전담 창구|검수|required_action|ORD-|규정에 없는")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--per-subject", type=int, default=40)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    items = [{**r, "subject": s} for s in SUBJECTS for r in list(load_dataset("HAERAE-HUB/KMMLU", s, split="test"))[: a.per_subject]]
    llm = LLM(a.model, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
    kw = {"chat_template_kwargs": {"enable_thinking": False}, "use_tqdm": False}
    ask = [[{"role": "user", "content": f"다음 문제의 정답 기호만 답하세요.\n\n{r['question']}\nA. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}\n\n정답:"}] for r in items]
    outs = llm.chat(ask, SamplingParams(temperature=0, max_tokens=16), **kw)
    by, broken = defaultdict(list), 0
    for r, o in zip(items, outs):
        # "A입니다"처럼 조사가 바로 붙은 답도 읽는다 (한글은 \b로 나뉘지 않는다)
        m = re.search(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", o.outputs[0].text)
        broken += m is None
        by[r["subject"]].append(bool(m) and m[1] == "ABCD"[int(r["answer"]) - 1])
    chat = llm.chat([[{"role": "user", "content": q}] for q in CHAT], SamplingParams(temperature=0, max_tokens=400), **kw)
    texts = [o.outputs[0].text for o in chat]
    m = {"model": a.model, "kmmlu": round(100 * sum(map(sum, by.values())) / len(items), 1), "kmmlu_n": len(items), "kmmlu_no_letter": broken,
         "kmmlu_by_subject": {k: round(100 * sum(v) / len(v), 1) for k, v in by.items()},
         "chat_leak": sum(bool(LEAK.search(t)) for t in texts), "chat_mean_chars": round(sum(map(len, texts)) / len(texts)), "chat_short": sum(len(t) < 40 for t in texts)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "score.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    (a.out / "chat.json").write_text(json.dumps([{"q": q, "a": t} for q, t in zip(CHAT, texts)], ensure_ascii=False, indent=1), encoding="utf-8")
    (a.out / "kmmlu.json").write_text(json.dumps([{"subject": r["subject"], "answer": "ABCD"[int(r["answer"]) - 1], "output": o.outputs[0].text} for r, o in zip(items, outs)], ensure_ascii=False, indent=0), encoding="utf-8")
    print("RESULT", json.dumps(m, ensure_ascii=False))


if __name__ == "__main__":
    main()
