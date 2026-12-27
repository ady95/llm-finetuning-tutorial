"""업무 데이터에 섞을 일반 대화를 만든다 (06-5). 학습하기 전의 모델이 스스로 묻고 답하게 하므로, 원래 말투를 되새기는 역할을 한다.

출력 (datasets/policy/train)
  replay.jsonl         일반 대화
  sft-w20-replay.jsonl 규정 질문 4,000건 + 일반 대화 두 번씩
  cpt-d10-replay.jsonl 규정 문서 400건 + 일반 대화
사용 예: CUDA_VISIBLE_DEVICES=0 python scripts/build_general_replay.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from eval_general import CHAT, LEAK  # noqa: E402

MODEL, OUT = "Qwen/Qwen3.5-4B", ROOT / "datasets/policy/train"
TOPICS = ["천문", "날씨", "요리", "제빵", "역사", "세계 지리", "한국 문학", "음악", "미술", "영화", "축구", "등산", "수영", "건강 검진", "영양", "수면", "심리", "육아", "학교 공부", "수학", "물리", "화학", "생물", "컴퓨터",
          "프로그래밍", "스프레드시트", "글쓰기", "번역", "맞춤법", "발표", "회의", "취업", "저축", "경제 상식", "법률 상식", "자동차", "대중교통", "국내 여행", "해외여행", "반려동물", "원예", "청소", "인테리어", "환경", "명절", "예절", "사진", "독서", "보드 게임", "우주 탐사"]


def main():
    from vllm import LLM, SamplingParams
    llm = LLM(MODEL, max_model_len=4096, gpu_memory_utilization=0.85, seed=0, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
    kw = {"chat_template_kwargs": {"enable_thinking": False}, "use_tqdm": False}
    ask = [[{"role": "user", "content": f"'{t}'에 관해 일반인이 AI에게 물어볼 만한 한국어 질문이나 부탁을 12개 쓰세요. 서로 다른 종류로, 한 줄에 하나씩, 번호 없이 문장만 쓰세요."}] for t in TOPICS]
    qs, test = [], {re.sub(r"\W", "", q) for q in CHAT}
    for o in llm.chat(ask, SamplingParams(temperature=0.7, max_tokens=800, seed=0), **kw):
        lines = [re.sub(r"^[\s\d.\-*)\"']+|[\"']+$", "", x).strip() for x in o.outputs[0].text.split("\n")]
        qs += [x for x in lines if 8 <= len(x) <= 80 and re.sub(r"\W", "", x) not in test and not LEAK.search(x)][:10]
    qs = list(dict.fromkeys(qs))
    rows = []
    for q, o in zip(qs, llm.chat([[{"role": "user", "content": q}] for q in qs], SamplingParams(temperature=0, max_tokens=700), **kw)):
        c = o.outputs[0]
        if c.finish_reason == "stop" and not LEAK.search(c.text):  # 끝까지 쓴 답만 쓴다
            rows.append({"id": f"replay-{len(rows)}", "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": c.text.strip()}]})
    tok = llm.get_tokenizer()
    docs = [json.loads(l) for l in open(OUT / "cpt-d10.jsonl", encoding="utf-8")]
    chat = [{"id": r["id"], "text": tok.apply_chat_template(r["messages"][:1], tokenize=False, add_generation_prompt=True, enable_thinking=False) + r["messages"][1]["content"] + "<|im_end|>"} for r in rows]
    sft = [json.loads(l) for l in open(OUT / "sft-w20.jsonl", encoding="utf-8")]
    for name, data in (("replay", rows), ("sft-w20-replay", sft + rows * 2), ("cpt-d10-replay", docs + chat)):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data), encoding="utf-8")
        print("RESULT", name, len(data))


if __name__ == "__main__":
    main()
