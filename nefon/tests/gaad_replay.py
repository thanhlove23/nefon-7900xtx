"""오프라인 전용 GaaD 요청 생성기와 결과 검사기. 서버에 연결하지 않는다.

기본 출력은 JSONL이다. 각 행의 request만 path에 전송하고 순서를 보존한다.
--check 입력은 행마다 id, response(일반 JSON 또는 SSE data JSON 배열,
[DONE] 제외), trace(해당 요청의 [gaad] 로그 문자열)를 담은 JSONL이다.
--control은 기능을 끈 대조군으로 폭과 거절 관측을 요구하지 않는다.
"""
import argparse
import json
import re
import sys

# Qwen4의 숫자 한 자리 단위 분리 규칙을 이용한다. 실제 길이는 usage로 재확인한다.
SYSTEM = "아래 숫자는 무시하고 마지막 사용자 요청만 수행하세요.\n" + "0123456789" * 1700
KEY = "number_01234567890123456789"
VALUE = '서울 "한강"\\공원'
MODEL = "qwen4-35b-a3b-macaq-r-exl3"
TOOLS = [
    {"name": "record", "description": "주어진 문구와 정수만 기록한다.",
     "parameters": {"type": "object", "required": ["text", KEY],
                    "properties": {"text": {"type": "string"}, KEY: {"type": "integer"},
                                   "optional": {"type": "string"}}}},
    {"name": "confirm", "description": "완료 확인",
     "parameters": {"type": "object", "properties": {}}},
]
EVENT = re.compile(r"\[gaad\] (xml|think) pos=(\d+) K=(\d+) verified=(\d+) accepted=(\d+) emitted=(\d+) advanced=(\d+)")


def cases(opt):
    anth = opt.api == "anthropic"
    path = "/v1/messages" if anth else "/v1/chat/completions"
    for temp in (0, 0.6):
        for kind in ("reference", "named", "after_named", "multi", "after_multi", "cut", "after_cut"):
            probe = kind == "reference" or kind.startswith("after_")
            think = kind == "named"
            sample = 0 if probe else temp
            body = dict(model=MODEL, stream=opt.stream, seed=4947, temperature=sample,
                        top_p=0.95, top_k=40, max_tokens=16 if probe else (2 if kind == "cut" else 512))
            if probe:
                prompt = "다른 말 없이 다음 두 글자만 그대로 출력하세요.\n정상"
                expected = []
            else:
                prompt = (f"record를 한 번 호출하세요. 첫째 인자 text는 다음 줄을 그대로 복사하세요.\n"
                          f"{VALUE}\n둘째 인자 {KEY}에는 정수 3을 넣으세요. optional은 생략하세요.")
                expected = [["record", {"text": VALUE, KEY: 3}]]
                multi = kind == "multi"
                if multi:
                    prompt += " 그 뒤 confirm도 인자 없이 한 번 호출하세요. 두 도구를 같은 응답에 순서대로 호출하세요."
                    expected.append(["confirm", {}])
                if kind == "cut":
                    expected = []
                if anth:
                    body["tools"] = [dict(name=t["name"], description=t["description"],
                                          input_schema=t["parameters"]) for t in TOOLS]
                    body["tool_choice"] = {"type": "any"} if multi else {"type": "tool", "name": "record"}
                else:
                    body["tools"] = [{"type": "function", "function": t} for t in TOOLS]
                    body["tool_choice"] = "required" if multi else {"type": "function", "function": {"name": "record"}}
            body["messages"] = [{"role": "user", "content": prompt}]
            if anth:
                body["system"] = SYSTEM
                body["thinking"] = {"type": "enabled", "budget_tokens": 64} if think else {"type": "disabled"}
            else:
                body["messages"].insert(0, {"role": "system", "content": SYSTEM})
                body["enable_thinking"] = think
                if think:
                    body["thinking_budget"] = 64
            yield {"id": f"{opt.api}-{int(opt.stream)}-M{opt.m}-T{temp}-{kind}",
                   "path": path, "request": body, "kind": kind, "temperature_group": temp,
                   "expected_calls": expected, "expected_probe": "정상" if probe else None,
                   "target_m": opt.m, "requires_w1_60": opt.m > 6}


def unpack(reply, api, stream):
    if stream != isinstance(reply, list):
        raise ValueError("응답 형식이 stream 설정과 다름")
    frames = reply if stream else [reply]
    text, calls, reason = "", [], None
    if api == "openai":
        length = frames[-1]["usage"]["prompt_tokens"]
        for frame in frames:
            c = frame["choices"][0]
            part = c["delta" if stream else "message"]
            text += part.get("content") or ""
            reason = c.get("finish_reason") or reason
            for call in part.get("tool_calls") or []:
                fn = call["function"]
                calls.append([fn["name"], json.loads(fn["arguments"])])
    else:
        msg = frames[0]["message"] if stream else reply
        usage = msg["usage"]
        length = usage["input_tokens"] + usage.get("cache_read_input_tokens", 0)
        reason = msg["stop_reason"]
        blocks = msg["content"].copy()
        for event in frames if stream else ():
            if event["type"] == "content_block_start":
                blocks.append(event["content_block"].copy())
            if event["type"] == "content_block_delta":
                block, d = blocks[event["index"]], event["delta"]
                block["text"] = block.get("text", "") + d.get("text", "")
                block["args"] = block.get("args", "") + d.get("partial_json", "")
            if event["type"] == "message_delta":
                reason = event["delta"]["stop_reason"]
        for block in blocks:
            if block["type"] == "text":
                text += block["text"]
            if block["type"] == "tool_use":
                args = json.loads(block["args"]) if block.get("args") else block["input"]
                calls.append([block["name"], args])
    return text.strip(), calls, reason, length


def check(opt, rows):
    widths, partial, thinking = set(), set(), set()
    for case in cases(opt):
        row = json.loads(next(rows, "null"))
        name, group = case["id"], case["temperature_group"]
        if not row or row["id"] != name:
            raise ValueError(f"{name} 입력 순서 또는 개수 불일치")
        text, calls, reason, length = unpack(row["response"], opt.api, opt.stream)
        if length <= 16384 or calls != case["expected_calls"]:
            raise ValueError(f"{name} 입력 길이 또는 호출 순서와 인자 불일치")
        trace = EVENT.findall(row.get("trace", ""))
        if opt.control and trace:
            raise ValueError(f"{name} 대조군에 GaaD 실행 기록이 있음")
        if case["expected_probe"]:
            if text != case["expected_probe"] or trace or reason not in ("stop", "end_turn"):
                raise ValueError(f"{name} 독립 후속 요청 불일치")
        elif case["kind"] == "cut":
            if reason not in ("length", "max_tokens"):
                raise ValueError(f"{name} 잘린 XML의 종료 사유 불일치")
        elif reason not in ("tool_calls", "tool_use") or "<tool_call>" in text:
            raise ValueError(f"{name} 호출 종료 또는 본문 불일치")
        for kind, *fields in trace:
            pos, k, verified, a, n, advanced = map(int, fields)
            if not (pos > 16384 and 0 <= a <= verified <= k and a + 1 == n == advanced and 0 < k < opt.m):
                raise ValueError(f"{name} 검증 폭 또는 수락 개수 불일치")
            if kind == "think" and case["kind"] == "named":
                thinking.add(group)
            if kind == "xml" and k + 1 == opt.m:
                widths.add(group)
            if kind == "xml" and verified < k:
                partial.add(group)
    if next(rows, None) is not None:
        raise ValueError("여분 입력")
    if not opt.control and (widths & partial & thinking) != {0, 0.6}:
        raise ValueError(f"검증 범위 부족 M={opt.m} 도달={widths} 부분수락/거절={partial} 추론={thinking}")
    print(f"PASS {opt.api} stream={opt.stream} M={opt.m} control={opt.control}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--m", type=int, choices=(6, 8, 9, 16), default=6)
    p.add_argument("--api", choices=("openai", "anthropic"), default="openai")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--control", action="store_true")
    args = p.parse_args()
    if args.check:
        check(args, iter(sys.stdin))
    else:
        for case in cases(args):
            print(json.dumps(case, ensure_ascii=False))
