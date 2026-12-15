#!/usr/bin/env python3
"""Sequential Korean and English chat completion benchmark."""
import argparse
import copy
import json
import statistics
import time
import urllib.request
from pathlib import Path

DEFAULT_URL = 'http://127.0.0.1:8917/v1/chat/completions'
ORIGINAL_REQUEST = {'model': 'qwen4-35b-a3b-macaq-r-exl3', 'messages': [{'role': 'user', 'content': '세 가지 항목으로 답하되 각 항목은 한 문장으로, 존댓말을 사용하세요. 주제: 비 오는 날 자전거 안전.'}], 'temperature': 0.0, 'top_p': 1.0, 'top_k': 64, 'seed': 1, 'enable_thinking': False, 'preserve_thinking': False, 'max_tokens': 96, 'stream': False}
METRICS = ('predicted_per_second', 'avg_accepted', 'm1_steps', 'spec_steps')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default=DEFAULT_URL)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--extra', action='store_true', help='use the held-out Korean prompts')
    args = parser.parse_args()
    original = copy.deepcopy(ORIGINAL_REQUEST)
    prompts = {
        'korean_instruction': None,
        'korean_explain': '초등학생도 이해할 수 있도록 무지개가 생기는 원리를 세 문단으로 설명해 주세요.',
        'korean_creative': '비 오는 밤에 문을 연 작은 서점을 배경으로 따뜻한 짧은 이야기를 써 주세요.',
        'korean_summary': '다음 내용을 핵심 세 가지로 요약해 주세요: 도서관은 평일에는 오전 9시부터 오후 8시까지, 주말에는 오전 10시부터 오후 5시까지 운영합니다. 매주 월요일은 휴관하며, 책은 한 사람당 다섯 권까지 2주 동안 빌릴 수 있습니다. 연체하면 연체한 날만큼 대출이 제한됩니다.',
        'english_control': 'Explain in three short paragraphs how rainbows form, in terms a child can understand.',
    }
    if args.extra:
        prompts = {
            'korean_advice_sleep': '잠들기 전 스마트폰을 오래 보는 습관을 줄이고 싶은데, 일상에서 실천할 수 있는 방법을 알려 주세요.',
            'korean_advice_meal': '혼자 사는 사람이 바쁜 평일에도 채소를 챙겨 먹을 수 있는 간단한 방법을 제안해 주세요.',
            'korean_dialogue': '친구 두 명이 오랜만에 만나 주말 계획을 이야기하는 자연스러운 대화를 써 주세요.',
            'korean_tech': '컴퓨터의 캐시가 무엇이고 왜 속도에 도움이 되는지 비유를 들어 설명해 주세요.',
            'korean_email': '회의 일정이 겹쳐 내일 예정된 면담을 다음 주로 변경해 달라고 정중하게 요청하는 이메일을 작성해 주세요.',
            'korean_extraction': '다음 기록에서 관측소 코드, 수온, 날짜만 순서대로 한 줄에 그대로 추출하세요. 기록: 관측소 코드 H-428, 수온 17.3도, 날짜 2025-06-14, 담당자 김서윤.',
        }
    data = {'url': args.url, 'extra': args.extra, 'cases': {}}
    output = args.output
    # Reserve the output without overwriting a prior benchmark.
    with output.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)

    def save():
        output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    for name, prompt in prompts.items():
        request = copy.deepcopy(original)
        if prompt is not None:
            request['messages'] = [{'role': 'user', 'content': prompt}]
        case = data['cases'][name] = {'request': request, 'runs': []}
        for i in range(4):
            run = {'phase': 'warmup' if i == 0 else 'measured', 'round': i}
            case['runs'].append(run)
            start = time.perf_counter()
            try:
                body = json.dumps(request, ensure_ascii=False).encode('utf-8')
                req = urllib.request.Request(args.url, data=body, headers={'Content-Type': 'application/json'}, method='POST')
                with urllib.request.urlopen(req, timeout=600) as response:
                    run['response'] = json.load(response)
            except Exception as exc:
                run['error'] = repr(exc)
                raise
            finally:
                run['wall_seconds'] = time.perf_counter() - start
                save()
        case['median'] = {key: statistics.median(run['response']['timings'][key] for run in case['runs'][1:]) for key in METRICS}
        save()
        print(name + ': ' + ', '.join(f'{key}={case["median"][key]:.3f}' for key in METRICS), flush=True)
    speeds = [run['response']['timings']['predicted_per_second'] for name, case in data['cases'].items() if name.startswith('korean_') for run in case['runs'][1:]]
    data['overall_korean_median_predicted_per_second'] = statistics.median(speeds)
    save()
    print(f'overall Korean median predicted_per_second={data["overall_korean_median_predicted_per_second"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
