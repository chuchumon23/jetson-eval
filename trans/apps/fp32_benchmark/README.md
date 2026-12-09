# FP32 GPU 성능 검증

Jetson AGX Orin 64GB의 CUDA Core FP32 이론 사양 5.32 TFLOPS와 실제 달성 처리량을
한 화면에서 비교한다. 119/125 모델 평가와 독립적인 합성 연산 벤치마크다.
모델, 데이터셋, GT, ImageSets 및 체크포인트를 읽거나 수정하지 않는다.

```bash
cd /mnt/ssd/jetson_eval
trans/bin/06_fp32_gpu_benchmark.sh
```

기본 실행은 **실제 계산 중의 TFLOPS와 그래프를 0.1초마다 실시간 표시**한다.
컴파일 후 준비 실행 12회를 수행하고 FP32 FMA를 30초 동안 연속 실행한다. 컴파일,
초기화와 준비 실행은 30초에 포함하지 않는다. 화면 갱신 주기와 독립적으로
**고정 길이 커널을 5회씩 묶어서 실행하고 측정**한다.
묶음 앞뒤에 CUDA event를 기록하고 완료 즉시 5회 총 연산량/묶음 전체의 GPU 시간으로
TFLOPS를 계산한다.
화면은 이 계산 주기와 독립적으로 0.1초마다 최신 값과 누적 그래프를 표시한다.
측정 간격은 각 묶음의 실제 실행 시간이다. 0.1초 간격인 것은
화면 갱신 목표 주기다. OS 및 GUI 스케줄링에 따른 지연이 생길 수 있다.

30초 측정과 수치 검증이 끝나면 **추가 자동 재생 없이 전체 보고서로 바로 전환**한다.
측정 중에는 중지 버튼, 보고서에서는 결과 폴더와 HTML 열기를 제공한다. 저장 결과를
다시 재생하고 싶을 때만 보고서의 `결과 재생`을 사용한다. 관리자 권한이나 Nsight
Compute 카운터 권한은 필요 없고 전력/클럭 설정은 변경하지 않는다.

```bash
# 화면 없이 실제 측정하고 PNG / HTML / JSON 저장
trans/bin/06_fp32_gpu_benchmark.sh --headless

# 기본 실행과 같은 실시간 측정 모드
trans/bin/06_fp32_gpu_benchmark.sh --live

# 필요 시 측정 시간을 변경 (기본 30초)
trans/bin/06_fp32_gpu_benchmark.sh --seconds 60

# 저장 보고서 보기: GPU 재측정 없이 전체 보고서 표시
trans/bin/06_fp32_gpu_benchmark.sh --view results/fp32_benchmark/run_.../result.json
```

결과는 `$JETSON_RESULT_ROOT/fp32_benchmark/run_날짜_시간_*/`에 저장한다. 기본 결과
루트는 `/mnt/ssd/jetson_eval/results`다.

| 파일 | 내용 |
|---|---|
| `report.png` | 공유할 수 있는 결과 그래프 |
| `report.html` | 이미지 내장형 독립 보고서, 로컬 브라우저에서 열기 |
| `result.json` | 실측 최고/중앙값/전체 평균, 수치 검증, 장치/환경/설정 |
| `samples.jsonl` | 구간별 GPU 시간, 연산량, TFLOPS, 클럭/온도 |
| `benchmark.cu`, `benchmark`, `benchmark.sass` | 실행 소스, 실행 파일, 실제 기계어 |
| `build.log`, `nvcc_version.txt`, `stderr.log` | 빌드 및 실행 근거 |

## 측정과 판정

- FMA는 스레드마다 독립 FP32 누산기 16개에 `fma.rn.f32`를 16회 펼친 루프를
  **4096회 고정 실행**한다. CUDA 기계어의 반복 구간은 256개의 FFMA로 구성되며,
  Tensor/FP16 연산이 없는지 검사한다. FMA는 곱셈+덧셈으로 2 FLOP다. 반복 구간
  외부의 초기화/저장 연산은 FLOP 분자에서 제외하지만 GPU 시간에는 포함된다.
- CUDA 컴파일러는 정수 상수 설정을 위해 반복 구간 밖에서 `HFMA2.MMA`와
  영(0) 피연산자를 사용할 수 있다. 이 명령은 계측된 FP32 계산이나 Tensor Core
  행렬 명령이 아니다. 정밀도 검사는 실제 반복 구간을 검사하며 이 상수 설정을
  유효 연산량으로 세지 않는다.
- 같은 GPU stream에서 CUDA 시작 event, 고정 길이 커널 5회, 종료 event 순으로
  기록하고 종료 event를 기다린다. 5회 총 연산량/묶음의 실측 GPU 시간으로
  TFLOPS 하나를 계산한다. 이를 30초 동안 반복하며 GPU 계측을 화면 갱신 경계에 맞추지 않는다.
  GUI는 100ms마다 최신 완료 구간을 표시하고 모든 실제 측정점을 그래프에 보존한다.
  각 묶음의 실제 측정값을 시간 순서대로 선으로 연결한다.
  임의 보간이나 이동 평균은 사용하지 않는다. 메모리 할당, CPU/GPU 전송, 수치 검증,
  워밍업 및 GUI 코드 실행 시간은 계측 구간에서 제외한다. 동시에 실행되는 화면
  처리 등 다른 GPU 작업의 간섭은 측정 성능에 영향을 줄 수 있다.
- FMA 결과 64개를 CPU FP32 FMA 기준과 대조한다. 오류/미완료/정밀도 검사 실패
  결과는 합격으로 판정하지 않는다. 행렬 연산 라이브러리에 의존하지 않는다.
- 전체 평균은 모든 구간의 총 FLOP / 총 GPU 시간이다. 30초 관찰 구간의 실제
  경과 시간과 합산 GPU 시간은 `measurement`에 별도로 저장한다. 원시 구간 기록과
  그래프의 경과 시간 0은 준비 실행이 끝난 측정 시작 시점이다.
- 30초 경계를 지난 진행 중 묶음까지 완료해 집계하므로 실제 종료는 한 묶음 정도
  늦을 수 있다. 실제 경과 시간과 마지막 기록 시각을 그대로 저장한다.
  `observation_wall_tflops`는 모든 완료 작업의 연산량을 실제 전체 경과 시간으로
  나눈 보조 수치다.
- 새 원시 구간은 `operations`에 커널 5회 총 연산량, `iterations_executed`에 실행 반복
  횟수, `gpu_ms`에 묶음 전체의 CUDA event 시간을 저장한다. `kernel_launches`와
  `repeats`는 5이며 실제 경계는 `window_start_s`/`window_end_s`로 확인한다.
  schema 4의 `measurement_strategy`는 `fixed_batch_cuda_events`다. 이전 1회 계측과 고정 묶음,
  가변 반복 및 비동기 큐 방식의 저장 결과도 읽을 수 있다.
- 기본 모드와 `--live`는 실시간 수치/그래프와 중지 버튼을 제공한다. 화면은 100ms
  타이머를 사용하고 그래프에서 새로 추가된 선 주변만 화면에 복사한다. 그래프와
  수치/진행률의 그리기는 Qt가 함께 처리하도록 예약해 즉시 재그리기 횟수를 줄인다.
  실시간 GUI와 데스크톱 합성은 같은
  GPU 자원을 공유할 수 있다. 화면 없이 측정할 때는 `--headless`를 사용한다.
- `status: complete`는 정상 실행과 수치 검증 완료를 뜻한다. **5.32 TFLOPS 도달은
  별도 판정**이다. `best_reaches_5_32`는 실측 최고 구간이 기준 이상인지,
  `aggregate_reaches_5_32`는 해당 방식 전체 평균이 기준 이상인지 나타낸다.
  기준 미달 수치를 반올림하거나 허용오차를 넣어 5.32 합격으로 바꾸지 않는다.

5.32 TFLOPS는 이상적인 FP32 FMA 처리 조건의 이론 사양이다. 실제 측정은 클럭,
명령 발행/루프/메모리 접근, 온도와 다른 GPU 작업의 영향을 받는다. 실제 5.32 이상이
관측되지 않으면 이 벤치마크가 증명한 것은 저장된 실측 처리량이며, 정확한 5.32의
실측 달성을 증명한 것은 아니다. `hardware_theoretical_tflops`는 확인된 코어 수와
허용 최대 클럭에서 계산한 이론치로, 실측값과 별도다.

근거: [NVIDIA Orin 기술 문서](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcf21/jetson-orin/nvidia-jetson-agx-orin-technical-brief.pdf).
