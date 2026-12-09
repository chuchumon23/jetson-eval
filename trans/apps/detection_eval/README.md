# App 3: CenterPoint 시험평가

119/125 Test split에서 선택 checkpoint를 로드해 전체 추론과 custom 3D AP_R40 mAP를
재산출한다. 평가 IoU는 119가 0.73, 125가 0.68이며 실제 적용 기준을 리포트에
표시한다. warm-up은 기본 50프레임이며 FPS에서
제외한다. 모델 forward(모델 내부
decode/NMS 포함), 파이프라인, 파일 I/O 포함 end-to-end FPS를 별도로 기록하고
tegrastats의 전력·온도·GPU 사용률을 함께 저장한다.

```bash
bin/03_centerpoint_evaluation.sh 119 --check
bin/03_centerpoint_evaluation.sh 119              # 실제 Test 추론 + GT/예측 GUI + 자동 리포트
bin/03_centerpoint_evaluation.sh 125 --precision fp32
bin/03_centerpoint_evaluation.sh 119 --evaluate   # GUI 없는 전체 평가 및 JSON 저장
```

`--evaluate`의 평가 출력은 기본적으로 `$JETSON_RESULT_ROOT/centerpoint/{119,125}`에
저장한다. 기본 GUI 실행은 저장된 `predictions.json`을 읽지 않고 선택 체크포인트로
Test split의 모든 프레임을 순서대로 실제 추론한다. GUI의 점수 threshold는 표시만
바꾸며, 전체 score prediction으로 마지막에 계산하는 mAP에는 영향을 주지 않는다.

GUI는 Dataset 119를 `정지 시 객체검출 정확도 평가`, Dataset 125를
`이동 시 객체검출 정확도 평가`로 표시한다. 프레임 간 의도적 대기 없이 연속 추론하며
재생/일시정지를 지원한다. 정지 상태의 버튼은 `재생 (x1)`이며 FPS를 고정하지 않는다.
순서와 평가 대상을 보장하기 위해 프레임 건너뛰기와
탐색은 허용하지 않는다. 각 프레임을 방금 실제 추론한 GUI 포함 end-to-end FPS(데이터
로드, 전처리, 모델 예측/후처리, 포인트/박스 생성, RViz 발행과 GUI 갱신 포함)를
실시간 숫자로 표시한다. 일시정지한 시간은 FPS 집계에서 제외한다.
GT 박스와 예측 박스는 같은 MarkerArray로 동시에 발행하고 RViz에 함께 표시한다.
초기에는 RViz가 포인트와 박스 토픽을 모두 구독한 것을 확인한 뒤 첫 추론 프레임을
발행한다. 두 토픽은 Reliable/depth 1로 같은 프레임의 독립 누락을 방지한다. RViz는
고정 intensity 범위와 point selection 비활성화를 사용해 큰 포인트클라우드 렌더링이
박스보다 늦어지는 현상을 줄인다.
모든 Test 프레임 처리가 끝나면 RViz가 종료되고, 방금 생성한 전체 prediction으로 mAP를
계산한 뒤 `객체 검출 평가 리포트`로 자동 전환된다. Dataset/평가명/전체 Test 프레임과
완료 상태, 객체 검출 정확도 및 객체 검출 속도만 표시한다. 정확도는
`mAP@IoU ≥ 0.5: …% (평가 IoU …)`와 `3 Class (Car, Pedestrian, Sign)`로 표시하며,
괄호의 실제 평가 IoU는 119에서 0.73, 125에서 0.68이다. 속도는 전체 GUI 포함
end-to-end 평균 FPS를 간단히 표시한다. 목표 충족 여부, 클래스별 AP, 상세 시간/처리
범위, GPU 사양 및 전력 정보는 보고서 화면에서 제거했으며 원시 JSON 기록은 유지한다.

## Nsight Compute 실제 FLOP 계측

Jetson 드라이버의 performance counter가 관리자 전용이므로 프로파일러만 sudo로
실행한다. 시스템 설정은 변경하지 않는다.

```bash
sudo /mnt/ssd/jetson_eval/trans/bin/04_nsight_compute_profile.sh
```

119/125 각각 warm-up 50프레임 후 Test index 100의 한 프레임에서 모든 모델 CUDA
커널을 계측한다. 우선 `launch__grid_size`로 전체 커널 목록을 확보하고, FP32 SASS
카운터를 별도 프로세스에서 기본 128개 커널씩 수집한다. 커널별 메모리 저장/복원을
피하는 application replay를 사용하고, 실패한 묶음만 더 작게 나눠 두 번 재시도한다.
이전 실패 경계인 index 480을 포함한 묶음부터 검사한다. 각 실행은 기본 120초 제한이며,
각 묶음의 진행 상황이 콘솔에 출력된다. `centerpoint_model`
NVTX 구간은 모델 forward와 내부 decode/NMS만 포함한다. 파일 로드, 전처리와 GUI는
카운터 및 모델 시간 범위에서 제외된다. 커널 이름, block/grid 크기와 순서를 전체
목록과 대조하며, 누락이나 중복이 있으면 전체 결과를 만들지 않는다.
FP32 커널별 수집은 `--rename-kernels off --kernel-name-base mangled --print-kernel-base mangled`로
자동 이름 축약을 끄고 원본 CUDA 심볼을 사용한다. 이름 대조 실패는 묶음을 줄여도
해결되지 않으므로 재시도하지 않는다. 이전에 자동 축약한 이름으로 저장된 CSV는
새 원본 심볼과 정확히 일치하는 접두 구간만 재사용할 수 있다.

Tensor 카운터는 커널별 재시도 대신 `--replay-mode app-range`로 `centerpoint_model`
전체 구간에서 집계한다. NVTX 구간 1개를 대상으로 TF32 단일 카운터만 기본 60초
제한으로 한 번 수집한다. 119/125에서 실제 성공한 이 경로를 바로 사용하며, 추가
application replay로 90초를 초과했던 FP16/BF16 동시 수집은 실행하지 않는다. 후처리
커널을 개별 직렬화하거나 추측으로 Tensor=0을 채우지 않는다. 나머지 정밀도와 전체
합계는 미측정으로 남긴다.

spconv의 자동 튜닝은 실행마다 다른 tile 알고리즘을 선택할 수 있으므로, 계측 모드는
일반 warm-up과 목표 프레임 실행에서 선택된 알고리즘을 `{dataset}_profile_plan.json`에
저장한다. 프로파일러 없는 시간 측정과 모든 계측 프로세스는 이 선택을 함께 사용한다.
기존 spconv 라이브러리와 일반 GUI 실행은 수정하지 않는다. plan은 체크포인트/config
SHA-256 및 GPU 아키텍처를 검증하고, 각 프로세스는 기록된 선택이 실제 사용됐는지도
확인한다. 선택을 채우기 위한 목표 프레임 2회의 추가 실행은 FPS에서 제외한다.

FP32는 `FADD + FMUL + 2 * FFMA`로 계산하며 TF32 Tensor Core 카운터와 별도로
기록한다. FP16/BF16은 수집하지 않은 값으로 표시한다. 분모에는 같은 대표 프레임을 프로파일러 없이 10회 실행한 평균
CUDA-event 시간을 사용한다. 이 결과는 대표 한 프레임의 달성 TFLOP/s이며 전체 Test
평균이나 RViz 렌더링 연산량을 뜻하지 않는다.

실행마다 `results/nsight_compute/run_날짜_시간_XXXXXX/`에 원시 CSV, 콘솔 로그,
정상 실행 시간, 커널 목록, 묶음별 CSV, `{119,125}_coverage.json`과
`{119,125}_tflops.json`을 보존한다. 필수 FP32 카운터 오류·누락·중복은
집계를 실패 처리한다. 선택 Tensor 카운터가 `n/a`이면 유효한 FP32 집계를 계속하되,
Tensor 연산량과 전체 합계는 0 대신 `null`로 남기고 `tensor_counter_status`에 표시한다.
주요 결과 필드는 `scalar_fp32_gflop_per_frame`,
`achieved_scalar_fp32_model_tflops`, `achieved_tensor_model_tflops`다.
TF32 전용 결과는 `achieved_tf32_tensor_model_tflops`에서 확인한다.
기본 FP32 실행에서도 cuDNN은 TF32를 허용하므로 `tensor_flop_by_type`에서
실제 TF32 Tensor 연산량을 FP32 CUDA 연산량과 구분해 확인한다.
`PROFILE_FRAME`, `PROFILE_WARMUP`, `PROFILE_CLEAN_REPEATS`, `PROFILE_TIMEOUT_SECONDS`로
측정 조건을 바꿀 수 있고, `PROFILE_CHUNK_KERNELS`로 묶음 크기를 바꾼다.
`PROFILE_RESUME_RUN`으로 이전 결과 폴더를 지정하면 같은 데이터셋/프레임/정밀도/
체크포인트 경로/warm-up 설정과 profile-plan SHA-256을 확인한 뒤, 현재 전체 커널 목록과 일치하고 카운터가
유한한 연속 접두 구간만 재사용한다. 실패 로그의 오류 표식과 `nan` 커널은 결과에
포함하지 않으며 재사용한 원본과 개수를 coverage 파일에 남긴다.
이전 자동 튜닝/이름 축약 방식의 결과에는 고정 plan이 없으므로 새 계측에서 재사용하지 않는다.

완료된 FP32 결과에서 Tensor/TF32만 복구할 때는 다음 명령을 쓴다.

```bash
sudo /mnt/ssd/jetson_eval/trans/bin/05_tf32_tensor_recovery.sh \
  /mnt/ssd/jetson_eval/results/nsight_compute/run_20261029_160607_5MXKSx
```

이 명령은 원본 결과를 보존하고 `tensor_recovery_*` 새 폴더에 결과를 쓴다. 원래
고정 plan과 정상 CUDA-event 시간을 재사용하며, dataset/frame/point count/정밀도/
TF32 설정/plan SHA-256이 일치한 범위 집계만 FP32 결과에 결합한다. 한 구간의
카운터가 중복되거나 여러 구간이 섞이거나 TF32가 `n/a`이면 성공 처리하지 않는다.
새 sudo 결과 폴더는 시작 시 사용자 소유로 만들어 실행 도중 로그도 읽을 수 있다.

2026-10-30 실제 측정 결과는 `results/nsight_compute/tensor_recovery_f475w58h/`에
있다. 원본 CSV의 `sm__ops_path_tensor_src_tf32_dst_fp32.sum`은 두 데이터셋 모두
프레임당 41.385197568 GFLOP였다. 기존 고정 plan의 정상 시간(119: 71.191664ms,
125: 67.551160ms)으로 나누면 TF32 Tensor 부분은 각각 0.58132083, 0.61264969
TFLOPS다. 단독 수집은 각각 약 37.7초, 37.4초에 성공했다. 기존 FP32 CUDA 부분은
각각 0.33337127, 0.34395882 TFLOPS로 보존했다. FP16/BF16을 측정하지 않았으므로
전체 GPU 합계는 확정하지 않는다.

