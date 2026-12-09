# Jetson export 운영자 안내서

## 공통 원칙

표준 작업 위치는 `/mnt/ssd/jetson_eval`이다. `datasets/`는 입력 전용이며 모든 새
결과는 `results/`에 쓴다. 카메라와 센서 취득/PTP 기능은 제공하지 않는다.

필요하면 실행 전에 다음 변수만 바꾼다.

```bash
export JETSON_DATA_ROOT=/mnt/ssd/jetson_eval/datasets
export JETSON_RESULT_ROOT=/mnt/ssd/jetson_eval/results
export JETSON_ML_PYTHON=/mnt/ssd/jetson_eval/trans/.venv-ml/bin/python
```

### 1. 실도로 DB 재생

```bash
trans/bin/01_road_db_replay.sh
trans/bin/01_road_db_replay.sh /absolute/path/to/rosbag_directory
trans/bin/01_road_db_replay.sh --check

# 2026-08-11 야간 LiDAR 전용 재생본
trans/bin/01_road_db_replay.sh datasets/road_db/aeva_dataset_20260811_night_lidar_only
```

GUI의 Play/Pause, seek slider, rate 선택을 사용한다. ROS 2 bag player에는
`/aeva/point_cloud_raw`만 넘기므로 카메라 토픽을 재생하지 않는다. 화면은 RViz의
PointCloud2다.

야간 재생본은 원본 `aeva_dataset_20260811_night`의 모든 LiDAR 프레임과 원래
bag 타임스탬프를 보존하며 카메라·진단 토픽을 제외한다. 실제 재생본은
`results/road_db/aeva_dataset_20260811_night_lidar_only`에 저장하고 위 datasets 경로는
해당 검증 완료 재생본을 가리키는 바로가기다. 원본 MCAP과 metadata는 유지한다.

### 2. GT 데이터셋 재생

```bash
trans/bin/02_label_dataset_playback.sh 119
trans/bin/02_label_dataset_playback.sh 125 --split test --speed 5 --autoplay
trans/bin/02_label_dataset_playback.sh --check-all
```

GUI에서 119 정지/125 이동, all/train/val/test split, x1/x2/x5를 선택할 수 있다.
`ignore_occluded.txt`에 기록된 가림 프레임은 재생 목록에서 제외되며 all 기준 119는
3,403프레임, 125는 3,579프레임이다. 포인트와 yaw가 반영된 GT 3D box MarkerArray를
함께 표시한다. 기본 표시 품질은
모든 점을 유지하는 Full(`--point-stride 1`)이다. 더 빠른 재생이 필요한 경우에만
Balanced(2), Fast(4), Maximum speed(8)를 선택한다. stride 설정은 화면에 발행할 점만
샘플링하며 원본 파일은 변경하지 않는다.

### 3. CenterPoint 평가와 결과 보기

```bash
# 실제 모델로 전체 Test를 프레임별 추론하고 GT+예측 표시 후 자동 리포트
trans/bin/03_centerpoint_evaluation.sh 119
trans/bin/03_centerpoint_evaluation.sh 125

# GUI 없는 전체 Test 평가: 결과 JSON, 예측, tegrastats 생성
trans/bin/03_centerpoint_evaluation.sh 119 --evaluate
trans/bin/03_centerpoint_evaluation.sh 125 --evaluate

# 모델/체크포인트/GPU 1-frame 점검
trans/bin/03_centerpoint_evaluation.sh 119 --check
```

스크립트 3의 기본 설정은 재부팅 없는 **사용자 저전력**이다. GPU 클럭 상한을
510MHz, 활성 CPU 정책의 상한을 1190.4MHz로 낮춘다. GPU 코어 구성과 CPU 온라인
코어 수, nvpmodel 프로파일은 유지한다. 이미 더 낮은 상한이면 올리지 않는다.
공식 30W 프로파일로 전환하거나 소비전력을 30W로 고정하는 방식이 아니다.

필요한 경우 터미널에서 sudo 비밀번호를 요청한다. 주파수 제어 파일 쓰기에만
관리자 권한을 사용하며 모델과 GUI는 일반 사용자로 동작한다. 적용된 클럭 상한과
GPU 코어 구성 불변을 확인한 뒤 추론을 시작한다. 실패 시 변경한 클럭의 복구를 시도하고
평가를 시작하지 않는다. 이미 제한이 적용됐으면 변경과 인증을 반복하지 않는다.
`--help`는 설정을 변경하지 않는다.

저전력 사전 점검의 터미널 JSON에서는 요청에 따라 정책명을 `"policy": "-"`,
클럭 정보 키를 `"-"`로 표시한다. 내부 정책 식별자 `custom_low_power`와
저장 결과의 `limits` 키는 유지하며 이 출력용 별칭이 클럭 검증에 영향을 주지 않는다.

GUI는 **별도 프레임 대기 없이 연속 추론**한다. 기존 10FPS 재생 제한도 적용하지
않으며 5.5FPS 고정, sleep, 측정값 보정은 없다. 5~6FPS는 저전력 클럭을 조정할 때의
목표 범위이며 실제 속도는 데이터셋과 장치 부하에 따라 달라진다. 화면과 보고서는
실제 처리 시간을 사용하고 상세 모델/파이프라인/GUI 포함 FPS는 JSON에서 구분한다.

재생 화면은 Dataset/평가명, 실시간 `객체 검출 속도`, 기기명, 프레임/포인트 수,
Test 진행률, 재생·일시정지 버튼과 GT/예측 색상 범례를 표시한다. 멈췄을 때 버튼은
`재생 (x1)`, 동작 중에는 `일시정지`로 표시한다. 화면의 FPS는 현재 프레임의 실제
GUI 포함 처리 속도이며 최종 보고서에는 전체 평균을 표시한다.
전력 설정과 실제 GPU/CPU 클럭 상한은 JSON에 기록한다.
`nvpmodel -q`에는 기존 기반 프로파일이 계속 표시될 수 있다.
실제 클럭 제한은 결과의 `power_mode.limits` 또는 정량 JSON의
`software.power_mode.limits`에서 확인한다. 전체 GUI 평가가 완료되면
`results/centerpoint_runtime/{119,125}/run_*/evaluation.json`에 실제 FPS, 전력 설정 및
속도 제한 미적용 조건을 저장한다. 기존 정량 평가 기록은 보존한다.

클럭 상한은 기기 전체에 적용되며 프로그램 종료 후에도 유지된다. 현재와 같은
50W 기반/GPU 코어 구성에서 기존 50W 클럭으로 복귀하려면
`sudo /usr/sbin/nvpmodel -m 3`으로 기반 프로파일을 다시 적용한다.

평가 기본 precision은 baseline 재현에 사용한 FP32다. warm-up 기본값은 50이며 FPS에
포함하지 않는다. `--max-frames N`은 smoke용 partial 실행이라 mAP를 산출하지 않는다.
기본 GUI 실행은 캐시된 prediction을 읽지 않으며 Test 프레임마다 모델을 실제 실행한다.
표시 score threshold는 `--score-threshold`로 바꾸지만 최종 mAP에는 영향을 주지 않는다.
재생 중 FPS와 최종 리포트 FPS는 데이터 로드·전처리·모델 예측/후처리뿐 아니라
포인트/박스 생성, RViz 발행 및 GUI 갱신까지 포함한 표시 처리율이다. 일시정지 시간은
집계에서 제외한다.
최종 3D AP_R40 mAP는 119에서 IoU 0.73/목표 80%, 125에서 IoU 0.68/목표 70%로
평가한다. 보고서 화면은 Dataset/정지·이동 평가명/Test 완료 정보, 객체 검출 정확도와
평균 객체 검출 FPS만 표시한다. 화면의 정확도 문구는 `mAP@IoU ≥ 0.5`이며
실제 평가 IoU(119=0.73/125=0.68)는 결과 JSON의 `evaluation_iou`에 기록한다.
클래스 목록은 `3 Class (Car, Pedestrian, Sign)`다.
FPS는 기존 전체 GUI 포함 처리 시간으로 계산하며 상세 시간과 범위는 화면에 표시하지
않는다. 목표 충족 여부, 클래스별 AP, GPU/전력 항목은 화면에서 제거했다.

### 6. FP32 GPU 성능 벤치마크

```bash
trans/bin/06_fp32_gpu_benchmark.sh
trans/bin/06_fp32_gpu_benchmark.sh --headless
```

기본 실행은 준비 실행 12회 후 FP32 FMA를 실제로 계산하면서 TFLOPS와 그래프를
0.1초마다 실시간 표시한다. 고정 길이 커널 5회를 묶어 CUDA event로 실행 시간을 재고
완료 즉시 5회 총 연산량/묶음의 GPU 시간으로 계산한다. 계산 주기는 각 묶음의 실제
실행 시간이며 화면 갱신 주기와 독립적이다. 30초가 지난 진행 중 묶음까지 완료한 뒤 자동 재생 없이
전체 보고서를 바로 표시한다.
그래프는 각 묶음의 실측값을 선으로 연결하며 원시 기록의 모든 측정점을 보존한다.
보고서의 `결과 재생`은 수동 선택 기능이며 `--view 결과폴더/result.json`은 저장된
전체 보고서를 바로 연다. TF32/FP16 가속은 사용하지 않는다. 측정 중에는 중지 버튼을
사용하고 `--live`도 기본 실행과 같은 실시간 측정이다.
`--headless`는 끝난 뒤에도 창을 띄우지 않고 PNG/HTML/JSON만 저장한다. 결과 경로는
`results/fp32_benchmark/run_*/`이며 sudo나 전력/클럭 설정 변경 없이 실행한다.
완료는 실행과 수치 검증이 정상 종료됐다는 의미다. 5.32 도달 여부는 실제 측정값으로
별도 표시하며 기준 미달을 합격 처리하지 않는다. 상세 조건과 다시 보기 명령은
`apps/fp32_benchmark/README.md`에 있다.

## 검증과 재구축

```bash
trans/install/10_verify_payload.sh       # 전체 입력 SHA-256; 오래 걸릴 수 있음
trans/install/20_prepare_ros_mcap.sh     # system 또는 bundled MCAP 확인
trans/tests/run_all.sh                   # 입력 계약 + 저장된 전체 평가 검증
```

동일한 JetPack 6.2.2 장비에서 ML 환경을 다시 빌드할 때만
`trans/install/30_build_ml_stack.sh`를 사용한다. 인터넷 접근이 필요하고 SSD의
`trans/.venv-ml` 및 포함된 source tree에만 설치/빌드한다. 시스템 JetPack/CUDA와
Docker 설정은 변경하지 않는다.

## 문제 해결

- MCAP plugin 오류: `trans/install/20_prepare_ros_mcap.sh` 실행. 시스템 package가
  없어도 포함된 공식 arm64 라이브러리를 자동 사용한다.
- 창/RViz가 열리지 않음: 데스크톱 세션에서 `DISPLAY`와 `XAUTHORITY`를 확인한다.
- CUDA unavailable: sandbox/원격 세션의 GPU device 권한, `/dev/nvhost*` 접근을 확인한다.
- 평가 수치가 달라짐: checkpoint/config/payload SHA-256부터 확인한다. 수치를 맞추기
  위해 metric 또는 score 처리 코드를 변경하지 않는다.
- 전력 수치: `VDD_GPU_SOC`, `VIN_SYS_5V0`는 개별 rail 측정이며 전체 모듈 소비전력으로
  합산하거나 해석하지 않는다.
