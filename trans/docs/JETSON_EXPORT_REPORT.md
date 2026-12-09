# Jetson AGX Orin 시험평가 export 최종 보고서

작성일: 2026-10-26 (Asia/Seoul)  
대상 장치: NVIDIA Jetson AGX Orin Developer Kit 64GB  
상태: A-H 구현 및 검증 완료

## 1. 결론

세 대표 프로그램을 JetPack 6.2.2/L4T 36.5.0/aarch64에서 구현하고 실제 Qt/RViz로
구동했다. 119 정지와 125 이동 Test 전체를 기존 metric으로 재평가한 mAP는 이관
baseline과 정확히 일치했다. FP32 batch 1의 model/pipeline/end-to-end 처리율은 두
조건 모두 4 FPS 목표를 넘었다.

원본 데이터, GT label, ImageSets, checkpoint에는 쓰지 않았다. 작업 시작 시 기존
payload SHA-256 28,595개가 전부 일치했다. 작업 도중 99GB 장시간 DB가 별도 전송되며
설명 문서 두 개가 갱신되어 최종 기존 manifest와는 두 문서만 달랐다. 보호 payload
불일치는 0개이고 새 DB의 독립 SHA-256도 전부 통과했다. 시스템 JetPack/CUDA,
Docker daemon 설정과 NVIDIA runtime도 변경하지 않았다.

## 2. A-B 환경 및 충돌 점검

| 항목 | 확인 결과 |
|---|---|
| OS/아키텍처 | Ubuntu 22.04.5, Linux 5.15.185-tegra, aarch64 |
| JetPack/L4T | JetPack 6.2.2 / L4T R36.5.0 |
| GPU | Orin, CUDA capability 8.7 |
| SSD | Samsung 990 PRO 2TB, ext4 `/mnt/ssd`, 시작 시 약 1.8TB 여유 |
| eMMC | root 약 57GB 중 약 12GB 여유(초기 점검), 대형 build/image 위험 |
| 기존 payload | 초기 28,595/28,595 통과; 최종 보호 payload 28,593 통과, 갱신 설명 문서 2개 예외 |
| 장시간 DB | 99GB/5 MCAP, 독립 `SHA256SUMS` 8/8 통과 |
| Docker | 29.1.3 active/enabled, NVIDIA runtime 등록, default runc, container/image 없음 |
| Docker data-root | `/var/lib/docker`가 eMMC에 있어 Docker 기반 대형 빌드는 사용하지 않음 |
| ROS/GUI | ROS 2 Humble, rosbag2, RViz2, PyQt5, X11 사용 가능 |
| 초기 결손 | MCAP storage plugin, PyTorch/spconv/OpenPCDet 없음 |

기존 `/etc/docker/daemon.json`은 읽기만 했고 덮어쓰지 않았다. root 권한 없이 공식
Ubuntu 22.04 arm64 `mcap-vendor` 및 `rosbag2-storage-mcap` 0.15.17을
`trans/.deps/mcap`에 풀어 system package 우선/로컬 fallback 방식으로 구성했다.

## 3. C-D 재생 프로그램

### 스크립트 1: 실도로 DB

`bin/01_road_db_replay.sh`는 기본 MCAP 또는 첫 positional argument의 bag 경로를 받고
`/aeva/point_cloud_raw` PointCloud2만 rosbag2에 지정한다. Play/Pause, rate, seek와
RViz를 한 Qt UI에서 제어한다. smoke MCAP의 1,043 cloud와 첫 cloud 67,915 point를
확인했다. 별도 전송된 장시간 DB도 2,727.23초, 27,273 cloud, 5개 MCAP 전체 checksum과
첫 cloud 137,916 point decode를 확인했다. camera topic은 filter에서 제외된다.

### 스크립트 2: GT 데이터셋

`bin/02_label_dataset_playback.sh`는 119/125, all/train/val/test/excluded split과
x1/x2/x5를 지원한다. PCD와 GT label을 읽어 PointCloud2 및 yaw-oriented MarkerArray로
발행한다. 119의 3,547 frame과 125의 3,582 frame, 각 ImageSets 수를 계약과 대조했다.
offscreen 및 실제 X11/RViz에서 두 데이터셋 재생을 확인했다.

후속 렌더링 최적화에서도 기본 Full 모드는 포인트를 샘플링하지 않는다. ROS Python의
`bytes` setter가 약 2.3MB payload를 바이트별 검사하던 병목을 `array('B')` fast path로
대체하고, RViz에서 쓰지 않는 velocity 전송과 point selection을 제거했다. 실제
X11/RViz 1× 재생은 119에서 141,613/141,613점 9.69 FPS, 125에서
143,177/143,177점 9.54 FPS였으며 두 시험 모두 시간축 skip은 0이었다. 원본의 5개
feature와 GT 파일은 변경하지 않았다.

## 4. E ML stack

| 구성요소 | 설치/빌드 결과 |
|---|---|
| Python | 3.10.12, SSD의 `trans/.venv-ml` |
| PyTorch | 2.8.0, CUDA 12.6, Jetson aarch64 wheel |
| torchvision | 0.23.0 |
| cumm | 0.7.11, commit `b8d83b6511b70746d04485d0d2ec00896b735430` |
| spconv | 2.3.8, commit `263d6b47425ef843c82f997b12d8b714013d216c`, sm_87 AOT |
| OpenPCDet | 0.6.0 snapshot, 7 CUDA extension 모두 ELF aarch64 |

PyTorch CUDA tensor와 spconv GPU sparse convolution을 실제 실행했다. 두 CenterPoint
checkpoint는 각각 parameter 279/279를 로드했다. `pip check`는 broken requirement가
없다. 고정 버전과 재구축 절차는 `config/ml_stack_versions.env` 및
`install/30_build_ml_stack.sh`에 기록했다.

JetPack/PyTorch 호환성은 NVIDIA의 [JetPack 6.2.2 안내](https://developer.nvidia.com/embedded/jetpack-sdk-622),
[PyTorch compatibility table](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html)과
[Jetson PyTorch 설치 문서](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/)를
기준으로 확인했다. spconv는 공식 저장소의 [Jetson/Orin sm_87 빌드 지침](https://github.com/traveller59/spconv)을 적용했다.

## 5. F 정확도 결과

평가 코드는 전달된 OpenPCDet custom dataset의 yaw-oriented 3D AP_R40, IoU 0.50을
변경하지 않았다. 모든 Test frame을 처리했다.

| 조건 | frame | Car AP | Pedestrian AP | Sign AP | mAP | baseline 차이 |
|---|---:|---:|---:|---:|---:|---:|
| 119 정지 | 691 | 100.0000 | 97.3851 | 97.3325 | **98.2392** | 0.0000 |
| 125 이동 | 717 | 97.2414 | 97.4547 | 91.3495 | **95.3485** | 0.0000 |

GPU 수치 표현 차이로 매우 낮은 score의 후보 개수는 119에서 5 frame, 125에서 12
frame 차이가 있었지만, 평가/표시 기준인 score>=0.05에서는 frame별 class count와
matching이 전부 일치했다. 최대 box 절대 오차는 119 0.001561m, 125 0.001447m였다.
mAP가 정확히 일치했으므로 metric이나 threshold를 보정하지 않았다.

이 split은 한 recording의 chronological holdout이다. 독립된 장소·객체 수집분에 대한
일반화 시험으로 과대 해석해서는 안 된다.

## 6. G 성능·전력·온도

조건은 PyTorch+spconv FP32, batch 1, MAXN이다. 최초 50 frame warm-up은 아래 모든
FPS에서 제외했다. model은 CUDA event로 model forward와 모델 내부 decode/NMS를,
pipeline은 전처리+H2D+model/postprocess+D2H를, end-to-end는 point file read까지
포함한다. GUI rendering은 정량 FPS에서 제외하고 실제 구동 smoke로 별도 확인했다.

| 조건 | model FPS | pipeline FPS | end-to-end FPS | model p95 | e2e p95 |
|---|---:|---:|---:|---:|---:|
| 119 정지 | 16.9859 | 12.7881 | 12.3994 | 71.656 ms | 96.724 ms |
| 125 이동 | 17.1790 | 13.1698 | 12.8407 | 71.674 ms | 94.440 ms |

| 조건 | sample | GPU util 평균/최고 | GPU 온도 평균/최고 | VDD_GPU_SOC 평균/최고 |
|---|---:|---:|---:|---:|
| 119 | 56 | 54.54/99% | 47.82/48.66 °C | 9,162/10,756 mW |
| 125 | 56 | 56.71/94% | 48.35/49.75 °C | 9,297/11,548 mW |

tegrastats는 1초 주기로 각 전체 평가 동안 수집했다. `VDD_GPU_SOC`은 rail 값이며 전체
모듈 전력으로 부르지 않는다. `jetson_clocks`는 root 권한이 없어 고정하지 않았다.

장치 사양 근거는 dense FP32 5.32 TFLOPS, dense FP16 Tensor Core 42.5 TFLOPS로 모두
100 TFLOPS 이하이다. sparse FP16 85 TFLOPS와 275 INT8 TOPS는 다른 조건이므로 이
시험의 FP32 FPS와 혼용하지 않았다. 이론 성능을 GPU 사용률과 곱해 모델 FLOPS로
역산하지 않았다.

## 7. H 실행·검증 산출물

- 대표 실행기: `bin/01_road_db_replay.sh`, `02_label_dataset_playback.sh`,
  `03_centerpoint_evaluation.sh`
- 재현 환경: `install/20_prepare_ros_mcap.sh`, `install/30_build_ml_stack.sh`
- 통합 검증: `tests/run_all.sh`
- 운영 문서: `docs/OPERATOR_GUIDE.md`
- 원시 결과: `../results/centerpoint/{119,125}/evaluation.json`, `predictions.json`,
  `tegrastats.log`

세 GUI는 실제 X11/RViz smoke를 통과했고 ROS 최근 log에서 error가 없었다. 비-GUI
통합 smoke는 MCAP 계약, 두 GT dataset 계약, 두 complete evaluation artifact와 4 FPS
조건을 검증한다. 기존 보호 payload와 새 장시간 DB checksum을 확인한 뒤에만
`config/export_complete`를 생성했다. 기존 manifest의 유일한 두 불일치는 장시간 DB
추가를 설명하도록 외부 전송 과정에서 갱신된 Markdown 문서이며 manifest를 임의로
다시 쓰지 않았다.

## 8. 남은 범위와 해석 제한

- TensorRT 변환은 4 FPS 목표를 PyTorch FP32로 충족해 수행하지 않았다.
- FP16은 최종 정확도 baseline으로 채택하지 않았으며 본 보고 수치는 FP32다.
- 정량 end-to-end는 GUI render를 제외한다. GUI 포함 수치는 Qt/RViz와 display 상태에
  크게 의존하므로 실제 동작 확인과 분리했다.
- 10분 thermal soak가 아니라 각 전체 Test 약 56초의 telemetry다.
- 센서 live acquisition, PTP, camera, Docker container화는 명시적으로 범위 밖이다.

## 9. 2026-11-03 추가: FP32 GPU 장치 성능 시험

`bin/06_fp32_gpu_benchmark.sh`는 모델 평가와 독립적으로 native FP32 FMA 및
PEDANTIC FP32 SGEMM을 측정한다. 실시간 그래프와 PNG/HTML/JSON을 제공하며,
원본 입력을 사용하거나 전력/클럭 설정을 바꾸지 않는다.

실제 15초씩 측정한 `../results/fp32_benchmark/run_20261103_113331_kvskzcoy/`에서
FMA 최고 5.198442115 TFLOPS(이론 사양 5.32의 97.7151%), 전체 평균 4.722842281
TFLOPS가 나왔다. SGEMM 최고는 3.312486996, 전체 평균은 3.097259509 TFLOPS다.
두 방식의 수치 검증과 FMA 반복 구간의 FP32 SASS 검사를 통과했다. 확인된 2048
CUDA cores와 허용 최대 1300.5MHz의 이론 계산은 5.326848 TFLOPS다.

실제 5.32 TFLOPS 이상은 관측되지 않았으므로 도달 판정은 미달이다. 이는 위
이론 사양 계산이나 119/125 모델의 FPS 및 연산 요구량과 별도다. 자세한 실행법은
`apps/fp32_benchmark/README.md`, 검증 기록은 `docs/EXPORT_TEST_LOG.md`에 있다.

같은 날 후속 요청으로 현재 실행기는 **FMA만 30초 측정 후 보고서 자동 표시**로
변경했다. SGEMM과 cuBLAS 의존성을 제거했다. 새 기본 실행
`../results/fp32_benchmark/run_20261103_130202_1721_f5n/`은 실제 30.056418초,
403구간을 측정했으며 평균 4.617864226, 최고 5.199230098 TFLOPS였다. 수치 검증,
구간 집계 및 보고서 자동 전환을 확인했다. 이전 결과는 당시 조건 그대로 보존한다.

중간 구현에서는 자체 GUI 없이 고정 길이 FMA를 30초 연속 실행하고 완료 작업을
0.1초 구간으로 집계한 뒤 보고서만 표시했다. 실시간 그래프는 `--live` 선택 옵션이었다.
`run_20261103_133320_mhfh355b`에서 실제 30.000187초와 300구간을 검증했으며,
평균 4.681504508, 최고 4.998952336 TFLOPS였다. 측정 종료 후에만 보고서 GUI가
생성됨을 확인했다. 자세한 비교 및 측정 범위는 테스트 로그에 기록했다.

후속 요청으로 계측 종료 후 저장 결과를 약 30초 동안 1배속으로 재생하도록 추가했다.
현재값과 그래프가 시간 순서대로 진행되며 일시정지/재생과 처음부터를 지원한다.
끝까지 재생하면 전체 보고서로 전환하고 보고서에서 다시 재생할 수 있다. 실제 30초
재생과 원시 측정 파일 불변, 재측정 미실행 및 관련 14개 테스트를 확인했다.

최신 요청에 따라 현재 기본 실행은 **실제 계산 중 TFLOPS와 그래프를 0.1초마다
실시간 표시하고 30초 후 전체 보고서로 바로 전환**한다. 측정 후 자동 재생은 끄고
보고서의 수동 결과 재생만 유지했다. `--headless`는 창 없이 저장하며 `--view`는
저장된 전체 보고서를 바로 연다. 실제 GUI 실행 `run_20261103_135001_bsag4v9f`에서
30.000251초 동안 300구간을 수집했고 실시간 갱신과 완료 후 보고서 전환을 확인했다.
수치 검증과 관련 14개 테스트를 통과했다.

직전 구현에서는 고정 길이 FMA 커널 5회를 CUDA event 한 쌍으로 측정하고, 화면만 별도
100ms 타이머로 갱신하는 방식이다. 측정 주기는 묶음의 실제 실행 시간이며 모든
측정점을 보존한다. 30초 경계를 지난 마지막 묶음까지 완료한 뒤 보고서를 표시한다.
`run_20261103_135901_swbibj5j`에서 실제 30.018149초, 385묶음, 평균 4.425729692,
최고 5.198086910 TFLOPS를 기록했다. 수치 검증 오차 0과 계측 수식, 실시간 표시,
보고서 전환 및 수동 재생을 확인했다. 사용자는 평균 4.8 TFLOPS 도달을 필수 조건에서
제외했으며 추가 성능 조정 없이 이 구현으로 마무리했다.

중간 구현에서는 **커널 1회마다 해당 연산량과 개별 CUDA event 시간으로
TFLOPS를 계산**했다. 화면은 독립적으로 0.1초마다 갱신하고 30초 후 보고서로 바로
전환한다. `run_20261103_140715_4re_pqgd`에서 30.000719초 동안 2,073회의 커널을
개별 측정했으며 평균 4.778449191, 최고 5.199139165 TFLOPS였다. 커널 1회 연산량
68,719,476,736 FLOP와 모든 구간의 계산식, 전체 평균, 수치 검증 오차 0 및 GUI의
실시간 표시/보고서 전환을 확인했다. 관련 14개 테스트와 shell 구문 검사도 통과했다.

밀집된 커널별 측정값을 연결했을 때 생기는 톱니 모양을 구분하기 쉽도록 한때 그래프는
각 실측값을 점으로 표시했다. 커널 1회 측정과 원시 기록, 전체 평균은 유지했다.
원시 측정에도 낮은 값이 존재하며 화면 없는 비교 실행에서도 변동이 나타났으므로
GUI만의 영향으로 단정하지 않았다. 최근 저장 보고서도 동일한 값으로 다시 생성하고
원시 JSON 및 구간 기록의 SHA-256 불변과 모든 점의 좌표/값 일치를 확인했다.

최신 요청에 따라 현재 기본 실행은 **커널 5회 묶음 계측과 선 그래프**로 복원했다.
5회 총 연산량을 해당 묶음의 CUDA event 시간으로 나누며, 화면은 별도로 0.1초마다
갱신하고 30초 후 보고서로 바로 전환한다. `run_20261103_141725_csmsx576`에서
30.025975초, 417묶음, 평균 4.780870197, 최고 5.198678545 TFLOPS를 기록했다.
각 묶음의 연산량/시간과 전체 평균, 수치 검증 오차 0 및 실시간 선 갱신/보고서 전환을
확인했다. 관련 14개 테스트와 shell 구문 검사도 통과했다. 기존 측정 기록은 보존했다.

## 10. 2026-11-03 추가: CenterPoint 평가 전력 모드 선택

스크립트 3에 119/125 평가 시작 전에 설치된 nvpmodel 설정에서 50W 프로파일을
찾아 적용하고 실제 모드를 확인하는 기능을 먼저 추가했다. 이 프로파일 ID는 3이다. 전력 전환에만
sudo를 사용하며 모델과 GUI는 실행한 사용자의 권한으로 동작한다. 인증/전환 실패,
모드 불일치 또는 재부팅 필요 시 평가를 시작하지 않고 자동 재부팅도 수행하지 않는다.

재생 화면과 최종 GUI 보고서는 실제 전력 모드를 표시한다. 정량 결과 JSON에도
전력 모드 ID/이름을 기록한다. 전력 모드는 프로그램 종료 후에도 유지된다. 기존
MAXN 평가 결과는 당시 조건의 기록으로 보존하며 50W 성능은 새 실행에서 측정한다.

13개 전력 모드/실행 순서 테스트와 통합 export smoke 및 구문 검사를 통과했다.
실제 비대화형 실행에서 인증 없이 모델을 시작하지 않는 동작을 확인했다. 현재
세션에는 sudo 인증이 없어 하드웨어 모드는 MAXN으로 유지됐고 실제 50W 추론은
미검증이다. 정상 터미널 실행 시 필요한 sudo 비밀번호를 입력한 뒤 전환/확인을 수행한다.

이후 읽기 전용 확인에서 실제 모드 `MODE_50W, ID=3`과 GPU 상한 816MHz, CPU 상한
1497.6MHz의 적용을 확인했다. 근거는 `results/power_checks/check_20261103_145817_kib5h4xc/`에
보존했다. GUI의 x1 재생 목표는 10FPS이므로 모드별 처리성능 차이는 실제 모드와 모델
실행 시간을 함께 비교해야 한다. 이번 확인은 별도의 MAXN/50W 성능 비교 시험을 포함하지 않는다.

이후 스크립트 3의 기본 전력 모드를 **30W(ID 2)**로 설정한 구현도 검증했다. 실제 모드와 GPU
코어 구성(TPC mask 240), 클럭 상한 612MHz를 확인한 뒤 추론을 시작한다. 재부팅 대기
중인 명목상 30W 상태도 검출하며 자동 재부팅은 수행하지 않는다. 첫 전환에서 재부팅을
요구하면 터미널에서 `sudo /usr/sbin/nvpmodel -m 2`를 실행해 재부팅 질문을 확인하고,
다시 로그인한 뒤 같은 평가 명령을 실행한다.

15개 전력 모드/시작 순서 테스트와 통합 export smoke 및 구문 검사를 통과했다.
현재 장치는 여전히 50W이며 이번 수정에서 전력 변경/재부팅을 실행하지 않았다.
실제 30W 추론 검증은 모드 적용과 필요한 재부팅 후에 진행할 수 있다.

최신 요청으로 현재 기본은 **재부팅 없는 사용자 저전력 클럭 제한**이다. GPU 상한
510MHz, CPU 상한 1190.4MHz를 적용하고 실제 제한값을 확인한다. GPU 코어 구성과
nvpmodel 프로파일은 유지한다. 화면과 보고서에는 사용자 저전력 설정과 실제 상한을
표시하며 공식 30W 모드로 표기하지 않는다.

프레임 간 의도적 대기와 FPS 고정은 제거했다. GUI 타이머는 0ms이고 실제 추론,
전처리 및 GUI 처리 시간으로 FPS를 계산한다. 5~6FPS는 클럭 설정 조정의 목표 범위다.
전체 GUI 결과는 별도의 centerpoint_runtime 폴더에 실제 FPS/조건과 함께 저장한다.

28개 전력/시작 순서/클럭 제한 테스트와 통합 smoke 및 구문 검사를 통과했다.
119/125 실제 모델 각 25프레임의 GUI smoke에서 의도적 대기 없는 실행과 FPS 계산을
확인했다. 이 GUI 검증은 기존 50W 클럭에서 수행했으며 실제 저전력 클럭 적용 시험은
sudo 인증 부재로 미검증이다. 다음 터미널 실행에서 필요한 인증 후 클럭을 적용한다.

## 11. 2026-11-03 추가: 119/125 실시간 화면 정리

스크립트 3의 재생 화면을 Dataset/정지·이동 평가명, 실시간 객체 검출 FPS, 기기명,
프레임/포인트 수, Test 진행률, 재생·일시정지 버튼과 GT/예측 색상 범례로 정리했다.
정지 상태의 버튼은 `재생 (x1)`, 동작 중에는 `일시정지`다. FPS는 직전 실제 GUI 포함
처리 시간으로 계산하며 최종 보고서에는 전체 평균을 유지한다.

119/125 각각 실제 모델 20프레임의 부분 GUI smoke에서 화면 구성, FPS 계산,
일시정지·재개, 포인트 수 유지 및 GT/예측 동시 발행을 확인했다. 구문 검사도 통과했다.
근거와 화면은 `results/power_checks/compact_viewer_20261103_154747_xjdgm6m9/`에
저장했다. 당시 MAXN 상태에서 수행한 UI 검증으로, 저전력 성능이나 전체 Test
정확도를 다시 측정한 결과는 아니다. 추론·정량평가와 최종 보고서의 계산은 유지했다.

## 12. 2026-11-03 추가: 119/125 최종 보고서 정리

보고서 화면을 제목과 Dataset/Test 완료 정보, 객체 검출 정확도·3개 클래스 목록 및
평균 객체 검출 FPS로 정리했다. 목표 충족 여부, 클래스별 AP, 상세 처리 시간과 범위,
GPU 사양 및 전력 항목은 화면에서 제거했다. 속도는 기존 GUI 포함 전체 평균을 사용한다.
`mAP@IoU ≥ 0.5` 옆에 실제 평가 IoU(119=0.73/125=0.68)를 명시하며 평가 계산과
JSON 기록은 유지한다.

두 데이터셋의 실제 Qt 보고서 위젯, 전체 Test 완료 조건과 닫기 버튼을 검증했다.
119는 기존 완료 보고서로, 125는 기존 정확도와 부분 GUI FPS를 이용한 화면 검증용
입력으로 확인했다. 새 전체 Test 추론 측정은 수행하지 않았다. 근거와 화면은
`results/power_checks/report_layout_20261103_160140_45aexpvd/`에 보존했다.

## 13. 2026-11-03 추가: 저전력 모듈 복구와 콘솔 표시

사용자 편집 중 끊어진 문자열로 발생한 시작 단계 SyntaxError를 복구했다.
정책 식별자와 클럭 정보 키는 실행 스크립트/결과 조회에 필요한 기존 값을 유지하며,
요청에 따라 터미널 출력에만 `policy: "-"`와 클럭 정보 키 `"-"`를 사용한다.
비워둔 성공 메시지 및 표시 label `-`는 유지했다.

관련 테스트 28개, Python 파일 16개의 구문 검사 및 실제 저전력 사전 점검 출력과
내부 상태 확인을 통과했다. GPU/CPU 클럭 상한과 GPU 코어 구성은 검증 전후 동일했다.
이번 검증에서는 모델 추론을 실행하지 않았다. 수정 전 파일과 검증 근거는
`results/power_checks/low_power_repair_20261103_161830_91sr87vs/`에 보존했다.

## 14. 2026-11-04 추가: 야간 실도로 LiDAR DB 준비

`aeva_dataset_20260811_night` 원본의 모든 LiDAR 30,949프레임을 보존한 별도 MCAP을
생성했다. 카메라·진단 등 다른 토픽을 제외하고 원래 직렬화 바이트와 bag 타임스탬프를
그대로 복사했다. 전체 메시지/타임스탬프 SHA-256 재대조와 원본 metadata 해시 및
파일 상태 불변 확인을 통과했다. 입력 원본과 GT/ImageSets/체크포인트는 보존했다.

재생본은 `results/road_db/aeva_dataset_20260811_night_lidar_only`에 있으며 6개 MCAP,
30,949프레임, 51분 34.85초다. datasets 아래에는 해당 검증 완료 재생본을 가리키는
바로가기를 연결했다. 다음 명령으로 재생한다.

```bash
cd /mnt/ssd/jetson_eval
trans/bin/01_road_db_replay.sh datasets/road_db/aeva_dataset_20260811_night_lidar_only
```

원본 포인트를 줄이거나 재인코딩하지 않았다. 소량 fixture와 기존 출력 보호,
스크립트 1의 기본/오후/야간 smoke, 실제 GUI의 표시·일시정지·재개·마지막 분할 구간
seek 및 구문 검사를 통과했다. 상세 검증은 재생본의 `topic_filter_report.json`과
`results/power_checks/night_lidar_20261104_130400_w5zqo_t3/`에 보존했다.

