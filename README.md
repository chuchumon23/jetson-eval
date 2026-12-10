# Jetson 실도로 LiDAR 및 객체검출 시험평가

FMCW all-in-one 라이다 칩 모빌리티 적용 과제의 Jetson 시험평가 작업을 정리한 저장소다. Jetson AGX Orin 64GB에서 SSD에 저장한 실도로 LiDAR DB와 정답 라벨을 재생하고, CenterPoint 모델의 차량·보행자·표지판 검출 성능을 평가한다. 시험 환경은 JetPack 6.2.2, L4T 36.5.0, ROS 2 Humble이다.

| 항목 | 확인 결과 |
| --- | --- |
| 실도로 DB | 3개 기록, 합계 176분 52.46초 |
| 객체검출용 데이터셋 | 정지 3,403프레임, 이동 3,579프레임 |
| 정지 Test (119) | 691프레임, 3D mAP 86.19% (IoU 0.73), 6.31 FPS (GUI 포함) |
| 이동 Test (125) | 717프레임, 3D mAP 74.16% (IoU 0.68), 6.14 FPS (GUI 포함) |
| FP32 FMA | 30초 장치 벤치마크 평균 4.870 TFLOPS, 최고 5.199 TFLOPS |

시험 절차, 계산 범위와 측정에 사용한 로컬 결과 경로는 [시험 방법 및 결과](trans/docs/TEST_METHODS_AND_RESULTS.md)에 정리했다. 초기 이관 평가와 후속 개발 이력은 [Jetson 이관 보고서](trans/docs/JETSON_EXPORT_REPORT.md)와 [검증 로그](trans/docs/EXPORT_TEST_LOG.md)에 있다.

## Jetson에서 실행

2차년도 공인 평가용 실행 스크립트와 소스는 [trans/year_2_evaluation](trans/year_2_evaluation/)에 있다. 전체 실행 명령과 재생 프레임 수는 [2차년도 공인 평가 실행 안내](trans/docs/YEAR_2_EVALUATION_COMMANDS.md)에 정리했다.

아래 명령은 시험에 사용한 Jetson에서 실행한다. 원본 DB, 데이터셋과 모델은 Jetson SSD의 `/mnt/ssd/jetson_eval/datasets`에, 원시 측정 결과는 `/mnt/ssd/jetson_eval/results`에 보관한다.

```bash
cd /mnt/ssd/jetson_eval

# 실도로 LiDAR 재생
trans/bin/01_road_db_replay.sh datasets/road_db/aeva_dataset_20260811_night_lidar_only

# 정답 박스와 포인트클라우드 재생
trans/bin/02_label_dataset_playback.sh 119
trans/bin/02_label_dataset_playback.sh 125

# Test 전체 프레임의 실제 추론과 평가 보고서
trans/bin/03_centerpoint_evaluation.sh 119
trans/bin/03_centerpoint_evaluation.sh 125

# FP32 FMA 장치 벤치마크
trans/bin/06_fp32_gpu_benchmark.sh
```

[`trans/bin`](trans/bin)의 스크립트 04·05는 Nsight Compute 프로파일링과 Tensor Core 카운터 복구에 사용한다. 실행 옵션과 사용자 저전력 설정은 [운영자 안내서](trans/docs/OPERATOR_GUIDE.md)에 있다.

## 소스와 실행 환경

- `trans/apps`, `trans/bin`, `trans/config`, `trans/tests`에 재생·평가·계측 코드와 설정 및 검증 도구가 있다.
- `trans/src/openpcdet`에는 이 평가의 3D AP 계산 코드와 CUDA 확장 빌드 소스가 있다. `trans/src/centerpoint_experiments`에는 데이터 분할 및 학습 관련 실험 스크립트가 있다.
- 다른 Jetson에서 재현하려면 원본 입력과 모델, ROS 2 Humble 및 MCAP 플러그인, ML 실행 환경을 별도로 준비한다. 외부 소스 cumm 및 spconv는 아래 경로에 두고, [고정 버전 설정](trans/config/ml_stack_versions.env)에 기록된 커밋을 사용한다.

| 소스 | 로컬 경로 |
| --- | --- |
| [cumm](https://github.com/FindDefinition/cumm) | `trans/src/cumm` |
| [spconv](https://github.com/traveller59/spconv) | `trans/src/spconv` |

ML 설치 진입점은 [`30_build_ml_stack.sh`](trans/install/30_build_ml_stack.sh)다. 모든 입력과 기존 평가 산출물이 있는 시험 장비에서는 통합 점검을 실행할 수 있다.

```bash
trans/tests/run_all.sh
```
