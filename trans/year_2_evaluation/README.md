# 2차년도 공인 평가 코드

Jetson에서 사용한 실도로 재생, GT 라벨 재생, CenterPoint 평가, FP32 FMA 벤치마크의 소스 사본이다. `bin/`의 실행 스크립트는 이 폴더 안의 `apps/` 코드를 사용한다. [2차년도 공인 평가 전체 실행 명령](../docs/YEAR_2_EVALUATION_COMMANDS.md)

| 실행 스크립트 | 소스 |
| --- | --- |
| [`01_road_db_replay.sh`](bin/01_road_db_replay.sh) | [`apps/road_db/`](apps/road_db)의 재생 GUI, MCAP 필터, RViz 설정 |
| [`02_label_dataset_playback.sh`](bin/02_label_dataset_playback.sh) | [`apps/label_playback/`](apps/label_playback)의 PointCloud·GT 표시와 RViz 설정 |
| [`03_centerpoint_evaluation.sh`](bin/03_centerpoint_evaluation.sh) | [`apps/detection_eval/`](apps/detection_eval)의 추론, 3D mAP 계산, 평가 GUI와 RViz 설정 |
| [`06_fp32_gpu_benchmark.sh`](bin/06_fp32_gpu_benchmark.sh) | [`apps/fp32_benchmark/`](apps/fp32_benchmark)의 CUDA 커널, 측정 및 보고서 |

[`apps/common/`](apps/common)은 데이터 로딩과 저전력 설정을, [`config/dataset_contract.yaml`](config/dataset_contract.yaml)은 데이터셋 경로, 클래스, 프레임 수와 실제 평가 IoU를 담는다.

## 실행 환경

Jetson의 ROS 2 Humble과 MCAP 플러그인, CUDA, `trans/.venv-ml`의 PyTorch·spconv·OpenPCDet를 사용한다. MCAP 플러그인은 시스템 설치 또는 `trans/.deps/mcap`의 설치본을 사용한다. ML 환경 설치 절차는 [운영자 안내서](../docs/OPERATOR_GUIDE.md)에 있다.

DB, 포인트클라우드, GT 라벨과 체크포인트는 프로젝트 루트의 `datasets/`에, 실행 결과는 `results/`에 둔다. `JETSON_DATA_ROOT`, `JETSON_RESULT_ROOT`, `JETSON_ML_PYTHON`을 설정하면 각 경로를 지정할 수 있다. CenterPoint 실행 시 클럭 상한을 적용해야 하면 터미널에서 관리자 인증이 필요하다.

## 실행 예시

```bash
cd /mnt/ssd/jetson_eval

trans/year_2_evaluation/bin/01_road_db_replay.sh \
  datasets/road_db/aeva_dataset_20260811_night_lidar_only
trans/year_2_evaluation/bin/02_label_dataset_playback.sh 119
trans/year_2_evaluation/bin/03_centerpoint_evaluation.sh 125
trans/year_2_evaluation/bin/06_fp32_gpu_benchmark.sh
```
