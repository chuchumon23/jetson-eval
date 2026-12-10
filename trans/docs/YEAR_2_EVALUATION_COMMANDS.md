# 2차년도 공인 평가 실행 안내

Jetson AGX Orin의 터미널에서 실행한다. 실도로 DB와 평가 데이터셋은 Jetson에 연결된 SSD에 저장되어 있다. 모든 실행 명령은 프로젝트 폴더를 기준으로 하므로, 새 터미널을 열 때마다 먼저 다음 명령으로 이동한다.

아래 명령은 [2차년도 공인 평가 코드](../year_2_evaluation/)에 들어 있는 실행 스크립트와 소스를 사용한다.

```bash
cd /mnt/ssd/jetson_eval
```

## 1. 실도로 PointCloud 재생

재생할 DB에 해당하는 명령을 실행한다.

**2026-10-28 실도로 DB**

```bash
trans/year_2_evaluation/bin/01_road_db_replay.sh \
  datasets/road_db/aeva_dataset_20261028_171619_lidar_only
```

**2026-08-11 야간 DB**

```bash
trans/year_2_evaluation/bin/01_road_db_replay.sh \
  datasets/road_db/aeva_dataset_20260811_night_lidar_only
```

**2026-08-11 오후 DB**

```bash
trans/year_2_evaluation/bin/01_road_db_replay.sh \
  datasets/road_db/aeva_dataset_20260811_afternoon_lidar_only
```

## 2. GT 라벨 데이터셋 재생

**119 정지 데이터**

```bash
trans/year_2_evaluation/bin/02_label_dataset_playback.sh 119
```

**125 이동 데이터**

```bash
trans/year_2_evaluation/bin/02_label_dataset_playback.sh 125
```

| 데이터셋 | 전체 프레임 | 가림으로 제외 | 재생 프레임 |
| --- | ---: | ---: | ---: |
| 119 정지 | 3,547 | 144 | 3,403 |
| 125 이동 | 3,582 | 3 | 3,579 |

## 3. CenterPoint 평가 결과 보기

각 명령은 Test 데이터를 프레임마다 추론한다. 전체 처리가 끝나면 평가 보고서가 표시된다.

**119 정지 조건**

```bash
trans/year_2_evaluation/bin/03_centerpoint_evaluation.sh 119
```

**125 이동 조건**

```bash
trans/year_2_evaluation/bin/03_centerpoint_evaluation.sh 125
```

## 4. Jetson TFLOPS 평가

FP32 FMA GPU 벤치마크를 실행한다. 기본 측정 시간은 30초이며, 측정이 끝나면 결과 보고서가 표시된다.

```bash
trans/year_2_evaluation/bin/06_fp32_gpu_benchmark.sh
```

평가 기준과 측정 결과는 [시험 방법 및 결과](TEST_METHODS_AND_RESULTS.md)에 있다.
