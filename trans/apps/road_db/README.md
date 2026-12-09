# App 1: 실도로 DB 재생

ROS2 MCAP에서 `/aeva/point_cloud_raw`만 재생하고 RViz2로 표시한다. 카메라 토픽은
player의 topic allow-list에 포함하지 않으므로 읽거나 publish하지 않는다. Qt 제어창은
재생/일시정지, 1×/2×/5× 속도, 처음으로 이동, 현재 시각과 드래그 seek bar를 제공한다.

```bash
bin/01_road_db_replay.sh [BAG_DIRECTORY_OR_MCAP] [--rate 1] [--loop]
bin/01_road_db_replay.sh --check
```

기본 경로는 `JETSON_DATA_ROOT`와 `ROAD_DB_NAME` 환경변수로 정한다. `--check`는 GUI를
열지 않고 MCAP을 실제로 열어 첫 PointCloud2를 역직렬화한다.

야간 데이터 재생:

```bash
cd /mnt/ssd/jetson_eval
trans/bin/01_road_db_replay.sh datasets/road_db/aeva_dataset_20260811_night_lidar_only
```

이 경로는 `results/road_db/aeva_dataset_20260811_night_lidar_only`의 검증 완료
재생본을 가리킨다. 원본 `datasets/road_db/aeva_dataset_20260811_night`는 보존한다.
재생본은 `/aeva/point_cloud_raw`만 담으며 포인트를 줄이거나 재인코딩하지 않는다.
전체 직렬화 메시지와 원래 bag 타임스탬프를 SHA-256으로 다시 읽어 대조하며 검증
내역은 재생본의 `topic_filter_report.json`에 기록한다.

`apps.road_db.extract_lidar`는 별도 MCAP을 생성하는 변환 모듈이다. ROS와 MCAP
플러그인 환경에서 source/output 경로를 받아 동작하고 기존 출력 경로는 덮어쓰지 않는다.

