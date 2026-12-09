# App 2: GT 라벨 데이터셋 재생

119/125를 선택하고 CenterPoint 데이터셋의 `points`, `source_labels`, `ImageSets`를
읽기 전용으로 사용해 포인트클라우드와 GT 3D 박스를 ROS2/RViz2에 표시한다.
`ImageSets/ignore_occluded.txt`의 가림 프레임은 모든 재생 목록에서 제외하므로 all 기준
119는 3,403프레임, 125는 3,579프레임을 재생한다. 1×/2×/5× 재생, 일시정지,
all/train/val/test 선택, 프레임 탐색을 지원한다.

```bash
bin/02_label_dataset_playback.sh 119 --split all --speed 1 --autoplay
bin/02_label_dataset_playback.sh 125 --split test --speed 5
bin/02_label_dataset_playback.sh --check-all
```

기본 데이터 root는 `JETSON_DATA_ROOT`, 기본 선택은 `DEFAULT_DETECTION_DATASET` 환경변수로
바꿀 수 있다. 출력 토픽은 `/jetson_eval/points`, `/jetson_eval/gt_boxes`다.

기본값인 Full은 원본 포인트를 모두 표시한다. RViz 메시지는 표시하지 않는 velocity를
제외하고 XYZ+intensity만 전달하며, 고정 intensity 범위와 point selection 비활성화로
전체 포인트 렌더링 비용을 줄였다. ROS `uint8[]`에는 `array('B')` fast path를 사용해
Python의 바이트별 검사를 피한다. 추가 성능이 필요한 경우 GUI의
`Display`에서 Full/Balanced/Fast/Maximum speed를 선택하거나
`--point-stride 1|2|4|8`로 지정할 수
있다. 이는 ROS 표시 메시지만 줄이며 SSD의 원본 포인트와 GT는 변경하지 않는다.
재생은 최신 프레임 우선 QoS와 monotonic clock을 사용하므로 RViz가 느려져도 오래된
프레임이 누적되지 않는다. 첫 프레임은 RViz가 포인트와 GT 박스 토픽을 모두 구독한
것을 확인한 뒤 발행해 초기 화면에서 서로 다른 프레임이 겹치는 것을 방지한다.

