# Jetson 시험평가 export

완료일: 2026-10-26  
대상: Jetson AGX Orin 64GB, JetPack 6.2.2 / L4T 36.5.0 / aarch64

이 패키지는 기존 데이터를 변경하지 않고 Jetson에서 재생·시각화·추론·평가한다.
센서 실시간 취득, PTP, 카메라, NUVO 네트워크 설정은 범위에 포함하지 않는다.

```text
/mnt/ssd/jetson_eval/
├── trans/       # 실행기, 소스, 환경, 문서
├── datasets/    # 읽기 전용으로 취급할 원본/GT/ImageSets/checkpoint
└── results/     # 새 평가 결과
```

## 대표 실행 명령

```bash
cd /mnt/ssd/jetson_eval
trans/bin/01_road_db_replay.sh
trans/bin/02_label_dataset_playback.sh 119
trans/bin/03_centerpoint_evaluation.sh 119
trans/bin/03_centerpoint_evaluation.sh 119 --evaluate
trans/bin/06_fp32_gpu_benchmark.sh
```

- 스크립트 1: Aeva PointCloud2 전용 MCAP GUI, 재생/일시정지/seek/rate
- 스크립트 2: 119/125 포인트+GT 3D 박스, split 선택, x1/x2/x5
- 스크립트 3: 119/125 Test 실시간 CenterPoint 추론, GT+예측 GUI, 완료 후 자동 리포트
- 스크립트 6: FP32 전용 GPU 연산 벤치마크, 실시간 그래프와 PNG/HTML 보고서

경로는 `JETSON_DATA_ROOT`, `JETSON_RESULT_ROOT`, `JETSON_ML_PYTHON`으로 바꿀 수
있다. 자세한 사용법은 `docs/OPERATOR_GUIDE.md`, 결과와 측정 범위는
`docs/JETSON_EXPORT_REPORT.md`를 참고한다.

## 검증

```bash
trans/install/00_preflight.sh
trans/install/10_verify_payload.sh
trans/install/20_prepare_ros_mcap.sh
trans/tests/run_all.sh
```

`config/export_complete`는 119/125 전체 mAP 재산출, 실제 GUI/RViz 실행, 통합 smoke,
문서화와 보호 payload 및 장시간 MCAP 체크섬 검증을 모두 통과한 뒤에만 생성된다.

GPU 공식 이론 성능과 이 장비에서 측정한 실제 FPS는 별개 수치다. 이 export는
`GPU 사용률 × 이론 TFLOPS`를 최소 요구 연산량으로 해석하지 않는다.

