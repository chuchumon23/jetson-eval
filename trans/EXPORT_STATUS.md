# Export 상태

상태: **완료 및 최종 검증됨** (2026-10-26)

## 완료 항목

- A: SSD/원본 checksum/공간/Docker 및 NVIDIA runtime 읽기 전용 점검
- B: ROS 2 Humble + 공식 arm64 MCAP 플러그인 로컬 fallback 검증
- C: 실도로 Aeva PointCloud2 전용 재생 GUI 구현 및 실제 RViz smoke
- D: 119/125 GT 3D 박스 재생 GUI와 x1/x2/x5 속도 구현 및 실제 RViz smoke
- E: Jetson용 PyTorch 2.8.0, CUDA 12.6, spconv 2.3.8(sm_87), OpenPCDet 0.6.0 빌드
- F: 119/125 전체 Test 추론과 AP_R40 mAP 재산출, baseline 일치
- G: warm-up 50 프레임 제외 후 model/pipeline/end-to-end FPS와 tegrastats 기록
- H: 세 대표 스크립트, 재현 설치, smoke test, 운영자 문서와 최종 보고서 완성

## 핵심 결과

| 데이터 | Test | mAP 3D AP_R40@0.50 | model FPS | pipeline FPS | end-to-end FPS |
|---|---:|---:|---:|---:|---:|
| 119 정지 | 691 | 98.2392 | 16.99 | 12.79 | 12.40 |
| 125 이동 | 717 | 95.3485 | 17.18 | 13.17 | 12.84 |

두 mAP 모두 이관 baseline과 계산 정밀도 내에서 정확히 일치하며, 세 FPS 범주는 모두
4 FPS 목표를 넘었다. 결과는 `../results/centerpoint/{119,125}/`에 보존된다.

보호 대상인 `datasets/`의 원본 데이터, GT 라벨, ImageSets, checkpoint는 수정하지
않았다. 상세 근거는 `docs/JETSON_EXPORT_REPORT.md`와 `docs/EXPORT_TEST_LOG.md`에 있다.

