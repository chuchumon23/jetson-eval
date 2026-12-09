# 프로젝트 맥락과 평가 계약

## 장비 역할

- NUVO: 센서 취득과 원본 데이터 보관, 기존 x86_64 학습·평가 기준 생성
- Jetson AGX Orin 64GB: 저장 데이터 재생, 라벨 검증, CenterPoint 추론 및 시험평가
- Jetson 저장소: Samsung 990 PRO 2TB, ext4, `/mnt/ssd`

Jetson은 센서 취득부, PTP Grandmaster, Basler/Aeva 실시간 드라이버를 구동하지 않는다.

## 학습 데이터

### 119 정지 조건

- 원본: `aeva_dataset_20260912_154119`
- Part 2~5: 3,547 frame
- Sign 가림으로 전체 제외: 144 frame
- 실제 사용: 3,403 frame
- Train/Validation/Test: 2,021/691/691
- 선택 모델: epoch 30
- 기존 NUVO Test mAP@0.50: 98.23917209740385%

### 125 이동 조건

- 원본: `aeva_dataset_20260912_160125`
- Part 2~5: 3,582 frame
- Sign 가림으로 전체 제외: 3 frame
- 실제 사용: 3,579 frame
- Train/Validation/Test: 2,146/716/717
- 선택 모델: epoch 25
- 기존 NUVO Test mAP@0.50: 95.34853206184768%

두 데이터 모두 같은 기록 내 시간순 약 60:20:20 분할이다. 새로운 장소·객체로 구성된
독립 시험이 아니라 동일 시퀀스의 후반 구간 일반화 평가라는 한계를 보고서에 명시한다.

## 모델 계약

- 계열: OpenPCDet CenterPoint
- 클래스: Car, Pedestrian, Sign
- 입력: x, y, z, intensity, velocity
- 학습: 30 epoch, batch size 2, Adam OneCycle, max LR 0.001,
  weight decay 0.01, seed 666
- 공간 범위: x=[0,80], y=[-40,40], z=[-3,5] m
- 주 지표: 3-class yaw-oriented 3D AP_R40 macro mAP
  - 119 정지 조건: IoU >= 0.73, 정확도 목표 80%
  - 125 이동 조건: IoU >= 0.68, 정확도 목표 70%
- 이 평가는 프로젝트 전용 custom 평가이며 공식 KITTI/Waymo leaderboard 지표가 아니다.

## 속도 측정 계약

다음 세 값을 따로 기록한다.

1. 모델 추론 FPS: GPU warm-up 이후 forward pass만 측정
2. 파이프라인 FPS: 전처리+추론+후처리
3. End-to-end FPS: 데이터 읽기+전처리+모델 예측/후처리 포함, GUI 렌더링 제외

시험 목표 4 FPS는 어떤 범위의 FPS인지 최종 평가 문서에서 명시한다. 권장 주 수치는
전처리+추론+후처리 FPS이며, 모델 추론 FPS와 end-to-end FPS를 보조 수치로 병기한다.

## GPU 성능 표현

Jetson 공식 문서의 dense FP16 Tensor Core 또는 FP32 이론 성능을 장치 사양으로 적고,
같은 장치에서 실제 4 FPS 이상이 측정됐다는 방식으로 입증한다. GPU 사용률로 최소
TFLOPS를 역산하지 않는다. INT8 TOPS, sparse FP16과 dense FP16/FP32를 혼용하지 않는다.

