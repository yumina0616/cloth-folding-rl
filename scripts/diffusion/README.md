# Low-level Diffusion Policy

## 1. 구현 목적

기존 계층적 천 접기 정책에서 저수준 정책을 Diffusion Policy로
대체하여 기존 BC 및 BC+PPO 방식과 성능을 비교한다.

| 실험 | High-level Policy | Low-level Policy |
|---|---|---|
| A | BC | BC |
| B | BC+PPO | BC+PPO |
| C | BC | Diffusion Policy |

실험 A와 C는 동일한 High-level BC 체크포인트를 사용한다.

물리 파지 방식, 관측 및 행동 공간, 시뮬레이션 환경,
추가 보정 방식, 성공 판정 기준을 동일하게 유지하여
저수준 정책에 따른 성능 차이를 비교한다.

기존 BC/PPO 코드는 수정하지 않으며,
Diffusion 관련 코드는 scripts/diffusion/ 내부에 독립적으로 구현한다.

## 2. 전체 실행 구조

High-level BC를 통한 파지 위치 결정
    ↓
기존 물리 파지 스크립트를 통한 접근 및 파지
    ↓
Low-level Diffusion Policy를 통한 행동 생성
    ↓
천 들어 올리기, 이동, 내려놓기, 그리퍼 개방
    ↓
기존 스크립트를 통한 후퇴 및 안정화
    ↓
모서리 거리 및 IoU 기반 성공 판정
    ↓
필요한 경우 추가 보정 수행

천을 놓거나 파지가 실패하면 이전에 생성한 행동 시퀀스를 폐기한다.
다음 파지 및 추가 보정 시에는 새로운 관측값을 기반으로 행동을 생성한다.

## 3. Diffusion Policy 모델 구조

- 모델: 상태 기반 조건부 DDPM
- 신경망: Residual Temporal CNN
- 관측 공간: 29차원
- 행동 공간: 8차원
  - 로봇 손끝 위치: 3차원
  - Quaternion 회전: 4차원
  - 그리퍼 개폐: 1차원
- Observation Horizon: 2
- Prediction Horizon: 16
- Action Horizon: 8
- Diffusion Steps: 100
- 노이즈 스케줄: Cosine Schedule
- 손실 함수: Masked Noise Prediction MSE

시연 데이터에 포함된 저수준 행동 시퀀스를 학습하고,
현재 관측값을 조건으로 미래 행동 시퀀스를 생성한다.

기본 설정에서는 16개의 미래 행동을 예측하고,
앞의 8개 행동을 실행한 후 새로운 행동 시퀀스를 생성한다.
단, 개방이나 실패가 발생하면 남은 행동은 폐기한다.

위 하이퍼파라미터는 초기 실험 설정이며,
실제 시연 데이터 분석 결과에 따라 조정할 수 있다.

## 4. 파일 구성

| 파일 | 주요 기능 |
|---|---|
| diffusion_dataset.py | 시연 데이터 로딩, 시퀀스 구성 및 정규화 |
| diffusion_policy.py | Diffusion 신경망 및 확산 과정 구현 |
| train_diffusion.py | 모방학습, 체크포인트 저장 및 학습 재개 |
| diffusion_agent.py | 학습 모델 로딩 및 행동 시퀀스 생성 |
| analyze_diffusion_data.py | 시연 데이터 특성 분석 |
| diffusion_episode.py | 기존 접기 단계와 Diffusion 정책 연결 |
| run_diffusion_policy.py | Isaac Sim 기반 단일 에피소드 실행 |
| evaluate_diffusion_multi.py | BC/PPO/Diffusion 반복 평가 |
| test_*.py | 각 기능의 단위 및 통합 테스트 |

## 5. 시연 데이터 분석

모든 명령어는 프로젝트 최상위 경로에서 실행한다.

아래 예시 경로를 실제 압축 해제된 시연 데이터 경로로 변경한다.

```bash
python -m scripts.diffusion.analyze_diffusion_data \
    --data /path/to/demonstrations \
    --output runs/diffusion/data_analysis.json
```

주요 분석 항목:

- 전체 에피소드 수
- 최초 파지 및 추가 보정 횟수
- 저수준 행동 데이터 개수
- 행동 시퀀스 길이
- 데이터 기록 시간 간격 및 주기
- 그리퍼 개방 행동 비율
- 개방 행동이 포함된 시퀀스 비율
- Horizon별 예상 행동 시간

분석 결과를 참고하여 Observation Horizon,
Prediction Horizon, Action Horizon을 설정한다.

## 6. Diffusion Policy 학습

기존 BC와 동일한 시연 데이터 및 학습/검증 데이터 분할 조건을 사용한다.
실험 전 실제 분할된 에피소드 목록도 동일한지 확인한다.

```bash
python -m scripts.diffusion.train_diffusion \
    --data /path/to/demonstrations \
    --output runs/diffusion/training \
    --epochs 100 \
    --batch_size 64 \
    --learning_rate 0.0003 \
    --seed 0 \
    --validation_fraction 0.2 \
    --device cuda \
    --obs_horizon 2 \
    --pred_horizon 16 \
    --action_horizon 8 \
    --diffusion_steps 100
```

### 주요 학습 파라미터

| 파라미터 | 기본값 | 설명 |
|---|---:|---|
| epochs | 100 | 전체 학습 횟수 |
| batch_size | 64 | 배치 크기 |
| learning_rate | 0.0003 | 학습률 |
| validation_fraction | 0.2 | 검증 데이터 비율 |
| obs_horizon | 2 | 관측값 시퀀스 길이 |
| pred_horizon | 16 | 예측 행동 시퀀스 길이 |
| action_horizon | 8 | 재계획 전 최대 실행 행동 수 |
| diffusion_steps | 100 | 확산 단계 수 |
| seed | 0 | 학습 및 데이터 분할 시드 |

### 학습 결과

학습 결과는 runs/diffusion/training/에 저장된다.

- diffusion_best.pt: 검증 손실이 가장 낮은 모델
- diffusion_latest.pt: 학습 재개용 체크포인트
- 학습 설정 JSON 파일
- 학습 결과 및 손실 기록 JSON 파일
- rejected_episodes.json: 제외된 시연 데이터 기록

### 학습 재개

기존 학습과 동일한 데이터, 설정 및 출력 경로를 사용하고,
전체 epochs 값을 증가시킨 후 --resume 옵션을 추가한다.

## 7. 단일 에피소드 실행

High-level Policy는 기존 BC 체크포인트를 사용하고,
Low-level Policy는 학습된 Diffusion 체크포인트를 사용한다.

아래 명령어는 기본 실행 확인용이다.

```bash
~/IsaacLab/isaaclab.sh -p scripts/diffusion/run_diffusion_policy.py \
    --task evaluate \
    --bc_dir runs/learning/bc_hierarchical \
    --diffusion_checkpoint runs/diffusion/training/diffusion_best.pt \
    --result_output runs/diffusion/evaluation.json \
    --grasp_mode physical \
    --num_envs 1 \
    --episodes 1 \
    --seed 1000 \
    --max_low_steps 5000 \
    --max_iterations 20000 \
    --success_distance 0.05 \
    --shape_iou_threshold 0.75 \
    --max_corrections 2 \
    --settle_seconds 0.5 \
    --final_settle_seconds 3.0 \
    --viz none presets=isaacsim_physx
```

실제 성능 비교 시에는 아래 반복 평가 코드에 정의된
전체 물성 및 물리 환경 설정을 사용한다.

## 8. BC/PPO/Diffusion 성능 비교

동일한 Seed 및 물리 환경 조건에서
세 가지 정책을 반복 실행하여 성능을 비교한다.

```bash
python -m scripts.diffusion.evaluate_diffusion_multi \
    --bc_dir runs/learning/bc_hierarchical \
    --ppo_dir /path/to/ppo_checkpoints \
    --diffusion_checkpoint runs/diffusion/training/diffusion_best.pt \
    --output runs/diffusion/comparison \
    --episodes 10 \
    --start_seed 1000
```

PPO 체크포인트 폴더는 기존 evaluate_multi.py에서 사용하는
파일명 규칙을 따라야 한다.

- high_bc_ppo.zip
- low_bc_ppo.zip
- low_action_bounds.json

각 에피소드는 새로운 Isaac Sim 프로세스에서 실행한다.

### 공통 평가 조건

| 항목 | 설정 |
|---|---|
| 천 크기 | 0.3 m |
| 초기 위치 변화 | ±0.03 m |
| 초기 회전각 변화 | ±30도 |
| 천 밀도 | 180 |
| Young's Modulus | 1000000 |
| Bend Stiffness | 185.1851851852 |
| 천 동적 마찰계수 | 10.0 |
| 천 정적 마찰계수 | 10.5 |
| 테이블 동적 마찰계수 | 0.8 |
| 테이블 정적 마찰계수 | 0.85 |
| 그리퍼 개방 폭 | 0.04 m |
| Press Depth | 0.0 m |
| 모서리 거리 성공 기준 | 0.05 m 이하 |
| IoU 성공 기준 | 0.75 이상 |
| 최대 추가 보정 횟수 | 2회 |
| 안정화 시간 | 0.5초 |
| 추가 최종 안정화 시간 | 3초 |
| 최대 저수준 행동 횟수 | 파지당 5000회 |

### 평가 지표

- 접기 성공률
- 평균 IoU
- 대응 모서리 사이의 평균 거리
- 천 미끄러짐 발생률
- 천 낙하 발생률
- 시간 초과 발생률
- 파지 초기화 실패율
- 들어 올림이 확인된 에피소드 비율

### 평가 결과 저장 구조

runs/diffusion/comparison/
    bc/
        episode_1000.json
        episode_1000.log
        ...
    ppo/
        episode_1000.json
        episode_1000.log
        ...
    diffusion/
        episode_1000.json
        episode_1000.log
        ...
    comparison.json

comparison.json에 세 가지 정책의 종합 평가 결과가 저장된다.

## 9. 테스트 및 검증 결과

```bash
python -m pytest scripts/learning scripts/diffusion -q
```

| 테스트 항목 | 통과 개수 |
|---|---:|
| 기존 BC/PPO | 32 |
| Diffusion 데이터 로더 | 15 |
| Diffusion 모델 | 9 |
| 학습 및 재개 | 3 |
| 추론 에이전트 | 8 |
| 시연 데이터 분석 | 4 |
| 에피소드 연결 | 6 |
| 반복 평가 | 4 |
| 학습 및 추론 통합 | 1 |
| 전체 | 82 |

로컬 CPU 환경에서 전체 82개 테스트를 통과하였다.

검증 완료 항목:

- 시연 데이터 로딩 및 시퀀스 구성
- 그리퍼 개방 행동의 학습 데이터 포함
- Diffusion 모델 학습 및 손실 계산
- 체크포인트 저장 및 학습 재개
- 학습된 모델을 이용한 8차원 행동 생성
- Quaternion 정규화 및 행동 범위 검증
- 파지 및 추가 보정 시 행동 시퀀스 초기화
- 개방 이후 남은 행동 폐기
- 가상 Bridge를 이용한 접기 단계 연결
- 기존 BC/PPO와 동일한 평가 실행 인자 확인
- 학습부터 체크포인트 로딩 및 추론까지 통합 검증

## 10. 향후 실험 및 검증 사항

- 실제 시연 데이터 분석 및 적절한 Horizon 설정
- 전체 시연 데이터를 이용한 Diffusion Policy 학습
- Isaac Sim에서 실제 정책 실행 검증
- 그리퍼 개방 시점 및 천 이동 경로 확인
- BC/PPO/Diffusion 성능 비교
- Diffusion 추론 시간 및 계산 비용 확인

현재 구현은 상태 기반의 경량 Temporal CNN을 사용하는 방식으로,
기존 Diffusion Policy 논문의 모델 구조를 그대로 재현한 것은 아니다.

그리퍼 개방 행동은 이미 학습 데이터에 포함되어 있다.
별도의 그리퍼 손실 가중치 및 EMA는 실제 실험 결과를 확인한 후
필요한 경우 추가한다.

현재까지의 테스트는 로컬 CPU 및 가상 Bridge 기반 검증이며,
실제 Isaac Sim에서의 물리적 동작 및 접기 성능은 아직 검증하지 않았다.

기존 BC/PPO 환경 설정이 변경되는 경우
Diffusion 실행 코드의 환경 설정도 동일하게 동기화해야 한다.

## Common BC/PPO Environment Synchronization

### Policy Contract v3

| Policy | Observation | Action |
|---|---:|---:|
| High-level BC | 33 | 2 |
| Low-level Diffusion | 29 | 8 |

- High-level: add active pair one-hot (2D) and correction flag (1D).
- Low-level: add correction flag (1D).
- Reuse existing demonstration metadata.
- Retrain models because v2 checkpoints are incompatible with v3.

### Common Execution Conditions

- Shared physical grasp executor and bridge.
- Scripted approach, grasp, initial lift and grasp verification.
- One scripted regrasp attempt before starting the low-level policy.
- Start diffusion inference only after successful grasp verification.
- Exclude scripted grasp-check actions from BC and Diffusion training.
- Share the same low-level transition filter across BC and Diffusion.
- Reset diffusion action queue and observation history for each pick.
- Skip unnecessary corrections during approach.
- Maximum low-level steps: 5000.
- Additional terminal settling: 3 seconds.
- Matched evaluation conditions across BC, PPO and Diffusion.

All 123 local tests passed (69 common BC/PPO + 54 Diffusion).
Tests cover scripted grasp handoff, shared dataset filtering,
non-terminal slippage penalties and continued policy execution.
Actual physical behavior and folding performance in Isaac Sim
still require validation.

### Scripted Grasp and Learned Carry

1. High-level BC selects the pick position.
2. The script approaches and closes the gripper.
3. The script settles, lifts and verifies the grasp.
4. On failure, the script retries the grasp once by default.
5. Only a verified grasp starts the low-level policy.
6. The low-level policy carries, folds and releases the cloth.

Existing scripted demonstrations retain detailed phases in
low_level_phase_detail.npy. Grasp-check commands are excluded
during dataset loading without modifying the original data.

The observation and action dimensions remain unchanged.
Low-level policies must be retrained for the new execution boundary.

### Slippage and Drop Handling

- Measure the grasp offset after scripted grasp verification.
- Penalize the first detected slip in each grasp with -5.0.
- Do not terminate or invalidate an episode due to slippage alone.
- Do not repeatedly penalize a persistent slip flag.
- Allow normal carry, release, retreat and fold success after slipping.
- Cloth dropping remains a terminal failure with a -5.0 penalty.
- Record slip events in BC/PPO and Diffusion rollout logs.
- Apply the same reward and termination rules across all three methods.

Physical environment parameters and observation/action dimensions
remain unchanged.


## 4-D Low-Level Action and Stable Normalization

- Observation dimension remains 29.
- Low-level diffusion action dimension is reduced from 8 to 4:
  [x, y, z, gripper].
- Quaternion prediction is removed from the learned action.
- The scripted grasp determines the quaternion for each carry segment.
- The quaternion remains fixed until the next grasp or correction.
- The final IK command remains 8-dimensional.
- Continuous observations use a minimum standard deviation of 0.01.
- Quaternion, gripper, pair index, grasping and correction observations
  are excluded from standardization.
- Existing demonstration data can be reused without modification.
- New low-level diffusion training is required.
- High-level BC and existing low-level BC/PPO remain unchanged.
- Legacy 8-D diffusion checkpoint inference remains supported.

Validation: 170 tests and 74 subtests passed.
Actual Isaac Sim folding performance remains to be evaluated.
