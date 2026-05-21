# VLA0-Gemma4

VLA-0의 text-action 방식을 `google/gemma-4-E2B-it` 백본으로 포팅해 LIBERO에서
학습/평가한 프로젝트입니다.

이 공개용 폴더는 프로젝트 설명, 성능 재현에 필요한 설정/코드/결과 문서를 중심으로
정리한 최소 공유본입니다. 체크포인트, 데이터셋, 생성 비디오, 로그, 대형 third-party
asset은 포함하지 않았습니다.

영문 README: [`README.md`](README.md)

## 핵심 결과

최고 성능 체크포인트 (production winner):

```text
H29 model_26
Backbone: google/gemma-4-E2B-it
Evaluation: LIBERO 4-suite, suite당 50 episode, 총 200 episode
Setting: action_horizon=2, ensemble_prediction=4, generate_action_steps=8
Score: 190/200 = 95.0%
다른 episode pool (shards 0-3, 80 ep) cross-validation: 74/80 = 92.5%
```

| Model | Params | Spatial | Object | Goal | Long10 | Avg |
|---|--:|--:|--:|--:|--:|--:|
| **VLA0-Gemma4 H29 m26** | **2B** | **98.0** | **100.0** | **90.0** | **92.0** | **95.0** |
| VLA0-Gemma4 H25 m21 (이전 best) | 2B | 96.0 | 98.0 | 92.0 | 90.0 | 94.0 |
| VLA-0, Qwen2.5-VL full FT | 3B | 97.8 | 97.0 | 96.2 | 87.6 | 94.7 |
| VLA-0-Smol | 0.5B | 92.2 | 97.2 | 95.6 | 91.2 | 94.1 |
| OpenVLA-OFT | 7B | 95.2 | 94.3 | 91.7 | 86.5 | 91.9 |

요약:

- 2B Gemma-4 백본으로 3B Qwen2.5-VL 기반 VLA-0를 평균 `+0.3pp` 초과했습니다.
- `libero_object`는 50-episode suite에서 `100.0%`를 기록했습니다.
- `libero_10`은 VLA-0보다 `+4.4pp` (`92.0` vs `87.6`) 높습니다.
- 다른 episode pool에서 cross-validation `92.5%` (74/80, `spatial`은 `20/20` perfect).
- 별도 action head 없이 action을 텍스트 토큰으로 출력합니다.

H25 m21 (`94.0%`)은 H29의 직전 단계입니다. H29는 m21에서 더 작은 learning rate
(`2e-6`, 기존의 0.4×)으로 5 epoch 추가 fine-tuning해 얻었습니다.

자세한 수치와 재현 명령은 [`research/RESULTS.md`](research/RESULTS.md)에 있습니다.

## VLA-0 대비 변경점

VLA-0는 로봇 action을 텍스트 토큰으로 표현합니다. 이 프로젝트는 그 인터페이스를
유지하면서 백본과 학습 recipe를 Gemma-4-E2B에 맞췄습니다.

- Backbone: `google/gemma-4-E2B-it`
- Action format: 7-DoF action, dimension별 1000-bin tokenization
- Top run training: full fine-tuning
- Evaluation scope: LIBERO only
- 주요 recipe:
  - gradient clipping `0.3`
  - 단계적 checkpoint resume
  - `whole_action` label masking
  - FlashAttention/SDPA hybrid dispatch
  - evaluation-time temporal ensemble

## 폴더 구성

```text
configs/                  Gemma4/VLA-0 LIBERO 설정
eval/eval_libero.py       LIBERO 평가 entrypoint
rv_train/                 모델, config, 학습 코드
scripts/                  학습/평가/결과 요약 launcher
research/RESULTS.md       성능 수치와 재현 설정
PUBLIC_REPRODUCTION.md    환경 및 재현 노트
SHARE_MANIFEST.md         포함/제외 파일 설명
libs/RoboVerse/           현재 dataloader/eval 경로가 쓰는 compatibility shim
```

제외한 것:

- 모델 체크포인트
- 데이터셋
- 생성 비디오
- 실행 로그
- 전체 LIBERO asset
- 전체 third-party vendor repository

## 설치

Python 3.10 환경을 만든 뒤 프로젝트를 설치합니다.

```bash
PIP_REQ_EXTRAS=gemma,libero pip install --no-build-isolation -e ".[gemma,libero]"
```

벤치마크 타깃은 LIBERO입니다. 다만 현재 VLA-0 코드 경로가 LIBERO dataset loading과
evaluation task discovery에 작은 RoboVerse/LeRobot wrapper를 사용합니다. 환경에
해당 패키지가 없다면 포함된 최소 subset도 설치합니다.

```bash
cd libs/RoboVerse
PIP_REQ_EXTRAS=lerobot pip install --no-build-isolation -e ".[lerobot]"
cd ../..
```

스크립트는 [`scripts/env.sh`](scripts/env.sh)를 source합니다. 기본 출력 위치는
`./.storage`입니다. 별도 storage를 쓰려면 다음처럼 지정합니다.

```bash
export VLA0_STORAGE_ROOT=/path/to/storage
```

또는 env 파일을 지정합니다.

```bash
export VLA0_ENV_FILE=/path/to/vla0-storage.env
```

자세한 환경 변수는 [`PUBLIC_REPRODUCTION.md`](PUBLIC_REPRODUCTION.md)를 보세요.

## H29 m26 평가 재현

체크포인트를 `${VLA0_OUTPUTS_DIR}` 아래에 둡니다. 체크포인트 디렉토리에는 다음이
같이 있어야 합니다.

```text
model_26.pth
model_26/              HF-format model folder와 processor 파일
dataset_stats.pkl
```

suite 하나를 평가하는 예:

```bash
MODEL_PATH=/path/to/model_26.pth \
SUITE_NAME=libero_spatial \
TASK_LIMIT=5 TASK_ID_COUNT=50 SHARD_START=4 SHARD_COUNT=10 \
MAX_PARALLEL=6 NUM_GPUS=2 GPU_IDS=0,1 GPU_WORKERS=6 \
ACTION_HORIZON=2 ENSEMBLE_PREDICTION=4 GENERATE_ACTION_STEPS=8 \
NOT_SKIP_EVALUATED=1 SAVE_VIDEO=0 \
bash scripts/run_gemma4_spatial_sharded_eval.sh
```

다음 4개 suite에 대해 반복합니다.

```text
libero_spatial
libero_object
libero_goal
libero_10
```

결과 요약:

```bash
python scripts/summarize_libero_eval.py /path/to/eval_root
```

## 학습

Top run config:

```bash
CONFIG=configs/vla0_gemma4_full_ft_merged_model14_vla0_recipe_libero.yaml \
bash scripts/train_gemma4_libero.sh
```

최고 성능은 단계적 resume으로 얻었습니다. 정확한 순서와 override는
[`research/RESULTS.md`](research/RESULTS.md)의 "Training Recipe" 섹션에 정리했습니다.

## 라이선스와 출처

이 공유본은 upstream VLA-0의 라이선스 파일을 보존합니다. VLA-0 코드와 VLA-0
LIBERO 모델은 CC BY-NC 4.0으로 공개되어 있으므로, 별도 허가가 없다면 이 패키지는
비상업 용도로 취급해야 합니다.

또한 Apache-2.0인 LeRobot 소스 일부를 포함합니다.
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)와
[`libs/RoboVerse/libs/lerobot/LICENSE`](libs/RoboVerse/libs/lerobot/LICENSE)를
확인하세요. Gemma weights, LIBERO assets, checkpoint는 포함하지 않았습니다.
이 항목들을 재배포하거나 checkpoint 공개, hosted inference, 상업적 사용을 하려면
각 라이선스를 별도로 확인해야 합니다.

VLA-0 recipe를 사용한다면 원 VLA-0 논문을 인용하세요.

```bibtex
@article{goyal2025vla0,
  title={VLA-0: Building State-of-the-Art VLAs with Zero Modification},
  author={Goyal, Ankit and Hadfield, Hugo and Yang, Xuning and Blukis, Valts and Ramos, Fabio},
  journal={arXiv preprint arXiv:2510.13054},
  year={2025}
}
```
