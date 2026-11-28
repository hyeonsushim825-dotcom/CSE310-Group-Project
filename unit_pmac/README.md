# Unit Direction Center와 PMAC-CLAN 실험

Fixed 200k 실험의 기존 `final.pt`를 고정하고, 같은 테스트 행에 대해 Original Mean, Unit Direction Center, Paired-Mask Angular Center(PMAC) 점수를 비교한다. 기본 실행은 **5% Distance → 5% Random** 순서다. 학습과 필터링은 이미 완료된 결과를 사용한다.

## 팀 공통 Notebook의 1. Settings

Unit Direction Center와 PMAC-CLAN은 모두 **1번 함수 호출 방식**이다. 학교 서버에서 팀 저장소의 최신 `main`을 pull하고, 프로젝트 최상위의 `Centroid_Evaluation.ipynb`를 `Python 3.12 (CSE310)` 커널로 연다. 프로젝트 루트에 `centroid_eval.py`가 함께 있어야 한다. [팀 공통 실행 가이드](../CENTROID_EVAL_RUN_GUIDE_KO.md)

`1. Settings`에서 기존 `METHODS` 선언 아래에 다음을 추가한다. 다른 팀원의 등록값과 함께 사용할 수 있다.

```python
METHODS.update({
    "unit": "unit_pmac.api:unit_direction_center",
    "pmac": "unit_pmac.api:pmac_center",
})
```

두 방법은 `METHODS`에만 등록한다. 이 둘의 `METHOD_KWARGS`와 `SAVED_CENTROIDS`에는 추가할 항목이 없다. 공통 평가기가 Distance와 Random 각각의 `train_embeddings`를 `embeddings`에 연결하고, PMAC에는 같은 순서의 `train_x`, 해당 checkpoint의 `model`, 공통 `BATCH_SIZE`(기본 1,024)도 넘긴다.

모든 팀 방법을 등록한 뒤 **Settings → Preflight → Evaluate → Analysis — Overall AUROC → Analysis — 19 Reversed Attack Types** 순서로 실행한다. 두 방법의 중심은 Evaluate에서 계산되므로 별도 파일을 미리 만들 필요가 없다. 결과는 공통 실행 폴더의 `summary.csv`, `per_attack.csv`, `reversed19_recovery.csv`에서 확인한다.

### 함수 경로와 인자

저장소 루트에서 아래 두 함수를 import한다. 공통 평가의 기본 입력은 해당 checkpoint의 **정규화 전 `model(x)` 학습 임베딩**이다. **두 함수 모두 최종 중심 하나를 `numpy.ndarray`, `float32`, `(64,)`로 반환한다.**

| 함수 | 입력 | 설정 |
|---|---|---|
| `unit_direction_center(embeddings)` | 원본 학습 projection `(N, 64)` | 별도 하이퍼파라미터 없음 |
| `pmac_center(embeddings, *, train_x, model, batch_size=1024)` | 같은 projection, 같은 순서의 scaled 학습 입력 `(N, 39)`, 해당 checkpoint의 PyTorch 모델 | `batch_size`는 입력 변형을 다시 인코딩할 때의 배치 크기. 기본 1,024 |

`embeddings`와 `train_x`는 NumPy 배열 또는 PyTorch Tensor를 받을 수 있다. 두 5% 조건에서 각각 해당 checkpoint와 실제로 그 모델이 학습한 190,000행을 사용한다. 같은 학습 배열에서 순서를 유지하여 `model.eval()`로 원본 임베딩을 먼저 구한다. 학습 파일을 읽는 쪽에서 checkpoint의 `metadata["data_sha256"]`와 파일 지문을 대조할 수 있다. 아래의 독립 실행 명령은 이 대조를 자동으로 수행한다.

직접 호출할 때의 함수 형식은 아래와 같다. `load_trained_model()`은 모델을 평가 모드로 돌려준다. PMAC은 전달받은 원본 임베딩을 재사용하고, 입력 특성을 바꾼 행에만 같은 모델을 적용한다. 모델이 올라간 CPU 또는 GPU를 자동으로 사용한다.

```python
from unit_pmac.api import unit_direction_center, pmac_center

unit = unit_direction_center(train_embeddings)
pmac = pmac_center(train_embeddings, train_x=X_train, model=model)
```

학습 라벨은 두 함수의 입력에 포함되지 않는다. Oracle Clean Centroid는 학습 라벨을 사용하는 팀의 별도 원인 분석으로 기록한다. 두 필터 조건은 각각 자기 Original Mean과 비교하고, 모든 방법에 같은 테스트 행·라벨과 `1 - cosine_similarity`를 적용한다.

### PMAC의 고정 하이퍼파라미터

공통 평가에서는 `train_x`와 `model`을 추가로 전달하면 된다. 아래 값은 축소 실험과 동일하게 고정되어 있으며 테스트 결과로 선택하지 않는다.

| 항목 | 기본값 |
|---|---|
| 학습 행 분할 | 행 해시 기준 약 80%로 중심 적합, 약 20%로 비라벨 채택 검사. 완전 중복 행은 같은 쪽에 할당 |
| 마스크와 반복 | 각 뷰의 특성 4개 교체(세 열을 공유), 균등 교체값 `[-1.7, 1.7]`. 입력 반응 `R=8`, 임베딩 계산용 `K=2`쌍 |
| 가중과 중심 보정 | 원본 신뢰도 하한 0.25, MAD 배율 1.4826·스케일 하한 0.02, hit 가중치 0.1·sham 가중치 0.9 × 원본 신뢰도, 음성 항 계수 0.25, 최대 회전 15° |
| 채택 규칙 | 일반 증강은 특성별 확률 0.1. 4개 블록 모두 32행 이상이고 3개 이상에서 평균 margin 증가 ≥0.005이며 원본 유사도 하위 10% 분위수 변화 ≥−0.02 |
| 난수 재현 | 입력 반응은 10,000행 블록마다 `4200 + 블록번호`, 임베딩 마스크는 1,024행 블록마다 `24000 + 블록번호`, 채택 검사는 `71042`. 이 블록들과 GPU 추론 배치는 독립 |

채택 기준 미달이면 `pmac_center`는 적합용 행의 단위 방향 중심(`unit_fit`)을 반환한다. 이는 전체 행의 `unit_direction`과 별도 기준이다. 분할이 비었거나 중심 방향을 정의할 수 없으면 직접 호출은 사유를 담은 `ValueError`를 낸다. 독립 실행 시에는 이 상태와 채택 진단을 `fit.json`에서 볼 수 있다.

## 개별 검증용 독립 실행 (선택)

이 폴더가 팀 저장소의 `train_ciciot.py`와 같은 위치에 있어야 한다. 기존 평가 노트북을 실행했던 CUDA Python 환경을 활성화한 뒤 저장소 루트에서 실행한다. 학습 환경의 PyTorch·NumPy와 평가 환경의 scikit-learn을 사용한다.

```bash
cd ~/cse310_chaeyeon/CSE310-Group-Project
python -m unit_pmac.run
```

기본값은 `--models c05_distance c05_random --device cuda --batch-size 1024`다. 첫 줄에 새 결과 디렉터리의 절대경로가 표시된다. 마지막 `Finished`와 각 모델 폴더의 `evaluation_summary.csv`를 확인한다. 기존 평가의 test NPY 세 개를 아래 경로에서 읽는다.

| 입력 | 기본 경로 또는 선택 규칙 |
|---|---|
| Distance checkpoint | `runs/fixed200k_c05_distance_s42/final.pt` |
| Random checkpoint | `runs/fixed200k_c05_random_s42/final.pt` |
| 중심을 계산할 학습 X | 각 checkpoint의 `metadata.args.train_npy`. 필터 결과 기본 위치는 `runs/filter_fixed200k_c05_distance_s42/train_5pct_distance_s42.npy`와 `runs/filter_fixed200k_c05_random_s42/train_5pct_random_s42.npy` |
| 공통 테스트 X·y·유형 | `datasets/evaluation/test_X_scaled.npy`, `test_y_binary.npy`, `test_attack_types.npy` |

두 필터 모델에 대응하는 **각각의 190,000 × 39** 배열을 사용한다. 프로그램이 체크포인트의 `data_sha256`과 학습 파일의 SHA-256, `used_shape`를 대조한다. 평가에는 기존 학습 scaler와 같은 열 순서로 준비한 테스트 NPY가 필요하다. 클래스 규칙은 정상 0, 공격 1이고, 세 파일의 행 순서가 서로 일치해야 한다. 학습 라벨은 입력으로 받지 않는다.

### 실행 옵션

```bash
# 개별 실험에서 중심을 별도로 보관할 때 사용한다. 두 5% 모델을 한 번에 처리한다.
python -m unit_pmac.run --fit-only --out runs/unit_pmac_centers_v1

# 특정 조건에서 Unit Direction Center와 Original Mean만 비교한다.
python -m unit_pmac.run --models c05_distance --unit-only

# 추론 메모리가 부족하면 한 번에 인코딩하는 행 수를 줄인다.
python -m unit_pmac.run --models c05_random --batch-size 256
```

추가 조건은 `clean`, `c05`, `c10`, `c10_distance`, `c10_random`이다. `--eval-dir`은 테스트 파일 세 개가 들어 있는 디렉터리다. 체크포인트나 학습 파일을 옮겼으면 `--models`를 하나만 지정한 뒤 `--checkpoint` 또는 `--train-npy`로 새 파일 위치를 준다. 예를 들어 학습 파일이 저장소의 `datasets/filtered`로 이동했다면 다음처럼 실행한다.

```bash
python -m unit_pmac.run --models c05_distance \
  --train-npy datasets/filtered/train_5pct_distance_s42.npy
```

## 독립 실행에서 비교하는 중심

| 결과 키 | 중심을 계산하는 방법 |
|---|---|
| `original_mean` | 해당 `final.pt`에 저장된 기존 raw projection 평균을 그대로 채점한다. 이미 계산한 학습 projection 평균과의 차이는 진단값으로도 기록한다. |
| `unit_direction` | 전체 학습 행의 `model(x)` projection을 행마다 길이 1로 만든 다음 평균을 구하고, 그 평균의 방향을 사용한다. 마지막 짧은 배치도 행 수에 맞춰 반영한다. |
| `unit_fit` | PMAC이 후보 중심을 만드는 데 쓴 약 80%의 학습 행으로 계산한 Unit Direction Center. **PMAC의 추가 효과를 비교할 기준**이다. |
| `pmac` | 같은 80%에서 짝지은 특성 교체 반응으로 중심을 보정한다. 남은 약 20%에서 비라벨 채택 조건을 통과하면 후보를 사용하고, 그 외에는 `unit_fit`을 사용한다. |

모든 점수는 **`1 − cosine_similarity(model(x), center)`**이며 클수록 공격으로 의심한다. `model(x)`는 팀 모델의 64차원 projection이다. 각 checkpoint에서 테스트 입력을 한 번 통과시켜 모든 중심을 같은 임베딩으로 채점한다. `--batch-size`는 추론용이다. PMAC의 의미 있는 난수 묶음과 시드는 기존 축소 실험대로 코드에 고정되어 있다.

`fit.json`에서 `pmac.status`를 확인한다. `accepted`는 후보 채택, `fallback_to_unit_fit`은 단위 중심으로 복귀했다는 뜻이다. 후자에서는 `pmac`과 `unit_fit`의 점수·AUROC가 같아야 한다. 비교용 부분집합이나 중심 방향을 정의할 수 없는 경우에는 `unavailable`과 이유를 기록하고 계산 가능한 중심만 저장한다. 이 절차에서 테스트 라벨은 최종 평가에만 사용한다.

## 독립 실행의 출력과 5% 성능 하락 분석

`runs/centroid_comparison_<시간>/<모델명>/`에 다음 파일이 생긴다. `--out`으로 지정한 경로는 새 디렉터리여야 한다. 중간에 멈춘 모델의 결과는 `.partial`에 남고, 완료된 모델의 폴더에는 해당 접미사가 없다. 한 모델만 다시 실행할 때는 `--models`와 새 출력 경로를 사용한다.

| 파일 | 확인할 내용 |
|---|---|
| `centers.npz`, `fit.json` | 중심 벡터, checkpoint·학습 파일 SHA-256, 사용한 행 수, 기존 중심 재계산 오차, PMAC 채택 여부와 블록별 판정값 |
| `evaluation_summary.csv` | 전체 AUROC, Original Mean 대비 변화량, Average Precision, 사다리꼴 PR-AUC, 공격 유형별 AUROC의 단순평균 |
| `per_attack_auroc.csv` | 유형별 AUROC와 같은 checkpoint·유형의 Original Mean 대비 변화량(`delta_auroc_vs_original`). `previously_inverted_5pct`가 기존에 공통으로 역전된 19개 유형을 표시한다. |
| `group_auroc.csv` | 해당 19개 유형 및 나머지 유형을 각각 전체 정상과 비교한 pooled AUROC, 같은 그룹의 Original Mean 대비 변화량과 행 수 |
| `scores/<중심>_test.npy` | 기존 테스트 행 순서 그대로 저장한 float32 점수. 다른 팀원 방법과 같은 행에서 비교 가능 |

상위 폴더의 `settings.json`에 장치·배치 크기·버전·테스트 파일 지문을 남긴다. 기본 2개 모델에서 4개 중심의 전체 점수를 저장하면 약 214 MiB가 필요하다. 같은 데이터와 checkpoint이면 먼저 `original_mean` AUROC가 기존 **Distance 0.01543, Random 0.01619**와 맞는지 확인한다. 차이가 크면 `fit.json`의 checkpoint·학습 지문과 `settings.json`의 테스트 지문을 기존 평가 `manifest.json`에 대조한다. 기존 manifest의 `test X`, `test y`, `test types` 및 모델 지문과, 학습 NPY에 대해서는 해당 checkpoint의 `metadata.data_sha256`을 사용한다.

5% 원인 분석에서는 전체 AUROC와 함께 `group_auroc.csv`의 `previously_inverted`(기존 19개), `other_attacks`(기존 14개)를 본다. 같은 checkpoint에서 팀의 Oracle 결과도 이 두 그룹에 대해 비교하면 정상 행으로만 중심을 계산했을 때 어디에서 회복되는지 볼 수 있다.

## 예전 Fixed-200k 분석 노트북에서 저장한 중심 불러오기 (선택)

이 예시는 별도 검산을 위해 `CLAN_Evaluation_Analysis_200k.ipynb`를 사용할 때 적용한다. 위 `--fit-only --out runs/unit_pmac_centers_v1` 명령으로 중심을 저장하고, 해당 노트북에서 모델·데이터·`metrics` 정의 셀 실행 후 아래를 추가한다. 상대경로는 `ROOT` 기준이다.

```python
name = "c05_distance"  # 또는 "c05_random"
model, ckpt = load_trained_model(MODELS[name][2], device=DEVICE)
path = ROOT / "runs/unit_pmac_centers_v1" / name / "centers.npz"

with np.load(path, allow_pickle=False) as centers:
    for method in centers.files:
        scores = anomaly_scores(model, X_test, centers[method], DEVICE, BATCH_SIZE)
        overall, per_type = metrics(y_test, scores, test_types)
        print(name, method, overall["overall_auroc"])
```

`VAL_X`, `VAL_Y`가 준비되어 운영 임계값·FPR·TPR까지 구할 때도 동결된 같은 중심을 기존 노트북의 validation 절차에 전달한다.

## 검증

```bash
OMP_NUM_THREADS=1 python -m unittest -v unit_pmac.test_centers
```

테스트는 공통 함수의 NumPy·Tensor 입력과 `(64,)` 출력, 중복 행 분할·PMAC 채택 규칙, 동점이 있는 유형별 AUROC와 기준 대비 변화량을 검사한다. 팀 학습기로 생성한 64차원 CPU 검증용 checkpoint를 이용해 직접 import한 중심과 CLI가 저장한 중심도 대조한다. 작은 학습은 이 테스트 명령에만 들어 있다.

5% 혼합 배열에 팀 훈련·필터 코드를 적용해 만든 CPU 검증용 checkpoint 두 개로 공통 평가기와 독립 실행을 대조했다. Distance와 Random 각각 190,000개 학습 행으로 얻은 Unit·PMAC 중심과 검증용 테스트 3,007행의 이상 점수가 두 실행에서 일치했다. 기존 축소 실험의 PMAC 구현과도 수치를 대조했고, 팀이 보관한 원점수 6,999,159행씩으로 기존 두 모델의 전체 및 33개 유형별 AUROC를 재현했다. 학교의 200-epoch `final.pt`에 대한 새 중심의 AUROC는 서버에서 `Centroid_Evaluation.ipynb`를 실행해 확인한다.
