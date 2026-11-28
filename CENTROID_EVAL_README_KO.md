# CLAN 공통 Centroid Evaluation — 사용 안내

## 목적과 고정 평가 조건

기존 `CLAN_Evaluation_Analysis_200k.ipynb`의 평가 기준을 유지합니다. Fixed-200k의 5% Distance(`c05_distance`)와 5% Random(`c05_random`) **각각의 기존 Checkpoint**, 각 모델이 학습한 **190k 필터링 데이터**, 동일한 테스트셋을 사용합니다. **모델 재학습 없음.** `model(x)`의 정규화 전 `(N,64)` 학습 Embedding을 기반으로 Center를 구성하고, 모든 방법에 동일한 `1 - cosine_similarity` 이상 점수를 적용합니다. Oracle은 **학습 라벨만** 사용하는 진단용 비교 방법입니다.

공통 평가 결과는 Overall AUROC, AP, PR-AUC, 33개 공격 유형별 및 평균 AUROC, 고정된 19개 유형의 Original Mean 대비 ΔAUROC입니다. 기존 Checkpoint의 Original Mean을 기준선으로 사용하며, 해당 기준선과 결과가 불일치하면 평가를 중단합니다.

## 1. 파일 배치

다섯 파일을 `train_ciciot.py`와 같은 **GitHub 프로젝트 최상위 폴더**에 둡니다.

```text
CSE310-Group-Project/
├── centroid_eval.py
├── Centroid_Evaluation.ipynb
├── CENTROID_EVAL_README_KO.md
├── CENTROID_EVAL_README_EN.md
├── CENTROID_EVAL_RUN_GUIDE_KO.md
├── train_ciciot.py                  (기존)
├── runs/                           (기존 Checkpoint 및 모델별 학습 NPY)
├── datasets/                       (기존 테스트 데이터)
└── centroid_outputs/               (.npy 방식인 경우에만 생성)
```

`runs/`의 대형 Checkpoint와 데이터셋 NPY를 GitHub에 업로드하지 않습니다. 팀원들의 `.py` 구현은 기존 위치에 두어도 됩니다. 프로젝트 루트에서 Import 가능한 경로만 공유하면 됩니다.

## 2. 팀원 Centroid 코드 연동 — 두 방식 모두 지원

**A. 함수 방식 (`METHODS`)**: 팀원 계산 함수를 `centroid_eval.py`가 직접 호출합니다. 기본 입력은 정규화 전 `(N,64)` NumPy float32 `train_embeddings`입니다. 함수 결과가 **유한한 비영벡터 `(64,)`**이면 `torch.Tensor`/`np.ndarray` 모두 허용됩니다. 함수가 요청하면 `model`, `train_x`, `checkpoint`, `device`, `batch_size`, `seed`도 전달할 수 있습니다. `train_labels`는 Oracle에만 허용됩니다.

```python
METHODS = {
    "unit": "centroids.unit:compute_centroid",  # 가상의 예시; 실제 이름으로 교체
}
METHOD_KWARGS = {
    # "unit": {"option": 1},  # 필요한 경우만; 예시
}
```

**B. 저장 파일 방식 (`SAVED_CENTROIDS`)**: 구현 담당자가 제공한 명령어로 Centroid 생성 스크립트를 **먼저** 실행하고, 각 Checkpoint에 맞는 `.npy` 파일 두 개를 저장한 뒤 Evaluation에 입력합니다. 파일 배열은 **유한한 비영벡터 `(64,)`**여야 합니다.

```python
SAVED_CENTROIDS = {
    "pmac": "centroid_outputs/{model}_pmac.npy",  # 예시
}
```

위 패턴은 자동으로 `centroid_outputs/c05_distance_pmac.npy`와 `centroid_outputs/c05_random_pmac.npy`를 사용합니다. 저장 파일은 해당 Checkpoint와 정확히 대응하는 **필터링된 190k 학습 데이터**로 계산해야 합니다. **한 모델의 Center를 다른 모델에 재사용하지 마세요.**

두 방식은 **방법별로 혼합 가능**하지만, 같은 방법을 양쪽에 중복 등록하면 안 됩니다. 팀원에게는 함수 방식이면 `모듈:함수`·필요 인자, `.npy` 방식이면 **실행 명령어·두 파일 경로**를 요청하면 됩니다. 현재 Notebook의 설정은 팀원 코드가 올라오기 전이므로 **비어 있는 것이 정상**입니다. 설정은 팀원 코드가 확인된 뒤 `1. Settings`에서 한 번 채웁니다.

## 3. Notebook의 정확한 실행 섹션

프로젝트 루트에서 `Centroid_Evaluation.ipynb`를 열고 학교 Jupyter **`Python 3.12 (CSE310)`** 커널을 선택합니다.

1. **1. Settings** — `METHODS`, `METHOD_KWARGS`, `SAVED_CENTROIDS`에 실제 팀원 연동 정보 등록. `RUN_EVALUATION=True` 유지.
2. **2. Preflight** — GPU, Checkpoint-190k 학습 NPY 해시, 테스트 파일, 함수 Import/인자 또는 저장 벡터 검사. **`PREFLIGHT PASSED`를 확인**합니다.
3. **3. Evaluate** — 같은 평가 엔진으로 Distance·Random 전체 Test 평가 및 CSV 저장.
4. **4. Analysis — Overall AUROC** — 전체 AUROC·Macro·AP·PR-AUC 비교표 및 그래프.
5. **5. Analysis — 19 Reversed Attack Types** — 역사적으로 역전된 고정 19개 유형 ΔAUROC 표·히트맵과 33개 유형 상세.

모든 방법을 최종 비교할 때 `EXPECTED_METHODS=("unit", "pmac", "median", "trimmed", "oracle")` 및 `REQUIRE_ALL_METHODS=True`를 유지합니다. **코드나 파일이 준비되지 않은 방법이 있으면 Preflight에서 중단되는 것이 정상입니다.** 전체 비교 완료로 보고하지 마세요.

## 4. 저장 결과와 재조회

새로운 `runs/centroid_comparison_YYYYMMDD_HHMMSS/`에 `summary.csv`, `per_attack.csv`, `reversed19_recovery.csv`, `manifest.json`, `centroids/*.npy`가 저장됩니다. Notebook의 분석을 실행하면 `figures/*.png`도 생성됩니다. 실행 Notebook과 결과 폴더를 함께 보관합니다.

기존 결과만 다시 보려면 **1. Settings**에서 `RUN_EVALUATION=False`, `RESULT_DIR=Path("정확한_기존_결과_폴더")`로 변경하고 나머지 섹션을 실행합니다. 임의로 최신 폴더를 자동 선택하지 않습니다.

## 5. 알아둘 점

- `.py` 엔진과 Notebook은 **같은 평가 엔진**을 사용하며, 각자 독립적으로 AUROC를 계산하지 않습니다.
- Preflight는 함수의 이름/인자와 저장 벡터 형식을 확인합니다. **팀원 알고리즘의 수학적 정확성이나 대규모 GPU 실행 성공을 보장하지는 않습니다.**
- `--skip-reference-check`는 실제 결과 보고에 사용하지 마세요. 추가 함수 방식 CLI 옵션은 `python centroid_eval.py --help`로 확인할 수 있습니다.
- `RUN_EVALUATION=True`에서 새로운 방법이 등록되지 않았는데도 결과를 보려면 임의로 누락 방법을 만들어 넣지 말고 구현 담당자에게 확인하세요.
