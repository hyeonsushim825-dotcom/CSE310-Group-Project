# Centroid Evaluation — 내일 GPU 실행 담당자용 체크리스트

## 실행 전

GitHub에서 최신 프로젝트 코드를 Pull합니다. `centroid_eval.py`와 `Centroid_Evaluation.ipynb`는 `train_ciciot.py`와 같은 **프로젝트 루트**에 있어야 합니다. Jupyter 커널은 **`Python 3.12 (CSE310)`**을 선택합니다.

**구현 담당자가 알려줘야 하는 정보**

- 함수 방식: 실제 Python Import 경로(`패키지.모듈:함수명`), 필요 인자·하이퍼파라미터
- `.npy` 방식: 해당 Centroid 생성 코드의 실행 명령어, 두 Checkpoint별 저장 경로

**두 방식을 방법별로 섞어도 됩니다.** 내일 새 평가 코드를 작성할 필요는 없고, Notebook의 **1. Settings**에 실제 경로를 한 번 등록하면 됩니다. 업로드된 코드가 없다면 임의로 경로를 추측하지 마세요.

## 순서: Notebook 제목과 완전히 동일

**1. Settings**

- 함수 방식이면 `METHODS`에 `"unit": "실제모듈:실제함수"`처럼 넣습니다. 필요한 추가 값은 `METHOD_KWARGS`에 넣습니다.
- 저장 파일 방식이면 구현 담당자의 **Centroid 생성 명령어부터 실행**합니다. 예: `centroid_outputs/c05_distance_pmac.npy`, `centroid_outputs/c05_random_pmac.npy`가 생성된 다음 `SAVED_CENTROIDS`에 `"pmac": "centroid_outputs/{model}_pmac.npy"`로 등록합니다.
- 같은 방법을 `METHODS`와 `SAVED_CENTROIDS` 둘 다에 넣지 않습니다.
- `RUN_EVALUATION=True`, `DEVICE="cuda"`, `REQUIRE_ALL_METHODS=True`를 유지합니다.

**2. Preflight**

실행하고 **`PREFLIGHT PASSED. Ready to evaluate.`** 출력이 나오는지 확인합니다. CUDA, 실제 Checkpoint/190k 학습 파일 해시, 테스트 파일, 함수 Import/인자 또는 `.npy` `(64,)` 배열을 검사합니다. 오류가 나면 해당 구현 담당자와 경로/입력을 확인하고 **Evaluate로 넘어가지 않습니다.**

**3. Evaluate**

Distance와 Random을 동일한 테스트셋으로 평가합니다. 전체 테스트는 약 700만 행이므로 오래 걸릴 수 있습니다. 성공하면 새 `runs/centroid_comparison_YYYYMMDD_HHMMSS/`에 `summary.csv`, `per_attack.csv`, `reversed19_recovery.csv`, `manifest.json`이 생성됩니다. 기존 Checkpoint를 변경하지 않습니다.

**4. Analysis — Overall AUROC**

Original Mean 및 새 방법의 AUROC·Macro·AP·PR-AUC 비교표와 그래프를 확인합니다.

**5. Analysis — 19 Reversed Attack Types**

기존 19개 유형의 ΔAUROC 표·히트맵과 33개 유형 상세 결과를 확인합니다.

## 실행 완료 후 공유

**실행 완료된 Notebook**, 정확한 `runs/centroid_comparison_.../` 경로, `summary.csv`, `per_attack.csv`, `reversed19_recovery.csv`, `figures/*.png`를 남겨 주세요. 큰 결과 파일은 GitHub에 무조건 올리기보다 팀원에게 별도로 공유하세요.

## 중간에 막히면

- `Missing centroid methods`: 현재 등록된 `METHODS`/`SAVED_CENTROIDS`가 `EXPECTED_METHODS`를 충족하는지 확인
- `ModuleNotFoundError` / `Cannot call`: 실제 함수 파일·경로·함수 Signature·`METHOD_KWARGS` 확인
- `Missing saved centroid` / `Invalid saved centroid`: `.npy` 파일 두 개의 경로, 배열 shape `(64,)`, NaN/Inf 여부 확인
- `Checkpoint/training ... mismatch`: 해당 5% Checkpoint와 정확한 190k 학습 데이터 일치 여부 확인
- `CUDA unavailable`: 커널을 `Python 3.12 (CSE310)`으로 변경
- Original Mean 불일치: 데이터·Checkpoint·점수 방향 확인; 검증 우회하지 않기

**일부 팀원 코드가 준비되지 않으면** `REQUIRE_ALL_METHODS=True` 때문에 Preflight가 중단되는 게 정상입니다. 임의의 Center로 대체하지 말고 미준비 상태를 공유하세요.

기존 결과 조회만 할 때는 **1. Settings**의 `RUN_EVALUATION=False`와 정확한 `RESULT_DIR`을 지정한 뒤 2~5번 섹션을 실행하면 됩니다.
