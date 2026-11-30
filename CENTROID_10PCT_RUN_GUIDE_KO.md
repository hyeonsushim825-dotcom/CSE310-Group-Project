# 10% Centroid 비교 GPU 실행 안내

이 파일은 5% 평가와 **독립적인 10% 추가 실험용**입니다. 기존 `Centroid_Evaluation.ipynb`, `centroid_eval.py`, 5% 결과 폴더는 수정하지 않습니다.

## 파일 배치

GitHub 프로젝트 최상위 폴더에 다음 **새 파일 2개**를 추가합니다.

- `centroid_eval_10pct.py` — 10% Distance / Random 전용 공통 평가 엔진
- `Centroid_Evaluation_10pct.ipynb` — 10% Settings, Preflight, Evaluate, Analysis, 선택적 5% vs 10% 비교

실행에 필요한 `train_ciciot.py`, 팀원들의 `unit_pmac/`, `geometric_median/`, `angular_trimmed/`, `oracle_centroid/` 등은 기존 프로젝트에 그대로 둡니다.

## 무엇이 달라지나?

| 항목 | 5% (기존) | 10% (추가) |
|---|---|---|
| Checkpoint | `runs/fixed200k_c05_distance_s42/final.pt`, `...c05_random...` | `runs/fixed200k_c10_distance_s42/final.pt`, `...c10_random...` |
| 학습 NPY | 필터링 후 `(190000, 39)` | 필터링 후 **`(180000, 39)`** |
| 원본 학습 라벨 (Oracle 전용) | `datasets/new_contaminated_training_sets/train_5pct_labels.npy` | `datasets/new_contaminated_training_sets/train_10pct_labels.npy` |
| 결과 | `runs/centroid_comparison_날짜시간/` | **`runs/centroid_comparison_10pct_날짜시간/`** |

10% 학습 파일 및 kept indices는 다음 경로를 사용합니다.

- Distance: `runs/filter_fixed200k_c10_distance_s42/train_10pct_distance_s42.npy` 및 `_kept_indices.npy`
- Random: `runs/filter_fixed200k_c10_random_s42/train_10pct_random_s42.npy` 및 `_kept_indices.npy`

10% Original Mean의 이전 AUROC 참고값은 Distance **0.58791**, Random **0.42433**입니다. 이전 `CLAN_Evaluation_Analysis_200k.ipynb`에 기재된 수치이며, 실행 시 허용 오차 0.0005로 확인합니다. 일치하지 않으면 체크포인트·데이터 매칭부터 확인하고 검사를 우회하지 마세요.

## GPU 실행

1. GPU 서버에서 GitHub 최신 코드를 Pull합니다. `git pull --ff-only origin main`을 권장하며, 서버 전용 데이터/Checkpoint를 삭제·초기화하지 마세요.
2. 서버 프로젝트 최상위 폴더에 **`Centroid_Evaluation_10pct.ipynb`와 `centroid_eval_10pct.py`가 함께 있는지** 확인합니다.
3. Notebook 커널은 **Python 3.12 (CSE310)**를 선택합니다.
4. Notebook의 **1. Settings**를 확인합니다. 기존 5% 완료 Notebook과 동일한 Unit / PMAC / Median / Trimmed / Oracle 함수 연결이 입력되어 있습니다. 변경된 구현이 있을 때만 이 부분을 수정합니다. `RUN_EVALUATION=True` 기본값입니다.
5. **2. Preflight**: `c10_distance`와 `c10_random`의 180k 필터링 학습 데이터, 라벨, SHA256, CUDA, 함수 입력을 확인합니다. **통과하지 않으면 Evaluate를 시작하지 마세요.**
6. **3. Evaluate** → **4. Analysis — Overall AUROC** → **5. Analysis — 19 Attack Types Previously Reversed at 5%**를 순서대로 실행합니다. 기존 19개는 **5%에서 역전됐던 고정 집합**이며 10%에서도 역전됐다는 가정은 하지 않습니다.
7. 선택 사항: 5%와 10%를 비교하려면 Settings의 `FIVE_PCT_RESULT_DIR`에 **완료된 5% 결과 폴더의 정확한 경로**를 입력하고 6번 셀을 실행합니다. 5% 재실행은 필요 없습니다. 두 오염 비율의 전체 AUROC뿐 아니라 **각 Original Mean 대비 개선량**도 비교합니다.
8. 10% 결과 폴더, `summary.csv`, `per_attack.csv`, `reversed19_recovery.csv`, `figures/`, 실행 후 저장한 Notebook을 공유합니다.

### 직접 명령 실행 (선택)

```bash
source /home/clean-clan/cse310_chaeyeon/venv312/bin/activate
cd /home/clean-clan/cse310_chaeyeon/CSE310-Group-Project
python centroid_eval_10pct.py --smoke-test
```

단, 이 명령은 **CPU 합성 데이터 점검**으로 실제 GPU/체크포인트 전체 평가를 대신하지 않습니다. 실제 평가는 10% Notebook으로 실행합니다.

## 주의사항

- `final.pt`, 원본 학습 NPY, 테스트 NPY는 **읽기만** 합니다. 재학습하지 않습니다.
- 10% 전용 `centroid_eval_10pct.py`는 원래 5% 엔진의 평가 로직을 그대로 유지하되 Checkpoint/학습/Oracle 라벨 경로와 참고 AUROC, 출력 폴더명을 10%로 바꾼 별도 파일입니다.
- Oracle은 함수 등록 키를 `oracle`로 두며, 학습 라벨만 사용하고 테스트 라벨로 Centroid를 계산하지 않습니다. 원본 200k 라벨에 대해 **10% 해당 필터의 `kept_indices`를 적용해 180k 학습 행과 정렬**합니다.
- `METHODS`에 연결한 함수 방식은 따로 `.npy` 입력을 생성할 필요가 없습니다. 계산한 Centroid는 10% 결과 폴더의 `centroids/`에 자동 저장됩니다.
- `SAVED_CENTROIDS`로 연결하는 경우에도 파일 이름에서 `{model}`이 **`c10_distance` / `c10_random`**으로 치환되도록 설정하고, 정확히 그 Checkpoint로 생성한 `.npy`만 사용하세요.
- `REQUIRE_ALL_METHODS=True`를 유지하여 5개 새 방법 누락을 방지합니다. 일부를 제외하는 비상 부분평가는 최종 비교로 보고하지 않습니다.
- 결과 폴더는 실행 시마다 새로 생성되며 과거 5%/10% 결과를 덮어쓰지 않습니다. 실패한 실행의 일부 CSV는 최종 결과로 사용하지 마세요.
- PMAC 계산 시간·GPU 메모리 측정과 5%의 점수 방향/분포 분석은 별도의 추가 분석 과제입니다. 이 10% Notebook만으로 새로운 원인 분석 또는 PMAC 효율성 실험이 자동 완성되는 것은 아닙니다.

## 검증 상태

Notebook의 셀 문법과 구조, 전용 평가기의 CPU smoke test를 확인합니다. 실제 학교 GPU Checkpoint 및 전체 테스트셋에 대한 10% 최종 결과는 GPU 서버에서 실행한 뒤 검증해야 합니다.
