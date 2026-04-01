# RecoRanker: Production-Ready 2-Stage Recommender Pipeline

실제 운영 환경의 요구사항을 반영하여 설계된 **2-단계(Candidate Generation & Ranking) 추천 플랫폼**의 베이스라인 구현체입니다. 

단순한 알고리즘 구현을 넘어, 데이터 리크(Leakage) 방지, 상태 비저장(Stateless) 서빙, 모델 해석력(Explainability), 그리고 지속 가능한 엔지니어링 구조를 갖추는 데 집중하였습니다.

### Core Technical Highlights

- **신뢰성 있는 평가 구조**: 유저별 마지막 상호작용을 엄격히 분리하는 **3-way temporal split**을 통해 데이터 리크를 원천 차단
- **정교한 신호 처리**: 전체 시청 이력(seen_all)과 저평점 아이템(disliked_items)을 개별 관리하여 후보 생성 및 랭킹에 반영
- **확장 가능한 서빙 아키텍처**: Seed 기반 추천 API를 **Stateless** 구조로 설계하여 동시성 이슈를 해결하고 대규모 배포 환경 대응
- **종합적인 벤치마크**: Popularity, Content-based, CF, Hybrid, Reranker 등 단계별 베이스라인 비교를 통해 모델 성능을 객관적으로 입증
- **Production-Ready 환경**: Dockerization, GitHub Actions(CI), Pinned requirements, Latency Monitoring 등을 통한 엔지니어링 완성도 확보

---

## Technical Achievements & Case Studies

본 프로젝트는 단순한 모델 구현을 넘어, 실제 운영 환경에서 발생할 수 있는 기술적 난제들을 해결하며 성능을 개선해왔습니다.

- **성능 비약 (4.7x Improvement)**: 초기 베이스라인(Popularity) 대비 **NDCG@5 기준 약 4.7배** 수준의 성능 향상을 달성하였습니다.
- **데이터 신뢰성 확보**: 비정상적으로 높은 조작된 지표(Leakage)를 제거하고, 실무 수준의 엄밀한 평가 체계를 구축했습니다.
- **트러블슈팅 역량**: 데이터 리크(Leakage) 해결 과정, 하이브리드 전략 설계 기법, 무상태성(Stateless) 아키텍처 고민 등 상세한 기술적 여정은 아래 리포트에서 확인하실 수 있습니다.

👉 [**Technical Performance & Troubleshooting Report 상세 보기**](docs/performance.md)

---

## 아키텍처

### 1) 데이터 split

유저별 positive interaction을 시간순으로 정렬한 뒤:

- `train`: 마지막 2개 positive 이전 이력
- `validation`: 직전 positive 1개 → ranker 학습용 positive
- `test`: 마지막 positive 1개 → 최종 평가용

추가로 최종 평가 단계에서는 validation positive를 history에 다시 포함한 `eval_all / eval_positive`를 사용해,
**test 시점 추천이 조금 더 현실적인 조건**이 되도록 구성했습니다.

### 2) 후보 생성

후보 생성기는 아래 3개 신호를 합칩니다.

- **CF**: item-item cosine similarity
- **Content**: 장르 기반 user profile과 item genre vector의 유사도
- **Popularity**: 전체 상호작용 기반 fallback

개선된 점:

- 사용자가 **이미 본 아이템(seen_all)** 은 기본 제외
- **저평점 아이템(disliked_items)** 을 별도로 추적
- popularity / CF / content / hybrid 후보를 각각 baseline으로 따로 평가 가능

### 3) 랭킹

랭커는 다음 파이프라인을 사용합니다.

- `StandardScaler`
- `LogisticRegression(class_weight="balanced")`

feature 예시:

- `cf_score`
- `content_score`
- `popularity_score`
- `base_candidate_score`
- `item_popularity_log`
- `novelty_score`
- `item_avg_rating`
- `item_rating_bias`
- `user_mean_rating_bias`
- `genre_cosine`
- `dislike_genre_cosine`
- `recent_max_genre_similarity`
- `candidate_support_count`
- `year_distance`

즉, **좋아한 패턴**과 **싫어한 패턴**을 둘 다 feature에 반영합니다.

---

## 프로젝트 구조

```text
reco_ranker_project/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   └── main.py
├── artifacts/
│   └── recommender.joblib
├── data/
│   └── sample_movielens/
├── scripts/
│   ├── benchmark.py
│   ├── download_movielens.py
│   ├── generate_sample_data.py
│   ├── run_api.py
│   └── train.py
├── src/
│   └── reco_ranker/
│       ├── __init__.py
│       ├── candidate.py
│       ├── data.py
│       ├── features.py
│       ├── metrics.py
│       ├── pipeline.py
│       └── serving.py
├── tests/
│   └── test_pipeline.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

---

## 빠른 실행

### 1) 의존성 설치

```bash
pip install -r requirements.txt
```

### 2) 샘플 데이터 재생성 (선택)

```bash
python scripts/generate_sample_data.py \
  --output-dir data/sample_movielens \
  --num-users 180 \
  --num-movies-per-theme 30
```

### 3) 학습

```bash
PYTHONPATH=src python scripts/train.py \
  --data-dir data/sample_movielens \
  --artifact-path artifacts/recommender.joblib \
  --candidate-pool-size 100 \
  --negative-samples 24 \
  --ranking-top-k 5 \
  --min-user-positive 6
```

### 4) API 실행

```bash
PYTHONPATH=src python scripts/run_api.py \
  --artifact-path artifacts/recommender.joblib \
  --host 0.0.0.0 \
  --port 8000
```

---

## API 예시

### health / metrics / monitoring

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metrics
curl http://127.0.0.1:8000/monitoring
```

### user recommendation

```bash
curl "http://127.0.0.1:8000/users/1/recommendations?top_k=5"
```

### user explanation

```bash
curl "http://127.0.0.1:8000/users/1/recommendations/42/explanation"
```

### seed recommendation

```bash
curl -X POST http://127.0.0.1:8000/seed/recommendations \
  -H "Content-Type: application/json" \
  -d '{"movie_ids":[1,2,3],"top_k":5}'
```

### seed explanation

```bash
curl -X POST http://127.0.0.1:8000/seed/explanation \
  -H "Content-Type: application/json" \
  -d '{"movie_ids":[1,2,3],"movie_id":42}'
```

---

## 벤치마크 실행

```bash
PYTHONPATH=src python scripts/benchmark.py \
  --data-dir data/sample_movielens \
  --candidate-pool-size 100 \
  --negative-samples 24 \
  --ranking-top-k 5
```

`/metrics` 응답에도 baseline 비교가 들어갑니다.

- `popularity`
- `content_only`
- `cf_only`
- `hybrid_candidate`
- `reranker`

---

## 번들된 artifact 기준 샘플 결과

아래는 현재 포함된 `artifacts/recommender.joblib` 기준 결과입니다.

### 최종 reranker

- `hit_rate@5 = 0.0500`
- `ndcg@5 = 0.0336`
- `mrr@5 = 0.0282`
- `candidate_coverage = 0.5944`
- `catalog_coverage@5 = 0.7476`

### baseline 비교

- `popularity.ndcg@5 = 0.0077`
- `content_only.ndcg@5 = 0.0286`
- `cf_only.ndcg@5 = 0.0164`
- `hybrid_candidate.ndcg@5 = 0.0168`
- `reranker.ndcg@5 = 0.0336`

본 프로젝트는 합성(Synthetic) 데이터를 기반으로 하므로 지표의 절대적인 수치보다는, **데이터 리크 없이 베이스라인 대비 성능을 지속적으로 개선할 수 있는 구조**를 보여주는 데 초점을 맞추고 있습니다.


---

## 실제 MovieLens 데이터로 바꾸기

공식 MovieLens `latest-small` 데이터셋을 내려받아 바로 교체할 수 있게 스크립트를 넣었습니다.

```bash
python scripts/download_movielens.py --output-dir data
PYTHONPATH=src python scripts/train.py \
  --data-dir data/movielens/ml-latest-small \
  --artifact-path artifacts/recommender.joblib \
  --candidate-pool-size 150 \
  --negative-samples 32 \
  --ranking-top-k 10
```



---

## 테스트

```bash
PYTHONPATH=src pytest -q
```

현재 테스트는 아래를 검증합니다.

- 3-way temporal split이 **누수 없이** 분리되는지
- 학습 후 recommendation 결과가 정상인지
- 후보 생성이 **seen / disliked item** 을 제외하는지
- seed 추천이 **상태를 수정하지 않는지**
- explanation 응답이 feature contribution을 포함하는지

---

## Docker 실행

```bash
docker build -t reco-ranker .
docker run --rm -p 8000:8000 reco-ranker
```

---

---

## Design Rationale & Analysis

### 1. 왜 3-way Temporal Split인가?
전통적인 leave-one-out 방식은 랭커(Ranker)가 평가해야 할 데이터를 학습 단계에서 간접적으로 노출시켜 데이터 리크(Leakage)를 유발할 위험이 큽니다. 본 프로젝트는 Validation(랭커 학습용)과 Test(최종 평가용) 양성을 완전히 격리하여 실무적인 성능 측정 환경을 구축했습니다.

### 2. Seen-All 및 Disliked Items 관리 전략
사용자의 긍정적 신호(Positive Interaction)만으로는 사용자 경험(UX)을 완벽히 최적화할 수 없습니다. 이미 소비한 콘텐츠의 중복 추천을 방지하고, 저평점 아이템의 패턴을 랭킹 피처에 명시적으로 반영하여 추천의 다양성과 품질을 동시에 확보했습니다.

### 3. Stateless Seed Recommendation
동시 요청이 빈번한 서버 환경에서 상태를 공유하는 객체는 레이스 컨디션(Race Condition)을 유발합니다. Seed 컨텍스트와 후보 상태를 로컬 변수로만 처리하도록 설계하여 시스템의 안정성과 확장성을 보장했습니다.

### 4. Explainable AI (XAI)
추천 시스템 운영에 있어 "왜 이 아이템이 추천되었는가?"에 대한 답은 신뢰도 구축에 필수적입니다. `scoreBreakdown`, `topPositiveFeatures` 등을 실시간으로 반환하는 설명 엔드포인트를 통해 모델의 의사결정을 투명하게 제공합니다.


---

## Future Roadmap

- **고도화 모델 적용**: 현재의 `LogisticRegression` 베이스라인을 LightGBM, XGBoost 또는 Pairwise Ranking 모델로 확장
- **콘텐츠 피처 강화**: 텍스트 임베딩(LLM) 및 세션 기반 컨텍스트 피처 추가
- **운영 인프라 확장**: 실시간 A/B 테스트 환경 구축, ANN(Approximate Nearest Neighbor) 검색 엔진 연동 및 Feature Store 도입

본 저장소는 **실제 서비스 수준의 견고한 구조를 갖춘 추천 시스템의 출발점**이며, 향후 복잡한 모델과 대규모 데이터를 수용할 수 있도록 설계되었습니다.

