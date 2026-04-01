
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="FastAPI 추천 서비스 실행")
    parser.add_argument("--artifact-path", type=Path, default=Path("artifacts/recommender.joblib"))
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    os.environ["RECO_ARTIFACT_PATH"] = str(args.artifact_path)

    import uvicorn

    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
