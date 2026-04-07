"""
FastAPI application for the Rust Coder OpenEnv environment.

This module is the Hugging Face Space entrypoint (see `openenv.yaml` and Docker `CMD`).

Endpoints (provided by OpenEnv `create_app`):
    - POST /reset
    - POST /step
    - GET  /state
    - GET  /schema
    - WS   /ws
"""

import os
import logging

from dotenv import load_dotenv
from openenv.core.env_server.http_server import create_app

from models import RustCoderAction, RustCoderObservation
from server.rust_coder_environment import RustCoderEnvironment

load_dotenv()

_LOG_LEVEL = (os.getenv("LOG_LEVEL") or "INFO").upper()
logging.basicConfig(
    level=getattr(logging, _LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)

app = create_app(
    RustCoderEnvironment,
    RustCoderAction,
    RustCoderObservation,
    env_name="rust_coder",
    max_concurrent_envs=1,
)


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
