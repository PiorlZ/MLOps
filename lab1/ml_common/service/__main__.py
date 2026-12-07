"""python -m ml_common.service — один воркер на APP_PORT (8082)."""
from __future__ import annotations

import uvicorn

from ml_common.service.app import app
from ml_common.service.identity import listen_port


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=listen_port(), workers=1)


if __name__ == "__main__":
    main()
