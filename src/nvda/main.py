"""Service entry point: validates configuration, starts the agent listener
automatically, then serves the REST API on port 8000."""
from __future__ import annotations

import logging
import os
import sys

import uvicorn

from .agent import Agent
from .api import create_app
from .config import ConfigError, load_settings


def main() -> int:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    log = logging.getLogger("nvda.main")
    try:
        settings = load_settings()
    except ConfigError as e:
        log.error("configuration error: %s", e)
        return 2
    log.info("starting with %s", settings.redacted())
    agent = Agent(settings)
    agent.start()
    uvicorn.run(create_app(agent), host="0.0.0.0", port=settings.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
