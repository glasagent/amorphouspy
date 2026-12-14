# amorphouspy-api service
FROM ghcr.io/prefix-dev/pixi:0.86.0-jammy-cuda-12.9.1

USER root
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    vim \
    procps \
    && apt-get autoremove -y && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# amorphouspy is an editable path dependency in pixi.toml, so its sources and
# pyproject.toml must be present before `pixi install`.
COPY pixi.toml pixi.lock pyproject.toml README.md LICENSE ./
COPY amorphouspy amorphouspy/
COPY amorphouspy_api amorphouspy_api/
RUN pixi install --locked && pixi clean cache --yes

EXPOSE 8000

CMD ["pixi", "run", "--frozen", "serve"]
