# geopolars publishes no linux/arm64 wheel, so arm64 compiles one from the sdist.
# Runs on the build host's own architecture and cross-compiles: building Rust
# under QEMU would take far longer. The result is abi3 (cp38+), like the PyPI
# wheels, so the Python 3.11 here does not have to match the runtime's. Rust is
# held at 1.65: geopolars' 2022 lock file does not compile on 1.70.
# On amd64 /wheels stays empty and the PyPI wheel from pixi.lock is used.
FROM --platform=$BUILDPLATFORM python:3.11-slim-bookworm AS geopolars-wheel
ARG BUILDARCH
ARG TARGETARCH
RUN set -eu; mkdir -p /wheels; \
    if [ "$TARGETARCH" = "arm64" ]; then \
        packages="build-essential cmake protobuf-compiler curl ca-certificates"; \
        if [ "$BUILDARCH" != "arm64" ]; then \
            packages="$packages gcc-aarch64-linux-gnu g++-aarch64-linux-gnu"; \
        fi; \
        apt-get update; \
        apt-get install -y --no-install-recommends $packages; \
        curl -sSfL https://sh.rustup.rs | sh -s -- -y --profile minimal \
            --default-toolchain 1.65.0 --target aarch64-unknown-linux-gnu; \
        pip install --no-cache-dir "maturin>=0.13,<0.14"; \
        mkdir /src; \
        curl -sSfL -o /src/geopolars-0.1.0a4.tar.gz \
            https://files.pythonhosted.org/packages/29/21/e9ee286d3b903451df084ca43a49be155678b6020154f95bc269282752ec/geopolars-0.1.0a4.tar.gz; \
        echo "ae09588631fbebd8a3746b033c603e402d4b10ea82a925c5315bd130538508e9  /src/geopolars-0.1.0a4.tar.gz" | sha256sum -c -; \
        tar -xzf /src/geopolars-0.1.0a4.tar.gz -C /src; \
        cd /src/geopolars-0.1.0a4; \
        export PATH="/root/.cargo/bin:$PATH"; \
        export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc; \
        maturin build --release --locked --target aarch64-unknown-linux-gnu \
            --compatibility off --out /wheels; \
    fi

# Build stage: pixi manages all deps (conda-forge + PyPI)
# linux/amd64 and linux/arm64 — keep in step with platforms in pixi.toml
FROM ghcr.io/prefix-dev/pixi:latest AS build
ARG TARGETARCH
WORKDIR /app

COPY pyproject.toml pixi.lock pixi.toml README.md ./

# Stub agrigee_lite package so heavy pixi install layer caches even when source changes.
# pip editable install only needs the directory to exist at install time.
RUN mkdir -p agrigee_lite && touch agrigee_lite/__init__.py
COPY --from=geopolars-wheel /wheels /wheels
RUN set -eu; \
    if [ "$TARGETARCH" = "arm64" ]; then \
        pixi install --frozen -e mcp --skip geopolars; \
        python_bin=/app/.pixi/envs/mcp/bin/python; \
        site=$("$python_bin" -c "import sysconfig; print(sysconfig.get_paths()['platlib'])"); \
        "$python_bin" -m zipfile -e /wheels/geopolars-*.whl "$site"; \
    else \
        pixi install --frozen -e mcp; \
    fi

# Overwrite stub with real source (entry points already registered by pixi install above)
COPY agrigee_lite/ ./agrigee_lite/

# Runtime stage: slim image with only the env + source
FROM debian:bookworm-slim
WORKDIR /app

COPY --from=build /app/.pixi/envs/mcp /app/.pixi/envs/mcp
COPY agrigee_lite/ ./agrigee_lite/

ENV PATH="/app/.pixi/envs/mcp/bin:$PATH"

# ---------------------------------------------------------------------------
# GEE credentials — pass at runtime, never bake into image:
#   docker run -v /host/sa.json:/secrets/sa.json:ro \
#              -e GEE_KEY=/secrets/sa.json ...
#   GEE_KEY_MULTIPLE_ACCOUNTS: comma-separated paths for multiple accounts
# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
ENV AGL_HOST="0.0.0.0"
ENV AGL_PORT="8000"
ENV AGL_MCP_PORT="8001"

# ---------------------------------------------------------------------------
# Performance tuning — all optional, defaults match config.py
# ---------------------------------------------------------------------------
ENV AGRIGEE_MAX_PARALLEL_DOWNLOADS="40"
ENV AGRIGEE_AIMD_INITIAL_DOWNLOADS="40"
ENV AGRIGEE_AIMD_SUCCESS_STRIDE="5"
ENV AGRIGEE_EE_INTERACTIVE_CONCURRENCY="40"
ENV AGRIGEE_EE_QPS="100"
ENV AGRIGEE_EE_BATCH_CONCURRENCY="2"
ENV AGRIGEE_SITS_CHUNKSIZE="10"
ENV AGRIGEE_MAX_RETRIES_PER_CHUNK="8"
ENV AGRIGEE_MAX_URL_WORKERS="10"
ENV AGRIGEE_AIOHTTP_TIMEOUT_SECONDS="600"
ENV AGRIGEE_USE_UVLOOP="true"
ENV AGRIGEE_EE_HIGH_VOLUME_ENDPOINT="https://earthengine-highvolume.googleapis.com"

EXPOSE 8000 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${AGL_PORT}/health')"

# Runs the REST API and the MCP server side by side. The MCP server runs in
# sidecar mode (--api-base-url), proxying to the API over HTTP instead of
# opening its own Earth Engine/cache/job-store state — the DuckDB cache file
# only tolerates one process at a time, and job state must live in a single
# place for `get_job`/`download_job_result` to see what other tools created.
# `wait -n` exits as soon as either process dies so the container restarts cleanly.
CMD ["bash", "-c", "agl_api --host ${AGL_HOST} --port ${AGL_PORT} & agl_mcp --transport http --host ${AGL_HOST} --port ${AGL_MCP_PORT} --api-base-url http://127.0.0.1:${AGL_PORT} & wait -n"]
