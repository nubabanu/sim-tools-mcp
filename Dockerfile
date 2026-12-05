# syntax=docker/dockerfile:1

FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /dist .

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
COPY --from=build /dist /dist
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu /dist/*.whl \
    && rm -rf /dist \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin mcp
USER 10001
ENTRYPOINT ["sim-tools-mcp"]
