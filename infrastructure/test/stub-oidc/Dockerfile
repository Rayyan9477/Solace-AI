# syntax=docker/dockerfile:1.7
# TEST ONLY (MVP-039): the stub OpenID Connect provider of the E2E stack; never deployed.
# Build context: repository root.  docker build -f infrastructure/test/stub-oidc/Dockerfile .
FROM python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30 AS builder
COPY --from=ghcr.io/astral-sh/uv:0.8.2@sha256:a7999d42cba0e5af47ef3c06ac310229c7f29c5314e35902f8353e8e170eeed1 /uv /usr/local/bin/uv
WORKDIR /build
COPY requirements.lock ./requirements.lock
RUN uv venv /opt/venv --python /usr/local/bin/python3.12 \
 && uv pip sync --python /opt/venv/bin/python --require-hashes requirements.lock
COPY docker/entrypoint.sh /build/entrypoint.sh
RUN sed -i 's/\r$//' /build/entrypoint.sh && chmod 0755 /build/entrypoint.sh

FROM python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30 AS runtime
RUN groupadd --gid 1000 appuser \
 && useradd --uid 1000 --gid appuser --create-home --shell /usr/sbin/nologin appuser
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /build/entrypoint.sh /app/docker/entrypoint.sh
WORKDIR /app
COPY infrastructure/test/stub-oidc/app.py ./app.py
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER appuser
EXPOSE 8090
ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["python", "-m", "uvicorn", "--factory", "app:create_app_from_env", "--host", "0.0.0.0", "--port", "8090", "--no-access-log", "--log-level", "warning"]
