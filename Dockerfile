# syntax=docker/dockerfile:1.7

# --------------------------------------------------------------------------
# Build stage: install dependencies into a virtualenv we can copy wholesale.
# Separating this from the runtime stage keeps compilers and build headers out
# of the shipped image, which is both smaller and a smaller attack surface.
# --------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Requirements first: this layer is cached until the dependency list itself
# changes, so an application edit does not reinstall numpy.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY helioslite ./helioslite
RUN pip install --no-cache-dir --no-deps .

# --------------------------------------------------------------------------
# Runtime stage
# --------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="HeliosLite" \
      org.opencontainers.image.description="Agentic codebase knowledge harness with verifiable citations" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/abhijeetmuneshwar/helioslite"

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HELIOSLITE_HOST=0.0.0.0 \
    HELIOSLITE_PORT=8000

# A non-root user with no login shell and no home directory to write into.
# Running as root inside a container turns a code-execution bug into a host
# escape attempt rather than a contained failure.
RUN groupadd --system --gid 10001 helios \
 && useradd --system --uid 10001 --gid helios --no-create-home --shell /usr/sbin/nologin helios

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=helios:helios helioslite ./helioslite

USER helios

EXPOSE 8000

# Liveness only: readiness is orchestrated by the platform against /readyz.
# A readiness probe here would restart a healthy process whose index is still
# warming, turning a slow start into a crash loop.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/livez', timeout=2).status == 200 else 1)"

ENTRYPOINT ["python", "-m", "helioslite.main"]
