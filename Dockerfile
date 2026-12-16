FROM python:3.13-slim

# EXTRAS=deepgram adds the package live speech-to-text needs
ARG EXTRAS=""

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".${EXTRAS:+[$EXTRAS]}"

RUN useradd --system --uid 10001 app
USER 10001

# set last, so a new commit does not rebuild the layers above
ARG REVISION="unknown"
ENV VOICE_HOST=0.0.0.0 PORT=8080 VOICE_REVISION=$REVISION PYTHONUNBUFFERED=1
EXPOSE 8080

HEALTHCHECK --interval=5s --timeout=3s --start-period=5s \
    CMD ["python", "-m", "voice_agent_lab.service", "healthcheck"]

# exec form: the server is process 1 and receives SIGTERM itself
CMD ["python", "-m", "voice_agent_lab.service"]
