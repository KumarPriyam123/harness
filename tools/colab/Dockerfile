# Google Colab CLI in a Linux container (the CLI supports Linux and macOS only).
# Build: docker build -t colab-cli tools/colab
# Use:   & .\tools\colab\colab.ps1 <colab arguments>
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends openssh-client \
    && rm -rf /var/lib/apt/lists/*
# keyrings.alt: no OS keyring in a container, so the OAuth refresh token is kept in a file on a named Docker volume.
RUN pip install --no-cache-dir google-colab-cli keyrings.alt
ENV PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
WORKDIR /work
ENTRYPOINT ["colab"]
