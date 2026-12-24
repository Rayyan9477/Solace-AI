# syntax=docker/dockerfile:1.7
# solace/sops-tools: the pinned sops and age, and the Python packages of deploy/render_secrets.py (D-07, WS-03.8).
#
#   docker build -f deploy/sops/Dockerfile -t solace/sops-tools .        (from the repository root)
#
# It holds no repository code, no SOPS file and no key. Mount the repository read-only at /src, run it with
# --network none, and mount the age key file read-only only for a render. Commands: docs/runbooks/secrets.md.
FROM python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30
COPY deploy/sops/tools.json deploy/sops/install_tools.sh deploy/sops/requirements.txt /opt/sops-tools/
RUN sed -i 's/\r$//' /opt/sops-tools/install_tools.sh \
 && sh /opt/sops-tools/install_tools.sh /opt/sops-tools/tools.json /usr/local/bin \
 && pip install --no-cache-dir --no-deps --require-hashes --only-binary :all: -r /opt/sops-tools/requirements.txt
ENV PYTHONPATH=/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /src
CMD ["sops", "--version"]
