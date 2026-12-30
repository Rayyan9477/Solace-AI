# LOCAL TEST ONLY. Stand-in for the pinned python base: the same image, plus the VM's CA bundle as trust store, and uv
# and pip told to use that trust store. No proxy variable is set here. The images need no Debian package (WS-01.F6).
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
# The VM's CA bundle: public roots plus the proxy and egress gateway CAs (PyPI is re-signed by the latter).
COPY ca-bundle.crt /etc/ssl/certs/ca-certificates.crt
RUN mkdir -p /etc/uv && echo 'native-tls = true' > /etc/uv/uv.toml
LABEL solace.local-test-only="true"
