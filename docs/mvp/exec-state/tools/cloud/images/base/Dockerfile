# LOCAL TEST ONLY. Stand-in for the pinned python base: the same image, plus Debian's curl package, the VM's CA
# bundle as trust store, and uv told to use that trust store. No proxy variable is set here.
FROM python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30
COPY merge_curl.py /tmp/merge_curl.py
RUN --mount=from=buildpack-deps:trixie-curl@sha256:913983eb93286eb9744814b63737c6015887fa8af1ecbb06bdc4affa47501dd9,target=/donor,ro \
    python -B /tmp/merge_curl.py && rm /tmp/merge_curl.py
# The VM's CA bundle: public roots plus the proxy and egress gateway CAs (PyPI is re-signed by the latter).
COPY ca-bundle.crt /etc/ssl/certs/ca-certificates.crt
# No apt source: the Debian mirror is refused here, so `apt-get update` must not ask for it.
RUN mkdir -p /etc/uv && echo 'native-tls = true' > /etc/uv/uv.toml \
 && rm -f /etc/apt/sources.list.d/* && curl --version && apt-get update && apt-get install -y --no-install-recommends curl
LABEL solace.local-test-only="true"
