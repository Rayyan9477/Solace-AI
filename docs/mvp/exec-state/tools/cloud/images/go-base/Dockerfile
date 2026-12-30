# LOCAL TEST ONLY. Stand-in for the Go image that builds sops, age and gosu: the same image, plus the VM's CA bundle as
# trust store (the Go module proxy is re-signed by the egress gateway). The checks of go.sum stay as they are.
FROM golang:1.27.5-alpine@sha256:8a75a689dd0c842764e6df05ff6d8a06fd2c2824f3668352f747bef28e6b39fa
COPY ca-bundle.crt /etc/ssl/cert.pem
LABEL solace.local-test-only="true"
