# LOCAL TEST ONLY. Stand-in for the base of deploy/backup/Dockerfile: the same postgres:16-alpine image, plus Debian's
# gpg (a glibc program with its own loader and libraries, which do not meet Alpine's) and a stub `aws` that always fails.
# So the shell, the busybox tools, su-exec and Postgres are the real ones; Alpine's own gnupg and aws-cli are not proved.
FROM buildpack-deps:trixie-curl@sha256:913983eb93286eb9744814b63737c6015887fa8af1ecbb06bdc4affa47501dd9 AS donor
RUN set -e; mkdir -p /out/usr/bin /out/lib/x86_64-linux-gnu /out/lib64; \
    for b in gpg gpg-agent gpgconf; do cp "/usr/bin/$b" /out/usr/bin/; ldd "/usr/bin/$b"; done \
      | sed -n 's|.*=> \(/[^ ]*\) .*|\1|p' | sort -u | xargs -I{} cp -L {} /out/lib/x86_64-linux-gnu/; \
    cp -L /lib64/ld-linux-x86-64.so.2 /out/lib64/
FROM postgres:16-alpine@sha256:e7642ac3e515e24afb33f63eb6a21f3326e4c0ae6110129f5ef206ee48502c93
COPY --from=donor /out/ /
COPY aws /usr/bin/aws
RUN chmod 0755 /usr/bin/aws && gpg --version && gpgconf --version
LABEL solace.local-test-only="true"
