"""errsum.py <dir>: the error lines of recorded container logs, without the broker noise of outages that a test makes."""
import glob, json, collections, re, sys, os
C = collections.Counter(); S = {}; NOISE = re.compile(r"node with id|metadata|NodeNotReady|GroupCoordinator|kafka:9092|Failed fetch|KafkaConnection|Heartbeat|partition|UnknownMember|NoBrokers", re.I)
for f in glob.glob(sys.argv[1] + "/*.log"):
    s = re.sub(r"^solace-e2e-\w+-(.*)-1-\w+\.log$", r"\1", os.path.basename(f))
    if s in ("kafka", "redis", "prometheus", "grafana", "jaeger", "zookeeper"): continue
    for l in open(f, errors="replace"):
        t, _, b = l.partition(" ")
        try: d = json.loads(b); lv = str(d.get("level") or "").lower(); m = str(d.get("event") or d.get("msg")); x = str(d.get("error_type") or d.get("error") or d.get("status") or "")
        except Exception: lv, m, x = ("text", b.strip(), "") if re.search(r"Traceback|Error\b|Exception|ERROR|FATAL|PANIC", b) else ("", "", "")
        if lv not in ("error", "critical", "fatal", "text") or NOISE.search(m + x): continue
        k = (s, lv, re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27}|\d+", "N", m)[:130], re.sub(r"\d+", "N", x)[:110]); C[k] += 1; S.setdefault(k, t[11:19])
for k, n in C.most_common(80): print(n, S[k], *k, sep=" | ")
