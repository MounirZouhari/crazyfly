import json, sys
path, mode = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "user"
rows = []
for line in open(path, encoding="utf-8"):
    try:
        d = json.loads(line)
    except Exception:
        continue
    t = d.get("type")
    if t not in ("user", "assistant") or d.get("isSidechain"):
        continue
    msg = d.get("message", {})
    c = msg.get("content")
    texts = []
    if isinstance(c, str):
        texts.append(c)
    elif isinstance(c, list):
        for b in c:
            if isinstance(b, dict) and b.get("type") == "text":
                texts.append(b["text"])
    txt = "\n".join(texts).strip()
    if not txt or txt.startswith("<system-reminder>") or "tool_use_id" in txt:
        continue
    rows.append((d.get("timestamp", "")[:16], t, txt))
for ts, t, txt in rows:
    if mode == "user" and t != "user":
        continue
    if t == "user" and (txt.startswith("<command") or txt.startswith("<local-command") or txt.startswith("<task-notification")):
        continue
    lim = 1500 if t == "user" else 600
    print(f"--- {ts} {t.upper()}: {txt[:lim]}")
