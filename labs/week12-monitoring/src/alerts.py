def alert(psi_history, windows=2, warn=0.10, act=0.25):
    last = psi_history[-windows:]
    if len(last) == windows and all(v >= act for v in last):
        return "ACT: retrain candidate"
    if len(last) == windows and all(v >= warn for v in last):
        return "WARN: investigate"
    return "ok"
