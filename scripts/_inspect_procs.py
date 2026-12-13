import psutil

for proc in psutil.process_iter(["pid", "cmdline", "memory_info", "create_time"]):
    cmd = " ".join(proc.info["cmdline"] or [])
    if "machineear.train" in cmd:
        print(proc.info["pid"], round(proc.info["memory_info"].rss / 2**20), cmd)
