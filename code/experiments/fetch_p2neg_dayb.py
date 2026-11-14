# fetch_p2neg_dayb.py  (Day B, run with python3 + paramiko)
# 脱敏示例：真实端点见内部部署记录；主机/端口/分区/凭证路径均为占位符。
# 用法: python3 ./fetch_p2neg_dayb.py
# 凭证: <credentials-file>（文本，运行时读取，绝不打印/落日志）
# 目的: 从超算 /data/home/$USER/run/data/p2_neg_staging/ 取回 B1 负口袋数据
#       → .\p2_neg_dayb_staging\（再 cp 进 data/p2_neg_staging/）
# 校验: lmdb/neg_labels 期望 sha256 内嵌（集群实测值，防错取）

import os
import sys
import hashlib
import socket
import time

import paramiko

CRED = r"<credentials-file>"
DST = r".\p2_neg_dayb_staging"
SRC = "/data/home/$USER/run/data/p2_neg_staging"

EXPECT = {
    "raw_processed_final.lmdb": (87154688,
        "d235ce33d15a279a5b4606278dae35f513442299e585897892b97e74885861e3"),
    "raw/neg_labels.json": (12773, None),
}

FILES = [
    (SRC + "/raw_processed_final.lmdb", "raw_processed_final.lmdb"),
    (SRC + "/raw/neg_labels.json", "raw/neg_labels.json"),
    (SRC + "/raw/4K33_FGFR3/4k33_acp.sdf", "raw/4k33_acp.sdf"),
    # 溯源件（共 <200KB）
    (SRC + "/fgfr_neg_ids.txt", "fgfr_neg_ids.txt"),
    (SRC + "/neg_files.txt", "neg_files.txt"),
    (SRC + "/build_lmdb.log", "build_lmdb.log"),
    (SRC + "/extract.done", "extract.done"),
    (SRC + "/raw/index.pkl", "raw/index.pkl"),
]


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(chunk), b""):
            h.update(c)
    return h.hexdigest()


def main():
    pw = open(CRED).read().strip()
    assert pw, "cred file empty"
    socket.setdefaulttimeout(180)
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect("<SCHEDULER_HOST>", port="<PORT>", username="$USER@<PARTITION>",
              password=pw, timeout=30, banner_timeout=30, auth_timeout=30)
    s = c.open_sftp()
    ok = True
    for rem, loc in FILES:
        lp = os.path.join(DST, loc)
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        t0 = time.time()
        last = [0]

        def cb(done, total, loc=loc, t0=t0, last=last):
            if done - last[0] >= 8 << 20 or done == total:
                last[0] = done
                print("  ... %s %d/%d MB (%.0fs)" % (loc, done >> 20, total >> 20,
                                                     time.time() - t0), flush=True)

        s.get(rem, lp, callback=cb)
        size = os.path.getsize(lp)
        line = "got %s -> %s (%d B)" % (rem, loc, size)
        if loc in EXPECT:
            esize, esha = EXPECT[loc]
            sha = sha256_file(lp)
            match = "OK" if size == esize and (esha is None or sha == esha) else "MISMATCH"
            if match != "OK":
                ok = False
            line += " | size %s | sha256 %s | %s" % (
                "OK" if size == esize else "EXPECT %d" % esize, sha[:16] + "...", match)
        print(line, flush=True)
    s.close()
    c.close()
    print("FETCH_%s" % ("DONE" if ok else "VERIFY_FAILED"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
