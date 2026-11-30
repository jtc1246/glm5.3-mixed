# 下载 bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ (跳过 mtp-draft 子目录和纯 MTP 分片)
import json, os, subprocess, time, threading
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 仓库根
files = json.load(open(f'{ROOT}/research/pollard_files.json'))
skip_shards = set(json.load(open(f'{ROOT}/research/pollard_skip_shards.json')))
MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')  # 权重根目录 (环境变量可覆盖)
DST = f'{MODELS}/glm53_pollard_gptq'
BASE = 'https://huggingface.co/bot-lab-21/GLM-5.3-Int4-Int8Mix-Pollard-GPTQ/resolve/main/'
files = [(p, s) for p, s in files if not p.startswith('mtp-draft-gptq-int8/') and p not in skip_shards]
lock = threading.Lock()
done_bytes = [0]
total = sum(s for _, s in files)
def dl(item):
    path, size = item
    out = os.path.join(DST, path)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for attempt in range(20):
        if os.path.exists(out) and os.path.getsize(out) == size:
            with lock:
                done_bytes[0] += size
                print(f'✅ {path} ({size/2**30:.2f}GiB) 完成 {done_bytes[0]/2**30:.1f}/{total/2**30:.1f}GiB', flush=True)
            return
        r = subprocess.run(f'curl -sS -L -C - --retry 5 --retry-delay 5 --connect-timeout 30 -o "{out}" "{BASE}{path}"', shell=True)
        if r.returncode != 0:
            print(f'⚠️ {path} 第{attempt+1}次失败 rc={r.returncode}, 重试', flush=True)
            time.sleep(10)
    print(f'❌ {path} 放弃', flush=True)
print(f'ℹ️ 共 {len(files)} 个文件 {total/2**30:.1f}GiB (已剔除 mtp-draft 目录和 {len(skip_shards)} 个纯 MTP 分片)', flush=True)
files.sort(key=lambda x: -x[1])  # 大文件优先
with ThreadPoolExecutor(16) as ex:
    list(ex.map(dl, files))
bad = [p for p, s in files if not os.path.exists(os.path.join(DST, p)) or os.path.getsize(os.path.join(DST, p)) != s]
print('❌ 未完成:' if bad else '✅ 全部校验通过', bad if bad else '', flush=True)
