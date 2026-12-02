#!/usr/bin/env python3
# 本机运行: 把 models/glm53_local/cuda/ 的 9 个在用文件上传到目标 HF 仓库 (与 hf_mirror_npu_experts.py 同一个仓库)
# cuda 侧含 q4_K 浮点量化, 异机重算不保证逐位一致, 故直接上传本地原件; 上传前后都比对 glm53_local_manifest.json
# 用法: HF_TOKEN=hf_xxx python3 hf_upload_cuda.py --repo user/repo [--private]
import argparse, hashlib, json, os, sys, time
from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument('--repo', required=True)
ap.add_argument('--private', action='store_true')
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get('GLM_MODELS', '/root/local_llm/models')  # 权重根目录 (环境变量可覆盖)
manifest = json.load(open(f'{HERE}/glm53_local_manifest.json'))['files']
log_f = open(f'{HERE}/../logs/hf_upload_cuda.log', 'a')
def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    log_f.write(line + '\n')
    log_f.flush()
    print(line, file=sys.stderr, flush=True)

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while d := f.read(32 << 20): h.update(d)
    return h.hexdigest()

api = HfApi()
api.create_repo(args.repo, private=args.private, exist_ok=True)
log(f'===== cuda 上传开始: 目标 {args.repo}')
def remote_sha(rpath):
    info = api.get_paths_info(args.repo, [rpath])
    if not info or info[0].lfs is None: return None
    return info[0].lfs.sha256
for rpath in sorted(p for p in manifest if p.startswith('cuda/')):
    want = manifest[rpath]['sha256']
    local = f'{MODELS}/glm53_local/{rpath}'
    got = sha256_file(local)
    if got != want: sys.exit(f'❌ 本地 {rpath} sha256 {got} != 清单 {want} (本地文件被改过?)')
    log(f'ℹ️ 输入(=输出) {rpath} {manifest[rpath]["size"]}B sha256 {got} 与清单一致')
    if remote_sha(rpath) == want:
        log(f'✅ {rpath} 远端已存在且 sha256 一致, 跳过')
        continue
    for attempt in range(5):
        try:
            api.upload_file(path_or_fileobj=local, path_in_repo=rpath, repo_id=args.repo, commit_message=f'add {rpath}')
            r = remote_sha(rpath)
            if r != want: sys.exit(f'❌ {rpath} 上传后远端 sha256 {r} != {want}')
            log(f'✅ 上传完成 {rpath} 远端 sha256 一致')
            break
        except Exception as e:
            log(f'⚠️ 上传 {rpath} 第{attempt+1}次失败: {e}')
            time.sleep(min(60, 5 * (attempt + 1)))
    else: sys.exit(f'❌ 上传 {rpath} 重试耗尽')
log('===== cuda 上传结束: 9 个文件全部完成')
