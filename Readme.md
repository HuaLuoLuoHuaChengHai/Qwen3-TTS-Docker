# Qwen3-TTS CPU Docker 部署

基于 Qwen3-TTS 的 CPU 环境 Docker 化部署方案，支持 WebUI 与 API 双模式，可离线迁移。

---

## 目录结构

```
/home/wjh/tmp/qwen3tts/
├── models/                          # 模型权重（运行时挂载）
│   ├── Qwen3-TTS-12Hz-1.7B-CustomVoice/
│   ├── Qwen3-TTS-Tokenizer-12Hz/
│   └── 0.6B/
├── ctx/                             # 构建上下文
│   ├── Dockerfile
│   ├── entrypoint.sh
│   └── api_server.py
└── app/                             # 运行时脚本映射（可选）
    ├── entrypoint.sh
    └── api_server.py
```

---

## 一、下载模型权重

```bash
mkdir -p /home/wjh/tmp/qwen3tts/{models,ctx}
cd /home/wjh/tmp/qwen3tts

pip install -U modelscope

# 主模型（1.7B CustomVoice）
modelscope download --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  --local_dir ./models/Qwen3-TTS-12Hz-1.7B-CustomVoice

# Tokenizer（必须下载）
modelscope download --model Qwen/Qwen3-TTS-Tokenizer-12Hz \
  --local_dir ./models/Qwen3-TTS-Tokenizer-12Hz

# 可选：0.6B 轻量模型
modelscope download --model Qwen/Qwen3-TTS-12Hz-0.6B-Base \
  --local_dir ./models/0.6B
```

---

## 二、entrypoint.sh

放置于 `ctx/entrypoint.sh`：

```bash
#!/bin/bash
set -e

# ============ 模型与环境变量 ============
export QWEN_TTS_MODEL="${QWEN_TTS_MODEL:-/models/Qwen3-TTS-12Hz-1.7B-CustomVoice}"
export QWEN_TTS_TOKENIZER="${QWEN_TTS_TOKENIZER:-/models/Qwen3-TTS-Tokenizer-12Hz}"
export QWEN_TTS_DEVICE="${QWEN_TTS_DEVICE:-cpu}"
export QWEN_TTS_DTYPE="${QWEN_TTS_DTYPE:-float32}"
export ATTN_IMPL="${ATTN_IMPL:-sdpa}"

# ============ 权重完整性校验 ============
for f in "$QWEN_TTS_MODEL" "$QWEN_TTS_TOKENIZER"; do
  if [ ! -d "$f" ]; then
    echo "❌ 权重目录缺失: $f"
    echo "   请检查 -v 挂载是否正确，例如: -v /home/wjh/tmp/qwen3tts/models:/models:ro"
    exit 1
  fi
done
echo "✅ 权重校验通过"

# ============ 启动分支 ============
case "${1:-webui}" in

  api)
    if [ -f api_server.py ]; then
      echo "🚀 启动 API 服务 (端口 8000)"
      exec python api_server.py
    else
      echo "❌ api_server.py 不存在；Qwen3-TTS 原生只提供 WebUI。"
      echo "   如需 API 服务，请自行封装 FastAPI 并在 Dockerfile 中 COPY 进来。"
      exit 1
    fi
    ;;

  webui|*)
    cd /app/Qwen3-TTS
    echo "🚀 使用 qwen-tts-demo 启动 WebUI (端口 7860)"
    exec qwen-tts-demo "$QWEN_TTS_MODEL" \
      --device "$QWEN_TTS_DEVICE" \
      --port 7860
    ;;

esac
```

---

## 三、api_server.py

放置于 `ctx/api_server.py`：

```python
import os, uuid, tempfile, torch, soundfile as sf, uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from qwen_tts import Qwen3TTSModel

MODEL_DIR = os.environ.get("QWEN_TTS_MODEL", "/models/Qwen3-TTS-12Hz-1.7B-CustomVoice")
DEVICE  = os.environ.get("QWEN_TTS_DEVICE", "cpu")
DTYPE   = torch.float32 if DEVICE == "cpu" else torch.bfloat16
ATTN    = os.environ.get("ATTN_IMPL", "sdpa")

app = FastAPI(title="Qwen3-TTS API")
model = None

@app.on_event("startup")
def load():
    global model
    print(f"加载模型: {MODEL_DIR} on {DEVICE} ...")
    model = Qwen3TTSModel.from_pretrained(
        MODEL_DIR, device_map=DEVICE, dtype=DTYPE, attn_implementation=ATTN
    )
    print("模型加载完成")

class TTSReq(BaseModel):
    text: str
    language: str = "zh"
    speaker: str = "default"
    stream: bool = False

@app.post("/api/tts")
def tts(req: TTSReq):
    if not req.text.strip():
        raise HTTPException(400, "text 不能为空")
    try:
        wav, sr = model.generate(text=req.text, language=req.language,
                                 speaker=req.speaker, stream=req.stream)
    except Exception as e:
        raise HTTPException(500, f"合成失败: {e}")
    out = os.path.join(tempfile.gettempdir(), f"tts_{uuid.uuid4().hex}.wav")
    sf.write(out, wav, sr)
    return FileResponse(out, media_type="audio/wav", filename="output.wav")

@app.get("/api/health")
def health():
    return {"status": "ok", "device": DEVICE, "model_loaded": model is not None}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

---

## 四、构建镜像

```bash
cd /home/wjh/tmp/qwen3tts
docker build -t qwen3-tts:cpu -f ctx/Dockerfile ctx/
```

> 注：`Dockerfile` 需自行准备（基于 `qwen_tts` 官方镜像，并 `COPY entrypoint.sh`、`api_server.py` 及 `chmod +x entrypoint.sh`）。

---

## 五、运行容器

### WebUI 模式（端口 7860）

```bash
docker run -d --name qwen3-tts-webui \
  --memory=8g --cpus=4 \
  -p 7860:7860 \
  -v /home/wjh/tmp/qwen3tts/models:/models:ro \
  qwen3-tts:cpu webui
```

### API 模式（端口 8000）

```bash
docker run -d --name qwen3-tts-api \
  --memory=8g --cpus=4 \
  -p 8000:8000 \
  -v /home/wjh/tmp/qwen3tts/models:/models:ro \
  qwen3-tts:cpu api
```

### 脚本热映射（开发调试用，可选）

如需修改脚本后无需重建镜像，可追加挂载：

```bash
-v /home/wjh/tmp/qwen3tts/ctx:/app/ctx \
-v /home/wjh/tmp/qwen3tts/app/entrypoint.sh:/app/entrypoint.sh \
-v /home/wjh/tmp/qwen3tts/app/api_server.py:/app/api_server.py \
```

---

## 六、离线迁移

```bash
# === 有网机器：导出镜像 + 打包权重 ===
docker save qwen3-tts:cpu | gzip > /home/wjh/tmp/qwen3-tts-cpu.tar.gz
tar -czf /home/wjh/tmp/qwen3tts-models.tar.gz -C /home/wjh/tmp/qwen3tts models

# === 目标机器：导入 ===
docker load -i qwen3-tts-cpu.tar.gz
tar -xzf qwen3tts-models.tar.gz
# 然后按第五节 docker run 启动，全程无需联网
```

---

## 七、CPU 环境预期表现

| 项目 | 数值 |
|------|------|
| 首次加载 | 约 80 秒（重启约 3 秒） |
| 合成 10 秒音频 | 约 6~8 秒（GPU 约 1 秒） |
| 内存占用 | 建议 `--memory=8g`，最低 6g |
| 并发 | 建议单请求串行，CPU 并发会互相拖慢 |

---

## 八、预置音色

| 音色 | 描述 | 语言 |
|------|------|------|
| Vivian | 明亮、略带锋芒的年轻女性声音 | 中文 |
| Serena | 温暖、温柔的年轻女性声音 | 中文 |
| Uncle_Fu | 经验丰富的男性嗓音，音色低沉柔和 | 中文 |
| Dylan | 年轻的北京男性嗓音，音色清晰自然 | 汉语（北京方言） |
| Eric | 活泼的成都男声，带着一丝沙哑明亮 | 中文（四川话） |
| Ryan | 充满活力的男性声音，节奏感强劲 | 英语 |
| Aiden | 阳光的美国男声，中音清晰 | 英语 |
| Ono_Anna | 活泼的日本女性声音，音色轻盈灵巧 | 日语 |
| Sohee | 温暖的韩国女性声音，情感丰富 | 朝鲜语 |

---

## 九、API 调用示例

### 请求

```bash
curl -X POST "http://192.168.99.103:8080/api/tts" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "前方停留车距离未知，注意联控！",
    "language": "Chinese",
    "speaker": "Vivian"
  }' -o output.wav
```

### 健康检查

```bash
curl http://192.168.99.103:8000/api/health
```

### 请求字段说明

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `text` | string | — | 待合成文本，不能为空 |
| `language` | string | `"zh"` | 语言，如 `zh` / `Chinese` / `en` |
| `speaker` | string | `"default"` | 音色名（见第八节） |
| `stream` | bool | `false` | 是否流式合成 |

---

## 十、环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `QWEN_TTS_MODEL` | `/models/Qwen3-TTS-12Hz-1.7B-CustomVoice` | 主模型目录 |
| `QWEN_TTS_TOKENIZER` | `/models/Qwen3-TTS-Tokenizer-12Hz` | Tokenizer 目录 |
| `QWEN_TTS_DEVICE` | `cpu` | 推理设备 |
| `QWEN_TTS_DTYPE` | `float32` | 精度（CPU 用 float32，GPU 用 bfloat16） |
| `ATTN_IMPL` | `sdpa` | 注意力实现 |

---

## 常见问题

**Q：容器启动报「权重目录缺失」？**
检查 `-v` 挂载路径与容器内 `QWEN_TTS_MODEL` / `QWEN_TTS_TOKENIZER` 是否一致。

**Q：API 模式启动失败，提示 `api_server.py 不存在`？**
需要在 Dockerfile 中 `COPY api_server.py /app/api_server.py`，或用第五节的热映射方式挂载。

**Q：CPU 合成太慢？**
可改用 `Qwen3-TTS-12Hz-0.6B-Base` 模型，或将 `--cpus` 提升至 8+，内存相应加大。

---

## License

遵循 [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) 的原始许可协议。