FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_DEFAULT_TIMEOUT=120

# 换国内 apt 源：Debian 13(trixie) 用的是 deb822 格式的 debian.sources
# 兼容两种格式，把 deb.debian.org / security.debian.org 全替换成阿里云
RUN set -eux; \
    if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i 's@http://deb.debian.org@http://mirrors.aliyun.com@g; s@http://security.debian.org@http://mirrors.aliyun.com@g' \
            /etc/apt/sources.list.d/debian.sources; \
    fi; \
    if [ -f /etc/apt/sources.list ]; then \
        sed -i 's@http://deb.debian.org@http://mirrors.aliyun.com@g; s@http://security.debian.org@http://mirrors.aliyun.com@g' \
            /etc/apt/sources.list; \
    fi

# ffmpeg: 音频解码 | sox + libsox-fmt-all: qwen_tts 运行必需（缺了会报 SoX could not be found）
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg git build-essential \
        sox libsox-fmt-all \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 第一步：单独装 PyTorch（CPU 版），走 PyTorch 官方 CPU 索引
# 避免从 PyPI 拉取带 CUDA 的巨大 wheel，显著降低超时概率
RUN pip install -U torch torchaudio \
    --index-url https://download.pytorch.org/whl/cpu

# 第二步：装其余依赖，走清华镜像（已由 ENV 指定）
RUN pip install -U \
        "transformers>=4.45.0" accelerate \
        soundfile librosa numpy \
        "gradio>=4.0.0" fastapi uvicorn pydantic

# 安装 Qwen3-TTS 本体
#RUN git clone https://github.com/QwenLM/Qwen3-TTS.git /app/Qwen3-TTS \
#    && pip install -e /app/Qwen3-TTS

RUN mkdir -p /app/Qwen3-TTS

COPY Qwen3-TTS /app/Qwen3-TTS/

RUN pip install -e /app/Qwen3-TTS


# CPU 专用启动脚本
COPY entrypoint.sh /app/entrypoint.sh
COPY api_server.py /app/api_server.py
RUN chmod +x /app/entrypoint.sh /app/api_server.py

EXPOSE 7860 8000
ENTRYPOINT ["/app/entrypoint.sh"]
