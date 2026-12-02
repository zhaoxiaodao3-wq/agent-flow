# 第 12 周：把服务打包成镜像
# 构建：docker build -t langpilot .
# 运行：docker run -p 8000:8000 --env-file .env langpilot
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Shanghai

WORKDIR /app

# 先只拷贝依赖清单，让这一层能被缓存（改代码不用重装依赖）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY lessons ./lessons
COPY scripts ./scripts
COPY web ./web
COPY data ./data
COPY pyproject.toml README.md ./

# 以非 root 用户运行（生产环境的最低要求）
RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
