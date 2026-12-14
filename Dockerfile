FROM python:3.11-slim

WORKDIR /app

# curl serve per HEALTHCHECK (non è preinstallato in python:slim)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copia uv (multi-arch: funziona sia su x86_64 sia su ARM64 / Raspberry Pi)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_NO_CACHE=1 \
    UV_LINK_MODE=copy

# Installa prima solo le dipendenze per sfruttare la cache dei layer Docker
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

ENV PATH="/app/.venv/bin:$PATH"

# Inietta GoatCounter nell'index.html di Streamlit con prefisso del sottodominio
RUN python -c "import pathlib, streamlit; p = pathlib.Path(streamlit.__file__).parent / 'static' / 'index.html'; html = p.read_text(); tag = '<script>window.goatcounter={path:function(p){return location.hostname+p}}</script><script data-goatcounter=\"https://erikdeluca.goatcounter.com/count\" async src=\"//gc.zgo.at/count.js\"></script></head>'; assert '</head>' in html; p.write_text(html.replace('</head>', tag, 1))"

COPY . .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "main.py", "--server.port=8501", "--server.address=0.0.0.0"]
