FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /project
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt pyproject.toml setup.py README.md LICENSE ./
COPY app ./app
COPY configs ./configs
COPY datasets ./datasets
COPY models ./models
COPY utils ./utils
COPY train.py evaluate.py predict.py ./
RUN python -m pip install --upgrade pip && python -m pip install .
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0"]
