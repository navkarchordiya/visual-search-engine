FROM python:3.11-slim

WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir -e .

ENTRYPOINT ["visual-search"]
