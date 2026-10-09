FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY scripts/ scripts/
ENTRYPOINT ["python"]
CMD ["scripts/keyword_search.py", "sun devil"]
