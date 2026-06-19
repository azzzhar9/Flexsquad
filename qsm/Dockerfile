FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY run.sh .
COPY src ./src

RUN chmod +x run.sh

ENTRYPOINT ["./run.sh"]
