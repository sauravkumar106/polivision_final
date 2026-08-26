FROM python:3.11-slim

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir -r "/app/mkb AAGGG!/mitron/POLIVISION/requirements.txt"

EXPOSE 7860

CMD ["streamlit", "run", "/app/mkb AAGGG!/mitron/POLIVISION/app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true"]