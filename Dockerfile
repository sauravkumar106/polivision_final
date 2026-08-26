FROM python:3.11-slim

WORKDIR /app

COPY . /app

RUN pip install --no-cache-dir -r /app/mkb_AAGGG/mitron/POLIVISION/requirements.txt

EXPOSE 7860

CMD ["sh", "-c", "PORT=${PORT:-7860}; case \"$PORT\" in ''|*[!0-9]*) PORT=7860 ;; esac; streamlit run /app/mkb_AAGGG/mitron/POLIVISION/app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true"]