FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create a non-root user with a writable home directory. Streamlit stores its
# installation/session metadata under $HOME/.streamlit.
RUN groupadd -r appuser && useradd -r -m -d /home/appuser -g appuser appuser
RUN chown -R appuser:appuser /app

USER appuser

CMD streamlit run app.py --server.port ${PORT:-8501} --server.address 0.0.0.0
