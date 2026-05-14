FROM python:3.10-slim

WORKDIR /app

# Install dependencies first (cached layer)
RUN pip install --no-cache-dir \
    pandas==2.1.4 \
    numpy==1.26.4 \
    scikit-learn==1.3.2 \
    xgboost==2.0.3 \
    matplotlib==3.8.3 \
    streamlit==1.32.0

# Copy all project files
COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
