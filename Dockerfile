FROM python:3.12-slim

WORKDIR /app

# Install the packages first (this layer is reused when only the code changes)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy the code and the raw recordings
COPY src/ src/
COPY api/ api/
COPY data/raw/ data/raw/

# Build the dataset and train the final model inside the image
RUN python -m src.segment && python -m src.train_final

# The API listens on port 8000
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]