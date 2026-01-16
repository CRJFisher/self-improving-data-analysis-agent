FROM python:3.12-slim

# Install only necessary packages for data analysis
RUN pip install --no-cache-dir \
    pandas==2.2.0 \
    numpy==1.26.3 \
    pyarrow==14.0.2

# Copy the executor script
COPY executor.py /app/executor.py

# Create workspace directory
RUN mkdir -p /workspace && chown nobody:nogroup /workspace

WORKDIR /workspace

ENTRYPOINT ["python", "/app/executor.py"]
