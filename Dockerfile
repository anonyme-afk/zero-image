FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[mcp]"
COPY zero_image_mcp ./zero_image_mcp
ENV ZERO_IMAGE_MODEL_DIR=/models ZERO_IMAGE_OUTPUT_DIR=/outputs
VOLUME ["/models", "/outputs"]
ENTRYPOINT ["zero-image-mcp"]
