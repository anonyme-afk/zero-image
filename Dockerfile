FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[mcp]"
COPY zero_image_mcp ./zero_image_mcp
COPY examples ./examples
ENV ZERO_IMAGE_OUTPUT_DIR=/outputs
VOLUME ["/outputs"]
ENTRYPOINT ["zero-image-mcp"]
