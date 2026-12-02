# ~/cpu-llm-lab/sd-cpp/Dockerfile
FROM debian:bookworm-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --depth 1 --recursive https://github.com/leejet/stable-diffusion.cpp.git .

# Compile with AVX2 enabled for dual Xeon E5-2620 v4 CPUs
RUN cmake -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DSD_BUILD_SERVER=ON \
      -DSD_AVX2=ON \
      -DSD_BUILD_SHARED_LIBS=OFF \
    && cmake --build build --config Release --target sd-server -j"$(nproc)"

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/build/bin/sd-server /usr/local/bin/sd-server
RUN chmod +x /usr/local/bin/sd-server && mkdir -p /models /output

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/sd-server"]
