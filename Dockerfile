# Rung B: EXL3 port overlay on the proven domrockt stack (base + their patches).
# Layer order keeps the extension build cached across package-only changes:
# csrc is compiled once into /tmp/exl3-so, then copied into the package layer.
FROM dsv41-sm80-hostkv:latest

ARG SITE_PACKAGES=/usr/local/lib/python3.14/dist-packages

# 1. The two registered vllm files (byte-verified against this image's tree).
COPY vllm_edits/quantization/__init__.py ${SITE_PACKAGES}/vllm/model_executor/layers/quantization/__init__.py
COPY vllm_edits/model_loader/__init__.py ${SITE_PACKAGES}/vllm/model_executor/model_loader/__init__.py

# 2. Build the EXL3 extension (CPU-only; SM 8.0 target). The image's toolkit is
#    trimmed (no cusparse/cublas/cusolver headers); torch's nvidia/cu13 wheel
#    ships the full header set -- stage ONLY the library headers (its bundled
#    cccl/crt clash with nvcc 13.2's own) into a minimal include dir.
COPY csrc/ /tmp/exl3-csrc/
RUN set -eux; \
    mkdir -p /tmp/exl3-extra-include; \
    W=/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include; \
    cp $W/cusparse*.h $W/cublas*.h $W/cusolver*.h /tmp/exl3-extra-include/; \
    mkdir -p /tmp/exl3-so; \
    env CPATH=/tmp/exl3-extra-include python3 /tmp/exl3-csrc/exl3/build_standalone.py \
      --out /tmp/exl3-so \
      --build-dir /tmp/exl3-build \
    && rm -rf /tmp/exl3-csrc /tmp/exl3-build /tmp/exl3-extra-include

# 3. The port package + the built extension.
COPY vllm_sm80_port/ ${SITE_PACKAGES}/vllm_sm80_port/
RUN cp /tmp/exl3-so/_exl3_C.abi3.so ${SITE_PACKAGES}/vllm_sm80_port/ \
    && rm -rf /tmp/exl3-so
