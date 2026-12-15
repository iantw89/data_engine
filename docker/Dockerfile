# syntax=docker/dockerfile:1.7
# de2: the Data Engine web application (python -m de2 serve) and the CPU side of its pipeline, as a Linux container.
#
# Lives in data_engine/docker/ (the image is this repository's); deployed by the services repository's
# stacks/de2/compose.yml, which builds it. Build contexts:
#   main context = this folder (data_engine/docker)
#   de           = the data_engine checkout to package (the owner's server: data_engine-live)
#   autofit      = Autofit's `main` as committed (a git archive the release makes; debug package, native tracker)
#   fastreid     = the fast-reid checkout (the re-id model's code and pretrained weights)
#
# Base: data_management's fitcam-gpu image (built by the services repo's fitcam stack). de2 never imports
# data_management: it runs it in data_management's own interpreter (de2/dm_adapter.py), and the pipeline runs Autofit
# in Autofit's. That image already holds both, side by side under /app as on the workstation:
#   /app/data_management  (interpreter /opt/venv/bin/python; linked as /app/data_management/.venv below)
#   /app/Autofit          (interpreter /app/Autofit/.venv/bin/python)
# so data_engine's site defaults (repos and interpreters as siblings of the checkout) resolve unchanged.
#
# One image for the server and the GPU stages. The server runs with no GPU (the stack gives it none, and
# CUDA_VISIBLE_DEVICES is empty below). The GPU stages (`de2 gpu-stage`, `de2 recover-run`) run in a container of this
# same image that gpuq starts with the GPU (services: hosts/ian-4090/de2-gpu.cmd), so they run the released code. The
# base holds data_management's TensorRT 10.9, ONNX Runtime GPU and CuPy (the detect worker's interpreter, /opt/venv);
# CUDA torch and NVDEC decoding are added to it below, and CUDA torch to de2's own venv (re-id training, embedding).
ARG BASE=autofit/fitcam-gpu:latest
FROM ${BASE}

USER root
# The workstation venv's versions (data_engine/.venv, 2026-12-04), headless OpenCV.
# The tracklets stage tracks with ultralytics' BoT-SORT (--no-deps keeps headless OpenCV and numpy).
# torch with CUDA 12.8 as on the workstation: the server never sees a GPU, the GPU stages do.
RUN python3 -m venv /app/data_engine/.venv \
    && /app/data_engine/.venv/bin/pip install \
         numpy==2.5.5 scipy==1.18.1 opencv-python-headless==5.1.0.95 av==19.0.2 \
         fastapi==0.165.0 starlette==1.10.0 pydantic==2.14.3 uvicorn==0.54.0 httpx==0.28.1 \
         jinja2==3.1.6 jsonschema==4.26.0 networkx==3.7 pandas==3.1.1 pillow==13.0.0 lap==0.5.14 tqdm==4.70.1 \
    && /app/data_engine/.venv/bin/pip install torch==2.9.1 torchvision==0.24.1 \
         --index-url https://download.pytorch.org/whl/cu128 \
    && /app/data_engine/.venv/bin/pip install onnxruntime-gpu==1.22.0 \
    && /app/data_engine/.venv/bin/pip install --no-deps ultralytics==8.3.228 pyyaml==6.0.3 \
    && /app/data_engine/.venv/bin/python -c "from ultralytics.trackers.bot_sort import BOTSORT" \
    && ln -sfn /opt/venv /app/data_management/.venv
# data_management's interpreter runs the detect worker (workers/detect_rfdetr_trt.py: ONNX Runtime's TensorRT provider
# fed through torch on the GPU) and the recovery's pose pass; NVDEC decoding through PyNvVideoCodec. The workstation's
# data_management venv versions.
RUN /opt/venv/bin/pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 \
    && /opt/venv/bin/pip install pynvvideocodec==2.2.4

# fast-reid as the workstation has it (its working tree: the re-id model's code and pretrained weights), at the site
# default /app/fast-reid. Build context `fastreid` (services: stacks/de2/compose.yml).
COPY --from=fastreid --chown=1000:1000 fastreid /app/fast-reid/fastreid
COPY --from=fastreid --chown=1000:1000 configs /app/fast-reid/configs
COPY --from=fastreid --chown=1000:1000 pretrained_download/msmt_sbs_R50.pth /app/fast-reid/pretrained_download/msmt_sbs_R50.pth

# Autofit as the pipeline's autofit stage runs it on the workstation: the NATIVE tracker (Autofit/native, a C++
# module built for Autofit's interpreter) and the `debug` package its worker imports. The base image holds only the
# live pipeline's part of Autofit. Build context `autofit` = Autofit's committed `main` (services: de2-release.sh).
# The module's name carries no Windows build: a *.pyd from the checkout is removed.
RUN apt-get update && apt-get install -y --no-install-recommends cmake && rm -rf /var/lib/apt/lists/*
COPY --from=autofit --chown=1000:1000 debug /app/Autofit/debug
COPY --from=autofit --chown=1000:1000 dm_calibration.py /app/Autofit/dm_calibration.py
COPY --from=autofit --chown=1000:1000 native/CMakeLists.txt /app/Autofit/native/CMakeLists.txt
COPY --from=autofit --chown=1000:1000 native/include /app/Autofit/native/include
COPY --from=autofit --chown=1000:1000 native/src /app/Autofit/native/src
COPY --from=autofit --chown=1000:1000 native/third_party /app/Autofit/native/third_party
COPY --from=autofit --chown=1000:1000 native/python /app/Autofit/native/python
COPY --from=autofit --chown=1000:1000 native/tools /app/Autofit/native/tools
RUN rm -f /app/Autofit/native/python/autofit_native/*.pyd \
    && cmake -S /app/Autofit/native -B /tmp/autofit_native -DCMAKE_BUILD_TYPE=Release \
         -DPython_EXECUTABLE=/app/Autofit/.venv/bin/python -DAUTOFIT_NATIVE_BUILD_SELFTEST=OFF \
    && cmake --build /tmp/autofit_native -j 6 \
    && rm -rf /tmp/autofit_native \
    && chown -R 1000:1000 /app/Autofit/native \
    && PYTHONPATH=/app/Autofit/native/python /app/Autofit/.venv/bin/python -c "import autofit_native"

WORKDIR /app/data_engine
COPY --from=de --chown=1000:1000 pyproject.toml README.md ./
COPY --from=de --chown=1000:1000 src ./src
COPY --chmod=0755 entrypoint.sh /usr/local/bin/de2-entrypoint

# The code identity publication records (data_engine/provenance.py): an image has no .git.
ARG DE2_GIT_COMMIT=""
ARG DE2_GIT_DIRTY=""
ARG DE2_GIT_REPOSITORY="data_engine"
ARG AUTOFIT_GIT_COMMIT=""
USER app
ENV PATH=/app/data_engine/.venv/bin:$PATH PYTHONPATH=/app/data_engine/src PYTHONIOENCODING=utf-8 \
    CUDA_VISIBLE_DEVICES="" \
    DE2_DATA_ROOT=/data_engine_data/_next DE2_GIT_COMMIT=${DE2_GIT_COMMIT} DE2_GIT_DIRTY=${DE2_GIT_DIRTY} \
    DE2_GIT_REPOSITORY=${DE2_GIT_REPOSITORY} AUTOFIT_GIT_COMMIT=${AUTOFIT_GIT_COMMIT}
EXPOSE 8610
ENTRYPOINT ["tini", "--", "de2-entrypoint"]
CMD ["serve"]
