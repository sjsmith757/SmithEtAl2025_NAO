# hash:sha256:c440aaf57e7e9a569c76db67444282aee7a3c30e374d7f25bcf6cc3363d6f564
FROM registry.codeocean.com/codeocean/py-r:python3.10.12-R4.3.2-JupyterLab4.0.10-RStudiorstudio-server-2023.12.0-369-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

COPY dmd_env.yml /tmp
 
RUN mamba env update --name base --file /tmp/dmd_env.yml && \
  mamba clean -ya