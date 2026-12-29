# Builds and uploads the release in a container: `make build-docker` and
# `make publish-docker`.
#
#   tools  the pinned build and upload tools, nothing of the project
#   build  the wheel and sdist, made with the network switched off
#   dist   only the built files, for `docker build --output`

FROM python:3.12-slim AS tools

RUN pip install --no-cache-dir --disable-pip-version-check \
    build==1.6.1 setuptools==84.2.1 twine==7.0.0 wheel==0.48.0

FROM tools AS build

WORKDIR /src
COPY . .
# --no-isolation uses the backend pinned above, so there is nothing to fetch.
RUN --network=none python -m build --no-isolation --outdir /dist \
    && twine check --strict /dist/*

FROM scratch AS dist
COPY --from=build /dist /
