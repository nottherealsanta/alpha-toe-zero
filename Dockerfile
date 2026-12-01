# The teach/ explainer, built then served by a small
# Go static server in a distroless image. Build from the repo root:
#   docker build -t alphatoezero .

# 1. Notebooks → teach/pages/*.html (nbconvert + beautifulsoup4, from uv.lock).
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS pages
WORKDIR /src
COPY pyproject.toml uv.lock .python-version ./
COPY teach/build_pages.py ./teach/
COPY teach/notebooks/ ./teach/notebooks/
RUN cd teach && uv run --frozen --no-dev python build_pages.py

# 2. Vite build. npm run build also vendors ONNX Runtime Web and Three.js.
FROM node:22-alpine AS web
WORKDIR /src/teach
COPY teach/package.json teach/package-lock.json ./
RUN npm ci
COPY teach/ ./
COPY --from=pages /src/teach/pages ./pages
RUN npm run build

# 3. Go server with the site embedded.
FROM golang:1.25-alpine AS server
WORKDIR /src
COPY server/go.mod server/main.go ./
COPY --from=web /src/teach/dist ./dist
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /alphatoezero .

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=server /alphatoezero /alphatoezero
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD ["/alphatoezero", "-healthcheck"]
ENTRYPOINT ["/alphatoezero"]
