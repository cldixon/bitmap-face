# Built from the repository root: the face decoder and its weights live outside app/.
FROM oven/bun:1.4.5-alpine AS build
WORKDIR /repo/app
COPY app/package.json app/bun.lock ./
RUN bun install --frozen-lockfile
COPY web/face32 /repo/web/face32
COPY data/face32/decoder.json data/face32/decoder.bin /repo/data/face32/
COPY app ./
RUN bun run build

FROM oven/bun:1.4.5-alpine
WORKDIR /app
COPY --from=build /repo/app/server ./server
COPY --from=build /repo/app/dist ./dist
USER bun
CMD ["bun", "server/index.ts"]
