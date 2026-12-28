# Built from the repository root: the face decoder and its weights live outside app/.
FROM oven/bun:1.4.5-alpine AS build
WORKDIR /repo/app
COPY app/package.json app/bun.lock ./
COPY app/packages/design/package.json ./packages/design/
RUN bun install --frozen-lockfile
COPY web/face32 /repo/web/face32
COPY data/face32/decoder.json data/face32/decoder.bin /repo/data/face32/
COPY bitmap_face/express/versions.json /repo/bitmap_face/express/
COPY app ./
RUN bun run build

FROM oven/bun:1.4.5-alpine
WORKDIR /app
COPY --from=build /repo/app/server ./server
COPY --from=build /repo/app/dist ./dist
# The one file the server and the page share.
COPY --from=build /repo/app/src/lib/tasks.ts ./src/lib/tasks.ts
USER bun
CMD ["bun", "server/index.ts"]
