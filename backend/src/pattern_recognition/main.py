from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from pattern_recognition.api import routes, ws

app = FastAPI(title="Fabric Defect Pattern Recognition", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    # Vite falls back to :5174, :5175, ... when :5173 is taken, so accept any
    # local dev port instead of a fixed one.
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routes.router)
app.include_router(ws.router)


def main() -> None:
    import uvicorn

    uvicorn.run("pattern_recognition.main:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
