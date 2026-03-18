import os

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()
app = FastAPI()


@app.get("/")
def read_root():
    tkm = os.getenv("HUGGING_FACE_TOKEN")
    print(tkm)
    return {"Hello": "World"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8080)
