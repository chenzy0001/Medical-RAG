import base64

local_pic = r"E:\SGG\medical\Medical-RAG\knowledge\test\import\img\test.jpg"

with open(local_pic, "rb") as img:
    print(base64.b64encode(img.read()).decode("utf-8"))
