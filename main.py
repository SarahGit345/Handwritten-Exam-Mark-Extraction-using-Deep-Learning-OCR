import cv2
import os
import torch
import pandas as pd
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# -------- SETTINGS --------
RAW_FOLDER = "dataset/raw"
OUTPUT_FILE = "output/results.xlsx"

IMAGE_W = 1654
IMAGE_H = 2339

# Crop table region (adjust once)
TABLE = (950,1700,880,1500)   # y1,y2,x1,x2

ROWS = 5
COLS = 3

# --------------------------

processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

def read_number(cell):

    img = Image.fromarray(cell)

    pixel_values = processor(images=img, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values)

    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    text = text.replace("O","0")
    text = text.replace("½",".5")

    try:
        return float(text)
    except:
        return 0


def process_image(path):

    img = cv2.imread(path)
    img = cv2.resize(img,(IMAGE_W,IMAGE_H))

    y1,y2,x1,x2 = TABLE
    table = img[y1:y2,x1:x2]

    h,w,_ = table.shape

    cell_h = h//ROWS
    cell_w = w//COLS

    marks = []

    for r in range(ROWS):

        row_sum = 0

        for c in range(COLS):

            cy1 = r*cell_h
            cy2 = (r+1)*cell_h
            cx1 = c*cell_w
            cx2 = (c+1)*cell_w

            cell = table[cy1:cy2,cx1:cx2]

            val = read_number(cell)

            if val>20: val=0

            row_sum += val

        marks.append(row_sum)

    total = sum(marks)

    return marks,total


def save_excel(roll,marks,total):

    os.makedirs("output",exist_ok=True)

    data={"Roll":roll}

    for i,m in enumerate(marks):
        data[f"Q{i+1}"]=m

    data["Total"]=total

    df_new=pd.DataFrame([data])

    if not os.path.exists(OUTPUT_FILE):
        df_new.to_excel(OUTPUT_FILE,index=False)

    else:
        df=pd.read_excel(OUTPUT_FILE)
        df=pd.concat([df,df_new],ignore_index=True)
        df.to_excel(OUTPUT_FILE,index=False)


def main():

    files=os.listdir(RAW_FOLDER)

    for i,f in enumerate(files):

        path=os.path.join(RAW_FOLDER,f)

        marks,total=process_image(path)

        save_excel(i+1,marks,total)

        print(f,marks,total)


if __name__=="__main__":
    main()