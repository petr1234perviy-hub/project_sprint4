#--%%writefile dataset.py
import os
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2 
import joblib

import torch
from torch.utils.data import Dataset
from PIL import Image
import timm
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
import albumentations as A
import cv2
from sklearn.preprocessing import StandardScaler

def replace_ingredients(ingr_str,id_to_name):
    """замена индексов

    Args:
        ingr_str (_type_): _description_
        id_to_name (_type_): _description_

    Returns:
        _type_: _description_
    """
    if pd.isna(ingr_str) or not str(ingr_str).strip():
        return ""
    
    names = []
    for item in str(ingr_str).split(";"):
        item = item.strip()
        if not item:
            continue
    
        num_id = int(item.replace("ingr_", ""))
        names.append(id_to_name.get(num_id, item).lower())
        
    return ", ".join(names)

def get_transformed_data(config, ds_type='train'):
    """FE и трансформация датафрейма

    Args:
        config (_type_): _description_
        ds_type (str, optional): _description_. Defaults to 'train'.

    Returns:
        _type_: _description_
    """
    dish_df = pd.read_csv(f"{config.DATA_PATH}/dish.csv")
    ingredients_df = pd.read_csv(f"{config.DATA_PATH}/ingredients.csv")
    id_to_name = dict(zip(ingredients_df["id"], ingredients_df["ingr"]))
    dish_df["ingredients"] = dish_df["ingredients"].apply(
        lambda x: replace_ingredients(x, id_to_name)
    )
    dish_df["text_word_len"] = dish_df["ingredients"].fillna("").str.split().str.len()
    scaler = StandardScaler()
    dish_df[['total_mass_trans','text_word_len_trans']] = scaler.fit_transform(dish_df[['total_mass','text_word_len']])
    joblib.dump(scaler, f"{config.SAVE_PATH}/mass_scaler_{ds_type}.joblib")
    return dish_df

class MultimodalDataset(Dataset):
    """датасет для мультимодальной модели

    Args:
        Dataset (_type_): _description_
    """
    
    def __init__(self, config, transforms, ds_type="train"):
        df_data = get_transformed_data(config, ds_type)
        self.df = df_data[df_data['split']==ds_type].reset_index(drop=True)
        self.image_cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)
        self.tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)
        self.transforms = transforms
        self.mask = config.MASK
        self.config = config
        self.masks = {m.strip() for m in config.MASK.split("|") if m.strip()} if config.MASK else set()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        tab_features = torch.tensor([self.df.loc[idx, "total_mass_trans"],
                                    self.df.loc[idx, "text_word_len_trans"],
                                    ],dtype=torch.float32,)
        text = self.df.loc[idx, "ingredients"]
        label = self.df.loc[idx, "total_calories"]
        img_path_ = self.df.loc[idx, "dish_id"]

        img_path = os.path.join(f"{self.config.DATA_PATH}", "images", str(img_path_), "rgb.png")
        image = Image.open(img_path).convert("RGB")
            
        if "image" in self.masks:
            image = np.random.randint(
                0, 256,
                (*self.image_cfg.input_size[1:], self.image_cfg.input_size[0]),
                dtype=np.uint8,
            )
        if "text" in self.masks:
            text = "text"
        if "mass" in self.masks:
            tab_features[0] = 0.0
                    
        image = np.array(image)
        image = self.transforms(image=image)["image"]
        return {"label": label, "image": image, "text": text, "mass": tab_features, "dish_id": img_path_}

def collate_fn(batch, tokenizer):
    #masses = torch.tensor([item["mass"] for item in batch], dtype=torch.float32)
    masses = torch.stack([item["mass"] for item in batch])
    texts = [str(item["text"]) for item in batch]
    images = torch.stack([item["image"] for item in batch])
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.float32)

    tokenized_input = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,       
        truncation=True,
        max_length=64       
    )

    return {
        "mass": masses,
        "label": labels,
        "image": images,
        "input_ids": tokenized_input["input_ids"],
        "attention_mask": tokenized_input["attention_mask"],
        "dish_id": [item["dish_id"] for item in batch]
    }


def get_transforms(config, ds_type="train"):
    """трансформации изображения

    Args:
        config (_type_): _description_
        ds_type (str, optional): _description_. Defaults to "train".

    Returns:
        _type_: _description_
    """
    cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)
    target_h, target_w = cfg.input_size[1], cfg.input_size[2]
    max_side = max(target_h, target_w)

    #left_crop = getattr(config, "LEFT_CROP_PERCENT", -0.15)
    base_preprocessing = [
        #A.CropAndPad(percent=(0, 0, 0, left_crop), keep_size=False, p=1.0),
        A.LongestMaxSize(max_size=max_side, p=1.0),
        A.PadIfNeeded(
            min_height=target_h,
            min_width=target_w,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            p=1.0,
        ),
    ]

    if ds_type == "train":
        transforms = A.Compose(
            base_preprocessing
            + [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Rotate(
                    limit=20,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0,
                    p=0.5,
                ),
                A.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.15,
                    hue=0.02,
                    p=0.5,
                ),
                A.GaussianBlur(blur_limit=(3, 5), p=0.15),
                A.Normalize(mean=cfg.mean, std=cfg.std),
                A.ToTensorV2(p=1.0),
            ],
            seed=42,
        )
    else:
        transforms = A.Compose(
            base_preprocessing
            + [
                A.Normalize(mean=cfg.mean, std=cfg.std),
                A.ToTensorV2(p=1.0),
            ],
            seed=42,
        )

    return transforms