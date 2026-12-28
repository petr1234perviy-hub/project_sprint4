#--%%writefile utils.py
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import torchmetrics
import timm
from transformers import AutoModel, AutoTokenizer
from functools import partial 
import urllib
import zipfile
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from scipy.stats import norm
import matplotlib.pyplot as plt
import seaborn as sns
import os
import random
import numpy as np
from PIL import Image
import cv2
import io
from tqdm import tqdm
from scripts.dataset import MultimodalDataset, collate_fn, get_transforms
import json
import textwrap
from sklearn.preprocessing import StandardScaler
import joblib
import time


def seed_everything(seed: int):
    """параметры воспроизводимости

    Args:
        seed (int): _description_
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = True


def set_requires_grad(module: nn.Module, unfreeze_pattern="", verbose=False):
    """управление слоями 

    Args:
        module (nn.Module): _description_
        unfreeze_pattern (str, optional): _description_. Defaults to "".
        verbose (bool, optional): _description_. Defaults to False.
    """
    if len(unfreeze_pattern) == 0:
        for _, param in module.named_parameters():
            param.requires_grad = False
        return

    pattern = unfreeze_pattern.split("|")

    for name, param in module.named_parameters():
        if any([name.startswith(p) for p in pattern]):
            param.requires_grad = True
            if verbose:
                print(f"Разморожен слой: {name}")
        else:
            param.requires_grad = False


class MultimodalCalorieModel(nn.Module):
    """мультимодальная модель

    Args:
        nn (_type_): _description_
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.image_model = timm.create_model(
            config.IMAGE_MODEL_NAME,
            pretrained=True,
            num_classes=0
        )
        img_out_dim = self.image_model.num_features

        self.text_model = AutoModel.from_pretrained(config.TEXT_MODEL_NAME,low_cpu_mem_usage=False)
        txt_out_dim = self.text_model.config.hidden_size

        hidden_dim = config.HIDDEN_DIM
        dropout = config.DROPOUT

        self.img_proj = nn.Sequential(
            nn.Linear(img_out_dim, hidden_dim)
        )

        self.txt_proj = nn.Sequential(
            nn.Linear(txt_out_dim, hidden_dim)
        )
        # проверка варианта с конкатенацией тензоров
        #self.tab_proj = nn.Sequential(
        #    nn.Linear(2, 64),
        #    nn.LayerNorm(64),
        #    nn.GELU(),
        #    nn.Linear(64, hidden_dim // 2),
        #    nn.LayerNorm(hidden_dim // 2),
        #    nn.GELU()
        #)

        # fusion_dim = hidden_dim + hidden_dim + (hidden_dim // 2)
        #self.head = nn.Sequential(
        #    nn.Linear(fusion_dim, hidden_dim),
        #    nn.LayerNorm(hidden_dim),
        #    nn.GELU(),
        #    nn.Dropout(dropout),
        #    nn.Linear(hidden_dim, config.NUM_CLASSES)
        #)
        
        self.tab_proj = nn.Sequential(
            nn.Linear(2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, hidden_dim),       
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), 
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, config.NUM_CLASSES)
        ) 

    def forward(self, image, input_ids, attention_mask, mass):
        
        image_features = self.image_model(image)
        image_emb = self.img_proj(image_features)

        text_features = self.text_model(input_ids, attention_mask).last_hidden_state[:,  0, :]
        txt_emb = self.txt_proj(text_features)

        #mass = mass.unsqueeze(1)
        tab_emb = self.tab_proj(mass.float())

        #fused = torch.cat([image_emb, txt_emb, tab_emb], dim=1)
        fused = image_emb * txt_emb * tab_emb
        return self.head(fused).squeeze(1)


def train(config, device):
    """функция обучения
    Args:
        config (Config): конфигурация
        device (Device): устройство
    """
    seed_everything(config.SEED)

    # Инициализация модели
    model = MultimodalCalorieModel(config).to(device)
    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)

    set_requires_grad(model.text_model, unfreeze_pattern=config.TEXT_MODEL_UNFREEZE, verbose=True)
    set_requires_grad(model.image_model, unfreeze_pattern=config.IMAGE_MODEL_UNFREEZE, verbose=True)
    
    #print(model.text_model)
    #print(model.image_model)

    # Оптимизатор с разными LR
    optimizer = AdamW([
        {'params': model.text_model.parameters(),'lr': config.TEXT_LR},
        {'params': model.image_model.parameters(),'lr': config.IMAGE_LR},
        {'params': model.img_proj.parameters(),'lr': config.REGRESSOR_LR},
        {'params': model.txt_proj.parameters(),'lr': config.REGRESSOR_LR},
        {'params': model.tab_proj.parameters(),'lr': config.REGRESSOR_LR},
        {'params': model.head.parameters(),'lr': config.REGRESSOR_LR},
    ], weight_decay=1e-2)
    
    total_params = sum(p.numel() for group in optimizer.param_groups for p in group['params'])
    trainable_params = sum(p.numel() for group in optimizer.param_groups for p in group['params'] if p.requires_grad)
    name = config.PROJECT_NAME
    hist = {name: {
        'epoch': [],
        'params': [], 
        'allparams': [], 
        'train_loss': [], 
        'val_loss': [], 
        'train_mae': [], 
        'val_mae': [], 
        'time': []} }

    criterion = nn.L1Loss()

    # Загрузка данных
    transforms = get_transforms(config, ds_type="train")
    val_transforms = get_transforms(config, ds_type="val")
    train_dataset = MultimodalDataset(config, transforms)
    val_dataset = MultimodalDataset(config, val_transforms, ds_type="test")
    train_loader = DataLoader(train_dataset,
                            batch_size=config.BATCH_SIZE,
                            shuffle=True,
                            collate_fn=partial(collate_fn,
                            tokenizer=tokenizer))
    val_loader = DataLoader(val_dataset,
                            batch_size=config.BATCH_SIZE,
                            shuffle=False,
                            collate_fn=partial(collate_fn,
                            tokenizer=tokenizer))

    # инициализируем метрику
    mae_metric_train = torchmetrics.MeanAbsoluteError().to(device)
    mae_metric_val = torchmetrics.MeanAbsoluteError().to(device)
    best_mae_val = float('inf')
    print("training started")
    for epoch in range(config.EPOCHS):
        start_time = time.perf_counter()
        train_loss, train_mae,_ = train_epoch(config, model, train_loader, criterion, optimizer, device, epoch, config.EPOCHS, mae_metric_train)
        val_loss, val_mae, _, _ = validate(config, model, val_loader, criterion, tokenizer, device, epoch, config.EPOCHS, mae_metric_val)
        epoch_time = time.perf_counter() - start_time
        mae_metric_train.reset()
        mae_metric_val.reset()
        
        hist[name]['train_loss'].append(train_loss)
        hist[name]['val_loss'].append(val_loss)
        hist[name]['train_mae'].append(train_mae)
        hist[name]['val_mae'].append(val_mae)
        hist[name]['time'].append(epoch_time)
        hist[name]['epoch'].append(epoch)
        hist[name]['params'].append(trainable_params)
        hist[name]['allparams'].append(total_params)
        
        if val_mae < best_mae_val:
            print(f"New best model! Val MAE improved: {best_mae_val:.2f} -> {val_mae:.2f}")
            best_mae_val = val_mae
            torch.save(model.state_dict(), f'{config.SAVE_PATH}/best_model.pth')
        print(f"Epoch {epoch:02d}/{config.EPOCHS:02d} | "
            f"Params: {total_params}/{trainable_params} | "
            f"Train Loss: {train_loss:.4f} | Train mae: {train_mae:.2f} | "
            f"Val Loss: {val_loss:.4f} | Val mae: {val_mae:.2f} | Time : {epoch_time:.2f}"
            )
    return hist

def train_epoch(config, model, dataloader, criterion, optimizer, device, epoch, epochs, mae_metric):
    """обучение одной эпохи

    Args:
        config (_type_): _description_
        model (_type_): _description_
        dataloader (_type_): _description_
        criterion (_type_): _description_
        optimizer (_type_): _description_
        device (_type_): _description_
        epoch (_type_): _description_
        epochs (_type_): _description_
        mae_metric (_type_): _description_

    Returns:
        _type_: _description_
    """
    model.train()
    total_loss = 0.0
    start_time = time.perf_counter()
    train_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1:02d}/{config.EPOCHS:02d} [Train]", leave=True)
    for batch  in train_bar:
        inputs = {
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device),
                'image': batch['image'].to(device),
                'mass': batch['mass'].to(device)
                }
        labels = batch['label'].to(device)
        optimizer.zero_grad()
        preds  = model(**inputs)
        loss = criterion(preds, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        mae_metric.update(preds, labels)
        train_bar.set_postfix(loss=f"{loss.item():.4f}",mae=f"{mae_metric.compute().item():.2f}")
    avg_loss = total_loss / len(dataloader)
    avg_mae = mae_metric.compute().item()
    epoch_time = time.perf_counter() - start_time
    return avg_loss, avg_mae, epoch_time

def validate(config, model, dataloader, criterion, tokenizer, device, epoch, epochs, mae_metric, val_scaler=True):
    """валидация

    Args:
        config (_type_): _description_
        model (_type_): _description_
        dataloader (_type_): _description_
        criterion (_type_): _description_
        tokenizer (_type_): _description_
        device (_type_): _description_
        epoch (_type_): _description_
        epochs (_type_): _description_
        mae_metric (_type_): _description_
        val_scaler (bool, optional): _description_. Defaults to True.

    Returns:
        _type_: _description_
    """
    model.eval()
    
    scaler = StandardScaler()
    if val_scaler==True:
        scaler = joblib.load(f"{config.SAVE_PATH}/mass_scaler_test.joblib")
    else:
        scaler = joblib.load(f"{config.SAVE_PATH}/mass_scaler_train.joblib")
        
    all_dish_ids = []
    all_targets = []
    all_preds = []
    all_mass = []
    all_texts = []
    val_loss = 0.0
    start_time = time.perf_counter()
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1:02d}/{epochs:02d} [Val]  ", leave=True)
    with torch.no_grad():
        for batch in progress_bar:
            inputs = {
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device),
                'image': batch['image'].to(device),
                'mass': batch['mass'].to(device)
            }
            labels = batch['label'].to(device)
            preds = model(**inputs)
            
            all_preds.extend(preds.cpu().numpy().flatten())
            all_targets.extend(batch["label"].cpu().numpy().flatten())
            all_texts.extend(tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=True))
            #masses_scaled = batch["mass"].cpu().numpy().reshape(-1, 1)
            #masses_real = scaler.inverse_transform(masses_scaled).flatten()
            masses_scaled = batch["mass"].cpu().numpy()
            masses_real = scaler.inverse_transform(masses_scaled)[:, 0]
            all_mass.extend(masses_real)
            all_dish_ids.extend(batch["dish_id"])
            
            loss = criterion(preds, labels)
            val_loss += loss.item()
            mae_metric.update(preds, labels)
            progress_bar.set_postfix(val_mae=f"{mae_metric.compute().item():.2f}")
        avg_loss = val_loss / len(dataloader)
        avg_mae = mae_metric.compute().item()
        epoch_time = time.perf_counter() - start_time
        
        df_results = pd.DataFrame({
                                    "dish_id": all_dish_ids,
                                    "ingredients": all_texts,
                                    "total_mass": all_mass,
                                    "total_calories": all_targets,
                                    "total_calories_pred": all_preds
                                })
        df_results["abs_error"] = (df_results["total_calories"] - df_results["total_calories_pred"]).abs()
        df_results["pct_error"] = (
                                    (df_results["total_calories"] - df_results["total_calories_pred"]).abs()
                                    / df_results["total_calories"].replace(0, float("nan"))
                                ) * 100
        
    return avg_loss, avg_mae, epoch_time, df_results

class DataUtils:
    """
    аналитика
    """

    def __init__(self):
        self.param = None

    @staticmethod
    def confusion_matrix_param(y_test_value: pd.Series, model_pd_value):
        """
        информация из матрици ошибок
        :param y_test_value:
        :param model_pd_value:
        :return:
        """
        cm = confusion_matrix(y_test_value, model_pd_value)
        tp = float(cm[1][1])
        fn = float(cm[1][0])
        fp = float(cm[0][1])
        tn = float(cm[0][0])
        tpr_ = tp / (tp + fn)
        nfpr_ = 1 - fp / (tn + fp)
        accuracy = accuracy_score(y_test_value, model_pd_value)
        out_value = f' TPR[{tpr_:.4f}] FPR[{nfpr_:.4f}] ACC[{accuracy:.4f}]'
        return tpr_, nfpr_, out_value, cm

    @staticmethod
    def tpr_from_confusion_matrix(cm):
        """
        информация из матрицы ошибок
        :param cm: матрица ошибок
        :return:
        """
        tp = float(cm[1][1])
        fn = float(cm[1][0])
        fp = float(cm[0][1])
        tn = float(cm[0][0])
        tpr_ = tp / (tp + fn)
        nfpr_ = 1 - fp / (tn + fp)
        out_value = f' TPR[{tpr_:.4f}] FPR[{nfpr_:.4f}]]'
        return tpr_, nfpr_, out_value, cm

    def quantile_plot(self, df_cp, field):
        """
        искажение нормального распределения
        :param df_cp: входные данные
        :param field: название поля
        :return:
        """
        df_copy = pd.DataFrame(df_cp)
        df_copy[field] = df_copy[field].fillna(df_copy[field].mean())

        d = {0: sorted(norm.rvs(loc=0, scale=1, size=len(df_copy[field]))), 1: sorted(df_copy[field])}

        ddf = pd.DataFrame(d)
        ddf.plot.scatter(0, 1, s=5, grid=True)
        plt.xlabel('Квантили теоретического нормального распределения')
        plt.ylabel('Квантили данных')
        boundaries = self.calculate_outliers(df_copy[field])
        plt.title(f'Квантильный график {field} left[{boundaries[0]:.2f}] right[{boundaries[1]:.2f}]')

    def box_plot(self, df_cp, field):
        """
        формирует боксплот по содержимому датафрейма
        :param df_cp:
        :param field:
        :return:
        """
        pd.DataFrame(df_cp[field]).boxplot(sym='o', whis=1.95, showmeans=True)
        plt.ylabel(f'Диаграмма {field}')
        plt.show()

    def calculate_outliers(self, data):
        """
        вычисление выбросов
        :param data: Series
        :return: допустимое значение
        """
        q25 = data.quantile(0.25)
        q75 = data.quantile(0.75)
        iqr = q75 - q25
        boundaries = (q25 - 1.5 * iqr, q75 + 1.5 * iqr)
        return boundaries

    def out_side(self, df, param_name):
        """
        гистограмма распределения признака и боксплот
        :param df:
        :param param_name:
        :return:
        """
        fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(10, 6), sharex=True)

        ax1.hist(df[param_name], color='blue', bins=15)
        ax1.grid(True, linestyle='--', alpha=0.6)

        ax1.set_title('Гистограмма ' + param_name)
        ax1.axvline(df[param_name].median(), color='red', linestyle='dotted', linewidth=2, label='median')
        ax1.axvline(df[param_name].min(), color='red', linestyle='dotted', linewidth=2)
        ax1.axvline(df[param_name].max(), color='red', linestyle='dotted', linewidth=2)

        ax1.text(df[param_name].median(), -100, 'median', rotation=0)
        ax1.text(df[param_name].min(), -100, 'min', rotation=0)
        ax1.text(df[param_name].max(), 100, 'max', rotation=0)

        ax2.boxplot(df[param_name], showmeans=False, orientation='horizontal');
        
        ax2.set_axisbelow(True)
        ax2.grid(True, axis='x', linestyle='--', alpha=0.6)
        
        ax2.axvline(df[param_name].median(), color='blue', linestyle='dotted', linewidth=2)
        ax2.set_title('Распределение для ' + param_name)

    def get_percent_nan(self, df_in):
        """
        вычисление процента пропусков
        :param df_in:
        :return:
        """
        missing_values = ((df_in.isna().sum() / len(df_in)) * 100).sort_values(ascending=False)
        print('Процент пропущенных значений:\n', missing_values)

    def delete_outliers(self, df, field_name):
        """
        обработка пропусков
        :param df:
        :param field_name:
        :return:
        """
        print(f'(prepare_outliers_{field_name}) 1. Begin Shape: {df.shape}')
        boundaries = self.calculate_outliers(df[field_name])
        df.loc[df[field_name] < boundaries[0], field_name] = round(boundaries[0])
        df.loc[df[field_name] > boundaries[1], field_name] = round(boundaries[1])
        print(f'(prepare_outliers_{field_name}) 2. End Shape: {df.shape}')
        
        
    # функции для отображения графиков и объединенных статистик
def print_statistic(histories: dict):
    """Визуализация истории обучения с уникальным цветом для каждой кривой."""
    if not histories:
        print("Нет данных для отображения.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for name, hist in histories.items():
        data = hist[name] if isinstance(hist, dict) and name in hist else hist
        epochs = range(1, len(data['train_loss']) + 1)

        axes[0].plot(epochs, data['train_loss'], linestyle='-', marker='o', label=f"{name} Train Loss")
        axes[0].plot(epochs, data['val_loss'],   linestyle='-',  marker='x', label=f"{name} Val Loss")

        axes[1].plot(epochs, data['train_mae'],  linestyle='-', marker='o', label=f"{name} Train mae")
        axes[1].plot(epochs, data['val_mae'],    linestyle='-',  marker='x', label=f"{name} Val mae")

    axes[0].set_title("Сравнение кривых потерь (Loss)")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Сравнение MAE")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("MAE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def history_to_dataframe(data):
    """преобразует статистику в датафрейм

    Args:
        data (_type_): _description_

    Returns:
        _type_: _description_
    """
    return pd.DataFrame(dict([(k, pd.Series(v)) for k, v in data.items()]))

def get_combined_df(histories: dict[str, dict]) -> pd.DataFrame:
    """Объединяет произвольное количество историй обучения в один DataFrame.
    Args:
        histories: Словарь формата {'имя_модели': словарь_с_историей}.
    """
    dfs = []
    for name, hist in histories.items():
        data = hist[name] 
        df = history_to_dataframe(data)
        df['model'] = name
        dfs.append(df)
        
    return pd.concat(dfs, ignore_index=True)
    
def unpack_to_folder(exernal_path, folder_path):
    """ скачивание и распаковка
    Args:
        exernal_path (str): внешний урл
        folder_path (str): путь назначения
    """
    url = exernal_path
    extract_dir = folder_path
    os.makedirs(extract_dir, exist_ok=True)
    with urllib.request.urlopen(url) as response:
        with zipfile.ZipFile(io.BytesIO(response.read())) as zip_ref:
            zip_ref.extractall(extract_dir)

    print(f'Файлы распакованы в {extract_dir}')
    
class BaseConfig:
        """класс для работы с конфигурацией
        """
        def save(self, path: str = "config.json"):
            if os.path.dirname(path):
                os.makedirs(os.path.dirname(path), exist_ok=True)

            all_attrs = {**type(self).__dict__, **self.__dict__}
            config_dict = {
                k: v for k, v in all_attrs.items()
                if not k.startswith("__")
                and not isinstance(v, (classmethod, staticmethod))
                and not callable(v)
            }

            with open(path, "w", encoding="utf-8") as f:
                json.dump(config_dict, f, indent=4, ensure_ascii=False)

        @classmethod
        def load(cls, path: str = "config.json", verbose: bool = True):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            instance = cls()
            for k, v in data.items():
                setattr(instance, k, v)
                if verbose:
                    print(f"{k}: {v}")
            return instance
    
def print_image(config, loader, tokenizer, ds_type='train'):
    """рисование изображения из лоадера

    Args:
        config (_type_): _description_
        loader (_type_): _description_
        tokenizer (_type_): _description_
        ds_type (str, optional): _description_. Defaults to 'train'.
    """
    scaler = StandardScaler()
    scaler = joblib.load(f"{config.SAVE_PATH}/mass_scaler_{ds_type}.joblib")
    cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)
    batch = next(iter(loader))
    images = batch["image"][:4]
    #masses_scaled = batch["mass"][:4].cpu().numpy().reshape(-1, 1)
    #masses_real = scaler.inverse_transform(masses_scaled).flatten()
    masses_scaled = batch["mass"][:4].cpu().numpy()
    masses_real = scaler.inverse_transform(masses_scaled)[:, 0]
    texts = tokenizer.batch_decode(batch["input_ids"][:4], skip_special_tokens=True)
    dish_ids = batch["dish_id"][:4]

    mean = cfg.mean
    std = cfg.std
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, img_tensor, mass, d_id, text  in zip(axes, images, masses_real, dish_ids, texts):
        img = img_tensor.permute(1, 2, 0).cpu().numpy()
        img = (img * std + mean).clip(0, 1)
        file_name = os.path.basename(str(d_id))
        ax.imshow(img)
        ax.set_title(f"Файл: {file_name}\nМасса: {mass:.1f} г", fontsize=10)
        wrapped_text = textwrap.fill(text, width=28)
        ax.set_xlabel(wrapped_text, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.show()
    
def print_from_id(config, df_res, dish_id):
    """Рисует одно изображение и статистику по заданному dish_id из итогового датафрейма.

    Args:
        df_res (pd.DataFrame): итоговый датафрейм с предсказаниями.
        dish_id (str | int): идентификатор блюда для поиска.
    """
    sample_df = df_res[df_res["dish_id"].astype(str) == str(dish_id)]
    if sample_df.empty:
        print(f"Блюдо с dish_id='{dish_id}' не найдено в датафрейме.")
        return

    row = sample_df.iloc[0]
    img_path = os.path.join(str(config.DATA_PATH), "images", str(row["dish_id"]), "rgb.png")
    image = Image.open(img_path).convert("RGB")
    ingr_text = textwrap.fill(str(row["ingredients"]), width=45)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image)
    ax.set_title(
        f"ID: {row['dish_id']} | mass: {row['total_mass']:.1f} г\n"
        f"Факт: {row['total_calories']:.1f} ккал | Предск: {row['total_calories_pred']:.1f} ккал | Err: {row['abs_error']:.1f} ккал",
        fontsize=10
    )
    ax.set_xlabel(ingr_text, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    plt.show()

def print_from_stat(config, df_res):
    """рисует 3х3 изображения из итогового датафрейма

    Args:
        df_res (_type_): датафрейма
    """
    sample_df = df_res.sort_values(by="abs_error", ascending=False).head(6)
    fig, axes = plt.subplots(2, 3, figsize=(15, 11))
    for ax, (_, row) in zip(axes.flat, sample_df.iterrows()):
        dish_id = row["dish_id"]
        img_path = os.path.join(str(config.DATA_PATH), "images", str(dish_id), "rgb.png")
        image = Image.open(img_path).convert("RGB")
        ingr_text = textwrap.fill(str(row["ingredients"]), width=38)
        ax.imshow(image)
        ax.set_title(
            f"ID: {dish_id} | mass: {row['total_mass']:.1f} г\n"
            f"Факт: {row['total_calories']:.1f} ккал | Предск: {row['total_calories_pred']:.1f} ккал | Err: {row['abs_error']:.1f} ккал",
            fontsize=10
        )
        ax.set_xlabel(ingr_text, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.show()

def histogramm_mae(df_res):
    """гистограмма распределения MAE

    Args:
        df_res (_type_): итоговый датафрейм
    """
    mae = df_res["abs_error"].mean()
    median_err = df_res["abs_error"].median()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_axisbelow(True)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.hist(df_res["abs_error"], bins=30, color='steelblue', edgecolor='black', alpha=0.8)
    ax.axvline(mae, color='red', linestyle='--', linewidth=2, label=f'MAE (среднее): {mae:.1f} ккал')
    ax.axvline(median_err, color='green', linestyle='-.', linewidth=2, label=f'Медиана: {median_err:.1f} ккал')
    ax.set_title("Распределение абсолютной ошибки предсказания калорийности (MAE)", fontsize=12)
    ax.set_xlabel("Абсолютная ошибка (ккал)", fontsize=10)
    ax.set_ylabel("Количество блюд", fontsize=10)
    ax.legend()
    plt.tight_layout()
    plt.show()
    
