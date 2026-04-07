import re
import string
import numpy as np
import pandas as pd
from collections import Counter
import os
import gc
import time

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import RobertaTokenizer, RobertaForSequenceClassification, get_linear_schedule_with_warmup
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from torch.cuda.amp import autocast, GradScaler


N = 3
K = 3
top_K = 100
local_path = './finetuned_roberta'
USE_FINETUNED_MODEL = True

# A100 优化配置
A100_CONFIG = {
    'batch_size': 64,          # A100 可以轻松处理 64-128
    'inference_batch_size': 128, # 推理时可以用更大的 batch
    'num_workers': 8,          # 多进程数据加载
    'pin_memory': True,        # 加速 GPU 数据传输
    'max_len': 512,            # RoBERTa 最大长度
    'epochs': 50,               # A100 可以训练更多 epochs
    'learning_rate': 3e-5,     # 稍微提高学习率
    'warmup_steps': 100,       # 学习率预热
    'gradient_accumulation_steps': 1,  # 梯度累积
    'max_grad_norm': 1.0,      # 梯度裁剪
    'mixed_precision': True,   # 混合精度训练
    'compile_model': True,     # PyTorch 2.0 编译优化
}


def extract_stylistic_features(text: str):
    text = text.strip()
    char_len = len(text)
    if char_len == 0:
        return np.zeros(8)
    words = text.split()
    word_count = len(words)
    
    if word_count == 0:
        avg_word_len = 0
        short_word_count = 0
        hapax_legomena = 0
    else:
        avg_word_len = np.mean([len(w) for w in words])
        short_word_count = sum(1 for w in words if len(w) <= N)
        word_freq = Counter(words)
        hapax_legomena = sum(1 for count in word_freq.values() if count == 1)
    
    digit_count = sum(c.isdigit() for c in text)
    upper_count = sum(c.isupper() for c in text)
    digit_ratio = digit_count / char_len
    upper_ratio = upper_count / char_len
    word_freq = Counter(words)
    hapax_legomena = sum(1 for count in word_freq.values() if count == 1)
    punct_count = sum(1 for c in text if c in string.punctuation)
    
    features = np.array([
        char_len, word_count, avg_word_len, short_word_count,
        digit_ratio, upper_ratio, hapax_legomena, punct_count
    ])

    return features


def extract_char_ngrams(text):
    if len(text) < K:
        return []
    ngrams = []
    for i in range(len(text) - K + 1):
        ngrams.append(text[i:i+K])

    ngram_counter = Counter(ngrams)
    top_ngrams = []
    for item in ngram_counter.most_common(top_K):
        ngram = item[0]
        top_ngrams.append(ngram)
    return top_ngrams


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )
        item_dict = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }
        if self.labels is not None:
            item_dict['labels'] = torch.tensor(self.labels[item], dtype=torch.long)
        return item_dict


def log_metrics_to_tensorboard(writer, metrics, step, prefix=""):
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            writer.add_scalar(f'{prefix}{key}', value, step)


def log_confusion_matrix(writer, y_true, y_pred, step, class_names=['Class 0', 'Class 1']):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    writer.add_figure('confusion_matrix', plt.gcf(), step)
    plt.close()


def get_gpu_memory_info():
    """获取 GPU 内存信息"""
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory
        allocated_memory = torch.cuda.memory_allocated(0)
        cached_memory = torch.cuda.memory_reserved(0)
        free_memory = total_memory - cached_memory
        
        return {
            'total': total_memory / 1024**3,  # GB
            'allocated': allocated_memory / 1024**3,
            'cached': cached_memory / 1024**3,
            'free': free_memory / 1024**3
        }
    return None


def print_gpu_status():
    """打印 GPU 状态"""
    gpu_info = get_gpu_memory_info()
    if gpu_info:
        print(f"🔥 A100 GPU 状态:")
        print(f"   总内存: {gpu_info['total']:.1f} GB")
        print(f"   已分配: {gpu_info['allocated']:.1f} GB")
        print(f"   已缓存: {gpu_info['cached']:.1f} GB")
        print(f"   可用: {gpu_info['free']:.1f} GB")
    else:
        print("❌ 未检测到 GPU")


if __name__ == '__main__':
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = f'./runs/text_classification_a100_{timestamp}'
    writer = SummaryWriter(log_dir)
    print(f"🚀 A100 优化版本启动！")
    print(f"TensorBoard日志将保存到: {log_dir}")
    print(f"使用以下命令启动TensorBoard: tensorboard --logdir {log_dir}")
    
    # 打印 GPU 状态
    print_gpu_status()
    
    global_step = 0
    
    print("=" * 80)
    print("🎯 A100 优化配置:")
    for key, value in A100_CONFIG.items():
        print(f"   {key}: {value}")
    print("=" * 80)
    
    train_path = r'/root/zyx/AIGC/task1/data/SubtaskA-20260117T150631Z-3-001/SubtaskA/subtaskA_train_monolingual.jsonl'
    dev_path = r'/root/zyx/AIGC/task1/data/SubtaskA-20260117T150631Z-3-001/SubtaskA/subtaskA_dev_monolingual.jsonl'
    
    print("📊 加载数据...")
    start_time = time.time()
    train_df = pd.read_json(train_path, lines=True)
    dev_df = pd.read_json(dev_path, lines=True)
    load_time = time.time() - start_time
    print(f"   数据加载耗时: {load_time:.2f} 秒")
    
    X_text_train = train_df['text'].values
    y_train = train_df['label'].values
    X_text_val = dev_df['text'].values
    y_val = dev_df['label'].values
    
    print(f"   训练集: {len(X_text_train):,}, 验证集: {len(X_text_val):,}")
    
    print("\n" + "=" * 80)
    print("🔧 步骤 1: 提取风格特征 (并行处理)")
    print("=" * 80)
    
    start_time = time.time()
    feature_series = train_df['text'].apply(extract_stylistic_features)
    X_style_train = np.vstack(feature_series.values)
    feature_series_val = dev_df['text'].apply(extract_stylistic_features)
    X_style_val = np.vstack(feature_series_val.values)
    feature_time = time.time() - start_time
    print(f"   风格特征提取耗时: {feature_time:.2f} 秒")
    
    scaler_style = StandardScaler()
    X_style_train = scaler_style.fit_transform(X_style_train)
    X_style_val = scaler_style.transform(X_style_val)
    
    print("\n" + "=" * 80)
    print("🔧 步骤 2: 提取 n-grams 特征 (A100 优化)")
    print("=" * 80)
    
    start_time = time.time()
    vectorizer = TfidfVectorizer(
        analyzer='char', 
        ngram_range=(2, 4), 
        max_features=10000,  # A100 可以处理更多特征
        sublinear_tf=True,   # 使用 sublinear TF
        min_df=1,            # 最小文档频率
        max_df=0.95          # 最大文档频率
    )
    X_ngram_train = vectorizer.fit_transform(X_text_train).toarray()
    X_ngram_val = vectorizer.transform(X_text_val).toarray()
    ngram_time = time.time() - start_time
    print(f"   n-grams 特征提取耗时: {ngram_time:.2f} 秒")
    print(f"   特征矩阵形状: 训练集 {X_ngram_train.shape}, 验证集 {X_ngram_val.shape}")
    
    scaler_ngram = StandardScaler()
    X_ngram_train = scaler_ngram.fit_transform(X_ngram_train)
    X_ngram_val = scaler_ngram.transform(X_ngram_val)
    
    print("\n" + "=" * 80)
    print("🤖 步骤 3: 训练 RoBERTa 模型 (A100 加速版)")
    print("=" * 80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 使用设备: {device}")
    
    if USE_FINETUNED_MODEL and os.path.exists(local_path):
        print(f"⚡ 从 {local_path} 加载已微调的 RoBERTa 模型...")
        model = RobertaForSequenceClassification.from_pretrained(local_path)
        tokenizer = RobertaTokenizer.from_pretrained(local_path)
    else:
        print("🚀 从头微调 RoBERTa 模型 (A100 优化)...")
        model = RobertaForSequenceClassification.from_pretrained('roberta-base', num_labels=2)
        tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
        
        model.to(device)
        
        # PyTorch 2.0 编译优化 (如果可用)
        if A100_CONFIG['compile_model'] and hasattr(torch, 'compile'):
            print("🔥 启用 PyTorch 2.0 编译优化...")
            model = torch.compile(model)
        
        # A100 优化的 DataLoader
        train_dataset = TextDataset(X_text_train, y_train, tokenizer, max_len=A100_CONFIG['max_len'])
        val_dataset = TextDataset(X_text_val, y_val, tokenizer, max_len=A100_CONFIG['max_len'])
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=A100_CONFIG['batch_size'],
            num_workers=A100_CONFIG['num_workers'],
            shuffle=True,
            pin_memory=A100_CONFIG['pin_memory'],
            persistent_workers=True  # 保持 worker 进程
        )
        
        val_loader = DataLoader(
            val_dataset, 
            batch_size=A100_CONFIG['batch_size'],
            num_workers=A100_CONFIG['num_workers'],
            shuffle=False,
            pin_memory=A100_CONFIG['pin_memory'],
            persistent_workers=True
        )
        
        # 优化器和调度器
        optimizer = AdamW(
            model.parameters(), 
            lr=A100_CONFIG['learning_rate'],
            weight_decay=0.01,
            eps=1e-8
        )
        
        total_steps = len(train_loader) * A100_CONFIG['epochs']
        scheduler = get_linear_schedule_with_warmup(
            optimizer, 
            num_warmup_steps=A100_CONFIG['warmup_steps'], 
            num_training_steps=total_steps
        )
        
        # 混合精度训练
        scaler = GradScaler() if A100_CONFIG['mixed_precision'] else None
        
        best_val_acc = 0
        patience = 3
        patience_counter = 0
        
        print(f"📈 开始训练 {A100_CONFIG['epochs']} 个 epochs...")
        print(f"🔥 Batch Size: {A100_CONFIG['batch_size']}")
        print(f"🔥 混合精度: {A100_CONFIG['mixed_precision']}")
        
        for epoch in range(A100_CONFIG['epochs']):
            epoch_start_time = time.time()
            
            # 训练阶段
            model.train()
            total_loss = 0
            train_correct = 0
            train_total = 0
            
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{A100_CONFIG['epochs']} [TRAIN]")
            
            for batch_idx, batch in enumerate(progress_bar):
                input_ids = batch['input_ids'].to(device, non_blocking=True)
                attention_mask = batch['attention_mask'].to(device, non_blocking=True)
                labels = batch['labels'].to(device, non_blocking=True)
                
                optimizer.zero_grad()
                
                # 混合精度前向传播
                if A100_CONFIG['mixed_precision']:
                    with autocast():
                        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                        loss = outputs.loss
                    
                    scaler.scale(loss).backward()
                    
                    # 梯度裁剪
                    if A100_CONFIG['max_grad_norm'] > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), A100_CONFIG['max_grad_norm'])
                    
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs.loss
                    loss.backward()
                    
                    if A100_CONFIG['max_grad_norm'] > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), A100_CONFIG['max_grad_norm'])
                    
                    optimizer.step()
                
                scheduler.step()
                total_loss += loss.item()
                
                preds = torch.argmax(outputs.logits, dim=1)
                train_correct += (preds == labels).sum().item()
                train_total += labels.size(0)
                
                # 更新进度条
                current_acc = train_correct / train_total
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{current_acc:.4f}',
                    'lr': f'{scheduler.get_last_lr()[0]:.2e}'
                })
                
                # 记录到 TensorBoard
                if batch_idx % 50 == 0:
                    step = global_step + epoch * len(train_loader) + batch_idx
                    writer.add_scalar('roberta/train_loss_step', loss.item(), step)
                    writer.add_scalar('roberta/learning_rate', scheduler.get_last_lr()[0], step)
            
            avg_train_loss = total_loss / len(train_loader)
            train_acc = train_correct / train_total
            
            # 验证阶段
            model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{A100_CONFIG['epochs']} [VAL]"):
                    input_ids = batch['input_ids'].to(device, non_blocking=True)
                    attention_mask = batch['attention_mask'].to(device, non_blocking=True)
                    labels = batch['labels'].to(device, non_blocking=True)
                    
                    if A100_CONFIG['mixed_precision']:
                        with autocast():
                            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                            loss = outputs.loss
                    else:
                        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                        loss = outputs.loss
                    
                    val_loss += loss.item()
                    
                    preds = torch.argmax(outputs.logits, dim=1)
                    val_correct += (preds == labels).sum().item()
                    val_total += labels.size(0)
            
            avg_val_loss = val_loss / len(val_loader)
            val_acc = val_correct / val_total
            epoch_time = time.time() - epoch_start_time
            
            print("-" * 80)
            print(f"📊 Epoch {epoch+1}/{A100_CONFIG['epochs']} 完成 (耗时: {epoch_time:.1f}s)")
            print(f"   训练 - Loss: {avg_train_loss:.4f} | Acc: {train_acc*100:.2f}%")
            print(f"   验证 - Loss: {avg_val_loss:.4f} | Acc: {val_acc*100:.2f}%")
            print_gpu_status()
            print("-" * 80)
            
            # 记录到 TensorBoard
            writer.add_scalar('roberta/epoch_train_loss', avg_train_loss, epoch)
            writer.add_scalar('roberta/epoch_train_acc', train_acc, epoch)
            writer.add_scalar('roberta/epoch_val_loss', avg_val_loss, epoch)
            writer.add_scalar('roberta/epoch_val_acc', val_acc, epoch)
            writer.add_scalar('system/epoch_time', epoch_time, epoch)
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                model.save_pretrained('./finetuned_roberta')
                tokenizer.save_pretrained('./finetuned_roberta')
                print(f"✅ 保存最佳模型 (val_acc: {val_acc*100:.2f}%)")
                patience_counter = 0
            else:
                patience_counter += 1
                print(f"⏳ Early Stopping 计数: {patience_counter}/{patience}")
                if patience_counter >= patience:
                    print("🛑 触发 Early Stopping!")
                    break
            
            # 清理 GPU 内存
            torch.cuda.empty_cache()
            gc.collect()
        
        model = RobertaForSequenceClassification.from_pretrained('./finetuned_roberta')
        tokenizer = RobertaTokenizer.from_pretrained('./finetuned_roberta')
    
    model.to(device)
    model.eval()
    
    print("\n" + "=" * 80)
    print("⚡ 步骤 4: 获取 RoBERTa 预测概率 (A100 加速)")
    print("=" * 80)
    
    def get_roberta_probs(texts, dataset_name="dataset"):
        dataset = TextDataset(texts, None, tokenizer, max_len=A100_CONFIG['max_len'])
        loader = DataLoader(
            dataset, 
            batch_size=A100_CONFIG['inference_batch_size'],
            num_workers=A100_CONFIG['num_workers'],
            shuffle=False,
            pin_memory=A100_CONFIG['pin_memory']
        )
        
        all_probs = []
        start_time = time.time()
        
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"获取 RoBERTa 概率 ({dataset_name})"):
                input_ids = batch['input_ids'].to(device, non_blocking=True)
                attention_mask = batch['attention_mask'].to(device, non_blocking=True)
                
                if A100_CONFIG['mixed_precision']:
                    with autocast():
                        outputs = model(input_ids, attention_mask=attention_mask)
                        probs = torch.softmax(outputs.logits, dim=1)
                else:
                    outputs = model(input_ids, attention_mask=attention_mask)
                    probs = torch.softmax(outputs.logits, dim=1)
                
                all_probs.extend(probs.cpu().numpy())
        
        inference_time = time.time() - start_time
        print(f"   {dataset_name} 推理耗时: {inference_time:.2f} 秒")
        return np.array(all_probs)
    
    roberta_train_probs = get_roberta_probs(X_text_train, "训练集")
    roberta_val_probs = get_roberta_probs(X_text_val, "验证集")
    
    print("\n" + "=" * 80)
    print("🔀 步骤 5: 交叉验证融合 (A100 并行优化)")
    print("=" * 80)
    
    n_splits = 5
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    style_train_pos_oof = np.zeros(len(X_text_train))
    hybrid_train_pos_oof = np.zeros(len(X_text_train))
    
    print(f"\n🔄 开始 {n_splits}-折交叉验证，获取 OOF 概率...")
    cv_start_time = time.time()
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_text_train)):
        print(f"\n--- Fold {fold+1}/{n_splits} ---")
        
        X_train_fold_text = X_text_train[train_idx]
        X_style_train_fold = X_style_train[train_idx]
        X_ngram_train_fold = X_ngram_train[train_idx]
        y_train_fold = y_train[train_idx]
        
        X_val_fold_text = X_text_train[val_idx]
        X_style_val_fold = X_style_train[val_idx]
        X_ngram_val_fold = X_ngram_train[val_idx]
        
        clf_style = LogisticRegression(C=1.0, max_iter=5000, n_jobs=-1, solver='lbfgs', tol=1e-4)
        clf_style.fit(X_style_train_fold, y_train_fold)
        style_train_pos_oof[val_idx] = clf_style.predict_proba(X_style_val_fold)[:, 1]
        
        clf_ngram = LogisticRegression(C=1.0, max_iter=5000, n_jobs=-1, solver='lbfgs', tol=1e-4)
        clf_ngram.fit(X_ngram_train_fold, y_train_fold)
        hybrid_train_pos_oof[val_idx] = clf_ngram.predict_proba(X_ngram_val_fold)[:, 1]
        
        print(f"Fold {fold+1} 完成")
    
    cv_time = time.time() - cv_start_time
    print(f"\n✅ 交叉验证完成！耗时: {cv_time:.2f} 秒")
    
    print("\n🎯 在完整训练集上训练最终分类器...")
    
    clf_style_final = LogisticRegression(C=1.0, max_iter=5000, n_jobs=-1, solver='lbfgs', tol=1e-4)
    clf_style_final.fit(X_style_train, y_train)
    style_val_pos = clf_style_final.predict_proba(X_style_val)[:, 1]
    
    clf_ngram_final = LogisticRegression(C=1.0, max_iter=5000, n_jobs=-1, solver='lbfgs', tol=1e-4)
    clf_ngram_final.fit(X_ngram_train, y_train)
    hybrid_val_pos = clf_ngram_final.predict_proba(X_ngram_val)[:, 1]
    
    X_final_train = np.column_stack([
        style_train_pos_oof,
        hybrid_train_pos_oof,
        roberta_train_probs[:, 1]
    ])
    
    X_final_val = np.column_stack([
        style_val_pos,
        hybrid_val_pos,
        roberta_val_probs[:, 1]
    ])
    
    print(f"\n📊 最终特征矩阵:")
    print(f"   训练集: {X_final_train.shape}")
    print(f"   验证集: {X_final_val.shape}")
    
    # 检查并处理 NaN 值
    print("\n🔍 检查 NaN 值...")
    import pandas as pd
    df_train = pd.DataFrame(X_final_train, columns=['style_pos', 'hybrid_pos', 'roberta_pos'])
    
    nan_counts = df_train.isna().sum()
    print(f"训练集 NaN 数量: {nan_counts}")
    
    if nan_counts.sum() > 0:
        print("⚠️  发现 NaN 值，正在处理...")
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy='mean')
        X_final_train = imputer.fit_transform(X_final_train)
        X_final_val = imputer.transform(X_final_val)
        print("✅ NaN 值已用均值填充")
    else:
        print("✅ 未发现 NaN 值")
    
    print("\n" + "=" * 80)
    print("🏆 步骤 6: 训练融合模型")
    print("=" * 80)
    
    fusion_start_time = time.time()
    clf_final = LogisticRegression(C=1.0, max_iter=5000, n_jobs=-1, solver='lbfgs', tol=1e-4)
    clf_final.fit(X_final_train, y_train)
    fusion_time = time.time() - fusion_start_time
    
    final_preds = clf_final.predict(X_final_val)
    final_acc = accuracy_score(y_val, final_preds)
    final_prec = precision_score(y_val, final_preds, zero_division=0)
    final_recall = recall_score(y_val, final_preds, zero_division=0)
    final_f1 = f1_score(y_val, final_preds, zero_division=0)
    
    total_time = time.time() - start_time
    
    print("\n" + "=" * 80)
    print("🎉 A100 优化版本 - 最终性能报告")
    print("=" * 80)
    print(f"🏆 准确率 (Accuracy): {final_acc * 100:.2f}%")
    print(f"🎯 精确率 (Precision): {final_prec * 100:.2f}%")
    print(f"🔍 召回率 (Recall): {final_recall * 100:.2f}%")
    print(f"⚡ F1分数 (F1 Score): {final_f1 * 100:.2f}%")
    print(f"⏱️  总训练时间: {total_time:.1f} 秒 ({total_time/60:.1f} 分钟)")
    print(f"🔥 融合模型训练时间: {fusion_time:.2f} 秒")
    print("=" * 80)
    
    print("\n📈 各单模型在验证集上的表现：")
    style_preds_val = clf_style_final.predict(X_style_val)
    print(f"   风格分类器: 准确率 = {accuracy_score(y_val, style_preds_val)*100:.2f}%")
    
    ngram_preds_val = clf_ngram_final.predict(X_ngram_val)
    print(f"   n-gram分类器: 准确率 = {accuracy_score(y_val, ngram_preds_val)*100:.2f}%")
    
    roberta_preds_val = np.argmax(roberta_val_probs, axis=1)
    print(f"   RoBERTa: 准确率 = {accuracy_score(y_val, roberta_preds_val)*100:.2f}%")
    
    print_gpu_status()
    
    # 记录到 TensorBoard
    final_metrics_dict = {
        'final_accuracy': final_acc,
        'final_precision': final_prec,
        'final_recall': final_recall,
        'final_f1': final_f1,
        'total_time': total_time
    }
    log_metrics_to_tensorboard(writer, final_metrics_dict, global_step, 'final_model/')
    log_confusion_matrix(writer, y_val, final_preds, global_step)
    
    if final_acc >= 0.7:
        print(f"\n🎉 [PASS] 模型通过性能验证！准确率达到: {final_acc * 100:.2f}%")
    else:
        print(f"\n⚠️  [FAIL] 模型未通过性能验证。准确率: {final_acc * 100:.2f}%，未达到70%阈值")
    
    writer.close()
    print(f"\n📊 TensorBoard日志已保存到: {log_dir}")
    print(f"🚀 启动命令: tensorboard --logdir {log_dir}")
    print("=" * 80)