# HW3-1 Naive DQN (Static Mode)

這個資料夾包含針對作業 HW3-1 的 GridWorld DQN 實作，已改寫為 PyTorch Lightning 版本，並加入較穩定的訓練技巧。

檔案:
- `gridworld_env.py`: 5x5 GridWorld 環境（靜態配置）
- `replay_buffer.py`: 經驗回放池實作
- `dqn_model.py`: 簡單 MLP DQN 網路
- `dqn_lightning.py`: Lightning 版 DQN 與訓練邏輯
- `train_dqn.py`: Lightning 訓練入口
- `evaluate_dqn.py` / `eval_and_visualize.py`: 模型評估與路徑視覺化
- `requirements.txt`: 相依套件

訓練改進:
- Double DQN 目標估計，降低 Q 值高估
- Huber loss 取代 MSE，對 outlier 較穩定
- gradient clipping
- cosine learning-rate scheduling
- 仍保留 epsilon-greedy 探索與 target network

使用方式（在工作目錄下）:

```bash
pip install -r requirements.txt
# static mode 範例訓練
python train_dqn.py --episodes 500 --env_mode static

# random mode 範例訓練
python train_dqn.py --episodes 1000 --env_mode random --hidden 256 --batch_size 128 --lr 5e-4 --eps_decay 15000
```

預設情況下輸出與重要產物會放到 `artifacts/` 資料夾（模型、訓練紀錄、視覺化圖片等）。你也可以指定 `--model_path` 與 `--log_path` 來覆寫輸出位置。

評估與路徑圖:

```bash
# 在 random mode 下進行批次評估（10 組隨機地圖）
python eval_random_mode.py --model_path artifacts/dqn_random_mode_optimized.pth

# 產生並儲存三個成功案例的視覺化圖（gridworld_path.png），預設會輸出至 artifacts/
python eval_and_visualize.py --model_path artifacts/dqn_random_mode_optimized.pth
```

輸出的路徑圖會標示 start、goal、pit、wall 與每一步的箭頭方向。

垃圾檔與歸檔

若你要將現有模型、訓練紀錄與圖片一次整理到 `artifacts/`，可執行：

```bash
python archive_artifacts.py
```

這會自動建立 `artifacts/` 並把專案根目錄下的 `*.pth`, `gridworld_path.png`, `training_*.txt` 與 `training_log*.txt` 移入該資料夾。
