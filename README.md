[立即打开在线回测工具](https://baiyan-ma-backtest.streamlit.app/)

# 双均线量化策略回测工具

使用 Streamlit 展示 A 股双均线策略的历史回测结果、交易记录与图表。可选使用 DeepSeek 生成回测结果解读。

## 运行环境

- Python 3.11 至 3.13，建议使用 Python 3.13
- Tushare Token，且账号具备日线行情接口访问权限
- DeepSeek API Key，仅在启用 AI 解读时需要

## 本地运行

下载仓库并在项目目录的终端执行：

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py
```

macOS 或 Linux：

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

打开终端中显示的本地网址，输入自己的 Tushare Token 和股票代码，设置参数后点击「开始回测」。如开启 DeepSeek 解读，还需要输入自己的 DeepSeek API Key。

## 部署为网页

可将仓库连接至 Streamlit Community Cloud，选择 `app.py` 作为入口。部署完成后，可将应用网址分享给使用者。每位使用者自行输入 Token。Linux 部署时 `packages.txt` 会安装图表中文字体。

## 说明

本工具用于课程学习和策略演示。历史回测结果受数据和模型假设影响，不代表未来收益，也不构成投资建议。
