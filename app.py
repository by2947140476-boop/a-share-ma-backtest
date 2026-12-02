# Allow VS Code's Run Python File button to start the Streamlit application.
if __name__ == "__main__":
    import sys

    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True) is None:
        from streamlit.web import cli as streamlit_cli

        sys.argv = [
            "streamlit",
            "run",
            __file__,
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "false",
            "--browser.gatherUsageStats",
            "false",
        ]
        sys.exit(streamlit_cli.main())

import streamlit as st
import tushare as ts
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import numpy as np

warnings.filterwarnings("ignore")

# ====================== DeepSeek 依赖 ======================
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


# ====================== 页面基础配置 ======================
st.set_page_config(
    page_title="双均线量化策略回测工具",
    page_icon="📈",
    layout="wide"
)

plt.rcParams["font.sans-serif"] = ["SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False


# ====================== 内置常用A股股票库 ======================
@st.cache_data(ttl=86400)
def get_stock_list():
    stock_dict = {
        "贵州茅台": "600519",
        "五粮液": "000858",
        "伊利股份": "600887",
        "海天味业": "603288",
        "泸州老窖": "000568",
        "山西汾酒": "600809",

        "中国平安": "601318",
        "招商银行": "600036",
        "工商银行": "601398",
        "建设银行": "601939",
        "宁波银行": "002142",

        "宁德时代": "300750",
        "比亚迪": "002594",
        "隆基绿能": "601012",
        "阳光电源": "300274",
        "通威股份": "600438",

        "药明康德": "603259",
        "爱尔眼科": "300015",
        "恒瑞医药": "600276",
        "迈瑞医疗": "300760",

        "三一重工": "600031",
        "美的集团": "000333",
        "格力电器": "000651",
        "万科A": "000002",
        "中国石油": "601857",
        "中国中免": "601888",

        "西藏珠峰": "600338",
        "紫金矿业": "601899",
        "赣锋锂业": "002460",
        "天齐锂业": "002466"
    }
    return stock_dict


# ====================== 策略核心函数 ======================
def run_strategy(
    ts_token,
    stock_code,
    start_date,
    end_date,
    initial_cash,
    short_ma,
    long_ma,
    stop_loss,
    use_volume_filter=True
):
    """运行双均线策略并返回结果"""

    pro = ts.pro_api(ts_token)

    # 1. 获取数据
    try:
        s = start_date.replace("-", "")
        e = end_date.replace("-", "")

        if stock_code.startswith("6"):
            ts_code = f"{stock_code}.SH"
        else:
            ts_code = f"{stock_code}.SZ"

        df = pro.daily(
            ts_code=ts_code,
            start_date=s,
            end_date=e,
            fields="trade_date,close,vol"
        )

        if df.empty:
            return None, "未获取到股票数据，请检查代码和日期"

        df = df.sort_values("trade_date").reset_index(drop=True)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df["date"] = df["trade_date"]
        df.set_index("trade_date", inplace=True)
        df.rename(columns={"close": "Close", "vol": "Volume"}, inplace=True)

        df[f"MA{short_ma}"] = df["Close"].rolling(short_ma).mean()
        df[f"MA{long_ma}"] = df["Close"].rolling(long_ma).mean()
        df["VOL_MA5"] = df["Volume"].rolling(5).mean()
        df.dropna(inplace=True)

        if len(df) < long_ma:
            return None, "数据量不足，无法计算均线"

    except Exception as e:
        return None, f"数据获取失败：{str(e)}"

    # 2. 生成交易信号：适度放宽版本
    df["Signal"] = 0

    # 买入条件：
    # 原来是严格金叉：短均线今天刚好上穿长均线
    # 现在改为：短均线在长均线上方，且昨天不在明显多头状态
    golden = (
        (df[f"MA{short_ma}"] > df[f"MA{long_ma}"]) &
        (df[f"MA{short_ma}"].shift(1) <= df[f"MA{long_ma}"].shift(1) * 1.01)
    )

    # 成交量过滤适度放宽：
    # 原来要求 Volume > VOL_MA5
    # 现在要求 Volume > VOL_MA5 * 0.8
    if use_volume_filter:
        golden = golden & (df["Volume"] > df["VOL_MA5"] * 0.8)

    # 卖出条件保持严格死叉
    death = (
        (df[f"MA{short_ma}"] < df[f"MA{long_ma}"]) &
        (df[f"MA{short_ma}"].shift(1) >= df[f"MA{long_ma}"].shift(1))
    )

    df.loc[golden, "Signal"] = 1
    df.loc[death, "Signal"] = -1

    # 3. 回测
    cash = initial_cash
    shares = 0
    entry_price = 0
    daily_assets = []
    trade_records = []

    commission = 0.0003
    stamp_duty = 0.001

    for _, row in df.iterrows():
        price = row["Close"]
        sig = row["Signal"]

        # 止损卖出
        if shares > 0 and (price - entry_price) / entry_price <= -stop_loss:
            sell_value = shares * price
            fee = sell_value * commission
            tax = sell_value * stamp_duty
            cash += sell_value - fee - tax

            trade_records.append({
                "日期": row["date"],
                "操作": "卖出",
                "价格": round(price, 2),
                "股数": shares,
                "手续费": round(fee, 2),
                "印花税": round(tax, 2),
                "原因": "止损卖出"
            })

            shares = 0
            entry_price = 0

        # 买入
        if sig == 1 and shares == 0:
            buy_num = int(cash / price / 100) * 100

            if buy_num > 0:
                buy_value = buy_num * price
                fee = buy_value * commission
                cash -= buy_value + fee

                shares = buy_num
                entry_price = price

                trade_records.append({
                    "日期": row["date"],
                    "操作": "买入",
                    "价格": round(price, 2),
                    "股数": buy_num,
                    "手续费": round(fee, 2),
                    "印花税": 0,
                    "原因": "均线转强买入"
                })

        # 死叉卖出
        if sig == -1 and shares > 0:
            sell_value = shares * price
            fee = sell_value * commission
            tax = sell_value * stamp_duty
            cash += sell_value - fee - tax

            trade_records.append({
                "日期": row["date"],
                "操作": "卖出",
                "价格": round(price, 2),
                "股数": shares,
                "手续费": round(fee, 2),
                "印花税": round(tax, 2),
                "原因": "死叉卖出"
            })

            shares = 0
            entry_price = 0

        total = cash + shares * price
        daily_assets.append({
            "date": row["date"],
            "total": total
        })

    # 最终平仓
    if shares > 0:
        final_price = df.iloc[-1]["Close"]
        sell_value = shares * final_price
        fee = sell_value * commission
        tax = sell_value * stamp_duty
        cash += sell_value - fee - tax

        if daily_assets:
            daily_assets[-1]["total"] = cash

        trade_records.append({
            "日期": df.iloc[-1]["date"],
            "操作": "卖出",
            "价格": round(final_price, 2),
            "股数": shares,
            "手续费": round(fee, 2),
            "印花税": round(tax, 2),
            "原因": "最终平仓"
        })

        shares = 0
        entry_price = 0

    # 4. 计算结果
    asset_df = pd.DataFrame(daily_assets).set_index("date")
    trade_df = pd.DataFrame(trade_records)

    strategy_ret = (cash / initial_cash - 1) * 100
    hold_ret = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100
    excess_ret = strategy_ret - hold_ret

    daily_return = asset_df["total"].pct_change().fillna(0)
    running_max = asset_df["total"].cummax()
    max_drawdown = (asset_df["total"] / running_max - 1).min() * 100

    total_days = len(asset_df)
    if total_days > 0:
        annual_return = ((cash / initial_cash) ** (252 / total_days) - 1) * 100
    else:
        annual_return = 0

    daily_std = daily_return.std()
    if daily_std != 0:
        sharpe = daily_return.mean() / daily_std * np.sqrt(252)
    else:
        sharpe = 0

    trade_count = len(trade_df)
    buy_signal_count = int((df["Signal"] == 1).sum())
    sell_signal_count = int((df["Signal"] == -1).sum())

    if trade_count == 0:
        result = {
            "初始资金": f"{initial_cash:,.0f} 元",
            "最终资产": f"{cash:.2f} 元",
            "策略收益率": f"{strategy_ret:.2f}%",
            "买入持有收益率": f"{hold_ret:.2f}%",
            "超额收益": f"{excess_ret:.2f}%",
            "交易天数": len(df),
            "交易次数": 0,
            "买入信号数": buy_signal_count,
            "卖出信号数": sell_signal_count,
            "最大回撤": "未发生持仓，无法有效评价",
            "年化收益率": "未发生持仓，无法有效评价",
            "夏普比率": "未发生持仓，无法有效评价",
            "策略状态": "未触发交易信号"
        }
    else:
        result = {
            "初始资金": f"{initial_cash:,.0f} 元",
            "最终资产": f"{cash:.2f} 元",
            "策略收益率": f"{strategy_ret:.2f}%",
            "买入持有收益率": f"{hold_ret:.2f}%",
            "超额收益": f"{excess_ret:.2f}%",
            "交易天数": len(df),
            "交易次数": trade_count,
            "买入信号数": buy_signal_count,
            "卖出信号数": sell_signal_count,
            "最大回撤": f"{max_drawdown:.2f}%",
            "年化收益率": f"{annual_return:.2f}%",
            "夏普比率": f"{sharpe:.2f}",
            "策略状态": "已触发交易"
        }

    raw_metrics = {
        "initial_cash": initial_cash,
        "final_cash": cash,
        "strategy_ret": strategy_ret,
        "hold_ret": hold_ret,
        "excess_ret": excess_ret,
        "max_drawdown": max_drawdown,
        "annual_return": annual_return,
        "sharpe": sharpe,
        "trade_count": trade_count,
        "buy_signal_count": buy_signal_count,
        "sell_signal_count": sell_signal_count,
        "use_volume_filter": use_volume_filter,
        "short_ma": short_ma,
        "long_ma": long_ma,
        "stop_loss": stop_loss
    }

    return (df, asset_df, result, raw_metrics, trade_df), None


# ====================== 绘图函数 ======================
def plot_results(df, asset_df, stock_name, short_ma, long_ma):
    """绘制策略结果图表"""

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.plot(df.index, df["Close"], label="收盘价", alpha=0.8)
    ax1.plot(df.index, df[f"MA{short_ma}"], label=f"{short_ma}日均线")
    ax1.plot(df.index, df[f"MA{long_ma}"], label=f"{long_ma}日均线")

    buy_signals = df[df["Signal"] == 1]
    sell_signals = df[df["Signal"] == -1]

    ax1.scatter(
        buy_signals.index,
        buy_signals["Close"],
        marker="^",
        c="red",
        s=80,
        label="买入"
    )

    ax1.scatter(
        sell_signals.index,
        sell_signals["Close"],
        marker="v",
        c="green",
        s=80,
        label="卖出"
    )

    ax1.set_title(f"{stock_name} 价格与交易信号", fontsize=14, fontweight="bold")
    ax1.legend()
    ax1.grid(alpha=0.3)

    initial_asset = asset_df["total"].iloc[0]
    strategy_curve = asset_df["total"] / initial_asset * 100
    benchmark_curve = df["Close"] / df["Close"].iloc[0] * 100

    ax2.plot(
        asset_df.index,
        strategy_curve,
        label="双均线策略",
        linewidth=2,
        c="#ff7f0e"
    )

    ax2.plot(
        df.index,
        benchmark_curve,
        label="买入持有",
        alpha=0.7,
        c="#1f77b4"
    )

    ax2.set_title("策略 vs 买入持有 收益对比（初始=100）", fontsize=14, fontweight="bold")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    return fig


# ====================== DeepSeek 解读函数 ======================
def deepseek_analyze(api_key, stock_name, stock_code, result, raw_metrics):
    """使用 DeepSeek 对回测结果进行解读"""

    if OpenAI is None:
        return "未安装 openai 库，请先运行：pip install openai"

    if not api_key:
        return "未填写 DeepSeek API Key，无法生成 AI 解读。"

    try:
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )

        prompt = f"""
你是一名量化策略分析助手。请基于以下双均线策略回测结果进行客观分析。

股票：{stock_name}（{stock_code}）

回测结果：
{result}

原始指标：
{raw_metrics}

请用中文输出，结构如下：

一、结果概览
二、策略表现判断
三、风险与不足
四、后续可改进方向

要求：
1. 不要给出确定性买卖建议。
2. 不要承诺未来收益。
3. 如果交易次数为0，请重点解释为什么可能没有触发交易。
4. 如果策略跑输买入持有，请说明可能原因。
5. 语言适合课程项目报告使用。
"""

        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "你是一个严谨的量化回测分析助手。"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            stream=False
        )

        return response.choices[0].message.content

    except Exception as e:
        error_msg = str(e)

        if "401" in error_msg or "Authentication" in error_msg:
            return "DeepSeek API Key 无效或未激活，请重新复制 API Key，并确认账户权限。"

        if "insufficient" in error_msg.lower() or "balance" in error_msg.lower():
            return "DeepSeek 账户余额不足或额度不足，请检查控制台额度。"

        return f"DeepSeek 调用失败：{error_msg}"


# ====================== 主页面 ======================
def main():
    st.title("📈 双均线量化策略回测工具")
    st.markdown("**全A股通用**：输入6位股票代码可用，常用股支持中文名称")
    st.info("本工具仅用于课程学习和策略回测演示，不构成任何投资建议。")

    stock_dict = get_stock_list()

    # 侧边栏
    with st.sidebar:
        st.header("⚙️ 策略配置")

        ts_token = st.text_input(
            "Tushare Token（必填）",
            type="password",
            help="注册 https://tushare.pro/ 后在个人中心获取"
        )

        st.subheader("回测参数")
        initial_cash = st.number_input(
            "初始资金（元）",
            value=100000,
            min_value=10000
        )

        start_date = st.date_input(
            "开始日期",
            value=pd.to_datetime("2020-01-01")
        )

        end_date = st.date_input(
            "结束日期",
            value=pd.to_datetime("2024-12-31")
        )

        st.subheader("策略参数")

        short_ma = st.slider(
            "短期均线周期",
            min_value=5,
            max_value=20,
            value=8
        )

        long_ma = st.slider(
            "长期均线周期",
            min_value=15,
            max_value=60,
            value=25
        )

        stop_loss = st.slider(
            "止损比例（%）",
            min_value=3,
            max_value=15,
            value=10
        ) / 100

        use_volume_filter = st.checkbox(
            "启用成交量过滤",
            value=True,
            help="开启后要求成交量达到5日均量的80%以上，关闭后只根据均线信号交易"
        )

        st.subheader("AI 解读（可选）")

        use_deepseek = st.checkbox(
            "启用 DeepSeek 回测解读",
            value=False
        )

        deepseek_api_key = ""
        if use_deepseek:
            deepseek_api_key = st.text_input(
                "DeepSeek API Key",
                type="password"
            )

    # 主区域
    col1, col2 = st.columns([3, 1])

    with col1:
        stock_input = st.text_input(
            "输入股票名称或6位代码",
            placeholder="例：贵州茅台 或 600519"
        )

    with col2:
        run_btn = st.button(
            "🚀 开始回测",
            type="primary",
            use_container_width=True
        )

    if run_btn:
        if not ts_token:
            st.error("请先输入 Tushare Token！")
            return

        if not stock_input:
            st.error("请输入股票名称或6位代码！")
            return

        if start_date >= end_date:
            st.error("开始日期必须早于结束日期。")
            return

        stock_code = ""
        stock_display_name = stock_input

        if stock_input.isdigit() and len(stock_input) == 6:
            stock_code = stock_input
            st.success(f"✅ 识别为股票代码：{stock_code}")

        elif stock_input in stock_dict:
            stock_code = stock_dict[stock_input]
            stock_display_name = stock_input
            st.success(f"✅ 匹配股票：{stock_input}（{stock_code}）")

        else:
            matches = [k for k in stock_dict.keys() if stock_input in k]

            if matches:
                st.warning(f"未找到精确匹配，近似股票：{', '.join(matches[:3])}")

            st.error("❌ 未找到该股票名称，请输入6位股票代码查询。")
            return

        with st.spinner("正在获取数据并回测..."):
            result_data, error = run_strategy(
                ts_token=ts_token,
                stock_code=stock_code,
                start_date=str(start_date),
                end_date=str(end_date),
                initial_cash=initial_cash,
                short_ma=short_ma,
                long_ma=long_ma,
                stop_loss=stop_loss,
                use_volume_filter=use_volume_filter
            )

        if error:
            st.error(error)
            return

        df, asset_df, result, raw_metrics, trade_df = result_data

        # 回测结果
        st.subheader("📊 回测结果")
        result_df = pd.DataFrame.from_dict(
            result,
            orient="index",
            columns=["数值"]
        )
        st.dataframe(result_df, use_container_width=True)

        if raw_metrics["trade_count"] == 0:
            st.warning(
                "本次回测期间没有触发交易信号。策略收益率为0%并不代表策略表现稳定，"
                "仅说明当前参数下策略一直空仓。可以尝试关闭成交量过滤、缩短均线周期，"
                "或扩大回测区间。"
            )

        # 交易记录
        st.subheader("📋 交易记录")

        if trade_df.empty:
            st.info("本次回测期间没有触发交易信号。")
        else:
            st.dataframe(trade_df, use_container_width=True)

        # 图表
        st.subheader("📈 可视化图表")
        fig = plot_results(df, asset_df, stock_display_name, short_ma, long_ma)
        st.pyplot(fig)

        # DeepSeek 解读
        if use_deepseek:
            st.subheader("🤖 DeepSeek 回测解读")
            st.caption("AI 解读只基于本次回测结果生成，不代表未来收益。")

            with st.spinner("正在生成 AI 解读..."):
                ai_text = deepseek_analyze(
                    api_key=deepseek_api_key,
                    stock_name=stock_display_name,
                    stock_code=stock_code,
                    result=result,
                    raw_metrics=raw_metrics
                )

            st.markdown(ai_text)

        # 下载资产数据
        csv = asset_df.to_csv().encode("utf-8")

        st.download_button(
            label="📥 下载资产数据CSV",
            data=csv,
            file_name=f"{stock_display_name}_策略回测结果.csv",
            mime="text/csv"
        )

    # 使用说明
    with st.expander("📖 使用说明"):
        st.markdown("""
### 快速使用

1. 获取 Tushare Token：访问 Tushare 官网注册账号，在个人中心复制 Token。
2. 输入股票：
   - 常用股：可以直接输入中文名称，如“贵州茅台”。
   - 其他 A 股：输入6位股票代码，如“600519”。
3. 设置回测参数：
   - 初始资金
   - 开始日期
   - 结束日期
   - 短期均线
   - 长期均线
   - 止损比例
4. 点击“开始回测”查看结果。

### 策略说明

当前策略使用的双均线策略：

- 当短期均线转强并位于长期均线上方时，产生买入信号。
- 如果启用成交量过滤，则要求当日成交量达到5日平均成交量的80%以上。
- 当短期均线下穿长期均线时，产生卖出信号。
- 如果持仓亏损超过设定止损比例，则触发止损卖出。

### 注意事项

本工具用于课程学习和策略演示。回测结果依赖历史数据和参数设置，不代表未来收益。
""")


if __name__ == "__main__":
    main()