def format_app_card(row: dict) -> str:
    return (
        "【事件合约下单建议（App手动确认）】\n"
        f"标的：{row['symbol']}\n"
        f"方向：{'上涨' if row['side']=='UP' else '下跌'}\n"
        f"时间：{int(row['T_minutes'])} 分钟\n"
        f"阈值：{row['delta']*100:.2f}%（模型内部定义）\n"
        "\n"
        f"融合概率 p_blend：{row['p_blend']:.3f}\n"
        f"历史胜率 p_hist：{row['p_hist']:.3f}（n={int(row['hist_n'])}, Wilson[{row['wilson_lo']:.3f},{row['wilson_hi']:.3f}]）\n"
        f"模型概率 p_model：{row['p_model']:.3f}\n"
        "\n"
        f"当前状态：rv_5m={row['state_rv_5m']:.6f}, rv_15m={row['state_rv_15m']:.6f}\n"
        "\n"
        "操作：打开 Binance App → 事件合约 → 选择同标的/时间 → 只按该方向考虑 → 输入金额 → 点击确认\n"
    )
