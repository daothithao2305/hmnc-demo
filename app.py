from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


FILES = (
    "test_hourly75.csv",
    "test_weekly75.csv",
    "test_summary75.csv",
)

SPLITS = {
    "test_a": "Test A · trước phong tỏa",
    "test_b": "Test B · giai đoạn phong tỏa",
}

CORE = [
    "mlp__base12",
    "mlp__weather_pca",
    "linear__base12",
    "linear__weather_pca",
    "cnd",
    "baseline_mean_234",
    "baseline_336",
]

NAMES = {
    "mlp__base12": "MLP · 12 biến, không thời tiết",
    "mlp__weather_pca": "MLP · 19 biến, PCA thời tiết",
    "linear__base12": "Tuyến tính · 12 biến, không thời tiết",
    "linear__weather_pca": "Tuyến tính · 19 biến, PCA thời tiết",
    "cnd": "CND · dự báo tham chiếu",
    "baseline_mean_234": "Baseline · trung bình tuần 2, 3, 4",
    "baseline_336": "Baseline · cùng giờ cách 2 tuần",
}

METRICS = ["MAPE_pct", "MAE_MWh", "RMSE_MWh"]

LABELS = {
    "model_id": "Mô hình",
    "week_start": "Tuần bắt đầu",
    "MAPE_pct": "MAPE (%)",
    "MAE_MWh": "MAE (MWh)",
    "RMSE_MWh": "RMSE (MWh)",
    "Skill_vs_CND": "Skill so với CND",
    "so_tuan": "Số tuần",
    "so_tuan_tot_hon_CND": "Số tuần tốt hơn CND",
    "MAPE_CI95_low": "CI MAPE · cận dưới",
    "MAPE_CI95_high": "CI MAPE · cận trên",
    "Delta_MAPE_vs_CND": "Chênh lệch MAPE với CND (điểm %)",
    "Delta_CI95_low": "CI chênh lệch · cận dưới",
    "Delta_CI95_high": "CI chênh lệch · cận trên",
}


# =========================================================
# ĐỌC VÀ KIỂM TRA DỮ LIỆU
# =========================================================

def find_tables(base):
    for folder in (base, base / "tables"):
        if all((folder / name).is_file() for name in FILES):
            return folder

    raise ValueError(
        "Chưa tìm thấy đủ ba CSV bước 75. "
        "Đặt app.py cùng thư mục với "
        + ", ".join(FILES)
        + ", hoặc đặt ba CSV vào thư mục tables cạnh app.py."
    )


def check_columns(frame, names, source):
    missing = sorted(set(names) - set(frame.columns))

    if missing:
        raise ValueError(
            f"{source} thiếu cột: {', '.join(missing)}. "
            "Hãy dùng CSV xuất ở bước 78."
        )


def load_tables(folder):
    hourly, weekly, summary = [
        pd.read_csv(folder / name, encoding="utf-8-sig")
        for name in FILES
    ]

    # Bỏ cột index được lưu kèm khi xuất CSV.
    for frame in (hourly, weekly, summary):
        frame.drop(
            columns=[
                c for c in frame
                if str(c).startswith("Unnamed:")
            ],
            inplace=True,
        )

    check_columns(
        hourly,
        ["tap", "datetime", "week_start", "nat_demand", "pred__cnd"],
        FILES[0],
    )

    check_columns(
        weekly,
        ["tap", "model_id", "week_start"] + METRICS,
        FILES[1],
    )

    check_columns(
        summary,
        ["tap", "model_id"] + METRICS,
        FILES[2],
    )

    for frame in (hourly, weekly, summary):
        if (
            frame["tap"].isna().any()
            or not frame["tap"].isin(SPLITS).all()
        ):
            raise ValueError(
                "Cột tap phải chỉ chứa test_a và test_b, "
                "không được bỏ trống."
            )

    for frame in (weekly, summary):
        if frame["model_id"].isna().any():
            raise ValueError("Có dòng thiếu mã model_id.")

        frame["model_id"] = frame["model_id"].astype(str)

    if (
        set(hourly.tap) != set(weekly.tap)
        or set(hourly.tap) != set(summary.tap)
    ):
        raise ValueError(
            "Ba CSV không chứa cùng các tập test A/B."
        )

    if set(zip(weekly.tap, weekly.model_id)) != set(
        zip(summary.tap, summary.model_id)
    ):
        raise ValueError(
            "Bảng từng tuần và tổng hợp không chứa cùng các mô hình."
        )

    for frame, cols in (
        (hourly, ["datetime", "week_start"]),
        (weekly, ["week_start"]),
    ):
        for col in cols:
            frame[col] = pd.to_datetime(
                frame[col],
                errors="raise",
            )

            if frame[col].isna().any():
                raise ValueError(
                    f"Có giá trị thiếu trong cột {col}."
                )

    pred_cols = [
        c for c in hourly
        if c.startswith("pred__")
    ]

    for frame, cols in (
        (hourly, ["nat_demand"] + pred_cols),
        (weekly, METRICS),
        (summary, METRICS),
    ):
        frame[cols] = frame[cols].apply(
            pd.to_numeric,
            errors="raise",
        )

        if not np.isfinite(
            frame[cols].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                "CSV có số liệu thiếu hoặc không hữu hạn "
                "trong dự báo/chỉ số."
            )

    if (hourly["nat_demand"] <= 0).any():
        raise ValueError(
            "Phụ tải thực phải lớn hơn 0 để tính APE."
        )

    for frame, keys in (
        (hourly, ["tap", "datetime"]),
        (weekly, ["tap", "model_id", "week_start"]),
        (summary, ["tap", "model_id"]),
    ):
        if frame.duplicated(keys).any():
            raise ValueError(
                "CSV có dòng trùng khóa thời gian hoặc mô hình."
            )

    hourly = hourly.sort_values(
        ["tap", "datetime"]
    ).reset_index(drop=True)

    # Mỗi tuần phải có đủ 168 giờ liên tục.
    for (split, week), group in hourly.groupby(
        ["tap", "week_start"]
    ):
        expected = pd.date_range(
            week,
            periods=168,
            freq="h",
        )

        if not pd.DatetimeIndex(
            group["datetime"]
        ).equals(expected):
            raise ValueError(
                f"{split}, tuần {week}: "
                "chưa đủ hoặc chưa đúng 168 giờ liên tục."
            )

    # Đối chiếu dự báo với chỉ số đã xuất từ notebook.
    for (split, model), rows in summary.groupby(
        ["tap", "model_id"]
    ):
        column = f"pred__{model}"

        if column not in hourly:
            raise ValueError(
                f"Thiếu cột {column} trong bảng từng giờ."
            )

        h = hourly.loc[
            hourly.tap.eq(split)
        ].copy()

        w = weekly.loc[
            weekly.tap.eq(split)
            & weekly.model_id.eq(model)
        ].sort_values("week_start")

        if (
            h.empty
            or list(w.week_start)
            != sorted(h.week_start.unique())
        ):
            raise ValueError(
                f"Ba bảng không khớp các tuần của {split}/{model}."
            )

        actual = h.nat_demand.to_numpy(dtype=float)
        error = h[column].to_numpy(dtype=float) - actual

        calculated = pd.DataFrame({
            "week_start": h.week_start,
            "ape": 100 * np.abs(error / actual),
            "ae": np.abs(error),
            "se": error ** 2,
        })

        calc = calculated.groupby("week_start").agg(
            MAPE_pct=("ape", "mean"),
            MAE_MWh=("ae", "mean"),
            RMSE_MWh=("se", "mean"),
        )

        calc["RMSE_MWh"] = np.sqrt(calc["RMSE_MWh"])

        if not np.allclose(
            calc[METRICS].to_numpy(),
            w[METRICS].to_numpy(),
            rtol=1e-5,
            atol=1e-5,
        ):
            raise ValueError(
                "Dự báo và chỉ số từng tuần không khớp: "
                f"{split}/{model}."
            )

        if not np.allclose(
            w[METRICS].mean().to_numpy(),
            rows[METRICS].iloc[0].to_numpy(dtype=float),
            rtol=1e-5,
            atol=1e-5,
        ):
            raise ValueError(
                "Chỉ số tổng hợp không khớp trung bình tuần: "
                f"{split}/{model}."
            )

    return hourly, weekly, summary


# =========================================================
# HÀM VẼ BIỂU ĐỒ
# =========================================================

def plot_lines(
    frame,
    specs,
    x="datetime",
    y_title="Phụ tải từng giờ (MWh)",
):
    fig = go.Figure()

    for col, label, color, dash in specs:
        fig.add_trace(
            go.Scatter(
                x=frame[x],
                y=frame[col],
                name=label,
                mode="lines",
                line={
                    "color": color,
                    "width": 2.5,
                    "dash": dash,
                },
            )
        )

    fig.update_layout(
        template="plotly_white",
        height=425,
        margin={"l": 15, "r": 15, "t": 20, "b": 20},
        hovermode="x unified",
        legend={
            "orientation": "h",
            "y": 1.12,
            "x": 0,
        },
        yaxis_title=y_title,
        xaxis_title="Thời gian theo dữ liệu",
        font={"family": "Arial", "size": 13},
    )

    return fig


def display_table(frame):
    return frame.rename(columns=LABELS).round(4)


# =========================================================
# GIAO DIỆN CHÍNH
# =========================================================

def main():
    st.set_page_config(
        page_title="HMNC · Demo dự báo phụ tải",
        page_icon="⚡",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            max-width: 1450px;
        }

        .energy-hero {
            background: #123c35;
            color: #fff;
            padding: 25px 30px;
            border-radius: 16px;
            margin-bottom: 20px;
        }

        .energy-hero h1 {
            color: #fff;
            font-size: 2rem;
            padding: 0 0 8px;
        }

        .energy-hero p {
            color: #d5ebe3;
            margin: 0;
            font-size: 1rem;
        }

        .energy-tag {
            color: #edc36a;
            letter-spacing: 2px;
            font-size: .76rem;
            margin-bottom: 9px;
        }

        [data-testid="stMetric"] {
            border: 1px solid #94a39b55;
            border-radius: 12px;
            padding: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="energy-hero">
            <div class="energy-tag">
                HỌC MÁY NÂNG CAO · ĐỀ 3
            </div>
            <h1>⚡ Dự báo phụ tải điện</h1>
            <p>
                Khám phá kết quả dự báo 168 giờ ·
                So sánh mô hình · Phân tích sai số
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        folder = find_tables(
            Path(__file__).resolve().parent
        )

        hourly, weekly, summary = load_tables(folder)

    except (ValueError, OSError, pd.errors.ParserError) as exc:
        st.error(str(exc))

        st.info(
            "Kiểm tra vị trí app.py và ba tệp CSV. "
            "Gửi ảnh lỗi này nếu bạn cần hỗ trợ."
        )

        st.stop()

    splits = [
        s for s in SPLITS
        if s in hourly.tap.unique()
    ]

    # Thanh điều khiển bên trái.
    with st.sidebar:
        st.title("Thiết lập demo")

        split = st.selectbox(
            "Giai đoạn",
            splits,
            format_func=lambda s: SPLITS[s],
            key="split",
        )

        available = summary.loc[
            summary.tap.eq(split),
            "model_id",
        ].tolist()

        models = [
            m for m in CORE
            if m in available
        ] + [
            m for m in available
            if m not in CORE
        ]

        model = st.selectbox(
            "Mô hình",
            models,
            format_func=lambda m: NAMES.get(m, m),
            key="model",
        )

        hsplit = hourly.loc[
            hourly.tap.eq(split)
        ]

        weeks = [
            pd.Timestamp(t).isoformat()
            for t in sorted(hsplit.week_start.unique())
        ]

        week = st.selectbox(
            "Tuần bắt đầu",
            weeks,
            format_func=lambda t: pd.Timestamp(t).strftime(
                "%d/%m/%Y %H:%M"
            ),
            key=f"week_{split}",
        )

        week = pd.Timestamp(week)

        show_cnd = st.checkbox(
            "Hiện đường dự báo CND",
            value=True,
        )

        st.divider()

        st.caption("Nhóm G = 4 · SEED = 2030")

        st.caption(
            "Dữ liệu lịch sử Panama · "
            "giữ nguyên nhãn thời gian của notebook."
        )

        st.caption(
            f"Đã nạp {len(weeks)} tuần · "
            f"{len(hsplit):,} giờ trong tập đang chọn."
        )

    st.info(
        "Demo trên dữ liệu lịch sử: giao diện đọc dự báo "
        "đã lưu từ notebook, không tạo dự báo mới."
    )

    row = summary.loc[
        summary.tap.eq(split)
        & summary.model_id.eq(model)
    ].iloc[0]

    oracle = row.get(
        "gia_dinh_thoi_tiet_hoan_hao",
        False,
    )

    if str(oracle).strip().lower() in ("true", "1", "1.0"):
        st.warning(
            "Mô hình đang chọn dùng thời tiết thực tại giờ "
            "cần dự báo: kịch bản giả định dự báo thời tiết "
            "hoàn hảo."
        )

    week_frame = hsplit.loc[
        hsplit.week_start.eq(week)
    ].copy()

    week_score = weekly.loc[
        weekly.tap.eq(split)
        & weekly.model_id.eq(model)
        & weekly.week_start.eq(week)
    ].iloc[0]

    st.subheader(NAMES.get(model, model))

    st.caption(
        f"Tuần từ {week:%d/%m/%Y %H:%M} "
        f"đến {week_frame.datetime.max():%d/%m/%Y %H:%M}"
    )

    cards = st.columns(4)

    cards[0].metric(
        "MAPE · tuần đang chọn",
        f"{week_score.MAPE_pct:.2f}%",
    )

    cards[1].metric(
        "MAE · tuần đang chọn",
        f"{week_score.MAE_MWh:.2f} MWh",
    )

    cards[2].metric(
        "RMSE · tuần đang chọn",
        f"{week_score.RMSE_MWh:.2f} MWh",
    )

    cards[3].metric(
        "Số giờ trong tuần",
        str(len(week_frame)),
    )

    view_week, view_all, view_error, view_method = st.tabs([
        "Dự báo từng tuần",
        "So sánh cả giai đoạn",
        "Phân tích sai số",
        "Giải thích phương pháp",
    ])

    pred_col = f"pred__{model}"

    # -----------------------------------------------------
    # THẺ 1: DỰ BÁO TỪNG TUẦN
    # -----------------------------------------------------

    with view_week:
        st.subheader("Thực tế và dự báo trong 168 giờ")

        specs = [
            (
                "nat_demand",
                "Thực tế",
                "#177d70",
                "solid",
            ),
            (
                pred_col,
                NAMES.get(model, model),
                "#e29329",
                "solid",
            ),
        ]

        if show_cnd and model != "cnd":
            specs.append((
                "pred__cnd",
                "CND",
                "#7b8190",
                "dot",
            ))

        st.plotly_chart(
            plot_lines(week_frame, specs),
            width="stretch",
            key="week_plot",
        )

        data = week_frame[
            ["datetime", "nat_demand", pred_col]
        ].copy()

        data.columns = [
            "Thời điểm",
            "Thực tế (MWh)",
            "Dự báo (MWh)",
        ]

        data["APE (%)"] = (
            100
            * abs(
                data["Dự báo (MWh)"]
                - data["Thực tế (MWh)"]
            )
            / data["Thực tế (MWh)"]
        )

        with st.expander("Xem bảng số liệu 168 giờ"):
            st.dataframe(
                data.round(4),
                hide_index=True,
                width="stretch",
            )

        st.download_button(
            "Tải CSV của tuần đang xem",
            data.to_csv(index=False).encode("utf-8-sig"),
            file_name=(
                f"{split}_{model}_{week:%Y%m%d}.csv"
            ),
            mime="text/csv",
        )

    # -----------------------------------------------------
    # THẺ 2: SO SÁNH CẢ GIAI ĐOẠN
    # -----------------------------------------------------

    with view_all:
        st.subheader(SPLITS[split])

        st.caption(
            "Các chỉ số ở đây là trung bình chỉ số từng tuần, "
            "lấy từ bảng kết quả notebook."
        )

        default_ids = [
            m for m in CORE
            if m in available
        ]

        comparison = st.multiselect(
            "Các mô hình cần đối chiếu",
            models,
            default=default_ids,
            format_func=lambda m: NAMES.get(m, m),
        )

        total = summary.loc[
            summary.tap.eq(split)
            & summary.model_id.isin(comparison)
        ].copy()

        if total.empty:
            st.info(
                "Chọn ít nhất một mô hình để đối chiếu."
            )

        else:
            fig = go.Figure(
                go.Bar(
                    x=[
                        NAMES.get(m, m)
                        for m in total.model_id
                    ],
                    y=total.MAPE_pct,
                    marker_color=[
                        "#e29329" if m == model else "#177d70"
                        for m in total.model_id
                    ],
                    text=total.MAPE_pct.round(2),
                    textposition="outside",
                )
            )

            fig.update_layout(
                template="plotly_white",
                height=400,
                yaxis_title="MAPE trung bình tuần (%)",
                margin={"t": 30, "b": 20},
                xaxis_tickangle=-20,
            )

            st.plotly_chart(
                fig,
                width="stretch",
                key="compare_plot",
            )

            cols = ["model_id"] + METRICS + [
                c for c in [
                    "Skill_vs_CND",
                    "so_tuan_tot_hon_CND",
                    "so_tuan",
                ]
                if c in total
            ]

            st.dataframe(
                display_table(total[cols]),
                hide_index=True,
                width="stretch",
            )

        ci_cols = [
            "MAPE_CI95_low",
            "MAPE_CI95_high",
            "Delta_MAPE_vs_CND",
            "Delta_CI95_low",
            "Delta_CI95_high",
        ]

        if all(c in summary for c in ci_cols):
            st.markdown(
                "**Khoảng tin cậy của mô hình đang chọn**"
            )

            st.dataframe(
                display_table(
                    pd.DataFrame([row[ci_cols]])
                ),
                hide_index=True,
                width="stretch",
            )

            st.caption(
                "CI 95% từ bootstrap ghép cặp nguyên tuần "
                "trong notebook. Chênh lệch = MAPE mô hình "
                "− MAPE CND; CI hoàn toàn dưới 0 ủng hộ MAPE "
                "thấp hơn CND trong thiết lập đánh giá này. "
                "CI chứa 0 chưa cho bằng chứng rõ."
            )

    # -----------------------------------------------------
    # THẺ 3: PHÂN TÍCH SAI SỐ
    # -----------------------------------------------------

    with view_error:
        st.subheader(
            "Sai số của mô hình trong cả giai đoạn"
        )

        errors = hsplit[
            [
                "datetime",
                "week_start",
                "nat_demand",
                pred_col,
            ]
        ].copy()

        errors["prediction"] = errors[pred_col]

        errors["APE_pct"] = (
            100
            * abs(errors.prediction - errors.nat_demand)
            / errors.nat_demand
        )

        errors["SPE_pct"] = (
            100
            * (errors.prediction - errors.nat_demand)
            / errors.nat_demand
        )

        errors["hour"] = errors.datetime.dt.hour

        by_hour = errors.groupby(
            "hour",
            as_index=False,
        ).agg(
            MAPE_pct=("APE_pct", "mean")
        )

        fig = plot_lines(
            by_hour,
            [
                (
                    "MAPE_pct",
                    "MAPE theo giờ",
                    "#177d70",
                    "solid",
                )
            ],
            x="hour",
            y_title="MAPE (%)",
        )

        fig.update_xaxes(
            title="Giờ theo nhãn thời gian dữ liệu",
            dtick=1,
        )

        st.plotly_chart(
            fig,
            width="stretch",
            key="hour_plot",
        )

        st.caption(
            "Đường này gộp các quan sát cùng giờ trong tập "
            "đang chọn; không chỉ riêng tuần ở thanh bên."
        )

        st.markdown(
            "**10 giờ có sai số phần trăm tuyệt đối lớn nhất**"
        )

        worst = errors.nlargest(
            10,
            "APE_pct",
        )[
            [
                "datetime",
                "nat_demand",
                "prediction",
                "APE_pct",
                "SPE_pct",
            ]
        ]

        worst = worst.rename(columns={
            "datetime": "Thời điểm",
            "nat_demand": "Thực tế (MWh)",
            "prediction": "Dự báo (MWh)",
            "APE_pct": "APE (%)",
            "SPE_pct": "SPE (%)",
        })

        st.dataframe(
            worst.round(4),
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "SPE dương: dự báo cao hơn thực tế. "
            "SPE âm: dự báo thấp hơn thực tế."
        )

    # -----------------------------------------------------
    # THẺ 4: GIẢI THÍCH PHƯƠNG PHÁP
    # -----------------------------------------------------

    with view_method:
        st.markdown(
            """
**Bài toán:** dự báo phụ tải điện từng giờ cho một tuần
gồm 168 giờ.

**Thông tin được phép dùng:** dự báo được chốt trước
đầu tuần 72 giờ. Đặc trưng phụ tải sử dụng các độ trễ
hợp lệ; chuẩn hóa và các phép biến đổi được học trên train.

**Các mô hình:** tuyến tính và MLP phục vụ hồi quy.
CND và các baseline là mốc so sánh. Mô hình được lựa chọn
bằng validation trước khi đánh giá test.

**Cách đọc kết quả:** MAPE, MAE và RMSE càng thấp càng tốt.
MAPE khoảng 4% không có nghĩa là độ chính xác 96%.
Chỉ số từng tuần trên màn hình đầu khác phạm vi với
trung bình toàn giai đoạn ở thẻ so sánh.

**Giới hạn demo:** chỉ xem dự báo lịch sử đã xuất,
không huấn luyện lại, không chọn lại cấu hình theo test.
Các mô hình dùng thời tiết được đánh giá trong giả định
thời tiết hoàn hảo.

**Khi trình bày:** chọn cùng một mô hình ở Test A và Test B
để chỉ ra mức sai số thay đổi; đối chiếu CND, rồi dùng
biểu đồ theo giờ và các ví dụ sai số lớn để giải thích.
            """
        )

    st.divider()

    st.caption(
        "Nguồn: test_hourly75.csv · test_weekly75.csv · "
        "test_summary75.csv, xuất từ notebook HMNC Đề 3."
    )


if __name__ == "__main__":
    main()