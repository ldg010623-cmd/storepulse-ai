from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ==============================================================================
# 1. 페이지 기본 설정 및 엔터프라이즈 SPA 커스텀 스타일링
# ==============================================================================
st.set_page_config(
    page_title="StorePulse AI 1.0 | SPA 매장 재고·손익 최적화 솔루션",
    page_icon="🧥",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_PASSWORD = "kmis"

STORE_PROFILES = {
    "S001": "S001 · 도심 플래그십 스토어 (대형 핵심상권)",
    "S002": "S002 · 복합쇼핑몰 패밀리점 (주말 집객형)",
    "S003": "S003 · 역세권 오피스 컴팩트점 (출퇴근 회전형)",
    "S004": "S004 · 교외 로드사이드 대형점 (차량 방문형)",
    "S005": "S005 · 대학가·트렌드 상권 표준점 (청년층 밀집형)",
}

PRODUCT_PROFILES = {
    "P0001": ("히트웨어 기능성 발열 크루넥", "FW_THERMAL"),
    "P0002": ("에어쿨 냉감 메쉬 티셔츠", "SS_COOL"),
    "P0003": ("울트라 경량 패딩 베스트", "FW_OUTER"),
    "P0004": ("플러피 플리스 풀집 재킷", "FW_OUTER"),
    "P0005": ("에센셜 셀비지 스트레치 데님", "ALL_BASIC"),
    "P0006": ("수피마 코튼 옥스퍼드 셔츠", "ALL_BASIC"),
    "P0007": ("프리미엄 리넨 블렌드 셔츠", "SS_COOL"),
    "P0008": ("방풍 블록테크 레인 파카", "RAIN_TECH"),
    "P0009": ("엑스트라 화인 메리노 니트", "FW_THERMAL"),
    "P0010": ("드라이 스웨트 와이드 팬츠", "ALL_BASIC"),
    "P0011": ("UV 프로텍션 포켓터블 파카", "SS_COOL"),
    "P0012": ("심리스 다운 쇼트 파카", "FW_OUTER"),
    "P0013": ("코튼 릴랙스 앵클 팬츠", "ALL_BASIC"),
    "P0014": ("히트웨어 기모 레깅스 팬츠", "FW_THERMAL"),
    "P0015": ("에어리 크루넥 반팔 티셔츠", "SS_COOL"),
    "P0016": ("워셔블 코튼 가디건", "ALL_BASIC"),
    "P0017": ("발수 코팅 유틸리티 블루종", "RAIN_TECH"),
    "P0018": ("보아 스웨트 풀집 후디", "FW_OUTER"),
    "P0019": ("이지케어 스트레치 슬랙스", "ALL_BASIC"),
    "P0020": ("기능성 드라이 피케 폴로셔츠", "SS_COOL"),
}

WEATHER_KO = {
    "Sunny": "맑음 (Sunny)",
    "Cloudy": "흐림 (Cloudy)",
    "Rainy": "비·우천 (Rainy)",
    "Snowy": "눈·한파 (Snowy)",
}

SEASON_KO = {
    "Spring": "봄 (Spring)",
    "Summer": "여름 (Summer)",
    "Autumn": "가을 (Autumn)",
    "Winter": "겨울 (Winter)",
}

DOS_LOW_THRESHOLD = 1.5
DOS_HIGH_THRESHOLD = 2.8


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 58%, #991B1B 100%);
            color: #FFFFFF;
            padding: 1.7rem 2rem;
            border-radius: 16px;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.16);
            margin-bottom: 1.2rem;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            color: #FCA5A5;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 800;
            margin: 0 0 0.35rem 0;
            line-height: 1.25;
        }
        .hero-sub {
            font-size: 0.96rem;
            color: #E2E8F0;
            margin: 0;
            line-height: 1.5;
        }
        .auth-header {
            background: linear-gradient(135deg, #991B1B 0%, #C8102E 55%, #1E293B 100%);
            color: #FFFFFF;
            padding: 2rem 1.8rem;
            border-radius: 16px;
            text-align: center;
            box-shadow: 0 10px 25px rgba(153, 27, 27, 0.18);
            margin-bottom: 1rem;
        }
        .auth-header h2 {
            margin: 0 0 0.5rem 0;
            font-size: 1.6rem;
            font-weight: 800;
        }
        .auth-header p {
            margin: 0;
            font-size: 0.95rem;
            color: #FEE2E2;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #C8102E;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.82rem;
            color: #64748B;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            color: #0F172A;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }
        .kpi-note {
            font-size: 0.78rem;
            color: #475569;
        }
        .action-box {
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-left: 5px solid #0F172A;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-top: 0.75rem;
        }
        .action-title {
            font-weight: 800;
            color: #0F172A;
            font-size: 1.02rem;
            margin-bottom: 0.45rem;
        }
        .status-pill {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
        }
        .pill-danger { background: #FEE2E2; color: #991B1B; }
        .pill-good { background: #DCFCE7; color: #166534; }
        .pill-warn { background: #FEF3C7; color: #92400E; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 2. 초기 보안 인증 게이트웨이 (비밀번호: kmis)
# ==============================================================================
def check_authentication() -> bool:
    if st.session_state.get("authenticated", False):
        return True

    _, center_col, _ = st.columns([1, 1.5, 1])
    with center_col:
        st.write("")
        st.write("")
        st.markdown(
            """
            <div class="auth-header">
                <h2>🔒 접근 권한 확인</h2>
                <p>StorePulse AI 1.0 · SPA 매장 재고·손익 최적화 의사결정 시스템입니다.<br>
                안내받은 시스템 접속 비밀번호를 입력해 주세요.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("login_gate_form", clear_on_submit=False):
            pw_input = st.text_input(
                "비밀번호 입력",
                type="password",
                placeholder="접속 비밀번호를 입력하세요",
            )
            submitted = st.form_submit_button(
                "시스템 입장하기", use_container_width=True
            )
            if submitted:
                if pw_input.strip() == APP_PASSWORD:
                    st.session_state["authenticated"] = True
                    st.rerun()
                else:
                    st.error("비밀번호가 일치하지 않습니다. 다시 확인해 주세요.")
        st.caption(
            "※ 본 시스템은 Kaggle 공개 리테일 데이터(Clothing 카테고리) 기반 AI 비즈니스 의사결정 웹앱입니다."
        )
    return False


# ==============================================================================
# 3. 데이터 로드, Clothing 필터링 및 시계열 파생변수 엔지니어링
# ==============================================================================
def get_sku_label(pid: str) -> str:
    name, _ = PRODUCT_PROFILES.get(pid, ("베이직 에센셜 의류", "ALL_BASIC"))
    return f"{pid} · {name}"


def get_sku_tag(pid: str) -> str:
    _, tag = PRODUCT_PROFILES.get(pid, ("베이직 에센셜 의류", "ALL_BASIC"))
    return tag


@st.cache_data(show_spinner=False)
def load_and_preprocess_clothing(csv_source) -> pd.DataFrame:
    df_raw = pd.read_csv(csv_source)

    required_cols = {
        "Date",
        "Store ID",
        "Product ID",
        "Category",
        "Region",
        "Inventory Level",
        "Units Sold",
        "Units Ordered",
        "Demand Forecast",
        "Price",
        "Discount",
        "Weather Condition",
        "Holiday/Promotion",
        "Competitor Pricing",
        "Seasonality",
    }
    missing = required_cols - set(df_raw.columns)
    if missing:
        raise ValueError(f"데이터셋에 필수 컬럼이 누락되어 있습니다: {missing}")

    df = df_raw[df_raw["Category"].astype(str).str.strip() == "Clothing"].copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Store ID", "Product ID", "Date"]).reset_index(drop=True)

    df["Store_Label"] = df["Store ID"].map(
        lambda x: STORE_PROFILES.get(x, f"{x} · 표준 리테일 매장")
    )
    df["Product_Label"] = df["Product ID"].map(get_sku_label)
    df["SKU_Tag"] = df["Product ID"].map(get_sku_tag)

    grp = df.groupby(["Store ID", "Product ID"])["Units Sold"]
    df["Sales_Rolling_7d"] = grp.transform(
        lambda s: s.shift(1).rolling(7, min_periods=1).mean()
    )
    df["Sales_Rolling_14d"] = grp.transform(
        lambda s: s.shift(1).rolling(14, min_periods=1).mean()
    )
    overall_median_sales = float(df["Units Sold"].median())
    df["Sales_Rolling_7d"] = df["Sales_Rolling_7d"].fillna(overall_median_sales)
    df["Sales_Rolling_14d"] = df["Sales_Rolling_14d"].fillna(overall_median_sales)

    df["Effective_Price"] = df["Price"] * (1.0 - df["Discount"] / 100.0)
    df["Price_Gap_Ratio"] = df["Effective_Price"] / df["Competitor Pricing"].replace(
        0, np.nan
    )
    df["Price_Gap_Ratio"] = df["Price_Gap_Ratio"].fillna(1.0)

    df["Month"] = df["Date"].dt.month
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)

    return df


# ==============================================================================
# 4. 데이터 누수 방지 머신러닝 파이프라인 학습 및 검증 캐싱
# ==============================================================================
@st.cache_resource(show_spinner=False)
def train_demand_model(df: pd.DataFrame) -> dict:
    # 원본 CSV의 'Demand Forecast'는 데이터 누수 방지를 위해 학습 입력(X)에서 제외
    num_features = [
        "Inventory Level",
        "Sales_Rolling_7d",
        "Sales_Rolling_14d",
        "Price",
        "Discount",
        "Effective_Price",
        "Competitor Pricing",
        "Price_Gap_Ratio",
        "Holiday/Promotion",
        "Month",
        "DayOfWeek",
        "IsWeekend",
    ]
    cat_features = [
        "Store ID",
        "Product ID",
        "Region",
        "Weather Condition",
        "Seasonality",
    ]
    feature_cols = num_features + cat_features

    df_sorted = df.sort_values("Date").reset_index(drop=True)
    split_idx = int(len(df_sorted) * 0.8)

    train_df = df_sorted.iloc[:split_idx]
    test_df = df_sorted.iloc[split_idx:]

    X_train, y_train = train_df[feature_cols], train_df["Units Sold"]
    X_test, y_test = test_df[feature_cols], test_df["Units Sold"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_features,
            ),
        ]
    )

    rf_model = RandomForestRegressor(
        n_estimators=140,
        max_depth=12,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline([("prep", preprocessor), ("model", rf_model)])
    pipeline.fit(X_train, y_train)

    y_pred = np.clip(pipeline.predict(X_test), 0, None)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    naive_pred = test_df["Sales_Rolling_7d"].values
    naive_mae = float(mean_absolute_error(y_test, naive_pred))

    ohe = pipeline.named_steps["prep"].named_transformers_["cat"]
    cat_ohe_names = list(ohe.get_feature_names_out(cat_features))
    all_transformed_names = num_features + cat_ohe_names
    raw_importances = pipeline.named_steps["model"].feature_importances_

    korean_label_map = {
        "Inventory Level": "매장 보유 재고량 (진열 가용성)",
        "Sales_Rolling_7d": "최근 7일 판매 모멘텀",
        "Sales_Rolling_14d": "최근 14일 판매 추세",
        "Price": "기본 판매 정가",
        "Discount": "프로모션 할인율",
        "Effective_Price": "실판매 단가 (할인 반영)",
        "Competitor Pricing": "경쟁 브랜드 가격",
        "Price_Gap_Ratio": "경쟁사 대비 가격경쟁력 지수",
        "Holiday/Promotion": "시즌 특별 프로모션 여부",
        "Month": "월별 시즌 주기",
        "DayOfWeek": "요일 패턴",
        "IsWeekend": "주말 집객 효과",
        "Store ID": "매장 상권 특성",
        "Product ID": "SPA 품목 고유 특성",
        "Region": "권역별 기후·상권",
        "Weather Condition": "기상 조건 (맑음/우천/강설)",
        "Seasonality": "4계절 시즌성",
    }

    grouped_imp = {}
    for fname, imp_val in zip(all_transformed_names, raw_importances):
        matched_parent = fname
        for c_col in cat_features:
            if fname.startswith(f"{c_col}_"):
                matched_parent = c_col
                break
        label_ko = korean_label_map.get(matched_parent, matched_parent)
        grouped_imp[label_ko] = grouped_imp.get(label_ko, 0.0) + float(imp_val)

    imp_df = (
        pd.DataFrame(
            {"변수명": list(grouped_imp.keys()), "중요도": list(grouped_imp.values())}
        )
        .sort_values("중요도", ascending=True)
        .reset_index(drop=True)
    )

    sample_eval_df = pd.DataFrame(
        {
            "Date": test_df["Date"].values[-180:],
            "실제 판매량": y_test.values[-180:],
            "AI 예측 판매량": np.round(y_pred[-180:], 1),
        }
    )

    return {
        "pipeline": pipeline,
        "feature_cols": feature_cols,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "naive_mae": naive_mae,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "importance_df": imp_df,
        "sample_eval_df": sample_eval_df,
    }


# ==============================================================================
# 5. 하이브리드 수요 예측 (ML 베이스 + SPA 가격·기상 탄력성 보정) 및 손익 계산
# ==============================================================================
def compute_weather_season_multiplier(
    sku_tag: str, weather: str, season: str
) -> float:
    mult = 1.0
    if sku_tag == "FW_THERMAL":
        if season in ("Autumn", "Winter"):
            mult += 0.14
        if weather == "Snowy":
            mult += 0.22
        elif weather == "Sunny" and season == "Summer":
            mult -= 0.25
    elif sku_tag == "FW_OUTER":
        if season in ("Autumn", "Winter"):
            mult += 0.16
        if weather in ("Snowy", "Cloudy"):
            mult += 0.15
        elif season == "Summer":
            mult -= 0.28
    elif sku_tag == "SS_COOL":
        if season in ("Spring", "Summer"):
            mult += 0.18
        if weather == "Sunny":
            mult += 0.12
        elif weather == "Snowy" or season == "Winter":
            mult -= 0.22
    elif sku_tag == "RAIN_TECH":
        if weather in ("Rainy", "Snowy"):
            mult += 0.24
        elif weather == "Cloudy":
            mult += 0.08
    return max(0.55, min(1.55, mult))


def predict_hybrid_demand(
    model_bundle: dict,
    base_row: pd.Series,
    price: float,
    discount_pct: float,
    competitor_price: float,
    weather: str,
    season: str,
    promo_flag: int,
    current_inventory: int,
    elasticity_weight: float,
) -> dict:
    eff_price = price * (1.0 - discount_pct / 100.0)
    gap_ratio = eff_price / max(competitor_price, 1.0)

    input_dict = {
        "Inventory Level": current_inventory,
        "Sales_Rolling_7d": float(base_row["Sales_Rolling_7d"]),
        "Sales_Rolling_14d": float(base_row["Sales_Rolling_14d"]),
        "Price": float(price),
        "Discount": float(discount_pct),
        "Effective_Price": float(eff_price),
        "Competitor Pricing": float(competitor_price),
        "Price_Gap_Ratio": float(gap_ratio),
        "Holiday/Promotion": int(promo_flag),
        "Month": int(base_row["Month"]),
        "DayOfWeek": int(base_row["DayOfWeek"]),
        "IsWeekend": int(base_row["IsWeekend"]),
        "Store ID": str(base_row["Store ID"]),
        "Product ID": str(base_row["Product ID"]),
        "Region": str(base_row["Region"]),
        "Weather Condition": str(weather),
        "Seasonality": str(season),
    }
    X_in = pd.DataFrame([input_dict])[model_bundle["feature_cols"]]
    ml_raw_pred = float(np.clip(model_bundle["pipeline"].predict(X_in)[0], 1.0, None))

    discount_lift = 1.0 + 0.016 * discount_pct + 0.00022 * (discount_pct**2)
    comp_effect = float(np.clip(1.0 + 0.42 * (1.0 - gap_ratio), 0.72, 1.35))
    promo_lift = 1.10 if promo_flag == 1 else 1.00
    weather_fit = compute_weather_season_multiplier(
        str(base_row["SKU_Tag"]), weather, season
    )

    domain_multiplier = discount_lift * comp_effect * promo_lift * weather_fit
    blended_multiplier = 1.0 + elasticity_weight * (domain_multiplier - 1.0)

    unconstrained_demand = max(1.0, ml_raw_pred * blended_multiplier)
    realized_sales = min(float(current_inventory), unconstrained_demand)
    lost_sales_units = max(0.0, unconstrained_demand - float(current_inventory))

    return {
        "ml_raw_pred": round(ml_raw_pred, 1),
        "predicted_demand": round(unconstrained_demand, 1),
        "expected_realized_sales": round(realized_sales, 1),
        "lost_sales_units": round(lost_sales_units, 1),
        "effective_price": round(eff_price, 2),
        "gap_ratio": round(gap_ratio, 2),
        "weather_fit": round(weather_fit, 2),
    }


def evaluate_store_pnl(
    predicted_demand: float,
    current_inventory: int,
    list_price: float,
    discount_pct: float,
    cogs_rate: float,
    holding_loss_rate: float,
    stockout_penalty_rate: float,
    horizon_days: int = 3,
) -> dict:
    eff_price = list_price * (1.0 - discount_pct / 100.0)
    unit_cost = list_price * cogs_rate
    unit_margin = eff_price - unit_cost

    period_demand = predicted_demand * horizon_days
    sold_units = min(float(current_inventory), period_demand)
    unmet_units = max(0.0, period_demand - float(current_inventory))
    leftover_units = max(0.0, float(current_inventory) - period_demand)

    revenue = sold_units * eff_price
    gross_profit = sold_units * unit_margin
    holding_cost = leftover_units * unit_cost * holding_loss_rate
    stockout_opportunity_cost = (
        unmet_units * max(unit_margin, 0.0) * stockout_penalty_rate
    )
    net_contribution = gross_profit - holding_cost - stockout_opportunity_cost

    return {
        "period_demand": round(period_demand, 1),
        "sold_units": round(sold_units, 1),
        "unmet_units": round(unmet_units, 1),
        "leftover_units": round(leftover_units, 1),
        "revenue": round(revenue, 2),
        "gross_profit": round(gross_profit, 2),
        "holding_cost": round(holding_cost, 2),
        "stockout_cost": round(stockout_opportunity_cost, 2),
        "net_contribution": round(net_contribution, 2),
        "unit_margin": round(unit_margin, 2),
    }


# ==============================================================================
# 6. 위젯 충돌 방지용 상태 예약 콜백 및 초기화 헬퍼
# ==============================================================================
def request_preset(mode: str) -> None:
    """프리셋 버튼 클릭 시 위젯 생성 이전에 상태를 갱신하도록 예약 플래그를 기록합니다."""
    st.session_state["pending_preset"] = mode


def sync_sim_state_from_row(row: pd.Series, sku_key: str) -> None:
    """선택된 매장·품목의 최신 데이터로 시뮬레이터 슬라이더 초기값을 안전하게 동기화합니다."""
    st.session_state["active_sku_key"] = sku_key
    st.session_state["sim_price"] = float(
        np.clip(round(float(row["Price"]), 1), 5.0, 150.0)
    )
    st.session_state["sim_discount"] = int(
        np.clip(int(round(float(row["Discount"]) / 5.0) * 5), 0, 35)
    )
    st.session_state["sim_comp"] = float(
        np.clip(round(float(row["Competitor Pricing"]), 1), 5.0, 150.0)
    )
    w_val = str(row["Weather Condition"])
    s_val = str(row["Seasonality"])
    st.session_state["sim_weather"] = w_val if w_val in WEATHER_KO else "Sunny"
    st.session_state["sim_season"] = s_val if s_val in SEASON_KO else "Winter"
    st.session_state["sim_promo"] = 1 if int(row["Holiday/Promotion"]) == 1 else 0
    st.session_state["sim_inv"] = int(np.clip(int(row["Inventory Level"]), 0, 600))
    st.session_state["sim_cover"] = 3


# ==============================================================================
# 7. 메인 애플리케이션 실행부
# ==============================================================================
def main() -> None:
    inject_custom_css()

    if not check_authentication():
        return

    candidate_paths = [
        Path("retail_store_inventory.csv"),
        Path("data/retail_store_inventory.csv"),
    ]
    csv_path = next((p for p in candidate_paths if p.exists()), None)

    uploaded_csv = None
    if csv_path is None:
        st.warning(
            "프로젝트 폴더에서 `retail_store_inventory.csv` 파일을 찾지 못했습니다. "
            "Kaggle에서 다운로드한 CSV 파일을 아래에 업로드하거나 프로젝트 루트 경로에 배치해 주세요."
        )
        uploaded_csv = st.file_uploader(
            "Kaggle retail_store_inventory.csv 파일 업로드", type=["csv"]
        )
        if uploaded_csv is None:
            st.stop()

    with st.spinner(
        "Kaggle 의류(Clothing) 데이터 전처리 및 수요 예측 AI 모델을 준비하는 중입니다..."
    ):
        df = load_and_preprocess_clothing(
            csv_path if csv_path is not None else uploaded_csv
        )
        model_bundle = train_demand_model(df)

    if "preset_notice" not in st.session_state:
        st.session_state["preset_notice"] = ""

    store_ids = sorted(df["Store ID"].unique())
    store_label_map = {sid: STORE_PROFILES.get(sid, sid) for sid in store_ids}
    if (
        "selected_store" not in st.session_state
        or st.session_state["selected_store"] not in store_ids
    ):
        st.session_state["selected_store"] = store_ids[0]

    # --------------------------------------------------------------------------
    # 사이드바 위젯 생성 전에 예약된 프리셋 상태를 먼저 반영 (위젯 충돌 에러 원천 방지)
    # --------------------------------------------------------------------------
    pending_mode = st.session_state.pop("pending_preset", None)
    cur_store = st.session_state["selected_store"]
    avail_products = sorted(df[df["Store ID"] == cur_store]["Product ID"].unique())

    if pending_mode == "A":
        target_pid = "P0001" if "P0001" in avail_products else avail_products[0]
        st.session_state["selected_product"] = target_pid
        t_row = (
            df[(df["Store ID"] == cur_store) & (df["Product ID"] == target_pid)]
            .sort_values("Date")
            .iloc[-1]
        )
        sync_sim_state_from_row(t_row, f"{cur_store}_{target_pid}")
        st.session_state["sim_weather"] = "Snowy"
        st.session_state["sim_season"] = "Winter"
        st.session_state["sim_discount"] = 5
        st.session_state["sim_promo"] = 1
        st.session_state["sim_inv"] = 135
        st.session_state["sim_cover"] = 3
        st.session_state["preset_notice"] = (
            "시나리오 A 적용됨: 겨울철 급격한 강설·한파 예보 상황에서 기능성 발열 이너웨어(P0001)의 "
            "수요 급증에 대비해 결품을 방어하고 전면 매대(VMD)를 전환하는 점장 의사결정 모드입니다."
        )
    elif pending_mode == "B":
        target_pid = "P0004" if "P0004" in avail_products else avail_products[-1]
        st.session_state["selected_product"] = target_pid
        t_row = (
            df[(df["Store ID"] == cur_store) & (df["Product ID"] == target_pid)]
            .sort_values("Date")
            .iloc[-1]
        )
        sync_sim_state_from_row(t_row, f"{cur_store}_{target_pid}")
        st.session_state["sim_weather"] = "Sunny"
        st.session_state["sim_season"] = "Spring"
        st.session_state["sim_discount"] = 15
        st.session_state["sim_promo"] = 1
        st.session_state["sim_inv"] = 480
        st.session_state["sim_cover"] = 3
        st.session_state["preset_notice"] = (
            "시나리오 B 적용됨: 봄 시즌 전환기 기온 상승으로 과잉 적체된 플리스 재킷(P0004)의 "
            "신규 발주를 중단하고, 매장 마진을 지키는 최적 마크다운(Tab 3 연동)을 검토하는 모드입니다."
        )
    elif pending_mode == "RESET":
        st.session_state["active_sku_key"] = ""
        st.session_state["preset_notice"] = ""

    # --------------------------------------------------------------------------
    # 좌측 사이드바: 매장·품목 선택 및 매장 손익(P&L) 기준 설정
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🏬 매장 및 주력 품목 선택")
        selected_store = st.selectbox(
            "운영 매장 (Store)",
            options=store_ids,
            format_func=lambda x: store_label_map[x],
            key="selected_store",
        )

        store_products = sorted(
            df[df["Store ID"] == selected_store]["Product ID"].unique()
        )
        if (
            "selected_product" not in st.session_state
            or st.session_state["selected_product"] not in store_products
        ):
            st.session_state["selected_product"] = store_products[0]

        selected_product = st.selectbox(
            "분석 의류 품목 (LifeWear SKU)",
            options=store_products,
            format_func=get_sku_label,
            key="selected_product",
        )

        st.divider()
        st.markdown("### 💼 매장 채산성(P&L) 시뮬레이션 가정")
        st.caption("아래 원가·손실 가정치에 따라 발주량과 최적 할인율 손익이 동적으로 산출됩니다.")

        cogs_pct = st.slider("평균 매출원가율 (COGS, %)", 25, 65, 42, 1)
        holding_pct = st.slider("과잉재고 보관·이월 손실률 (%)", 5, 30, 12, 1)
        stockout_pct = st.slider("결품 시 이탈 기회손실 반영률 (%)", 10, 60, 35, 5)
        elasticity_weight = st.slider(
            "가격·기상 탄력성 보정 강도",
            0.0,
            1.5,
            1.0,
            0.1,
            help="0.0으로 설정하면 순수 머신러닝 예측값만 반영하며, 1.0은 SPA 표준 가격·기상 탄력성을 함께 반영합니다.",
        )

        st.divider()
        if st.button("🔒 시스템 잠금 (로그아웃)", use_container_width=True):
            st.session_state["authenticated"] = False
            st.rerun()

    cogs_rate = cogs_pct / 100.0
    holding_rate = holding_pct / 100.0
    stockout_rate = stockout_pct / 100.0

    sku_df = (
        df[
            (df["Store ID"] == selected_store)
            & (df["Product ID"] == selected_product)
        ]
        .sort_values("Date")
        .reset_index(drop=True)
    )
    latest_row = sku_df.iloc[-1]

    # 사이드바에서 매장·품목이 변경된 경우 Tab 2 위젯 렌더링 전에 초기값 동기화
    sku_key_prefix = f"{selected_store}_{selected_product}"
    if st.session_state.get("active_sku_key") != sku_key_prefix:
        sync_sim_state_from_row(latest_row, sku_key_prefix)
        st.session_state["preset_notice"] = ""

    # --------------------------------------------------------------------------
    # 상단 엔터프라이즈 히어로 배너
    # --------------------------------------------------------------------------
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">ENTERPRISE RETAIL AI SOLUTION · VER 1.0</div>
            <div class="hero-title">🧥 StorePulse AI 1.0 : 지능형 SPA 매장 재고·손익 최적화 시스템</div>
            <p class="hero-sub">
                기상 변화·가격 탄력성·상권 판매 모멘텀을 통합 분석하여 매장 경영자(점장·MD)의 <b>결품 방어 발주</b>,
                <b>매대(VMD) 전환</b>, <b>손익 방어형 마크다운</b> 및 <b>인근 매장 점간 이동</b> 의사결정을 지원합니다.<br>
                현재 선택: <b>{store_label_map[selected_store]}</b> &nbsp;|&nbsp; 품목: <b>{get_sku_label(selected_product)}</b>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 1. 일일 매장 경영 브리핑",
            "🌦️ 2. 기상 연동 발주 & 매대(VMD) 처방",
            "🏷️ 3. 마크다운(할인) 매장 손익 시뮬레이터",
            "🚚 4. 인근 매장 점간 이동 & AI 모델 검증",
        ]
    )

    # ==========================================================================
    # TAB 1: 일일 매장 경영 브리핑 (Daily Store Cockpit)
    # ==========================================================================
    with tab1:
        current_stock = int(latest_row["Inventory Level"])
        recent_avg_sales = float(sku_df.tail(14)["Units Sold"].mean())
        dos = current_stock / max(recent_avg_sales, 0.5)

        if dos < DOS_LOW_THRESHOLD:
            status_text = "결품 위험 (긴급 보충 필요)"
            pill_cls = "pill-danger"
        elif dos <= DOS_HIGH_THRESHOLD:
            status_text = "적정 회전 (건전 재고)"
            pill_cls = "pill-good"
        else:
            status_text = "과잉 적체 (마크다운·이관 검토)"
            pill_cls = "pill-warn"

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">현재 매장 보유 재고</div>
                    <div class="kpi-value">{current_stock:,} 개</div>
                    <div class="kpi-note">최근 기준일 ({latest_row['Date'].strftime('%Y-%m-%d')})</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">최근 14일 일평균 판매량</div>
                    <div class="kpi-value">{recent_avg_sales:.1f} 개/일</div>
                    <div class="kpi-note">직전 7일 이동평균: {latest_row['Sales_Rolling_7d']:.1f}개</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">예상 재고 소진일수 (DOS)</div>
                    <div class="kpi-value">{dos:.1f} 일분</div>
                    <div class="kpi-note">권장 안전 회전 구간: {DOS_LOW_THRESHOLD:.1f}일 ~ {DOS_HIGH_THRESHOLD:.1f}일</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">매장 재고 건전성 진단</div>
                    <div class="kpi-value"><span class="status-pill {pill_cls}">{status_text}</span></div>
                    <div class="kpi-note">현재 정가 ${latest_row['Price']:.2f} (할인 {int(latest_row['Discount'])}%)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        c_left, c_right = st.columns([1.35, 1])

        with c_left:
            st.markdown("#### 📈 선택 품목의 최근 재고 수위 및 일일 판매 추이")
            recent_df = sku_df.tail(45)
            fig_ts = go.Figure()
            fig_ts.add_trace(
                go.Scatter(
                    x=recent_df["Date"],
                    y=recent_df["Inventory Level"],
                    name="보유 재고량",
                    mode="lines",
                    line=dict(color="#94A3B8", width=2),
                    fill="tozeroy",
                    fillcolor="rgba(148, 163, 184, 0.16)",
                )
            )
            fig_ts.add_trace(
                go.Scatter(
                    x=recent_df["Date"],
                    y=recent_df["Units Sold"],
                    name="실제 판매량",
                    mode="lines+markers",
                    line=dict(color="#C8102E", width=2.5),
                    marker=dict(size=5),
                )
            )
            fig_ts.update_layout(
                height=360,
                margin=dict(l=20, r=20, t=20, b=20),
                legend=dict(orientation="h", y=1.12, x=0),
                xaxis_title="일자",
                yaxis_title="수량 (개)",
                template="plotly_white",
            )
            st.plotly_chart(fig_ts, use_container_width=True)

        with c_right:
            st.markdown("#### 🌦️ 선택 매장 의류 전체 계절 × 기상별 평균 판매량")
            store_all_df = df[df["Store ID"] == selected_store].copy()
            piv = (
                store_all_df.groupby(["Seasonality", "Weather Condition"])[
                    "Units Sold"
                ]
                .mean()
                .reset_index()
            )
            piv["계절"] = piv["Seasonality"].map(SEASON_KO)
            piv["기상"] = piv["Weather Condition"].map(WEATHER_KO)
            fig_weather = px.bar(
                piv,
                x="계절",
                y="Units Sold",
                color="기상",
                barmode="group",
                color_discrete_sequence=[
                    "#0F172A",
                    "#C8102E",
                    "#64748B",
                    "#3B82F6",
                ],
                labels={"Units Sold": "일평균 판매량 (개)"},
            )
            fig_weather.update_layout(
                height=360,
                margin=dict(l=20, r=20, t=20, b=20),
                legend=dict(orientation="h", y=1.15, x=0, title=None),
                template="plotly_white",
            )
            st.plotly_chart(fig_weather, use_container_width=True)

        st.markdown("#### 🗂️ 선택 매장 내 20개 SPA 의류 품목 실시간 재고 소진일수(DOS) 현황")
        latest_store_snap = (
            df[df["Store ID"] == selected_store]
            .sort_values("Date")
            .groupby("Product ID")
            .tail(1)
            .copy()
        )
        latest_store_snap["예상소진일수(DOS)"] = (
            latest_store_snap["Inventory Level"]
            / latest_store_snap["Sales_Rolling_14d"].clip(lower=1.0)
        ).round(1)
        latest_store_snap["품목명"] = latest_store_snap["Product ID"].map(
            lambda x: PRODUCT_PROFILES.get(x, ("베이직 의류", ""))[0]
        )
        latest_store_snap["상태"] = np.where(
            latest_store_snap["예상소진일수(DOS)"] < DOS_LOW_THRESHOLD,
            "결품 위험",
            np.where(
                latest_store_snap["예상소진일수(DOS)"] <= DOS_HIGH_THRESHOLD,
                "적정 회전",
                "과잉 적체",
            ),
        )
        fig_dos = px.bar(
            latest_store_snap.sort_values("예상소진일수(DOS)"),
            x="Product ID",
            y="예상소진일수(DOS)",
            color="상태",
            hover_data=["품목명", "Inventory Level", "Sales_Rolling_14d"],
            color_discrete_map={
                "결품 위험": "#DC2626",
                "적정 회전": "#16A34A",
                "과잉 적체": "#D97706",
            },
        )
        fig_dos.add_hline(
            y=DOS_LOW_THRESHOLD,
            line_dash="dot",
            line_color="#DC2626",
            annotation_text=f"결품 위험선 ({DOS_LOW_THRESHOLD}일)",
        )
        fig_dos.add_hline(
            y=DOS_HIGH_THRESHOLD,
            line_dash="dot",
            line_color="#D97706",
            annotation_text=f"과잉 적체선 ({DOS_HIGH_THRESHOLD}일)",
        )
        fig_dos.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=20, b=20),
            xaxis_title="품목 코드 (마우스 오버 시 상세 품목명 확인)",
            yaxis_title="재고 소진일수 (일)",
            template="plotly_white",
        )
        st.plotly_chart(fig_dos, use_container_width=True)

    # ==========================================================================
    # TAB 2: 기상 연동 수요 예측 & 발주·매대(VMD) 처방
    # ==========================================================================
    with tab2:
        st.markdown("#### ⚡ 발표 시연 및 현장 의사결정 원클릭 시나리오 프리셋")
        p_col1, p_col2, p_col3 = st.columns(3)

        with p_col1:
            st.button(
                "❄️ 시나리오 A: 급격한 한파·강설 예보 (결품 방어 발주)",
                use_container_width=True,
                on_click=request_preset,
                args=("A",),
            )
        with p_col2:
            st.button(
                "🏷️ 시나리오 B: 시즌 전환기 재고 적체 (손익 방어 마크다운)",
                use_container_width=True,
                on_click=request_preset,
                args=("B",),
            )
        with p_col3:
            st.button(
                "🔄 현재 품목 최신 데이터 기준으로 초기화",
                use_container_width=True,
                on_click=request_preset,
                args=("RESET",),
            )

        if st.session_state["preset_notice"]:
            st.info(st.session_state["preset_notice"])

        in_col, out_col = st.columns([1.05, 1.35])

        with in_col:
            st.markdown("#### 🎛️ 매장 운영 및 외부 환경 변수 입력")
            sim_price = st.slider(
                "판매 정가 ($)",
                min_value=5.0,
                max_value=150.0,
                step=0.1,
                key="sim_price",
            )
            sim_discount = st.slider(
                "계획 할인율 (%)",
                min_value=0,
                max_value=35,
                step=5,
                key="sim_discount",
            )
            sim_comp = st.slider(
                "경쟁 브랜드 유사 품목 가격 ($)",
                min_value=5.0,
                max_value=150.0,
                step=0.1,
                key="sim_comp",
            )
            c_w, c_s = st.columns(2)
            with c_w:
                sim_weather = st.selectbox(
                    "예보 기상 조건",
                    options=list(WEATHER_KO.keys()),
                    format_func=lambda x: WEATHER_KO[x],
                    key="sim_weather",
                )
            with c_s:
                sim_season = st.selectbox(
                    "운영 시즌",
                    options=list(SEASON_KO.keys()),
                    format_func=lambda x: SEASON_KO[x],
                    key="sim_season",
                )

            c_p, c_cov = st.columns(2)
            with c_p:
                sim_promo = st.selectbox(
                    "주말·특별 프로모션 여부",
                    options=[0, 1],
                    format_func=lambda x: "진행 (ON)" if x == 1 else "미진행 (OFF)",
                    key="sim_promo",
                )
            with c_cov:
                sim_cover = st.slider(
                    "목표 재고 커버 일수 (리드타임+안전재고)",
                    min_value=1,
                    max_value=6,
                    step=1,
                    key="sim_cover",
                )

            sim_inv = st.slider(
                "현재 매장 보유 재고량 (개)",
                min_value=0,
                max_value=600,
                step=1,
                key="sim_inv",
            )

        pred_res = predict_hybrid_demand(
            model_bundle=model_bundle,
            base_row=latest_row,
            price=sim_price,
            discount_pct=sim_discount,
            competitor_price=sim_comp,
            weather=sim_weather,
            season=sim_season,
            promo_flag=sim_promo,
            current_inventory=sim_inv,
            elasticity_weight=elasticity_weight,
        )

        eff_p = pred_res["effective_price"]
        unit_cost_est = sim_price * cogs_rate
        cu = max(eff_p - unit_cost_est, 1.0) * (1.0 + stockout_rate)
        co = max(unit_cost_est * holding_rate, 0.5)
        critical_ratio = cu / (cu + co)
        safety_factor = 0.12 + 0.25 * critical_ratio

        target_stock_level = int(
            np.ceil(
                pred_res["predicted_demand"] * sim_cover * (1.0 + safety_factor * 0.35)
            )
        )
        recommended_order = max(0, target_stock_level - sim_inv)

        pnl_without_order = evaluate_store_pnl(
            predicted_demand=pred_res["predicted_demand"],
            current_inventory=sim_inv,
            list_price=sim_price,
            discount_pct=sim_discount,
            cogs_rate=cogs_rate,
            holding_loss_rate=holding_rate,
            stockout_penalty_rate=stockout_rate,
            horizon_days=sim_cover,
        )
        pnl_with_order = evaluate_store_pnl(
            predicted_demand=pred_res["predicted_demand"],
            current_inventory=sim_inv + recommended_order,
            list_price=sim_price,
            discount_pct=sim_discount,
            cogs_rate=cogs_rate,
            holding_loss_rate=holding_rate,
            stockout_penalty_rate=stockout_rate,
            horizon_days=sim_cover,
        )
        expected_gain = round(
            pnl_with_order["net_contribution"] - pnl_without_order["net_contribution"],
            2,
        )

        with out_col:
            st.markdown("#### 🎯 AI 수요 예측 및 최적 발주 처방 결과")
            r1, r2, r3 = st.columns(3)
            r1.metric(
                "AI 예상 일일 수요",
                f"{pred_res['predicted_demand']:.1f} 개/일",
                delta=f"순수 ML 베이스 {pred_res['ml_raw_pred']:.1f}개",
            )
            r2.metric(
                f"{sim_cover}일 목표 적정 재고",
                f"{target_stock_level:,} 개",
                delta=f"서비스 수준 {critical_ratio*100:.0f}% 반영",
            )
            r3.metric(
                "권장 신규 발주 수량",
                f"{recommended_order:,} 개",
                delta=(
                    f"추정 손익 개선 +${expected_gain:,.1f}"
                    if recommended_order > 0 and expected_gain > 0
                    else "현 보유 재고로 대응 가능"
                ),
            )

            bar_comp_df = pd.DataFrame(
                {
                    "구분": [
                        "현재 매장 재고",
                        f"{sim_cover}일간 예상 누적 수요",
                        "권장 목표 재고 (안전재고 포함)",
                    ],
                    "수량": [
                        sim_inv,
                        round(pred_res["predicted_demand"] * sim_cover, 1),
                        target_stock_level,
                    ],
                    "색상": ["#64748B", "#0F172A", "#C8102E"],
                }
            )
            fig_order = go.Figure(
                go.Bar(
                    x=bar_comp_df["수량"],
                    y=bar_comp_df["구분"],
                    orientation="h",
                    marker_color=bar_comp_df["색상"],
                    text=bar_comp_df["수량"],
                    textposition="auto",
                )
            )
            fig_order.update_layout(
                height=225,
                margin=dict(l=10, r=20, t=15, b=10),
                xaxis_title="수량 (개)",
                template="plotly_white",
            )
            st.plotly_chart(fig_order, use_container_width=True)

            vmd_tips = []
            if recommended_order >= 60:
                vmd_tips.append(
                    f"<b>[긴급 발주 및 결품 방어]</b> 향후 {sim_cover}일간 약 <b>{pred_res['predicted_demand']*sim_cover:.0f}개</b>의 수요가 예상되어 "
                    f"현 재고({sim_inv}개) 유지 시 결품 기회손실이 발생할 가능성이 높습니다. 즉시 <b>{recommended_order}개 보충 발주</b>(또는 Tab 4 인근 매장 전입)를 진행하세요."
                )
            elif recommended_order > 0:
                vmd_tips.append(
                    f"<b>[정기 보충 발주]</b> 안전재고 확보를 위해 <b>{recommended_order}개 소량 보충 발주</b>를 권장하며, 주력 사이즈(M·L) 결품 여부를 우선 점검하세요."
                )
            else:
                vmd_tips.append(
                    f"<b>[발주 보류 및 재고 소진 우선]</b> 현재 재고({sim_inv}개)가 향후 {sim_cover}일 예상 수요를 충분히 상회합니다. 추가 발주를 중단하고 <b>Tab 3 마크다운 시뮬레이터</b>에서 이익 방어형 할인율을 검토하세요."
                )

            if pred_res["weather_fit"] >= 1.12:
                vmd_tips.append(
                    f"<b>[기상 연동 VMD 매대 전환]</b> 예보된 <b>{WEATHER_KO[sim_weather]} · {SEASON_KO[sim_season]}</b> 조건에서 본 품목의 기상 적합도 지수가 <b>{pred_res['weather_fit']:.2f}배</b>로 상승합니다. 매장 입구 주동선 곤돌라(End-cap) 및 마네킹 착장을 해당 품목 중심으로 전면 배치하세요."
                )
            elif pred_res["weather_fit"] <= 0.88:
                vmd_tips.append(
                    f"<b>[매장 레이아웃 조정]</b> 현재 기상·계절 조건과 품목 특성의 부합도가 낮습니다({pred_res['weather_fit']:.2f}배). 주동선 전면 매대는 계절 주력 상품에 양보하고 본 품목은 벽면 베이직 존으로 이동 배치하세요."
                )

            if pred_res["gap_ratio"] > 1.06:
                vmd_tips.append(
                    f"<b>[가격 경쟁력 주의]</b> 실판매가(${eff_p:.2f})가 경쟁사(${sim_comp:.2f}) 대비 약 {(pred_res['gap_ratio']-1)*100:.1f}% 높습니다. 한정 기간 프로모션 POP 연출 또는 묶음 구매 유도를 통해 가격 저항을 낮추세요."
                )
            else:
                vmd_tips.append(
                    f"<b>[가격 경쟁력 확보]</b> 실판매가(${eff_p:.2f})가 경쟁사(${sim_comp:.2f}) 대비 우위 또는 동등 수준입니다. 무리한 추가 할인 없이 가치 소구형 연출로 매장 마진율을 방어하세요."
                )

            tips_html = "<br><br>".join(vmd_tips)
            st.markdown(
                f"""
                <div class="action-box">
                    <div class="action-title">📋 점장(Store Manager) 현장 실행 & VMD 처방 가이드</div>
                    <div style="font-size:0.91rem; color:#1E293B; line-height:1.55;">{tips_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ==========================================================================
    # TAB 3: 마크다운(할인) 매장 손익 시뮬레이터 (Store P&L & Dynamic Markdown)
    # ==========================================================================
    with tab3:
        st.markdown("#### 🏷️ 할인율(0%~35%) 구간별 예상 판매량 및 매장 순기여이익(P&L) 최적화")
        st.caption(
            f"Tab 2에 설정된 매장 환경(정가 ${sim_price:.2f}, 현재고 {sim_inv}개, {WEATHER_KO[sim_weather]}, 분석 기간 {sim_cover}일)과 "
            f"사이드바 원가·재고손실 가정치를 기준으로 할인율 변화에 따른 매출 외형과 실질 마진의 트레이드오프를 시뮬레이션합니다."
        )

        discount_grid = list(range(0, 40, 5))
        md_records = []
        for d_rate in discount_grid:
            p_out = predict_hybrid_demand(
                model_bundle=model_bundle,
                base_row=latest_row,
                price=sim_price,
                discount_pct=d_rate,
                competitor_price=sim_comp,
                weather=sim_weather,
                season=sim_season,
                promo_flag=sim_promo,
                current_inventory=sim_inv,
                elasticity_weight=elasticity_weight,
            )
            pnl_out = evaluate_store_pnl(
                predicted_demand=p_out["predicted_demand"],
                current_inventory=sim_inv,
                list_price=sim_price,
                discount_pct=d_rate,
                cogs_rate=cogs_rate,
                holding_loss_rate=holding_rate,
                stockout_penalty_rate=stockout_rate,
                horizon_days=sim_cover,
            )
            md_records.append(
                {
                    "할인율(%)": f"{d_rate}%",
                    "discount_num": d_rate,
                    "실판매가($)": p_out["effective_price"],
                    "기간 예상 판매량(개)": pnl_out["sold_units"],
                    "잔여 재고(개)": pnl_out["leftover_units"],
                    "예상 매출액($)": pnl_out["revenue"],
                    "매출총이익($)": pnl_out["gross_profit"],
                    "재고·결품 손실비용($)": round(
                        pnl_out["holding_cost"] + pnl_out["stockout_cost"], 2
                    ),
                    "매장 순기여이익($)": pnl_out["net_contribution"],
                }
            )

        md_df = pd.DataFrame(md_records)
        best_profit_row = md_df.loc[md_df["매장 순기여이익($)"].idxmax()]
        best_rev_row = md_df.loc[md_df["예상 매출액($)"].idxmax()]
        zero_disc_row = md_df.iloc[0]

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "순이익 극대화 최적 할인율",
            best_profit_row["할인율(%)"],
            delta=f"실판매가 ${best_profit_row['실판매가($)']:.2f}",
        )
        m2.metric(
            f"최적 할인 시 {sim_cover}일 순기여이익",
            f"${best_profit_row['매장 순기여이익($)']:,.2f}",
            delta=f"무할인(0%) 대비 ${best_profit_row['매장 순기여이익($)'] - zero_disc_row['매장 순기여이익($)']:+,.2f}",
        )
        m3.metric(
            "외형 매출 최대화 할인율",
            best_rev_row["할인율(%)"],
            delta=f"예상 판매 {best_rev_row['기간 예상 판매량(개)']:.0f}개",
        )

        fig_md = make_subplots(specs=[[{"secondary_y": True}]])
        fig_md.add_trace(
            go.Bar(
                x=md_df["할인율(%)"],
                y=md_df["기간 예상 판매량(개)"],
                name=f"{sim_cover}일 예상 판매량 (개)",
                marker_color="rgba(15, 23, 42, 0.25)",
            ),
            secondary_y=False,
        )
        fig_md.add_trace(
            go.Scatter(
                x=md_df["할인율(%)"],
                y=md_df["매출총이익($)"],
                name="단순 매출총이익 ($)",
                mode="lines+markers",
                line=dict(color="#64748B", width=2, dash="dot"),
            ),
            secondary_y=True,
        )
        fig_md.add_trace(
            go.Scatter(
                x=md_df["할인율(%)"],
                y=md_df["매장 순기여이익($)"],
                name="재고손실 차감 후 매장 순기여이익 ($)",
                mode="lines+markers",
                line=dict(color="#C8102E", width=3.5),
                marker=dict(size=9),
            ),
            secondary_y=True,
        )
        fig_md.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=25, b=20),
            legend=dict(orientation="h", y=1.13, x=0),
            template="plotly_white",
        )
        fig_md.update_yaxes(title_text="예상 판매 수량 (개)", secondary_y=False)
        fig_md.update_yaxes(title_text="손익 금액 ($)", secondary_y=True)
        st.plotly_chart(fig_md, use_container_width=True)

        st.dataframe(
            md_df.drop(columns=["discount_num"]),
            use_container_width=True,
            hide_index=True,
        )

    # ==========================================================================
    # TAB 4: 인근 매장 점간 이동(Transfer) & AI 모델 검증 (XAI)
    # ==========================================================================
    with tab4:
        t_left, t_right = st.columns([1.15, 1.1])

        with t_left:
            st.markdown(
                f"#### 🚚 [{get_sku_label(selected_product)}] 매장 간 수평 이동(전출·전입) 추천"
            )
            st.caption(
                "본부 신규 발주 비용을 지출하기 전, 5개 매장 권역의 균형 소진일수를 기준으로 과잉 재고 매장에서 결품 위험 매장으로 재고를 재배치(Rebalancing)하는 실행안입니다."
            )

            sku_all_stores = (
                df[df["Product ID"] == selected_product]
                .sort_values("Date")
                .groupby("Store ID")
                .tail(1)
                .copy()
            )
            sku_all_stores["일평균판매"] = (
                sku_all_stores["Sales_Rolling_14d"].clip(lower=1.0).round(1)
            )
            sku_all_stores["소진일수(DOS)"] = (
                sku_all_stores["Inventory Level"] / sku_all_stores["일평균판매"]
            ).round(1)

            regional_balanced_dos = float(
                np.clip(
                    sku_all_stores["Inventory Level"].sum()
                    / sku_all_stores["일평균판매"].sum(),
                    1.6,
                    2.8,
                )
            )
            target_col_name = f"권역균형재고({regional_balanced_dos:.1f}일)"
            sku_all_stores[target_col_name] = np.ceil(
                sku_all_stores["일평균판매"] * regional_balanced_dos
            ).astype(int)
            sku_all_stores["과부족수량"] = (
                sku_all_stores["Inventory Level"] - sku_all_stores[target_col_name]
            )

            donors = sku_all_stores[sku_all_stores["과부족수량"] > 10].sort_values(
                "과부족수량", ascending=False
            )
            receivers = sku_all_stores[sku_all_stores["과부족수량"] < -10].sort_values(
                "과부족수량", ascending=True
            )

            transfer_rows = []
            donor_pool = {
                r["Store ID"]: int(r["과부족수량"]) for _, r in donors.iterrows()
            }
            for _, rec in receivers.iterrows():
                need_qty = abs(int(rec["과부족수량"]))
                for d_sid, avail_qty in list(donor_pool.items()):
                    if avail_qty <= 0 or need_qty <= 0:
                        continue
                    move_qty = min(avail_qty, need_qty)
                    if move_qty >= 5:
                        transfer_rows.append(
                            {
                                "품목코드": selected_product,
                                "품목명": PRODUCT_PROFILES.get(
                                    selected_product, ("의류", "")
                                )[0],
                                "전출 매장 (과잉)": STORE_PROFILES.get(d_sid, d_sid),
                                "전입 매장 (부족)": STORE_PROFILES.get(
                                    rec["Store ID"], rec["Store ID"]
                                ),
                                "권장 이동 수량(개)": move_qty,
                                "신규발주 대체 원가절감 추정($)": round(
                                    move_qty * float(rec["Price"]) * cogs_rate * 0.25,
                                    1,
                                ),
                            }
                        )
                        donor_pool[d_sid] -= move_qty
                        need_qty -= move_qty

            status_table = sku_all_stores[
                [
                    "Store ID",
                    "Inventory Level",
                    "일평균판매",
                    "소진일수(DOS)",
                    target_col_name,
                    "과부족수량",
                ]
            ].rename(
                columns={
                    "Store ID": "매장코드",
                    "Inventory Level": "현재고(개)",
                }
            )
            st.dataframe(status_table, use_container_width=True, hide_index=True)

            if transfer_rows:
                trans_df = pd.DataFrame(transfer_rows)
                st.success(
                    f"총 {len(trans_df)}건의 매장 간 수평 이동(총 {trans_df['권장 이동 수량(개)'].sum()}개)을 통해 결품 방어와 과잉 재고 해소를 동시에 달성할 수 있습니다."
                )
                st.dataframe(trans_df, use_container_width=True, hide_index=True)
                csv_bytes = trans_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="📥 점간 이동(Transfer) 지시서 CSV 다운로드",
                    data=csv_bytes,
                    file_name=f"store_transfer_plan_{selected_product}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.info(
                    "현재 해당 품목은 매장 간 재고 편차가 크지 않아 점간 이동 없이 개별 매장 정기 발주로 운영 가능합니다."
                )

        with t_right:
            st.markdown("#### 🔍 AI 수요 예측 모델 검증 및 변수 중요도 (XAI)")
            st.caption(
                f"Kaggle Clothing 데이터 총 {model_bundle['train_size'] + model_bundle['test_size']:,}건 "
                f"(학습 {model_bundle['train_size']:,}건 / 시계열 검증 {model_bundle['test_size']:,}건) 기준 · "
                f"데이터 누수 방지를 위해 원본 'Demand Forecast' 컬럼은 학습 입력에서 제외했습니다."
            )

            e1, e2, e3 = st.columns(3)
            e1.metric("검증 결정계수 (R²)", f"{model_bundle['r2']:.3f}")
            e2.metric(
                "평균절대오차 (MAE)",
                f"{model_bundle['mae']:.1f} 개",
                delta=f"단순 이동평균 대비 {model_bundle['mae'] - model_bundle['naive_mae']:.1f}개",
                delta_color="inverse",
            )
            e3.metric("평균제곱근오차 (RMSE)", f"{model_bundle['rmse']:.1f} 개")

            fig_imp = px.bar(
                model_bundle["importance_df"].tail(10),
                x="중요도",
                y="변수명",
                orientation="h",
                color_discrete_sequence=["#0F172A"],
            )
            fig_imp.update_layout(
                height=310,
                margin=dict(l=10, r=20, t=15, b=10),
                xaxis_title="상대적 변수 기여도 (Feature Importance)",
                yaxis_title=None,
                template="plotly_white",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

            with st.expander("실제 판매량 vs AI 예측 판매량 시계열 검증 차트 보기"):
                eval_df = model_bundle["sample_eval_df"]
                fig_eval = go.Figure()
                fig_eval.add_trace(
                    go.Scatter(
                        x=eval_df["Date"],
                        y=eval_df["실제 판매량"],
                        name="실제 판매량",
                        mode="lines",
                        line=dict(color="#94A3B8", width=1.8),
                    )
                )
                fig_eval.add_trace(
                    go.Scatter(
                        x=eval_df["Date"],
                        y=eval_df["AI 예측 판매량"],
                        name="AI 예측 판매량",
                        mode="lines",
                        line=dict(color="#C8102E", width=2),
                    )
                )
                fig_eval.update_layout(
                    height=240,
                    margin=dict(l=10, r=10, t=10, b=10),
                    template="plotly_white",
                )
                st.plotly_chart(fig_eval, use_container_width=True)


if __name__ == "__main__":
    main()
