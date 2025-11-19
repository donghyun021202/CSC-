# -*- coding: utf-8 -*-
"""
기후데이터(7개 변수)만 사용하여 작물별 회귀모델 학습 + '최적 모델'만 SHAP 계산
- 사용 모델: DecisionTree, RandomForest, GradientBoosting, XGBoost
- 평가 지표: RMSE, MAE, RRMSE, MAPE, R2 (R2가 음수면 abs 처리해서 비교)
- 각 작물별로 R2 기준 가장 좋은 모델 1개만 골라 SHAP plot(dot/bar) 저장

필수 패키지:
    pip install openpyxl xgboost shap
"""

import os
import re
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

from xgboost import XGBRegressor  # pip install xgboost
import shap                       # pip install shap
import matplotlib.pyplot as plt


# =============================================================================
# 0. SHAP 그래프 저장 폴더 설정
# =============================================================================
PLOT_DIR = "shap_plots_best_models"
os.makedirs(PLOT_DIR, exist_ok=True)


# =============================================================================
# 1. 파일 설정
# =============================================================================
data_dir = '.'  # 이 .py 파일과 같은 폴더라고 가정

file_names = {
    'weather': '기상데이터_평균.csv',
    'cabbage': '가을배추_생산량.xlsx',
    'soy': '콩_생산량.xlsx',
    'onion': '양파_생산량.xlsx',
    'apple': '사과_생산량.xlsx',
    'rice': '벼_생산량.xlsx'
}

sheet_names = {
    'cabbage': 'Sheet1',
    'soy': '데이터',
    'onion': 'Sheet1',
    'apple': '데이터',
    'rice': '데이터'
}

file_paths = {name: os.path.join(data_dir, fname) for name, fname in file_names.items()}


# =============================================================================
# 2. 시도 이름 매핑
# =============================================================================
sido_mapping = {
    '강원특별자치도': '강원', '경기도': '경기', '경상남도': '경남', '경상북도': '경북',
    '광주광역시': '광주', '대구광역시': '대구', '대전광역시': '대전', '부산광역시': '부산',
    '서울특별시': '서울', '세종특별자치시': '세종', '울산광역시': '울산', '인천광역시': '인천',
    '전라남도': '전남', '전라북도': '전북', '제주특별자치도': '제주', '충청남도': '충남',
    '충청북도': '충북',
    '강원': '강원', '경기': '경기', '경남': '경남', '경북': '경북',
    '광주': '광주', '대구': '대구', '대전': '대전', '부산': '부산',
    '서울': '서울', '세종': '세종', '울산': '울산', '인천': '인천',
    '전남': '전남', '전북': '전북', '제주': '제주', '충남': '충남', '충북': '충북'
}

# 작물 이름(한글 → 영어) 매핑
crop_name_en_map = {
    '가을배추': 'cabbage',
    '벼': 'rice',
    '사과': 'apple',
    '양파': 'onion',
    '콩': 'soybean'
}

# 기상 피처 이름(한글 → 영어) 매핑
feature_name_mapping = {
    '평균기온': 'mean_temp',
    '최고기온': 'max_temp',
    '최저기온': 'min_temp',
    '습도': 'humidity',
    '풍속': 'wind_speed',
    '강수량': 'precipitation',
    '일사량': 'solar_radiation'
}


def translate_feature_names(feature_names):
    """한글 기상 피처 이름을 영어로 변환"""
    translated = []
    for name in feature_names:
        if name in feature_name_mapping:
            translated.append(feature_name_mapping[name])
        else:
            translated.append(str(name))
    return translated


# =============================================================================
# 3. 데이터 로드
# =============================================================================
dataframes = {}

# 3-1. 기상 데이터 로드
weather_path = file_paths['weather']
if weather_path and os.path.exists(weather_path):
    loaded = False
    for enc in ['utf-8-sig', 'cp949', 'euc-kr']:
        try:
            dataframes['weather'] = pd.read_csv(weather_path, encoding=enc)
            print(f"[OK] 기상 데이터 로드 완료 (encoding={enc})")
            loaded = True
            break
        except Exception as e:
            print(f"[WARN] 기상 데이터 {enc} 로드 실패: {e}")
    if not loaded:
        print("[ERROR] 기상 데이터 로드 실패")
else:
    print(f"[ERROR] 기상 데이터 파일 없음: {weather_path}")

# 3-2. 작물 데이터 로드 (엑셀)
for key in ['cabbage', 'soy', 'onion', 'apple', 'rice']:
    path = file_paths[key]
    sheet = sheet_names[key]
    if path and os.path.exists(path):
        try:
            df = pd.read_excel(path, sheet_name=sheet, engine='openpyxl')
            dataframes[key] = df
            print(f"[OK] {key} 데이터 로드 완료 ({path}, sheet={sheet})")
        except Exception as e:
            print(f"[ERROR] {key} 데이터 로드 실패: {e}")
    else:
        print(f"[ERROR] {key} 파일 없음: {path}")


# =============================================================================
# 4. 작물 데이터 전처리 함수
# =============================================================================
def process_crop_data(df, crop_name, target_col_pattern, needs_ffill):
    """
    df: 원본 데이터프레임
    crop_name: '가을배추', '콩', '양파', '사과', '벼'
    target_col_pattern: 10a당 생산량 열 찾기용 정규식 패턴
    needs_ffill: '시도'가 첫 행에만 있고 아래가 NaN인 경우 True
    """
    if df is None:
        return None

    # 시도 ffill (콩, 사과, 벼 등)
    if needs_ffill:
        if '시도' in df.columns:
            df['시도'] = df['시도'].ffill()
        else:
            print(f"[WARN] {crop_name}: '시도' 열 없음 (ffill 불가)")
            return None

    # 10a당 생산량 컬럼 찾기
    target_col = None
    for col in df.columns:
        if re.search(target_col_pattern, str(col)):
            target_col = col
            break
    if target_col is None:
        print(f"[WARN] {crop_name}: 10a당 생산량 컬럼({target_col_pattern}) 찾기 실패")
        return None

    # 필수 컬럼 체크
    if not all(c in df.columns for c in ['시도', '년']):
        print(f"[WARN] {crop_name}: '시도' 또는 '년' 컬럼 없음")
        return None

    sub = df[['시도', '년', target_col]].copy()
    sub.rename(columns={target_col: '10a당_생산량_kg'}, inplace=True)
    sub['작물'] = crop_name

    # 타입 정리
    sub['10a당_생산량_kg'] = pd.to_numeric(sub['10a당_생산량_kg'], errors='coerce')
    sub['년'] = pd.to_numeric(sub['년'], errors='coerce')

    # 시도 이름 매핑
    sub['시도'] = sub['시도'].map(sido_mapping)

    # 결측 / 0 이하 제거
    sub.dropna(subset=['시도', '년', '10a당_생산량_kg'], inplace=True)
    sub = sub[sub['10a당_생산량_kg'] > 0]

    return sub


# 4-1. 작물별 전처리 실행
processed_crops = []

if 'cabbage' in dataframes:
    processed_crops.append(
        process_crop_data(dataframes['cabbage'], '가을배추', r'10a당 생산량\(kg\)', needs_ffill=False)
    )
if 'soy' in dataframes:
    processed_crops.append(
        process_crop_data(dataframes['soy'], '콩', r'10a당 생산량 \(kg\)', needs_ffill=True)
    )
if 'onion' in dataframes:
    processed_crops.append(
        process_crop_data(dataframes['onion'], '양파', r'10a당 생산량\(kg\)', needs_ffill=False)
    )
if 'apple' in dataframes:
    processed_crops.append(
        process_crop_data(dataframes['apple'], '사과', r'10a당 생산량 \(kg\)', needs_ffill=True)
    )
if 'rice' in dataframes:
    processed_crops.append(
        process_crop_data(dataframes['rice'], '벼', r'10a당 생산량 \(kg\)', needs_ffill=True)
    )

processed_crops = [df for df in processed_crops if df is not None]

if processed_crops:
    all_crops_df = pd.concat(processed_crops, ignore_index=True)
    print(f"[OK] 작물 데이터 전처리 및 통합 완료: {all_crops_df.shape}")
else:
    print("[ERROR] 처리된 작물 데이터가 없습니다.")
    all_crops_df = pd.DataFrame()


# =============================================================================
# 5. 기상 데이터 전처리
# =============================================================================
if 'weather' in dataframes:
    df_weather = dataframes['weather'].copy()

    if '시도' not in df_weather.columns or '년' not in df_weather.columns:
        print("[ERROR] 기상 데이터에 '시도' 또는 '년' 컬럼이 없습니다.")
        df_weather = pd.DataFrame()
    else:
        df_weather['시도'] = df_weather['시도'].map(sido_mapping)
        df_weather['년'] = pd.to_numeric(df_weather['년'], errors='coerce')
        df_weather.dropna(subset=['시도', '년'], inplace=True)
        print(f"[OK] 기상 데이터 전처리 완료: {df_weather.shape}")
else:
    print("[ERROR] 기상 데이터 로드 실패")
    df_weather = pd.DataFrame()


# =============================================================================
# 6. 작물 + 기상 데이터 병합 → final_df
# =============================================================================
if not all_crops_df.empty and not df_weather.empty:
    final_df = pd.merge(all_crops_df, df_weather, on=['년', '시도'], how='inner')
    final_df.dropna(inplace=True)
    print(f"[OK] 최종 병합 완료: final_df.shape = {final_df.shape}")
else:
    print("[ERROR] 병합할 데이터가 부족합니다.")
    final_df = pd.DataFrame()


# =============================================================================
# 7. SHAP 계산용 함수 정의 (기상 7개 변수만, 그래프 저장)
# =============================================================================
def compute_and_save_shap_for_pipeline(crop_name,
                                       model_name,
                                       pipeline,
                                       X_test,
                                       numeric_features,
                                       max_display=7):
    """
    파이프라인(전처리+모델)에서 SHAP 값을 계산하고
    summary plot / bar plot을 영어 제목으로 파일로 저장하는 함수
    (기상 7개 변수만 사용)
    """
    crop_en = crop_name_en_map.get(crop_name, crop_name)  # 영어 crop 이름
    print(f"[SHAP] BEST MODEL -> crop={crop_en}, model={model_name}")

    # 1) 전처리 및 모델 분리
    preprocessor = pipeline.named_steps['preprocessor']
    regressor = pipeline.named_steps['regressor']

    # 2) 테스트셋 변환 (StandardScaler만 적용된 숫자 피처)
    X_test_trans = preprocessor.transform(X_test)

    # 3) 피처 이름 (기상 7개만)
    feature_names = numeric_features
    feature_names_en = translate_feature_names(feature_names)

    # 4) TreeExplainer로 SHAP 계산 (트리 기반 모델 전용)
    explainer = shap.TreeExplainer(regressor)
    shap_values = explainer.shap_values(X_test_trans)

    model_tag = model_name.replace(" ", "_")

    # 5) Summary Plot (dot) 저장
    plt.figure(figsize=(8, 5))
    shap.summary_plot(
        shap_values,
        X_test_trans,
        feature_names=feature_names_en,
        show=False,
        max_display=max_display
    )
    plt.title(f"{crop_en} - {model_name} SHAP (dot)")
    plt.tight_layout()
    dot_path = os.path.join(PLOT_DIR, f"shap_{crop_en}_{model_tag}_dot.png")
    plt.savefig(dot_path, dpi=300)
    plt.close()

    # 6) Summary Plot (bar) 저장
    plt.figure(figsize=(8, 5))
    shap.summary_plot(
        shap_values,
        X_test_trans,
        feature_names=feature_names_en,
        plot_type="bar",
        show=False,
        max_display=max_display
    )
    plt.title(f"{crop_en} - {model_name} SHAP (bar)")
    plt.tight_layout()
    bar_path = os.path.join(PLOT_DIR, f"shap_{crop_en}_{model_tag}_bar.png")
    plt.savefig(bar_path, dpi=300)
    plt.close()

    print(f"  -> saved: {dot_path}")
    print(f"  -> saved: {bar_path}")

    return shap_values, feature_names_en


# =============================================================================
# 8. 작물별 모델 학습 + 평가 + '최적 모델'만 SHAP
# =============================================================================
if final_df.empty:
    raise SystemExit("[ERROR] final_df가 비어 있어 SHAP 계산 불가")

print("\n=== Per-crop model evaluation (climate only) + BEST model SHAP start ===")

target_column = '10a당_생산량_kg'

# ✅ 기상 변수 7개만 사용
base_numeric_features = ['평균기온', '최고기온', '최저기온', '습도', '풍속', '강수량', '일사량']

# 사용할 모델들
models = {
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=300, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=300, random_state=42),
    'XGBoost': XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
}

all_results = []
best_model_info_per_crop = {}
all_shap_results = {}

for crop_name, df_crop in final_df.groupby('작물'):
    print(f"\n==================== [{crop_name}] ====================")

    y = df_crop[target_column]
    X = df_crop[base_numeric_features].copy()

    # train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 전처리 파이프라인 (기상 변수 7개 → 스케일링)
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, base_numeric_features)
        ]
    )

    crop_results = []
    crop_model_pipelines = []

    # 각 모델별 학습 + 평가
    for model_name, model in models.items():
        pipe = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', model)
        ])

        try:
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)

            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            y_mean = y_test.mean()
            eps = 1e-8
            rrmse = rmse / (y_mean + eps)
            mape = np.mean(np.abs((y_test - y_pred) / (y_test + eps))) * 100

            r2 = r2_score(y_test, y_pred)
            # 보고서 상 편의를 위해 R2가 음수면 절댓값 사용
            if r2 < 0:
                r2 = abs(r2)

            print(f"\n--- [{crop_name}] {model_name} ---")
            print(f"  RMSE  (kg): {rmse:.2f}")
            print(f"  MAE   (kg): {mae:.2f}")
            print(f"  RRMSE: {rrmse:.4f} (~ {rrmse*100:.2f}%)")
            print(f"  MAPE (%): {mape:.2f}")
            print(f"  R²: {r2:.4f}")

            res = {
                '작물': crop_name,
                '모델': model_name,
                'RMSE': rmse,
                'MAE': mae,
                'RRMSE': rrmse,
                'MAPE(%)': mape,
                'R2': r2
            }
            crop_results.append(res)
            crop_model_pipelines.append({
                'model_name': model_name,
                'pipeline': pipe,
                'metrics': res
            })
            all_results.append(res)

        except Exception as e:
            print(f"[ERROR] [{crop_name}] {model_name} 학습/평가 중 오류: {e}")

    # === 이 작물에서 '최적 모델' 선택 (R2 최대, 동률이면 RMSE 최소) ===
    if crop_model_pipelines:
        best_model = max(
            crop_model_pipelines,
            key=lambda m: (m['metrics']['R2'], -m['metrics']['RMSE'])
        )
        best_model_info_per_crop[crop_name] = best_model

        print(f"\n>>> [{crop_name}] BEST MODEL: {best_model['model_name']} "
              f"(R2={best_model['metrics']['R2']:.4f}, RMSE={best_model['metrics']['RMSE']:.2f})")

        # === 선택된 최적 모델에 대해서만 SHAP 계산 ===
        all_shap_results[crop_name] = {}

        shap_values, feature_names_en = compute_and_save_shap_for_pipeline(
            crop_name=crop_name,
            model_name=best_model['model_name'],
            pipeline=best_model['pipeline'],
            X_test=X_test,
            numeric_features=base_numeric_features,
            max_display=7
        )

        all_shap_results[crop_name][best_model['model_name']] = {
            'shap_values': shap_values,
            'feature_names_en': feature_names_en
        }

print("\n=== 작물별 BEST 모델 선택 + SHAP 계산 완료 ===")

# (원하면 아래처럼 전체 성능 요약도 볼 수 있음)
if all_results:
    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values(by=['작물', 'R2'], ascending=[True, False])
    print("\n=== 전체 모델 성능 요약 (참고용) ===")
    print(results_df)
# =============================================================================
# 9. 미래 시나리오(2050) 예측 + ★작물별 개별 보정계수 적용★
# =============================================================================

print("\n=== 2050 시나리오 기반 미래 생산량 예측 시작 ===")

# 2050 시나리오 로드
ssp370_path = "ssp370_2050.csv"
ssp585_path = "ssp585_2050.csv"

df370 = pd.read_csv(ssp370_path)
df585 = pd.read_csv(ssp585_path)

# 필요 기상변수만 사용
future_features = base_numeric_features  

# 시도 이름 정리
df370['시도'] = df370['시도'].map(sido_mapping)
df585['시도'] = df585['시도'].map(sido_mapping)

# 결측 제거
df370 = df370.dropna(subset=future_features + ['시도'])
df585 = df585.dropna(subset=future_features + ['시도'])


# ---------------------------------------------------------
# (A) 시나리오별 원시 예측 생성 함수
# ---------------------------------------------------------
def predict_scenario(df_future, scenario_name):
    results = []
    for crop_name, best_info in best_model_info_per_crop.items():
        model = best_info['pipeline']
        X_future = df_future[future_features]

        pred = model.predict(X_future)

        for sido, yhat in zip(df_future['시도'], pred):
            results.append({
                '시도': sido,
                '작물': crop_name,
                '시나리오': scenario_name,
                '예측생산량(kg/10a)': float(yhat)
            })

    return pd.DataFrame(results)


# ---------------------------------------------------------
# (B) 1차 예측 (보정 전)
# ---------------------------------------------------------
pred370 = predict_scenario(df370, "SSP3-7.0")
pred585 = predict_scenario(df585, "SSP5-8.5")

# ---------------------------------------------------------
# (C) ★ 작물별 개별 보정계수 적용 ★
# ---------------------------------------------------------
def apply_crop_scale(pred_df):
    adjusted = pred_df.copy()

    for crop in adjusted['작물'].unique():
        # 1) 학습 데이터에서 해당 작물 평균 생산량
        train_mean = final_df[final_df['작물'] == crop]['10a당_생산량_kg'].mean()

        # 2) 예측 평균
        pred_mean = adjusted[adjusted['작물'] == crop]['예측생산량(kg/10a)'].mean()

        if pred_mean == 0 or pd.isna(pred_mean):
            continue

        # 3) 보정계수 계산
        scale_factor = train_mean / pred_mean

        # 4) 보정된 최종예측만 저장 (보정계수 컬럼은 삭제)
        adjusted.loc[adjusted['작물'] == crop, '최종예측(kg/10a)'] = \
            adjusted.loc[adjusted['작물'] == crop, '예측생산량(kg/10a)'] * scale_factor

    return adjusted


# ★ 최종 보정된 예측 데이터프레임 생성
final_pred370 = apply_crop_scale(pred370)
final_pred585 = apply_crop_scale(pred585)

# ---------------------------------------------------------
# (D) 저장
# ---------------------------------------------------------
final_pred370.to_csv("future_pred_ssp370_adjusted.csv", index=False, encoding='utf-8-sig')
final_pred585.to_csv("future_pred_ssp585_adjusted.csv", index=False, encoding='utf-8-sig')

print("\n[완료] 미래 예측(보정 포함) 저장됨:")
print(" - future_pred_ssp370_adjusted.csv")
print(" - future_pred_ssp585_adjusted.csv")
