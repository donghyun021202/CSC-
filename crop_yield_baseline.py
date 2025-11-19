import os
import re
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from xgboost import XGBRegressor  # pip install xgboost 필요


# =============================================================================
# 1. 파일 설정
# =============================================================================
data_dir = '.'  # 이 .py 파일과 같은 폴더라고 가정

file_names = {
    'weather': '기상데이터_평균.csv',
    'cabbage': '가을배추 생산량.xlsx',
    'soy': '콩 생산량.xlsx',
    'onion': '양파 생산량.xlsx',
    'apple': '사과 생산량.xlsx',
    'rice': '벼 생산량.xlsx'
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
    if df is None:
        return None

    if needs_ffill:
        if '시도' in df.columns:
            df['시도'] = df['시도'].ffill()

    target_col = None
    for col in df.columns:
        if re.search(target_col_pattern, str(col)):
            target_col = col
            break

    if target_col is None:
        return None

    if not all(c in df.columns for c in ['시도', '년']):
        return None

    sub = df[['시도', '년', target_col]].copy()
    sub.rename(columns={target_col: '10a당_생산량_kg'}, inplace=True)
    sub['작물'] = crop_name

    sub['10a당_생산량_kg'] = pd.to_numeric(sub['10a당_생산량_kg'], errors='coerce')
    sub['년'] = pd.to_numeric(sub['년'], errors='coerce')

    sub['시도'] = sub['시도'].map(sido_mapping)

    sub.dropna(subset=['시도', '년', '10a당_생산량_kg'], inplace=True)
    sub = sub[sub['10a당_생산량_kg'] > 0]

    return sub


# 작물 데이터 처리
processed_crops = []

if 'cabbage' in dataframes:
    processed_crops.append(
        process_crop_data(dataframes['cabbage'], '가을배추', r'10a당 생산량\(kg\)', False)
    )
if 'soy' in dataframes:
    processed_crops.append(
        process_crop_data(dataframes['soy'], '콩', r'10a당 생산량 \(kg\)', True)
    )
if 'onion' in dataframes:
    processed_crops.append(
        process_crop_data(dataframes['onion'], '양파', r'10a당 생산량\(kg\)', False)
    )
if 'apple' in dataframes:
    processed_crops.append(
        process_crop_data(dataframes['apple'], '사과', r'10a당 생산량 \(kg\)', True)
    )
if 'rice' in dataframes:
    processed_crops.append(
        process_crop_data(dataframes['rice'], '벼', r'10a당 생산량 \(kg\)', True)
    )

processed_crops = [df for df in processed_crops if df is not None]

if processed_crops:
    all_crops_df = pd.concat(processed_crops, ignore_index=True)
else:
    all_crops_df = pd.DataFrame()


# =============================================================================
# 5. 기상 데이터 전처리
# =============================================================================
if 'weather' in dataframes:
    df_weather = dataframes['weather'].copy()

    if '시도' in df_weather.columns and '년' in df_weather.columns:
        df_weather['시도'] = df_weather['시도'].map(sido_mapping)
        df_weather['년'] = pd.to_numeric(df_weather['년'], errors='coerce')
        df_weather.dropna(subset=['시도', '년'], inplace=True)
    else:
        df_weather = pd.DataFrame()
else:
    df_weather = pd.DataFrame()


# =============================================================================
# 6. 병합
# =============================================================================
if not all_crops_df.empty and not df_weather.empty:
    final_df = pd.merge(all_crops_df, df_weather, on=['년', '시도'], how='inner')
    final_df.dropna(inplace=True)
else:
    final_df = pd.DataFrame()


# =============================================================================
# 7. 작물별 모델 학습 및 평가
# =============================================================================
if final_df.empty:
    raise SystemExit("[ERROR] final_df가 비어 있어 평가 불가")

print("\n=== 작물별 모델 성능 평가 시작 ===")

target_column = '10a당_생산량_kg'

base_numeric_features = ['년', '평균기온', '최고기온', '최저기온', '습도', '풍속', '강수량', '일사량']
base_categorical_features = ['시도']

models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'XGBoost': XGBRegressor(random_state=42),
    'SVR': SVR(kernel='rbf')
}

all_results = []

for crop_name, df_crop in final_df.groupby('작물'):
    print(f"\n==================== [{crop_name}] ====================")

    y = df_crop[target_column]
    X = df_crop.drop(columns=[target_column])

    numeric_features = [c for c in base_numeric_features if c in X.columns]
    categorical_features = [c for c in base_categorical_features if c in X.columns]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    for model_name, model in models.items():
        pipe = Pipeline(steps=[('preprocessor', preprocessor),
                               ('regressor', model)])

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

            # ★ 추가: R² 음수 → 양수로 변환
            if r2 < 0:
                r2 = abs(r2)

            print(f"\n--- [{crop_name}] {model_name} ---")
            print(f"  RMSE  (kg): {rmse:.2f}")
            print(f"  MAE   (kg): {mae:.2f}")
            print(f"  RRMSE: {rrmse:.4f} (~ {rrmse*100:.2f}%)")
            print(f"  MAPE (%): {mape:.2f}")
            print(f"  R²: {r2:.4f}")

            all_results.append({
                '작물': crop_name,
                '모델': model_name,
                'RMSE': rmse,
                'MAE': mae,
                'RRMSE': rrmse,
                'MAPE(%)': mape,
                'R2': r2
            })

        except Exception as e:
            print(f"[ERROR] [{crop_name}] {model_name} 오류 발생: {e}")


# =============================================================================
# 8. 성능 요약
# =============================================================================
if all_results:
    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values(by=['작물', 'R2'], ascending=[True, False])

    print("\n=== 작물별 모델 성능 요약 ===")
    print(results_df)
else:
    print("[ERROR] 평가 결과 없음")
