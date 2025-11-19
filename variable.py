import os
import re
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# =============================================================================
# 0. 파일 경로 및 시트 설정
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

# 시도명 매핑 (긴 행정명 → 짧은 시도명)
sido_mapping = {
    '강원특별자치도': '강원', '경기도': '경기', '경상남도': '경남', '경상북도': '경북',
    '광주광역시': '광주', '대구광역시': '대구', '대전광역시': '대전', '부산광역시': '부산',
    '서울특별시': '서울', '세종특별자치시': '세종', '울산광역시': '울산', '인천광역시': '인천',
    '전라남도': '전남', '전라북도': '전북', '제주특별자치도': '제주', '충청남도': '충남',
    '충청북도': '충북', '강원': '강원', '경기': '경기', '경남': '경남', '경북': '경북',
    '광주': '광주', '대구': '대구', '대전': '대전', '부산': '부산', '서울': '서울',
    '세종': '세종', '울산': '울산', '인천': '인천', '전남': '전남', '전북': '전북',
    '제주': '제주', '충남': '충남', '충북': '충북'
}

# =============================================================================
# 1. 데이터 로드
# =============================================================================
dataframes = {}

# 1-1. 기상 데이터(CSV)
weather_path = file_paths['weather']
if os.path.exists(weather_path):
    for enc in ['utf-8-sig', 'cp949', 'euc-kr']:
        try:
            dataframes['weather'] = pd.read_csv(weather_path, encoding=enc)
            print(f"[OK] 기상 데이터 로드 완료 (encoding={enc})")
            break
        except Exception as e:
            print(f"[WARN] 기상 데이터 {enc} 로드 실패: {e}")
    if 'weather' not in dataframes:
        print("[ERROR] 기상 데이터 로드 완전 실패")
else:
    print(f"[ERROR] 기상 데이터 파일 없음: {weather_path}")

# 1-2. 작물 데이터(Excel)
for key in ['cabbage', 'soy', 'onion', 'apple', 'rice']:
    path = file_paths[key]
    sheet = sheet_names[key]
    if os.path.exists(path):
        try:
            df = pd.read_excel(path, sheet_name=sheet, engine='openpyxl')
            dataframes[key] = df
            print(f"[OK] {key} 데이터 로드 완료 ({path}, sheet={sheet})")
        except Exception as e:
            print(f"[ERROR] {key} 데이터 로드 실패: {e}")
    else:
        print(f"[ERROR] {key} 파일 없음: {path}")

# =============================================================================
# 2. 작물 데이터 전처리 함수
# =============================================================================
def process_crop_data(df, crop_name, target_col_pattern, needs_ffill):
    """
    df: 원본 데이터프레임
    crop_name: '가을배추', '콩', '양파', '사과', '벼'
    target_col_pattern: 정규식 패턴 (10a당 생산량 열 찾기용)
    needs_ffill: 시도가 첫 행에만 있고 아래 NaN인 구조인지 여부
    """
    if df is None:
        return None

    # 시도 ffill이 필요한 엑셀(콩, 사과, 벼 등)
    if needs_ffill:
        if '시도' in df.columns:
            df['시도'] = df['시도'].ffill()

    # 10a당 생산량 컬럼 찾기
    target_col = None
    for col in df.columns:
        if re.search(target_col_pattern, str(col)):
            target_col = col
            break
    if target_col is None:
        print(f"[WARN] {crop_name}: 10a당 생산량 컬럼 찾기 실패")
        return None

    # 필수 컬럼 체크
    if not all(c in df.columns for c in ['시도', '년']):
        print(f"[WARN] {crop_name}: '시도' 또는 '년' 컬럼 없음")
        return None

    # 필요한 컬럼만 뽑기
    sub = df[['시도', '년', target_col]].copy()
    sub.rename(columns={target_col: '10a당_생산량_kg'}, inplace=True)
    sub['작물'] = crop_name

    # 타입 정리
    sub['10a당_생산량_kg'] = pd.to_numeric(sub['10a당_생산량_kg'], errors='coerce')
    sub['년'] = pd.to_numeric(sub['년'], errors='coerce')

    # 시도 매핑
    sub['시도'] = sub['시도'].map(sido_mapping)

    # 시도/년/생산량 결측 제거
    sub.dropna(subset=['시도', '년', '10a당_생산량_kg'], inplace=True)

    # 0 이하 값 제거
    sub = sub[sub['10a당_생산량_kg'] > 0]

    return sub

# 2-1. 작물별 처리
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

if not processed_crops:
    print("[ERROR] 처리된 작물 데이터가 없습니다.")
    all_crops_df = pd.DataFrame()
else:
    all_crops_df = pd.concat(processed_crops, ignore_index=True)
    print(f"[OK] 작물 데이터 통합 완료: {all_crops_df.shape}")

# =============================================================================
# 3. 기상 데이터 전처리
# =============================================================================
if 'weather' in dataframes:
    df_weather = dataframes['weather'].copy()

    # 시도 매핑
    if '시도' in df_weather.columns:
        df_weather['시도'] = df_weather['시도'].map(sido_mapping)
    else:
        print("[ERROR] 기상 데이터에 '시도' 컬럼이 없습니다.")
        df_weather = pd.DataFrame()

    # 년 정수 변환
    if '년' in df_weather.columns:
        df_weather['년'] = pd.to_numeric(df_weather['년'], errors='coerce')
    else:
        print("[ERROR] 기상 데이터에 '년' 컬럼이 없습니다.")
        df_weather = pd.DataFrame()

    # 필요 없는 행 제거
    df_weather.dropna(subset=['시도', '년'], inplace=True)

    print(f"[OK] 기상 데이터 전처리 완료: {df_weather.shape}")
else:
    print("[ERROR] 기상 데이터가 로드되지 않았습니다.")
    df_weather = pd.DataFrame()

# =============================================================================
# 4. 작물 + 기상 데이터 병합 (final_df)
# =============================================================================
if all_crops_df.empty or df_weather.empty:
    print("[ERROR] 병합에 사용할 데이터가 비어 있습니다.")
    final_df = pd.DataFrame()
else:
    final_df = pd.merge(all_crops_df, df_weather, on=['년', '시도'], how='inner')
    final_df.dropna(inplace=True)  # 분석 안정성을 위해 결측 제거
    print(f"[OK] 최종 병합 완료: final_df.shape = {final_df.shape}")

# =============================================================================
# 5. VIF + OLS(P-value) 분석
# =============================================================================
if final_df.empty:
    print("[ERROR] final_df가 비어 있어서 분석을 진행할 수 없습니다.")
else:
    print("\n===================== 분석 시작 (VIF / OLS) =====================")

    target_column = '10a당_생산량_kg'

    # 숫자형 후보 (있으면 쓰고, 없으면 자동 필터)
    numeric_candidates = [
        '년', '평균기온', '최고기온', '최저기온',
        '습도', '풍속', '강수량', '일사량'
    ]
    numeric_features = [c for c in numeric_candidates if c in final_df.columns]

    # 범주형
    categorical_candidates = ['시도', '작물']
    categorical_features = [c for c in categorical_candidates if c in final_df.columns]

    # 숫자형 강제 변환
    for col in [target_column] + numeric_features:
        final_df[col] = pd.to_numeric(final_df[col], errors='coerce')

    # 범주형 문자열 변환
    for col in categorical_features:
        final_df[col] = final_df[col].astype(str)

    # 분석용 데이터프레임 구성
    base_cols = [target_column] + numeric_features + categorical_features
    work_df = final_df[base_cols].dropna().copy()

    print(f"[INFO] 분석에 사용되는 행 수: {len(work_df)}")

    # -------------------------------------------------------------------------
    # 5-1. VIF 계산 (numeric_features만 사용)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("① VIF(다중공선성) 분석 결과")
    print("=" * 80)

    if len(numeric_features) > 1:
        X_vif = work_df[numeric_features].astype(float)
        vif_list = []
        for i in range(X_vif.shape[1]):
            vif_value = variance_inflation_factor(X_vif.values, i)
            vif_list.append(vif_value)

        vif_df = pd.DataFrame({
            'feature': numeric_features,
            'VIF': vif_list
        })

        print(vif_df)
        print("\n※ 일반적으로 VIF > 10이면 강한 다중공선성으로 봅니다.")
    else:
        print("⚠ 숫자형 변수가 2개 미만이라 VIF를 계산할 수 없습니다.")

    # -------------------------------------------------------------------------
    # 5-2. OLS 회귀분석 (P-value 확인)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("② OLS 회귀분석 결과 (P-value)")
    print("=" * 80)

    # 숫자형 X
    X_num = work_df[numeric_features].astype(float)

    # 범주형 더미
    if categorical_features:
        X_cat = pd.get_dummies(work_df[categorical_features], drop_first=True)
    else:
        X_cat = pd.DataFrame(index=work_df.index)

    # 합치기
    X_all = pd.concat([X_num, X_cat], axis=1).astype(float)

    # 상수항 추가
    X_ols = sm.add_constant(X_all, has_constant='add')

    # y
    y = work_df[target_column].astype(float).values

    # OLS
    ols_model = sm.OLS(y, X_ols)
    ols_result = ols_model.fit()

    print(ols_result.summary())

    print("\n[p-value 간단 해석]")
    print("- P>|t| 값이 0.05 미만 → 유의미한 변수")
    print("- P>|t| 값이 크고, VIF까지 높으면 → 선형 모형에서 해석 불안정")
    print("  → 이런 이유로 트리 기반 비선형 모델(RandomForest, XGBoost, CatBoost)을 사용하는 근거가 됩니다.")
